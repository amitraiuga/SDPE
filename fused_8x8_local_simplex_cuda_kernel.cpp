#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

constexpr int TILE_DIM = 8;
constexpr int M_LOCAL  = 8;
constexpr int C_FEAT   = 96;
constexpr int CHUNK_C  = 16; // half2 stream chunks (16 floats = 8 half2 per chunk)

// Grid: (W4 / 8 = 28, H4 / 8 = 16, B), Block: (8, 8) = 64 threads/block
__global__ void launch_local_simplex_8x8_fwd_kernel(
    const __half* __restrict__ feat4,         // [B, 96, H4, W4]
    const float*  __restrict__ depth4,        // [B, H4, W4]
    const float*  __restrict__ valid4,        // [B, H4, W4] in {0, 1}
    const float*  __restrict__ beta_bg,       // [B, H4, W4]
    const float   beta_hole,                  // scalar hole bias offset
    const __half* __restrict__ slot_proto,    // [B, K, 96]
    const float*  __restrict__ c_init,        // [B, K, 3]
    const float*  __restrict__ box_uv4,       // [B, K, 2]
    const float*  __restrict__ sigma_uv4,     // [B, K, 2]
    const float*  __restrict__ sigma_z,       // [B, K]
    const float*  __restrict__ has_z_seed,    // [B, K] in {0, 1}
    const float*  __restrict__ alpha_exist,   // [B, K] in [0, 1]
    const int*    __restrict__ tile_cand_ids, // [B, Ty, Tx, 8]
    const float fx, const float fy, const float cx, const float cy,
    const float inv_tau, const float gamma_uv, const float gamma_z,
    const float beta_hole_scale,
    const int H4, const int W4, const int K,
    float* __restrict__ m_local_out,          // [B, 8, H4, W4]
    float* __restrict__ m_bg_out              // [B, 1, H4, W4]
) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_DIM + tx;       // 0..63
    const int tile_x = blockIdx.x;
    const int tile_y = blockIdx.y;
    const int b = blockIdx.z;

    const int u = tile_x * TILE_DIM + tx;
    const int v = tile_y * TILE_DIM + ty;

    // Shared memory: FP16 prototypes (8 * 96 * 2B = 1.5 KB) + seeds (~0.3 KB)
    __shared__ int    s_ids[M_LOCAL];
    __shared__ __half s_proto[M_LOCAL][C_FEAT];
    __shared__ float  s_c[M_LOCAL][3];
    __shared__ float  s_uv[M_LOCAL][2];
    __shared__ float  s_inv_sig_uv[M_LOCAL][2];
    __shared__ float  s_inv_sig_z[M_LOCAL];
    __shared__ float  s_has_z[M_LOCAL];
    __shared__ float  s_log_a[M_LOCAL];

    const int num_tiles_x = (W4 + TILE_DIM - 1) / TILE_DIM;
    const int num_tiles_y = (H4 + TILE_DIM - 1) / TILE_DIM;
    const int tile_base = ((b * num_tiles_y + tile_y) * num_tiles_x + tile_x) * M_LOCAL;

    if (tid < M_LOCAL) {
        int kid = tile_cand_ids[tile_base + tid];
        s_ids[tid] = kid;
        if (kid >= 0 && kid < K) {
            float a = fmaxf(alpha_exist[b * K + kid], 1e-6f);
            s_log_a[tid] = logf(a);
            s_c[tid][0] = c_init[(b * K + kid) * 3 + 0];
            s_c[tid][1] = c_init[(b * K + kid) * 3 + 1];
            s_c[tid][2] = c_init[(b * K + kid) * 3 + 2];
            s_uv[tid][0] = box_uv4[(b * K + kid) * 2 + 0];
            s_uv[tid][1] = box_uv4[(b * K + kid) * 2 + 1];
            s_inv_sig_uv[tid][0] = 1.0f / fmaxf(sigma_uv4[(b * K + kid) * 2 + 0], 1e-3f);
            s_inv_sig_uv[tid][1] = 1.0f / fmaxf(sigma_uv4[(b * K + kid) * 2 + 1], 1e-3f);
            s_inv_sig_z[tid] = 1.0f / fmaxf(sigma_z[b * K + kid], 1e-3f);
            s_has_z[tid] = has_z_seed[b * K + kid];
        } else {
            s_log_a[tid] = -1e20f;
            s_has_z[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Cooperative load of 8 x 96 = 768 halfs across 64 threads (12 halfs/thread)
    for (int idx = tid; idx < M_LOCAL * C_FEAT; idx += TILE_DIM * TILE_DIM) {
        int m = idx / C_FEAT;
        int c = idx % C_FEAT;
        int kid = s_ids[m];
        s_proto[m][c] = (kid >= 0 && kid < K)
            ? slot_proto[(b * K + kid) * C_FEAT + c]
            : __float2half(0.0f);
    }
    __syncthreads();

    if (u >= W4 || v >= H4) return;

    const int pix_idx = (b * H4 + v) * W4 + u;
    const float v_mask = (valid4[pix_idx] > 0.5f) ? 1.0f : 0.0f;
    const float z = depth4[pix_idx];
    const float px = z * (static_cast<float>(u) - cx) / fx;
    const float py = z * (static_cast<float>(v) - cy) / fy;
    const float uf = static_cast<float>(u);
    const float vf = static_cast<float>(v);

    // Register-safe: only 8 float accumulators (no float f_reg[96] array)
    float dot[M_LOCAL] = {0.0f};
    const int hw = H4 * W4;
    const int f_base = b * C_FEAT * hw + v * W4 + u;

    for (int c0 = 0; c0 < C_FEAT; c0 += CHUNK_C) {
        __half f_chunk[CHUNK_C];
        #pragma unroll
        for (int dc = 0; dc < CHUNK_C; ++dc) {
            f_chunk[dc] = feat4[f_base + (c0 + dc) * hw];
        }
        #pragma unroll
        for (int m = 0; m < M_LOCAL; ++m) {
            if (s_ids[m] < 0) continue;
            float acc = 0.0f;
            #pragma unroll
            for (int dc = 0; dc < CHUNK_C; dc += 2) {
                __half2 f2 = __halves2half2(f_chunk[dc], f_chunk[dc + 1]);
                __half2 p2 = *reinterpret_cast<const __half2*>(&s_proto[m][c0 + dc]);
                float2 d2 = __half22float2(__hmul2(f2, p2));
                acc += d2.x + d2.y;
            }
            dot[m] += acc;
        }
    }

    float logits[M_LOCAL + 1];
    logits[M_LOCAL] = beta_bg[pix_idx] + (1.0f - v_mask) * beta_hole * beta_hole_scale;
    float max_logit = logits[M_LOCAL];

    #pragma unroll
    for (int m = 0; m < M_LOCAL; ++m) {
        if (s_ids[m] < 0) {
            logits[m] = -1e20f;
            continue;
        }
        float du = (uf - s_uv[m][0]) * s_inv_sig_uv[m][0];
        float dv = (vf - s_uv[m][1]) * s_inv_sig_uv[m][1];
        float pen_2d = gamma_uv * (du * du + dv * dv);

        float z_gate = v_mask * s_has_z[m];
        float dz_norm = fabsf(z - s_c[m][2]) * s_inv_sig_z[m];
        float pen_z = z_gate * gamma_z * dz_norm;

        float l = s_log_a[m] + inv_tau * dot[m] - pen_2d - pen_z;
        logits[m] = l;
        max_logit = fmaxf(max_logit, l);
    }

    float denom = expf(logits[M_LOCAL] - max_logit);
    float exps[M_LOCAL];
    #pragma unroll
    for (int m = 0; m < M_LOCAL; ++m) {
        exps[m] = (s_ids[m] >= 0) ? expf(logits[m] - max_logit) : 0.0f;
        denom += exps[m];
    }
    const float inv_denom = 1.0f / fmaxf(denom, 1e-8f);

    m_bg_out[pix_idx] = expf(logits[M_LOCAL] - max_logit) * inv_denom;
    const int out_base = b * M_LOCAL * hw + v * W4 + u;
    #pragma unroll
    for (int m = 0; m < M_LOCAL; ++m) {
        m_local_out[out_base + m * hw] = exps[m] * inv_denom;
    }
}

extern "C" void run_local_simplex_8x8_cuda(
    const void* feat4_fp16,
    const float* depth4,
    const float* valid4,
    const float* beta_bg,
    float beta_hole,
    const void* slot_proto_fp16,
    const float* c_init,
    const float* box_uv4,
    const float* sigma_uv4,
    const float* sigma_z,
    const float* has_z_seed,
    const float* alpha_exist,
    const int* tile_cand_ids,
    float fx, float fy, float cx, float cy,
    float inv_tau, float gamma_uv, float gamma_z, float beta_hole_scale,
    int B, int H4, int W4, int K,
    float* m_local_out,
    float* m_bg_out,
    cudaStream_t stream
) {
    dim3 block(TILE_DIM, TILE_DIM, 1); // 8 x 8 = 64 threads
    dim3 grid((W4 + TILE_DIM - 1) / TILE_DIM, (H4 + TILE_DIM - 1) / TILE_DIM, B);
    launch_local_simplex_8x8_fwd_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(feat4_fp16),
        depth4, valid4, beta_bg, beta_hole,
        reinterpret_cast<const __half*>(slot_proto_fp16),
        c_init, box_uv4, sigma_uv4, sigma_z, has_z_seed, alpha_exist,
        tile_cand_ids, fx, fy, cx, cy, inv_tau, gamma_uv, gamma_z, beta_hole_scale,
        H4, W4, K, m_local_out, m_bg_out
    );
}