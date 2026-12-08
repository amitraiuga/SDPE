#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <vector>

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
);

std::vector<torch::Tensor> local_simplex_8x8_forward(
    torch::Tensor feat4,
    torch::Tensor depth4,
    torch::Tensor valid4,
    torch::Tensor beta_bg,
    double beta_hole,
    torch::Tensor slot_proto,
    torch::Tensor c_init,
    torch::Tensor box_uv4,
    torch::Tensor sigma_uv4,
    torch::Tensor sigma_z,
    torch::Tensor has_z_seed,
    torch::Tensor alpha_exist,
    torch::Tensor tile_cand_ids,
    torch::Tensor K_stride4,
    double inv_tau,
    double gamma_uv,
    double gamma_z,
    double beta_hole_scale
) {
    TORCH_CHECK(feat4.is_cuda(), "feat4 must be CUDA");
    TORCH_CHECK(feat4.dtype() == torch::kFloat16, "feat4 must be float16");
    TORCH_CHECK(slot_proto.dtype() == torch::kFloat16, "slot_proto must be float16");

    feat4 = feat4.contiguous();
    depth4 = depth4.contiguous().float();
    valid4 = valid4.contiguous().float();
    beta_bg = beta_bg.contiguous().float();
    slot_proto = slot_proto.contiguous();
    c_init = c_init.contiguous().float();
    box_uv4 = box_uv4.contiguous().float();
    sigma_uv4 = sigma_uv4.contiguous().float();
    sigma_z = sigma_z.contiguous().float();
    has_z_seed = has_z_seed.contiguous().float();
    alpha_exist = alpha_exist.contiguous().float();
    tile_cand_ids = tile_cand_ids.contiguous().to(torch::kInt32);
    auto k_cpu = K_stride4.contiguous().cpu().to(torch::kFloat32);

    const int B = feat4.size(0);
    const int H4 = feat4.size(2);
    const int W4 = feat4.size(3);
    const int K = slot_proto.size(1);
    const int M = tile_cand_ids.size(3);

    auto opts_f32 = torch::TensorOptions().device(feat4.device()).dtype(torch::kFloat32);
    auto m_local_out = torch::empty({B, M, H4, W4}, opts_f32);
    auto m_bg_out = torch::empty({B, 1, H4, W4}, opts_f32);

    const float* k_ptr = k_cpu.data_ptr<float>();
    float fx = k_ptr[0];
    float fy = k_ptr[4];
    float cx = k_ptr[2];
    float cy = k_ptr[5];

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(feat4.get_device());
    run_local_simplex_8x8_cuda(
        feat4.data_ptr(),
        depth4.data_ptr<float>(),
        valid4.data_ptr<float>(),
        beta_bg.data_ptr<float>(),
        static_cast<float>(beta_hole),
        slot_proto.data_ptr(),
        c_init.data_ptr<float>(),
        box_uv4.data_ptr<float>(),
        sigma_uv4.data_ptr<float>(),
        sigma_z.data_ptr<float>(),
        has_z_seed.data_ptr<float>(),
        alpha_exist.data_ptr<float>(),
        tile_cand_ids.data_ptr<int>(),
        fx, fy, cx, cy,
        static_cast<float>(inv_tau),
        static_cast<float>(gamma_uv),
        static_cast<float>(gamma_z),
        static_cast<float>(beta_hole_scale),
        B, H4, W4, K,
        m_local_out.data_ptr<float>(),
        m_bg_out.data_ptr<float>(),
        stream
    );

    return {m_local_out, m_bg_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("local_simplex_8x8_forward", &local_simplex_8x8_forward, "8x8 Tile Local Simplex Forward (CUDA)");
}