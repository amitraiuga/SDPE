import math
import torch
from dense3d_resolvable.paper1_spatial.backbone_fdr import DenseO2OFDRDecoder, DepthGatedHybridEncoder
from dense3d_resolvable.paper1_spatial.local_simplex import SeedThenRefineLocalSimplexV21
from dense3d_resolvable.paper1_spatial.surface_alignment import (
    SurfaceModeAndSpatialPoseHead,
    build_minimum_variance_mst,
)
from dense3d_resolvable.paper2_identity.morph_ssm import VisibilityGatedMorphSSM
from dense3d_resolvable.paper2_identity.set_identity_contract import FloorPlaneCollisionClusterSolver
from dense3d_resolvable.paper3_behavior.affordance_controls import SceneAffordanceShortcutGate
from dense3d_resolvable.paper3_behavior.fhsds_jepa import (
    FactorizedFHSDSJEPA,
    MultiTimescaleDwellBuffer,
    dirichlet_weighted_sinkhorn,
)
from dense3d_resolvable.paper3_behavior.ui_cielab_viz import render_ui_sparse_action_mask
from dense3d_resolvable.eval.eval_paper2 import set_identity_brier_and_ece


def _scene_512x896(K: int = 24, seed: int = 42):
    torch.manual_seed(seed)
    H4, W4, C = 128, 224, 96
    K_s4 = torch.tensor([[[150.0, 0.0, 112.0], [0.0, 150.0, 64.0], [0.0, 0.0, 1.0]]])
    depth4 = torch.full((1, H4, W4), 2.4)
    valid4 = torch.ones((1, H4, W4))
    feat4 = torch.randn((1, C, H4, W4)) * 0.05
    beta_bg = torch.full((1, H4, W4), -0.5)
    proto = torch.nn.functional.normalize(torch.randn((1, K, C)), dim=-1)
    box_uv4 = torch.stack([
        torch.linspace(24.0, 200.0, K),
        torch.full((K,), 64.0),
    ], dim=-1).unsqueeze(0)
    sigma_uv4 = torch.full((1, K, 2), 8.0)
    sigma_z = torch.full((1, K), 0.15)
    alpha = torch.full((1, K), 0.9)
    return feat4, depth4, valid4, beta_bg, proto, box_uv4, sigma_uv4, sigma_z, alpha, K_s4


def test_backbone_distill_and_depth_hole_gating():
    torch.manual_seed(42)
    enc = DepthGatedHybridEncoder()
    dec = DenseO2OFDRDecoder(k_max=512, m_birth=32)
    rgb = torch.randn(1, 3, 512, 896)
    depth = torch.full((1, 1, 512, 896), 2.4)
    valid = torch.ones(1, 1, 512, 896)

    f4, f8, f16 = enc(rgb, depth, valid)
    kd_loss = enc.offline_dinov3_distill_loss(f8, f16, torch.randn(1, 1024, 64, 112), torch.randn(1, 1024, 32, 56))
    assert torch.isfinite(kd_loss)
    dec_out = dec(f4, f8, active_k=256)
    assert dec_out["box_uv4"].shape == (1, 288, 2)

    feat4, depth4, valid4, beta_bg, proto, box_uv4, sig_uv, sig_z, alpha, K_s4 = _scene_512x896()
    mod = SeedThenRefineLocalSimplexV21(tile_size=8, m_local=8)
    n_g = torch.tensor([[0.0, 0.0, 1.0]])
    d_g = torch.tensor([-2.4])

    depth_hole = depth4.clone()
    valid_hole = valid4.clone()
    depth_hole[:, 56:72, 100:124] = 0.0
    valid_hole[:, 56:72, 100:124] = 0.0

    out_rgb = mod(feat4, torch.zeros_like(depth4), torch.zeros_like(valid4), beta_bg, proto, box_uv4, sig_uv, sig_z, alpha, K_s4, n_g, d_g, use_cuda_ext=False)
    out_hole = mod(feat4, depth_hole, valid_hole, beta_bg, proto, box_uv4, sig_uv, sig_z, alpha, K_s4, n_g, d_g, use_cuda_ext=False)

    assert out_hole.m_local.shape == (1, 8, 128, 224)
    assert out_hole.tile_cand_ids.shape == (1, 16, 28, 8)
    assert torch.allclose(out_rgb.m_local.sum(dim=1) + out_rgb.m_bg.squeeze(1), torch.ones((1, 128, 224)), atol=1e-5)
    assert out_hole.m_local.sum() > 0.5 * out_rgb.m_local.sum()


def test_45deg_tilted_floor_basis_and_mst_chain():
    mod = SeedThenRefineLocalSimplexV21()
    angle = math.radians(45.0)
    n_g = torch.tensor([[0.0, math.sin(angle), math.cos(angle)]])
    u_g, v_g, n_unit = mod.orthonormal_floor_basis(n_g)
    assert torch.allclose((u_g * v_g).sum(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose((u_g * n_unit).sum(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose((v_g * n_unit).sum(), torch.tensor(0.0), atol=1e-5)

    N, J = 40, 5
    X = torch.zeros((N, J, 3))
    for j in range(1, J):
        X[:, j, 0] = j * 0.1 + torch.randn(N) * 1e-4
    adj, _ = build_minimum_variance_mst(X, torch.full((N, 3), 0.5), torch.ones((N, J), dtype=torch.bool))
    expected_edges = {(0, 1), (1, 2), (2, 3), (3, 4)}
    got_edges = {(min(int(i), int(j)), max(int(i), int(j))) for i, j in torch.nonzero(torch.triu(adj, 1) > 0.5)}
    assert got_edges == expected_edges

    args = _scene_512x896()
    s_out = mod(*args[:10], n_g, torch.tensor([-2.4]), use_cuda_ext=False)
    pose = SurfaceModeAndSpatialPoseHead(num_joints=7)
    p_out = pose(torch.randn((1, 3, 128, 224)), s_out.m_local, s_out.tile_cand_ids, s_out.visible_surface_centroid, u_g.squeeze(0), v_g.squeeze(0), n_unit.squeeze(0))
    assert p_out.joints_ego_spatial.shape == (1, 24, 7, 6)

    ui_rgb = render_ui_sparse_action_mask(s_out.m_local, s_out.tile_cand_ids, torch.arange(24).unsqueeze(0) % 8, torch.arange(24).unsqueeze(0) % 12)
    assert ui_rgb.shape == (1, 3, 128, 224)


def test_paper2_set_id_contract_and_paper3_controls_schur_450():
    ssm = VisibilityGatedMorphSSM(id_dim=16, obs_dim=16)
    z0 = torch.randn((2, 16))
    obs = torch.randn((2, 16))
    z_frozen = ssm.step_identity(z0, obs, torch.tensor([0.0, 0.0]))
    assert (z_frozen[0] - z0[0]).norm().item() < 1e-6

    solver = FloorPlaneCollisionClusterSolver(max_horizon=15)
    frame = solver.resolve_frame(
        frame_idx=1,
        track_ids=[101, 102, 103],
        p_floor=torch.tensor([[0.0, 0.0, 2.0], [0.05, 0.0, 2.0], [2.0, 2.0, 2.0]]),
        vis_ext=torch.full((3, 3), 0.25),
        uncertainty_cov=torch.eye(3).unsqueeze(0).repeat(3, 1, 1) * 0.01,
        u_g=torch.tensor([1.0, 0.0, 0.0]),
        v_g=torch.tensor([0.0, 1.0, 0.0]),
        horizon_frames=torch.zeros(3, dtype=torch.long),
        epoch_ids=torch.zeros(3, dtype=torch.long),
    )
    assert frame.candidate_id_set[0] == [101, 102]
    assert frame.candidate_id_set[2] == [103]
    cal = set_identity_brier_and_ece(frame.marginal_id_probs, frame.candidate_id_set, [101, 102, 103])
    assert 0.0 <= cal["set_id_brier"] <= 2.0

    gate = SceneAffordanceShortcutGate()
    aff = torch.ones((4, 16))
    assert torch.all(gate.apply(aff) == 0.0)
    for c in ("coordinate_only", "pose_only", "leave_zone_out", "moved_equipment", "cross_site"):
        gate.record_control_result(c, True)
    assert torch.all(gate.apply(aff) == 1.0)

    fhsds = FactorizedFHSDSJEPA(macro_dim=14, micro_dim=63, state_dim=24, k_macro=8, k_micro=12)
    assert fhsds.dyn_mac.max_eigen_modulus(delta=450.0) <= 1.0 + 1e-6
    out = fhsds(torch.randn((8, 14)), torch.randn((8, 63)), delta_mac=450.0, delta_mic=15.0)
    assert torch.isfinite(out["h_hat_mac"]).all()

    dwell = MultiTimescaleDwellBuffer(fps=30.0)
    st = dwell.update(dwell.init_state(4, 2, torch.device("cpu")), torch.ones((4, 2)))
    assert st.shape == (4, 3, 2)

    q = dirichlet_weighted_sinkhorn(torch.randn((20, 8)), torch.full((8,), 1.0 / 8.0))
    assert torch.allclose(q.sum(dim=-1), torch.ones(20), atol=1e-4)