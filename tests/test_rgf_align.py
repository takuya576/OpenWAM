"""Relational Geometry Forcing baseline (openwam/model/rgf_align.py, training.rgf)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from openwam.model.rgf_align import (
    RGF_PROJECTOR_FILE_PREFIX,
    RGFCacheReader,
    RGFConfig,
    _delta_relation,
    apply_head_fp32,
    exclude_rgf_from_state_dict,
    latent_frame_positions,
    rgf_loss,
    rgf_motion_loss,
    rgf_projector_path,
    save_rgf_projector,
    view_token_indices,
)


def test_view_slots_partition_the_canvas_grid():
    idx = view_token_indices()
    assert [len(i) for i in idx] == [80, 20, 20]
    allidx = torch.cat(idx)
    assert sorted(allidx.tolist()) == list(range(120))
    # left wrist = rows 8-11, cols 0-4 of the 12x10 grid
    assert idx[1].tolist()[:5] == [80, 81, 82, 83, 84] and idx[1].tolist()[5] == 90


def test_latent_frame_positions():
    assert latent_frame_positions(9).tolist() == [0, 4, 8]
    assert latent_frame_positions(1).tolist() == [0]
    with pytest.raises(ValueError):
        latent_frame_positions(8)


def _rand_inputs(b=2, f=3, t=6, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    grid = torch.randn(b, f, 120, d, generator=g)
    scene = torch.randn(b, t, 3, d, generator=g)
    return grid, scene


def test_loss_is_zero_when_relations_match_and_scale_invariant():
    grid, scene = _rand_inputs()
    vv = torch.ones(2, 3, dtype=torch.bool)
    av = torch.ones(2, 6, dtype=torch.bool)
    out = rgf_loss(grid * 3.0, grid, vv, scene.reshape(2, 6, -1) * 0.5, scene, av, view_token_indices())
    for k, v in out.items():
        assert v.abs().item() < 1e-6, k
    other, oscene = _rand_inputs(seed=1)
    out2 = rgf_loss(other, grid, vv, oscene.reshape(2, 6, -1), scene, av, view_token_indices())
    assert all(v.item() > 1e-3 for v in out2.values())


def test_invalid_frames_and_padded_steps_do_not_count():
    grid, scene = _rand_inputs()
    feat, sfeat = _rand_inputs(seed=3)
    vv = torch.tensor([[True, True, False], [True, True, True]])
    av = torch.ones(2, 6, dtype=torch.bool)
    av[0, 4:] = False
    za = sfeat.reshape(2, 6, -1)
    base = rgf_loss(feat, grid, vv, za, scene, av, view_token_indices())
    feat2, za2 = feat.clone(), za.clone()
    feat2[0, 2] = torch.randn_like(feat2[0, 2]) * 10  # invalid latent frame
    za2[0, 4:] = torch.randn_like(za2[0, 4:]) * 10  # padded action steps
    moved = rgf_loss(feat2, grid, vv, za2, scene, av, view_token_indices())
    for k in base:
        assert torch.allclose(base[k], moved[k]), k


def test_values_match_a_hand_computation():
    # one view of 2 tokens, 1 latent frame, 2 action steps: every term is the Huber error of one cosine
    s = torch.tensor([[[[1.0, 0.0], [1.0, 1.0]]]])  # student tokens, cos = 1/sqrt2
    g = torch.tensor([[[[1.0, 0.0], [-1.0, 0.0]]]])  # teacher tokens, cos = -1
    e = 1 / 2**0.5 + 1  # |difference| > beta=1 -> |e| - 0.5
    want = e - 0.5
    out = rgf_loss(s, g, None, s[:, 0], g[:, 0].unsqueeze(2), None, [torch.tensor([0, 1])])
    assert out["intra"].item() == pytest.approx(want, rel=1e-5)
    assert out["temporal"].item() == pytest.approx(want, rel=1e-5)
    assert out["cross"].item() == 0.0  # a single view has no view pairs
    # small residual -> quadratic branch: 0.5 e^2
    g2 = torch.tensor([[[[1.0, 0.0], [1.0, 0.8]]]])
    e2 = 1 / 2**0.5 - float(F.cosine_similarity(g2[0, 0, 0], g2[0, 0, 1], dim=0))
    out2 = rgf_loss(s, g2, None, s[:, 0], g2[:, 0].unsqueeze(2), None, [torch.tensor([0, 1])])
    assert out2["intra"].item() == pytest.approx(0.5 * e2**2, rel=1e-4)


# --- motion term (relations of adjacent-latent-frame differences) ---


def test_motion_loss_is_zero_when_difference_relations_match():
    grid, _ = _rand_inputs()
    vv = torch.ones(2, 3, dtype=torch.bool)
    q, _ = torch.linalg.qr(torch.randn(16, 16, generator=torch.Generator().manual_seed(5)))
    # a rotation and a positive scale of the feature space change no relation of the differences
    same = rgf_motion_loss((grid @ q) * 3.0, grid, vv, view_token_indices())
    assert same.abs().item() < 1e-6
    other, _ = _rand_inputs(seed=1)
    assert rgf_motion_loss(other, grid, vv, view_token_indices()).item() > 1e-3
    # a per-frame rotation keeps every per-frame relation (intra and cross are still 0) but not the differences
    q2, _ = torch.linalg.qr(torch.randn(16, 16, generator=torch.Generator().manual_seed(6)))
    per_frame = torch.stack([grid[:, 0] @ q, grid[:, 1] @ q2, grid[:, 2] @ q], dim=1)
    scene = torch.randn(2, 6, 3, 16)
    static = rgf_loss(per_frame, grid, vv, scene.reshape(2, 6, -1), scene, None, view_token_indices())
    assert static["intra"].abs().item() < 1e-6 and static["cross"].abs().item() < 1e-6
    assert rgf_motion_loss(per_frame, grid, vv, view_token_indices()).item() > 1e-3


def test_motion_relation_matches_a_hand_computation():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 5, 4, generator=g)  # 2 frames, 5 tokens
    xn = x / x.norm(dim=-1, keepdim=True)
    d = xn[1] - xn[0]
    for center in (False, True):
        dd = d - d.mean(0, keepdim=True) if center else d
        want = F.cosine_similarity(dd[:, None], dd[None, :], dim=-1)
        got = _delta_relation(x, center=center)
        assert got.shape == (1, 5, 5) and torch.allclose(got[0], want, atol=1e-6), center
    # 2 tokens, no centring: the term is the Huber error of one cosine (here in the linear branch, |e| > 1)
    s = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [-1.0, 0.0]]]])  # differences (-1, 1), (-1, -1): cos 0
    t = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]])  # differences (-1, 1), (1, -1): cos -1
    out = rgf_motion_loss(s, t, None, [torch.tensor([0, 1])], center=False)
    assert out.item() == pytest.approx(0.5, rel=1e-5)  # |0 - (-1)| = 1 = beta -> 0.5 e^2
    out = rgf_motion_loss(s, t, None, [torch.tensor([0, 1])], center=False, beta=0.5)
    assert out.item() == pytest.approx(1.0 - 0.25, rel=1e-5)  # |e| - beta / 2
    with pytest.raises(ValueError):
        rgf_motion_loss(s[:, :1], t[:, :1], None, [torch.tensor([0, 1])])


def test_motion_centering_removes_a_shift_common_to_the_view():
    g = torch.Generator().manual_seed(4)
    d = torch.randn(6, 8, generator=g) * 0.1  # differences of 6 tokens
    shift = torch.randn(8, generator=g)

    def rel_of(delta, center):  # the relation of given differences (the function's last two steps)
        dd = delta - delta.mean(0, keepdim=True) if center else delta
        dn = F.normalize(dd, dim=-1)
        return dn @ dn.T

    assert torch.allclose(rel_of(d, True), rel_of(d + shift, True), atol=1e-5)
    assert (rel_of(d, False) - rel_of(d + shift, False)).abs().max() > 0.5  # uncentred: the shift dominates


def test_motion_only_counts_pairs_of_valid_frames():
    grid, _ = _rand_inputs()
    feat, _ = _rand_inputs(seed=3)
    vi = view_token_indices()
    vv = torch.tensor([[True, True, False], [True, True, True]])
    base = rgf_motion_loss(feat, grid, vv, vi)
    feat2 = feat.clone()
    feat2[0, 2] = torch.randn_like(feat2[0, 2]) * 10  # invalid frame: the pair 1 -> 2 of sample 0 is dropped
    assert torch.allclose(base, rgf_motion_loss(feat2, grid, vv, vi))
    feat3 = feat.clone()
    feat3[0, 1] = torch.randn_like(feat3[0, 1])  # a valid frame of a valid pair does count
    assert not torch.allclose(base, rgf_motion_loss(feat3, grid, vv, vi))
    # a sample whose middle frame is invalid has no valid pair at all
    vv2 = torch.tensor([[True, False, True], [True, True, True]])
    only1 = rgf_motion_loss(feat, grid, vv2, vi)
    feat4 = feat.clone()
    feat4[0] = torch.randn_like(feat4[0])
    assert torch.allclose(only1, rgf_motion_loss(feat4, grid, vv2, vi))
    assert torch.allclose(only1, rgf_motion_loss(feat[1:], grid[1:], None, vi))


def test_fp32_head_matches_the_head_and_trains_bf16_weights():
    from openwam.model.rgf_align import RGFProjector

    torch.manual_seed(0)
    heads = RGFProjector(video_dim=8, action_dim=4, hidden_dim=6, proj_dim=5)
    x = torch.randn(3, 7, 8)
    assert torch.allclose(apply_head_fp32(heads.video, x), heads.video(x), atol=1e-6)
    heads = heads.to(torch.bfloat16)
    y = apply_head_fp32(heads.video, x.to(torch.bfloat16))
    assert y.dtype == torch.float32
    y.pow(2).sum().backward()
    assert heads.video[0].weight.grad is not None and heads.video[0].weight.grad.abs().sum() > 0


def test_config_motion_options():
    from omegaconf import OmegaConf

    node = {"rgf": {"enabled": True, "w_motion": 1.0, "w_intra": 0.0, "w_cross": 0.0, "motion_center": False}}
    cfg = RGFConfig.from_training_cfg(OmegaConf.create(node))
    assert (cfg.w_motion, cfg.w_intra, cfg.w_cross, cfg.w_temporal, cfg.motion_center) == (1.0, 0.0, 0.0, 1.0, False)
    plain = RGFConfig.from_training_cfg(OmegaConf.create({"rgf": {"enabled": True}}))
    assert plain.w_motion == 0.0 and plain.motion_center is True  # default = the paper's RGF
    node["rgf"].update(w_motion=0.0, w_temporal=0.0)
    with pytest.raises(ValueError):
        RGFConfig.from_training_cfg(OmegaConf.create(node))


def test_cache_reader_indexing(tmp_path):
    t, d = 7, 4
    grid = np.arange(t, dtype=np.float16)[:, None, None] * np.ones((t, 120, d), np.float16)
    pool = np.arange(t, dtype=np.float16)[:, None, None] * np.ones((t, 3, d), np.float16)
    np.save(tmp_path / "episode_000003_grid.npy", grid)
    np.save(tmp_path / "episode_000003_pool.npy", pool)
    (tmp_path / "meta.json").write_text(json.dumps({"grid": [12, 10], "dim": d}))
    r = RGFCacheReader(str(tmp_path))
    assert r.grid(3, [0, 4, 9])[:, 0, 0].tolist() == [0, 4, 6]  # past the end repeats the last frame
    assert r.pool(3, [2, 3]).shape == (2, 3, d)


def test_heads_are_kept_out_of_checkpoints_and_saved_separately(tmp_path):
    from safetensors import safe_open

    from openwam.model.rgf_align import RGFConfig, RGFProjector

    heads = RGFProjector(video_dim=8, action_dim=4, hidden_dim=6, proj_dim=5)
    sd = {"video_backbone.dit.x": torch.zeros(1), **{f"rgf_projector.{k}": v for k, v in heads.state_dict().items()}}
    assert list(exclude_rgf_from_state_dict(sd)) == ["video_backbone.dit.x"]

    class _M:
        _rgf_cfg = RGFConfig()

    p = rgf_projector_path(str(tmp_path), 40)
    assert p.endswith(f"{RGF_PROJECTOR_FILE_PREFIX}40.safetensors") and "checkpoint_step_" not in p
    assert save_rgf_projector(p, sd, _M(), 40) == 8
    with safe_open(p, "pt") as f:
        assert set(f.keys()) == set(heads.state_dict()) and f.metadata()["global_step"] == "40"


def _tiny_driver(num_layers=4, dim=32, heads=4):
    from openwam.model.action_backbone.separate_action_dit import ActionDiT
    from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
    from tests.test_openwam_trainer import _MockVideoBackbone

    vb = _MockVideoBackbone(dim=dim, num_layers=num_layers, num_heads=heads)
    ab = ActionDiT(
        action_dim=7,
        dim=dim,
        ffn_dim=2 * dim,
        num_heads=heads,
        num_layers=num_layers,
        video_dim=dim,
        bridge_layers=tuple(range(num_layers)),
        variant="joint_self_attn",
        text_dim=dim,
    )
    return vb, ab, DualSystemMoTDriver(vb, ab, mot_checkpoint_mixed_attn=False)


@torch.no_grad()
def test_driver_captures_action_states_after_the_same_block():
    torch.manual_seed(0)
    vb, ab, drv = _tiny_driver()
    vstate = vb.prepare(latents=torch.zeros(2, 4, 3, 2, 2))
    astate = ab.prepare_state(
        torch.randn(2, 5, 7),
        torch.rand(2),
        context=torch.randn(2, 3, 32),
        context_mask=torch.ones(2, 3, dtype=torch.bool),
    )
    import copy

    v0, a0 = copy.deepcopy(vstate), copy.deepcopy(astate)
    drv.capture_layers = (2,)
    drv.run_joint_loop(vstate, astate)
    # manual reference: run the first two steps with the same pre-built mask
    mask = drv._build_attention_mask(s_video=12, s_action=5, video_tokens_per_frame=4, device=torch.device("cpu"))
    for layer in range(2):
        v0, a0 = drv.step(layer, v0, a0, attn_mask=mask)
    assert torch.allclose(drv.captured[2], v0.hidden_states)
    assert torch.allclose(drv.captured_action[2], a0.payload.x_action)


@pytest.mark.parametrize("motion", ["off", "add", "only"])
def test_compute_loss_end_to_end_with_rgf(motion):
    """Tiny dual-system architecture on CPU: the RGF terms are added with their weight and train the heads."""
    from tests.test_architecture_variants import _build_arch, _run_compute_loss  # noqa: F401
    from tests.test_openwam_trainer import _make_fake_loss_inputs

    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 7,
        "dim": 64,
        "ffn_dim": 128,
        "num_heads": 4,
        "bridge_layers": None,
        "bridge_interval": 1,
        "attention_mask_mode": "mutual",
    }
    arch = _build_arch("dual_system_self_attn", cfg, num_layers=4)
    # the mock's prediction is a fixed 8x8 grid; match the 12x10 canvas latent grid used here
    arch.video_backbone.finalize = lambda st: torch.randn(
        st.hidden_states.shape[0], 16, st.grid_frames, st.grid_height, st.grid_width
    )
    extra = {"off": {}, "add": {"w_motion": 1.0}, "only": {"w_motion": 1.0, "w_intra": 0.0, "w_cross": 0.0}}[motion]
    arch.enable_rgf(RGFConfig(layer=2, proj_dim=16, hidden_dim=16, **extra))
    arch.init_training_schedulers(1000)
    torch.manual_seed(0)
    t_action = 32
    inputs = _make_fake_loss_inputs(B=2, action_dim=7, T_action=t_action, video_dim=64)
    inputs["input_latents"] = torch.randn(2, 16, 3, 12, 10)  # 3 latent frames on the 12x10 canvas grid
    inputs["context"] = torch.randn(2, 4, arch.action_backbone.text_dim)
    inputs["context_mask"] = torch.ones(2, 4, dtype=torch.bool)
    inputs["seq_lens"] = torch.tensor([4, 4])
    inputs["rgf_grid"] = torch.randn(2, 3, 120, 24).half()
    inputs["rgf_grid_valid"] = torch.tensor([[True, True, True], [True, True, False]])
    inputs["rgf_pool"] = torch.randn(2, t_action, 3, 24).half()
    inputs["rgf_pool_valid"] = torch.ones(2, t_action, dtype=torch.bool)
    if arch.uses_proprioception:
        inputs["proprio"] = torch.randn(2, int(arch.action_backbone.state_dim))
    actions = torch.randn(2, t_action, 7)
    # the switch leaves the three RGF terms as they are: same noise draw, motion term off
    torch.manual_seed(1)
    plain_cfg, arch._rgf_cfg = arch._rgf_cfg, RGFConfig(layer=2, proj_dim=16, hidden_dim=16)
    with torch.no_grad():
        plain = arch.compute_loss(**inputs, actions=actions)
    arch._rgf_cfg = plain_cfg
    torch.manual_seed(1)
    out = arch.compute_loss(**inputs, actions=actions)
    for k in ("loss_rgf_intra", "loss_rgf_cross", "loss_rgf_temporal", "loss_video", "loss_action"):
        assert torch.equal(out[k], plain[k]), k
    for k in ("loss_rgf", "loss_rgf_intra", "loss_rgf_cross", "loss_rgf_temporal"):
        assert torch.isfinite(out[k]) and out[k].item() > 0, k
    assert out["loss"].item() == pytest.approx(
        (out["loss_video"] + out["loss_action"] + 0.5 * out["loss_rgf"]).item(), rel=1e-5
    )
    static = out["loss_rgf_intra"] + out["loss_rgf_cross"]
    if motion == "off":
        assert "loss_rgf_motion" not in out
        want = static + out["loss_rgf_temporal"]
    else:
        assert torch.isfinite(out["loss_rgf_motion"]) and out["loss_rgf_motion"].item() > 0
        want = out["loss_rgf_motion"] + out["loss_rgf_temporal"] + (static if motion == "add" else 0.0)
    assert out["loss_rgf"].item() == pytest.approx(float(want), rel=1e-5)
    out["loss"].backward()
    for name in ("video", "action"):
        g = getattr(arch.rgf_projector, name)[0].weight.grad
        assert g is not None and g.abs().sum() > 0, name
    # the deploy checkpoint keeps none of it
    assert not [k for k in exclude_rgf_from_state_dict(arch.state_dict()) if k.startswith("rgf_projector.")]
