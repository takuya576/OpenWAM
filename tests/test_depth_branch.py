"""WAM4D-style depth branch (openwam/model/depth_branch.py, training.depth_branch)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from openwam.model.depth_branch import (
    DEPTH_FILE_PREFIX,
    DepthBranch,
    DepthBranchConfig,
    depth_branch_loss,
    depth_branch_path,
    exclude_depth_branch_from_state_dict,
    load_depth_branch,
    save_depth_branch,
)

VIDEO_DIM, ACTION_DIM, HEADS, HEAD_DIM = 48, 20, 4, 12


def _branch(register_attention="frame", layers=(1, 2), seed=0, read_action=False):
    torch.manual_seed(seed)
    cfg = DepthBranchConfig(
        layers=layers,
        dim=32,
        ffn_dim=64,
        head_hidden_dim=40,
        channels=6,
        register_attention=register_attention,
        read_action=read_action,
    )
    return DepthBranch(VIDEO_DIM, HEADS, HEAD_DIM, cfg, action_dim=ACTION_DIM if read_action else None).eval()


def _levels(n=2, b=2, n_latent=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(b, n_latent, 120, VIDEO_DIM, generator=g) for _ in range(n)]


def _action_levels(n=2, b=2, n_action=32, seed=2):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(b, n_action, ACTION_DIM, generator=g) for _ in range(n)]


@torch.no_grad()
def test_shapes_and_token_count():
    branch = _branch()
    assert branch.registers.shape == (120, 32)  # one 12x10 grid, repeated for every future video frame
    pred = branch(_levels())
    assert pred.shape == (2, 8, 3, 6, 32, 40)  # 8 future frames x 3 cameras, each on a 32x40 grid
    assert torch.isfinite(pred).all()


@torch.no_grad()
def test_registers_of_a_frame_read_only_the_video_tokens_of_its_latent_frame():
    branch = _branch("frame")
    levels = _levels()
    base = branch(levels)
    moved = [lv.clone() for lv in levels]
    for lv in moved:
        lv[:, 1] = torch.randn_like(lv[:, 1])  # change latent frame 2 (video frames 5-8) at every level
    out = branch(moved)
    assert torch.equal(out[:, :4], base[:, :4])  # frames 1-4 read latent frame 1 only
    assert (out[:, 4:] - base[:, 4:]).abs().max() > 1e-3
    # the four frames of one latent frame read the same tokens but are told apart by their time position
    assert (base[:, 0] - base[:, 1]).abs().max() > 1e-4


@torch.no_grad()
def test_register_attention_all_lets_frames_exchange_through_the_registers():
    branch = _branch("all")
    levels = _levels()
    base = branch(levels)
    moved = [lv.clone() for lv in levels]
    moved[0][:, 1] = torch.randn_like(moved[0][:, 1])  # latent frame 2, first depth block only
    out = branch(moved)
    # Frames 1-4 still cannot attend to the tokens of latent frame 2 (first block: unchanged registers),
    # but from the second block on they see the registers of frames 5-8, which did.
    assert (out[:, :4] - base[:, :4]).abs().max() > 1e-5
    one = _branch("all", layers=(1,))
    lv = _levels(n=1)
    base1 = one(lv)
    lv2 = [lv[0].clone()]
    lv2[0][:, 1] = torch.randn_like(lv2[0][:, 1])
    assert torch.allclose(one(lv2)[:, :4], base1[:, :4], atol=1e-6)


@torch.no_grad()
def test_frame_and_all_modes_use_the_same_attention_when_given_the_same_mask():
    """The batched per-frame path equals the masked path restricted to the same visibility."""
    frame = _branch("frame")
    masked = _branch("all")
    masked.load_state_dict(frame.state_dict())
    levels = _levels()
    rope_reg, rope_video, lat_of_frame, mask, rope_action = masked._layout(2, torch.device("cpu"))
    s, f = 120, 8
    frame_of_query = torch.arange(f).repeat_interleave(s)
    mask = mask.clone()
    mask[:, : f * s] = frame_of_query[:, None] == frame_of_query[None, :]  # registers: own frame only
    masked.__dict__["_layout_cache"][(2, "cpu")] = (rope_reg, rope_video, lat_of_frame, mask, rope_action)
    assert torch.allclose(frame(levels), masked(levels), atol=1e-5)


@torch.no_grad()
def test_read_action_registers_of_every_frame_read_the_action_tokens():
    branch = _branch(read_action=True)
    levels, actions = _levels(), _action_levels()
    base = branch(levels, actions)
    assert base.shape == (2, 8, 3, 6, 32, 40) and torch.isfinite(base).all()
    moved = [a.clone() for a in actions]
    moved[0][:, 20:] = torch.randn_like(moved[0][:, 20:])  # the last 12 action steps, first depth block
    out = branch(levels, moved)
    for frame in range(8):  # every frame reads every action token, also those after it
        assert (out[:, frame] - base[:, frame]).abs().max() > 1e-4, frame
    # the video tokens are still read per frame
    video = [lv.clone() for lv in levels]
    for lv in video:
        lv[:, 1] = torch.randn_like(lv[:, 1])
    out = branch(video, actions)
    assert torch.equal(out[:, :4], base[:, :4]) and (out[:, 4:] - base[:, 4:]).abs().max() > 1e-3
    # action tokens are given exactly when the branch reads them
    with pytest.raises(ValueError):
        branch(levels)
    with pytest.raises(ValueError):
        _branch()(levels, actions)
    with pytest.raises(ValueError):
        DepthBranch(VIDEO_DIM, HEADS, HEAD_DIM, DepthBranchConfig(layers=(1,), read_action=True))
    # the video-only branch has no parameter for the action tokens
    assert not [k for k in _branch().state_dict() if "action" in k]
    assert sorted({k.split(".")[2] for k in branch.state_dict() if "action" in k}) == [
        "k_action",
        "norm_action",
        "norm_k_action",
        "v_action",
    ]


def test_read_action_time_positions():
    """Action step i ends at (i + 1) / 4 video frames: the step that leads to frame t has frame t's time."""
    branch = _branch(read_action=True)
    (cos_r, sin_r), _, _, _, (cos_a, sin_a) = branch._layout(2, torch.device("cpu"), 32)
    pairs = HEAD_DIM // 2
    n_t = pairs - 2 * (pairs // 3)
    assert cos_a.shape == (32, pairs)
    for frame in range(1, 9):  # the register of frame t (row t - 1), any grid location: the time pairs
        assert torch.allclose(cos_a[4 * frame - 1, :n_t], cos_r[frame - 1, 0, :n_t], atol=1e-6)
        assert torch.allclose(sin_a[4 * frame - 1, :n_t], sin_r[frame - 1, 0, :n_t], atol=1e-6)
    assert not torch.allclose(cos_a[0, :n_t], cos_a[1, :n_t])  # steps inside one frame are told apart
    # no row or column: those pairs are not rotated
    assert torch.equal(cos_a[:, n_t:], torch.ones(32, pairs - n_t)) and sin_a[:, n_t:].abs().sum() == 0
    # another chunk length spans the same frames
    _, _, _, _, (cos16, _) = branch._layout(2, torch.device("cpu"), 16)
    assert torch.allclose(cos16[1], cos_a[3], atol=1e-6)


@torch.no_grad()
def test_read_action_frame_and_all_modes_agree_under_the_same_mask():
    frame = _branch("frame", read_action=True)
    masked = _branch("all", read_action=True)
    masked.load_state_dict(frame.state_dict())
    levels, actions = _levels(), _action_levels()
    rope_reg, rope_video, lat_of_frame, mask, rope_action = masked._layout(2, torch.device("cpu"), 32)
    s, f = 120, 8
    assert mask.shape == (f * s, f * s + 2 * s + 32) and mask[:, -32:].all()  # every register sees every action
    frame_of_query = torch.arange(f).repeat_interleave(s)
    mask = mask.clone()
    mask[:, : f * s] = frame_of_query[:, None] == frame_of_query[None, :]
    masked.__dict__["_layout_cache"][(2, "cpu", 32)] = (rope_reg, rope_video, lat_of_frame, mask, rope_action)
    assert torch.allclose(frame(levels, actions), masked(levels, actions), atol=1e-5)


def test_read_action_checkpointed_forward_matches_and_trains_every_part():
    branch = _branch(read_action=True).train()
    levels = [lv.requires_grad_(True) for lv in _levels()]
    actions = [a.requires_grad_(True) for a in _action_levels()]
    plain = branch(levels, actions)
    ckpt = branch(levels, actions, use_checkpoint=True)
    assert torch.allclose(plain, ckpt, atol=1e-6)
    ckpt.pow(2).mean().backward()
    missing = [n for n, p in branch.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, missing
    assert all(lv.grad is not None and lv.grad.abs().sum() > 0 for lv in levels)
    assert all(a.grad is not None and a.grad.abs().sum() > 0 for a in actions)  # the loss reaches the action tokens


def test_checkpointed_forward_matches_and_trains_every_part():
    branch = _branch().train()
    levels = [lv.requires_grad_(True) for lv in _levels()]
    plain = branch(levels)
    ckpt = branch(levels, use_checkpoint=True)
    assert torch.allclose(plain, ckpt, atol=1e-6)
    ckpt.pow(2).mean().backward()
    missing = [n for n, p in branch.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, missing
    assert all(lv.grad is not None and lv.grad.abs().sum() > 0 for lv in levels)  # the loss reaches the video tokens


def test_loss_values_and_masking():
    torch.manual_seed(0)
    target = torch.randn(2, 8, 3, 6, 27, 36)
    resized = F.interpolate(target.reshape(-1, 6, 27, 36), size=(32, 40), mode="bilinear", align_corners=False)
    perfect = resized.reshape(2, 8, 3, 6, 32, 40)
    for mode in ("smooth_l1", "mse", "cosine", "cosine_mse"):
        out = depth_branch_loss(perfect, target, None, mode)
        assert out["loss"].abs().item() < 1e-5 and out["cos"].abs().item() < 1e-5, mode
    # SmoothL1 with beta 1: 0.5 e^2 below 1, |e| - 0.5 above
    same = torch.zeros(1, 1, 1, 2, 4, 4)
    assert depth_branch_loss(same + 0.5, same, None, "smooth_l1")["loss"].item() == pytest.approx(0.125)
    assert depth_branch_loss(same + 3.0, same, None, "smooth_l1")["loss"].item() == pytest.approx(2.5)
    assert depth_branch_loss(same + 3.0, same, None, "smooth_l1", beta=2.0)["loss"].item() == pytest.approx(2.0)
    # frames past the end of the episode do not count
    pred = torch.randn(2, 8, 3, 6, 32, 40)
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[0, 5:] = False
    base = depth_branch_loss(pred, target, valid)
    pred2 = pred.clone()
    pred2[0, 5:] += 10.0
    moved = depth_branch_loss(pred2, target, valid)
    assert torch.allclose(base["loss"], moved["loss"]) and torch.allclose(base["cos"], moved["cos"])
    assert not torch.allclose(base["loss"], depth_branch_loss(pred2, target, None)["loss"])


def test_config_parsing_and_validation():
    assert DepthBranchConfig.from_training_cfg({"depth_branch": {"enabled": False}}) is None
    cfg = DepthBranchConfig.from_training_cfg({"depth_branch": {"enabled": True, "layers": [3, 5], "weight": 0.5}})
    assert cfg.layers == (3, 5) and cfg.weight == 0.5 and cfg.loss == "smooth_l1" and cfg.register_attention == "frame"
    assert cfg.read_action is False
    assert DepthBranchConfig.from_training_cfg({"depth_branch": {"enabled": True, "read_action": True}}).read_action
    for bad in ({"loss": "l1"}, {"register_attention": "none"}, {"layers": [5, 3]}, {"layers": [0, 2]}, {"layers": []}):
        with pytest.raises(ValueError):
            DepthBranchConfig.from_training_cfg({"depth_branch": {"enabled": True, **bad}})


def test_branch_is_kept_out_of_checkpoints_and_saved_separately(tmp_path):
    from openwam.deploy.model_loader import _find_latest_checkpoint as find_latest_checkpoint
    from openwam.train.utils.checkpointing import find_latest_weights

    branch = _branch().to(torch.bfloat16)
    state_dict = {"video_backbone.x": torch.zeros(2)}
    state_dict.update({f"depth_branch.{k}": v for k, v in branch.state_dict().items()})
    assert list(exclude_depth_branch_from_state_dict(state_dict)) == ["video_backbone.x"]

    d = str(tmp_path)
    torch.save({}, os.path.join(d, "checkpoint_step_20.safetensors"))  # stand-in deploy file
    path = depth_branch_path(d, 20)
    assert os.path.basename(path) == f"{DEPTH_FILE_PREFIX}20.safetensors" and "checkpoint_step_" not in path
    assert save_depth_branch(path, state_dict, SimpleNamespace(depth_branch=branch), 20) == len(branch.state_dict())
    loaded, info = load_depth_branch(path)
    assert info["global_step"] == 20 and info["config"]["layers"] == [1, 2] and loaded.cfg == branch.cfg
    for k, v in branch.state_dict().items():
        assert torch.equal(loaded.state_dict()[k].to(v.dtype), v), k
    levels = _levels()
    with torch.no_grad():
        assert torch.allclose(loaded.float()(levels), branch.float()(levels), atol=1e-6)
    # Deploy and finetune lookups still pick the deploy checkpoint, never the branch file.
    assert os.path.basename(find_latest_weights(d)) == "checkpoint_step_20.safetensors"
    assert os.path.basename(find_latest_checkpoint(d)) == "checkpoint_step_20.safetensors"


def test_read_action_branch_file_round_trip_and_files_written_before_the_option(tmp_path):
    from safetensors.torch import save_file

    branch = _branch(read_action=True)
    state_dict = {f"depth_branch.{k}": v for k, v in branch.state_dict().items()}
    path = depth_branch_path(str(tmp_path), 7)
    save_depth_branch(path, state_dict, SimpleNamespace(depth_branch=branch), 7)
    loaded, info = load_depth_branch(path)
    assert loaded.cfg == branch.cfg and loaded.action_dim == ACTION_DIM and info["config"]["read_action"] is True
    levels, actions = _levels(), _action_levels()
    with torch.no_grad():
        assert torch.allclose(loaded(levels, actions), branch(levels, actions), atol=1e-6)

    # a file written before read_action existed: no action_dim in the metadata, no read_action in the config
    old = _branch()
    config = {
        "layers": [1, 2],
        "weight": 1.0,
        "loss": "smooth_l1",
        "beta": 1.0,
        "dim": 32,
        "ffn_dim": 64,
        "head_hidden_dim": 40,
        "channels": 6,
        "register_attention": "frame",
    }
    meta = {
        "format": "openwam.depth_branch.v1",
        "global_step": "4032",
        "video_dim": str(VIDEO_DIM),
        "num_heads": str(HEADS),
        "head_dim": str(HEAD_DIM),
        "frames_per_latent": "4",
        "slots": "[[0, 8, 0, 10, 4], [8, 12, 0, 5, 8], [8, 12, 5, 10, 8]]",
        "grid": "[12, 10]",
        "config": __import__("json").dumps(config),
    }
    old_path = str(tmp_path / "depth_branch_step_4032.safetensors")
    save_file({k: v.contiguous() for k, v in old.state_dict().items()}, old_path, metadata=meta)
    loaded, info = load_depth_branch(old_path)
    assert loaded.cfg.read_action is False and loaded.action_dim is None and info["global_step"] == 4032
    with torch.no_grad():
        assert torch.allclose(loaded(levels), old(levels), atol=1e-6)


def test_branch_files_pruned_with_their_checkpoints(tmp_path):
    from openwam.train.utils.checkpointing import finalize_keep_weights_only, manage_checkpoints

    d = str(tmp_path)
    for step in (10, 20, 30):
        for name in (f"checkpoint_step_{step}.safetensors", f"depth_branch_step_{step}.safetensors"):
            open(os.path.join(d, name), "w").close()
    manage_checkpoints(d, keep_last_k=2)
    assert sorted(os.listdir(d)) == [
        "checkpoint_step_20.safetensors",
        "checkpoint_step_30.safetensors",
        "depth_branch_step_20.safetensors",
        "depth_branch_step_30.safetensors",
    ]
    finalize_keep_weights_only(d, keep_last_k=1)
    assert sorted(os.listdir(d)) == ["checkpoint_step_30.safetensors", "depth_branch_step_30.safetensors"]


def _tiny_arch():
    from tests.test_architecture_variants import _build_arch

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
    fixed = {}

    def finalize(st):  # the mock's prediction is a fixed 8x8 grid; return one on the 12x10 canvas grid
        key = tuple(st.hidden_states.shape)
        if key not in fixed:
            fixed[key] = torch.randn(st.hidden_states.shape[0], 16, st.grid_frames, st.grid_height, st.grid_width)
        return fixed[key]

    arch.video_backbone.finalize = finalize
    arch.init_training_schedulers(1000)
    return arch


def _tiny_inputs(arch, t_action=32):
    from tests.test_openwam_trainer import _make_fake_loss_inputs

    inputs = _make_fake_loss_inputs(B=2, action_dim=7, T_action=t_action, video_dim=64)
    inputs["input_latents"] = torch.randn(2, 16, 3, 12, 10)  # 3 latent frames on the 12x10 canvas grid
    inputs["context"] = torch.randn(2, 4, arch.action_backbone.text_dim)
    inputs["context_mask"] = torch.ones(2, 4, dtype=torch.bool)
    inputs["seq_lens"] = torch.tensor([4, 4])
    if arch.uses_proprioception:
        inputs["proprio"] = torch.randn(2, int(arch.action_backbone.state_dim))
    return inputs, torch.randn(2, t_action, 7)


def test_compute_loss_end_to_end_with_depth_branch():
    """Tiny dual-system architecture on CPU: the depth loss is added with its weight, trains the branch,
    reaches the video backbone, and leaves the video and action losses of the model unchanged."""
    arch = _tiny_arch()
    torch.manual_seed(0)
    inputs, actions = _tiny_inputs(arch)
    target = torch.randn(2, 8, 3, 5, 27, 36).half()
    valid = torch.tensor([[True] * 8, [True] * 5 + [False] * 3])

    torch.manual_seed(123)
    plain = arch.compute_loss(**inputs, actions=actions)
    assert "loss_depth" not in plain

    cfg = DepthBranchConfig(layers=(1, 2, 3), weight=0.7, dim=32, ffn_dim=64, head_hidden_dim=40, channels=5)
    arch.enable_depth_branch(cfg)
    assert arch._mot_driver.capture_layers == (1, 2, 3)
    torch.manual_seed(123)
    # without targets in the batch the branch is idle
    assert "loss_depth" not in arch.compute_loss(**inputs, actions=actions)
    torch.manual_seed(123)
    out = arch.compute_loss(**inputs, actions=actions, gae_target=target, gae_valid=valid)
    for k in ("loss_depth", "loss_depth_cos"):
        assert torch.isfinite(out[k]) and out[k].item() > 0, k
    # the branch only reads: the model's own losses are those of the run without it
    assert out["loss_video"].item() == pytest.approx(plain["loss_video"].item(), rel=1e-6)
    assert out["loss_action"].item() == pytest.approx(plain["loss_action"].item(), rel=1e-6)
    assert out["loss"].item() == pytest.approx(
        (out["loss_video"] + out["loss_action"] + 0.7 * out["loss_depth"]).item(), rel=1e-5
    )
    out["loss"].backward()
    missing = [n for n, p in arch.depth_branch.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, missing
    # the deploy checkpoint keeps none of it
    assert not [k for k in exclude_depth_branch_from_state_dict(arch.state_dict()) if k.startswith("depth_branch.")]
    assert any(k.startswith("depth_branch.") for k in arch.state_dict())


def test_depth_loss_gradient_reaches_the_video_tokens_it_reads():
    arch = _tiny_arch()
    arch.enable_depth_branch(DepthBranchConfig(layers=(1, 2), dim=32, ffn_dim=64, head_hidden_dim=40, channels=5))
    torch.manual_seed(0)
    inputs, actions = _tiny_inputs(arch)
    targets = {"gae_target": torch.randn(2, 8, 3, 5, 27, 36), "gae_valid": torch.ones(2, 8, dtype=torch.bool)}
    torch.manual_seed(1)
    arch.compute_loss(**inputs, actions=actions, **targets)
    captured = arch._mot_driver.captured
    assert sorted(captured) == [1, 2]
    depth = arch._compute_depth_branch_loss(targets)
    early, last = torch.autograd.grad(depth["loss"], [captured[1], captured[2]])
    n_tok = 120
    # Only the future latent frames are read, so at the last layer read the clean first frame gets no gradient.
    assert last[:, :n_tok].abs().sum() == 0 and last[:, n_tok:].abs().sum() > 0
    # Earlier layers get it for every token, through the DiT blocks in between: the loss trains the backbone.
    assert early[:, :n_tok].abs().sum() > 0 and early[:, n_tok:].abs().sum() > 0


def test_compute_loss_end_to_end_with_read_action():
    """read_action: the depth loss reaches the action tokens it reads; the model's own losses do not move."""
    targets = {"gae_target": torch.randn(2, 8, 3, 5, 27, 36), "gae_valid": torch.ones(2, 8, dtype=torch.bool)}
    grads = {}
    for read_action in (False, True):
        arch = _tiny_arch()
        torch.manual_seed(0)
        inputs, actions = _tiny_inputs(arch)
        torch.manual_seed(123)
        plain = arch.compute_loss(**inputs, actions=actions)
        cfg = DepthBranchConfig(
            layers=(1, 2), weight=0.7, dim=32, ffn_dim=64, head_hidden_dim=40, channels=5, read_action=read_action
        )
        arch.enable_depth_branch(cfg)
        assert arch.depth_branch.action_dim == (arch.action_backbone.dim if read_action else None)
        torch.manual_seed(123)
        out = arch.compute_loss(**inputs, actions=actions, **targets)
        assert out["loss_video"].item() == pytest.approx(plain["loss_video"].item(), rel=1e-6)
        assert out["loss_action"].item() == pytest.approx(plain["loss_action"].item(), rel=1e-6)
        assert out["loss"].item() == pytest.approx(
            (out["loss_video"] + out["loss_action"] + 0.7 * out["loss_depth"]).item(), rel=1e-5
        )
        driver = arch._mot_driver
        assert sorted(driver.captured_action) == [1, 2] and driver.captured_action[2].shape[1] == 32
        depth = arch._compute_depth_branch_loss(targets)
        grads[read_action] = torch.autograd.grad(
            depth["loss"], [driver.captured_action[2], driver.captured[2]], allow_unused=True
        )
        if read_action:
            out["loss"].backward()
            missing = [n for n, p in arch.depth_branch.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
            assert not missing, missing
            assert not [k for k in exclude_depth_branch_from_state_dict(arch.state_dict()) if "depth_branch" in k]
    # At the last layer read, the action tokens get a gradient from the depth loss only when the registers read them.
    assert grads[False][0] is None or grads[False][0].abs().sum() == 0
    assert grads[True][0] is not None and grads[True][0].abs().sum() > 0
    assert grads[False][1].abs().sum() > 0 and grads[True][1].abs().sum() > 0  # the video tokens always do


def test_depth_branch_is_exclusive_with_the_other_alignment_losses():
    from openwam.model.rgf_align import RGFConfig

    arch = _tiny_arch()
    arch.enable_rgf(RGFConfig(layer=2, proj_dim=16, hidden_dim=16))
    with pytest.raises(ValueError):
        arch.enable_depth_branch(DepthBranchConfig(layers=(1, 2)))
    arch = _tiny_arch()
    with pytest.raises(ValueError):
        arch.enable_depth_branch(DepthBranchConfig(layers=(3, 5)))  # the tiny DiT has 4 blocks
