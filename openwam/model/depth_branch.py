"""WAM4D-style depth branch (``training.depth_branch``): training-only spatial register tokens.

An adaptation of the register branch of WAM4D (arXiv 2606.14048, Sec. 3.2-3.5) to OpenWAM,
used as a baseline next to the GAE alignment (``gae_align.py``) and RGF (``rgf_align.py``).
Description, differences from the paper and checks: ``docs/depth_branch.md``.

What it does
------------
* One learnable register grid (12x10 on the YAM canvas, the grid of the video tokens) is
  repeated for each future video frame: 8 frames x 120 = 960 register tokens.
* After each of ``layers`` DiT blocks (default 12, 14, 16, 18) a depth block updates the
  registers. The registers of video frame t attend to the registers of frame t and to the
  video tokens of the latent frame that holds frame t (the video hidden states after that
  block). No token of the model attends to a register, so the video and action predictions
  do not depend on the branch.
* ``read_action: true`` (not in the paper): the registers of every frame also attend to the
  action tokens of the chunk (the action expert's hidden states after the same block).
* Linear adapters and a small head map the register states after the depth blocks to the
  GAE latent of frame t, which is compared with the cached GAE latent of the recorded frame
  (``dataloader.gae_cache_dir``, the targets of ``training.gae_align``).

Pieces
------
* :class:`DepthBranch`       registers + depth blocks + readout. Lives on the architecture as
  ``depth_branch``. Kept out of the deploy checkpoint; saved for later analysis as
  ``depth_branch_step_N.safetensors`` next to each ``checkpoint_step_N.safetensors``
  (:func:`save_depth_branch` / :func:`load_depth_branch`).
* :func:`depth_branch_loss`  SmoothL1 (WAM4D), MSE or cosine between prediction and target.

Shapes (YAM canvas 384x320, 9 video frames, Wan2.2 VAE + patch 2 -> 3 latent frames of 12x10
tokens): video hidden states of the 2 future latent frames ``(B, 2, 120, D)`` after each of
the 4 blocks -> prediction ``(B, 8, 3, 64, 32, 40)`` = 8 future video frames x 3 cameras, each
camera on a 32x40 grid (the layout of :class:`openwam.model.gae_align.GAEProjector`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from openwam.model.gae_align import YAM_SLOTS

DEPTH_STATE_DICT_PREFIX = "depth_branch."
DEPTH_FILE_PREFIX = "depth_branch_step_"  # must NOT start with "checkpoint_step_" (deploy / pruning globs)
DEPTH_FORMAT = "openwam.depth_branch.v1"
LOSS_MODES = ("smooth_l1", "mse", "cosine", "cosine_mse")
REGISTER_ATTENTION_MODES = ("frame", "all")


@dataclass(frozen=True)
class DepthBranchConfig:
    """``training.depth_branch`` options. See configs/train.yaml for the documented block."""

    layers: Tuple[int, ...] = (12, 14, 16, 18)  # a depth block after this many DiT blocks (1-based; WAM4D default)
    weight: float = 1.0  # lambda_depth (WAM4D: 1)
    loss: str = "smooth_l1"  # WAM4D: SmoothL1
    beta: float = 1.0  # SmoothL1 threshold
    dim: int = 1024  # register width (the action expert's width)
    ffn_dim: int = 4096
    head_hidden_dim: int = 2048
    channels: int = 64  # GAE latent channels
    register_attention: str = "frame"  # frame: registers of one frame see each other; all: all registers (WAM4D)
    read_action: bool = False  # registers also attend to the action tokens of the chunk (not in WAM4D)

    @classmethod
    def from_training_cfg(cls, training_cfg) -> Optional["DepthBranchConfig"]:
        node = training_cfg.get("depth_branch", None) if training_cfg is not None else None
        if node is None or not bool(node.get("enabled", False)):
            return None
        d = cls()
        cfg = cls(
            layers=tuple(int(v) for v in node.get("layers", d.layers)),
            weight=float(node.get("weight", d.weight)),
            loss=str(node.get("loss", d.loss)),
            beta=float(node.get("beta", d.beta)),
            dim=int(node.get("dim", d.dim)),
            ffn_dim=int(node.get("ffn_dim", d.ffn_dim)),
            head_hidden_dim=int(node.get("head_hidden_dim", d.head_hidden_dim)),
            channels=int(node.get("channels", d.channels)),
            register_attention=str(node.get("register_attention", d.register_attention)),
            read_action=bool(node.get("read_action", d.read_action)),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.loss not in LOSS_MODES:
            raise ValueError(f"training.depth_branch.loss must be one of {LOSS_MODES}, got {self.loss!r}")
        if self.register_attention not in REGISTER_ATTENTION_MODES:
            raise ValueError(
                f"training.depth_branch.register_attention must be one of {REGISTER_ATTENTION_MODES}, "
                f"got {self.register_attention!r}"
            )
        if not self.layers or min(self.layers) < 1 or list(self.layers) != sorted(set(self.layers)):
            raise ValueError(
                f"training.depth_branch.layers must be increasing counts of DiT blocks from 1, got {list(self.layers)}"
            )
        if self.beta <= 0:
            raise ValueError("training.depth_branch.beta must be positive")


# --- 3-D RoPE (time, row, column), the channel split of Wan's ---


def _rope_tables(head_dim: int, t_pos: Tensor, grid: Tuple[int, int], theta: float = 10000.0) -> Tuple[Tensor, Tensor]:
    """cos / sin tables ``(len(t_pos), H*W, head_dim // 2)`` for tokens at times ``t_pos`` on an HxW grid."""
    if head_dim % 2:
        raise ValueError(f"depth branch: head_dim must be even, got {head_dim}")
    pairs = head_dim // 2
    n_hw = pairs // 3
    n_t = pairs - 2 * n_hw

    def angles(pos: Tensor, n: int) -> Tensor:
        inv = 1.0 / theta ** (torch.arange(n, dtype=torch.float64) / max(n, 1))
        return torch.outer(pos.to(torch.float64), inv)

    gh, gw = grid
    n = len(t_pos)
    ang = torch.cat(
        [
            angles(t_pos, n_t).view(n, 1, 1, n_t).expand(n, gh, gw, n_t),
            angles(torch.arange(gh), n_hw).view(1, gh, 1, n_hw).expand(n, gh, gw, n_hw),
            angles(torch.arange(gw), n_hw).view(1, 1, gw, n_hw).expand(n, gh, gw, n_hw),
        ],
        dim=-1,
    ).reshape(n, gh * gw, pairs)
    return ang.cos().float(), ang.sin().float()


def _rope_time_table(head_dim: int, t_pos: Tensor, theta: float = 10000.0) -> Tuple[Tensor, Tensor]:
    """cos / sin tables ``(len(t_pos), head_dim // 2)`` for tokens with a time and no grid position.

    The time pairs are those of :func:`_rope_tables`; the row and column pairs are not rotated.
    """
    pairs = head_dim // 2
    n_t = pairs - 2 * (pairs // 3)
    inv = 1.0 / theta ** (torch.arange(n_t, dtype=torch.float64) / max(n_t, 1))
    ang = torch.zeros(len(t_pos), pairs, dtype=torch.float64)
    ang[:, :n_t] = torch.outer(t_pos.to(torch.float64), inv)
    return ang.cos().float(), ang.sin().float()


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor, num_heads: int) -> Tensor:
    """Rotate the channel pairs of every head. ``x`` (..., S, heads * head_dim); ``cos`` / ``sin`` (..., S, head_dim // 2)."""
    shape = x.shape
    xf = x.float().reshape(*shape[:-1], num_heads, -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
    out = torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1)
    return out.reshape(shape).to(x.dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class DepthBlock(nn.Module):
    """One depth block: the registers attend to registers and to video tokens, then an FFN.

    Queries are the registers only, so the video tokens are read and never written. The
    registers and the video tokens have their own key / value projections into the shared
    ``num_heads * head_dim`` attention space, as the two experts of the MoT have. With
    ``action_dim`` the block also has key / value projections for the action tokens, and the
    registers attend to them as well.
    """

    def __init__(
        self,
        dim: int,
        video_dim: int,
        num_heads: int,
        head_dim: int,
        ffn_dim: int,
        eps: float = 1e-6,
        action_dim: Optional[int] = None,
    ):
        super().__init__()
        attn_dim = num_heads * head_dim
        self.num_heads = int(num_heads)
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.q = nn.Linear(dim, attn_dim)
        self.k = nn.Linear(dim, attn_dim)
        self.v = nn.Linear(dim, attn_dim)
        self.norm_q = _RMSNorm(attn_dim, eps=eps)
        self.norm_k = _RMSNorm(attn_dim, eps=eps)
        self.norm_video = nn.LayerNorm(video_dim, eps=eps)
        self.k_video = nn.Linear(video_dim, attn_dim)
        self.v_video = nn.Linear(video_dim, attn_dim)
        self.norm_k_video = _RMSNorm(attn_dim, eps=eps)
        self.reads_action = action_dim is not None
        if self.reads_action:
            self.norm_action = nn.LayerNorm(action_dim, eps=eps)
            self.k_action = nn.Linear(action_dim, attn_dim)
            self.v_action = nn.Linear(action_dim, attn_dim)
            self.norm_k_action = _RMSNorm(attn_dim, eps=eps)
        self.o = nn.Linear(attn_dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))

    def forward(
        self,
        reg: Tensor,
        video: Tensor,
        rope_reg: Tuple[Tensor, Tensor],
        rope_video: Tuple[Tensor, Tensor],
        lat_of_frame: Tensor,
        mask: Optional[Tensor],
        action: Optional[Tensor] = None,
        rope_action: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tensor:
        """``reg`` (B, F, S, dim) registers of F video frames; ``video`` (B, L, S, video_dim) tokens of L latent frames.

        ``mask`` None: the registers of frame f see the registers of frame f and the video tokens of
        latent frame ``lat_of_frame[f]``. Otherwise ``mask`` (F*S, F*S + L*S [+ A]) bool, True = visible.
        ``action`` (B, A, action_dim), for a block built with ``action_dim``: the A action tokens are
        keys of every register (the last A columns of ``mask``).
        """
        from openwam.model.kernels.attention import sdpa

        b, f, s, _ = reg.shape
        n = self.num_heads
        h = self.norm1(reg)
        q = _apply_rope(self.norm_q(self.q(h)), *rope_reg, n)
        k = _apply_rope(self.norm_k(self.k(h)), *rope_reg, n)
        v = self.v(h)
        z = self.norm_video(video)
        kz = _apply_rope(self.norm_k_video(self.k_video(z)), *rope_video, n)
        vz = self.v_video(z)

        def heads(x: Tensor, batch: int) -> Tensor:  # (..., A) -> (batch, heads, tokens, head_dim)
            return x.reshape(batch, -1, n, x.shape[-1] // n).transpose(1, 2)

        if self.reads_action != (action is not None):
            raise ValueError(
                "depth block: action tokens must be given exactly when the block was built with action_dim"
            )
        if mask is None:
            keys = [k, kz[:, lat_of_frame]]  # each (B, F, S, attn)
            values = [v, vz[:, lat_of_frame]]
        else:
            keys = [k.reshape(b, f * s, -1), kz.reshape(b, -1, kz.shape[-1])]
            values = [v.reshape(b, f * s, -1), vz.reshape(b, -1, vz.shape[-1])]
        if action is not None:
            a = self.norm_action(action)
            ka = _apply_rope(self.norm_k_action(self.k_action(a)), *rope_action, n)  # (B, A, attn)
            va = self.v_action(a)
            if mask is None:  # the same action tokens for the registers of every frame
                ka = ka[:, None].expand(b, f, *ka.shape[1:])
                va = va[:, None].expand(b, f, *va.shape[1:])
            keys.append(ka)
            values.append(va)
        if mask is None:
            keys, values = torch.cat(keys, dim=2), torch.cat(values, dim=2)
            out = sdpa(heads(q, b * f), heads(keys, b * f), heads(values, b * f))
        else:
            keys, values = torch.cat(keys, dim=1), torch.cat(values, dim=1)
            out = sdpa(heads(q, b), heads(keys, b), heads(values, b), attn_mask=mask)
        out = out.transpose(1, 2).reshape(b, f, s, -1)
        reg = reg + self.o(out)
        return reg + self.ffn(self.norm2(reg))


class GAEReadout(nn.Module):
    """Register states after the depth blocks -> GAE latent patches.

    One linear adapter per depth block (WAM4D's projection P_g), summed, then a two-layer head.
    A register in the head view predicts 4x4 GAE tokens and one in a wrist view 8x8, so every
    camera is predicted on the same grid (32x40), as in :class:`openwam.model.gae_align.GAEProjector`.
    """

    def __init__(
        self,
        dim: int,
        n_levels: int,
        hidden_dim: int,
        channels: int,
        slots: Sequence[Tuple[int, int, int, int, int]],
        grid: Tuple[int, int],
    ):
        super().__init__()
        sizes = {((r1 - r0) * s, (c1 - c0) * s) for r0, r1, c0, c1, s in slots}
        if len(sizes) != 1:
            raise ValueError(f"GAEReadout: every slot must give the same target grid, got {sorted(sizes)}")
        self.slots = tuple(tuple(int(v) for v in s) for s in slots)
        self.grid = (int(grid[0]), int(grid[1]))
        self.out_size = next(iter(sizes))
        self.channels = int(channels)
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_levels)])
        self.adapters = nn.ModuleList([nn.Linear(dim, hidden_dim) for _ in range(n_levels)])
        self.mid = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.ModuleDict(
            {str(s): nn.Linear(hidden_dim, s * s * self.channels) for s in sorted({s[4] for s in self.slots})}
        )

    def forward(self, levels: Sequence[Tensor]) -> Tensor:
        """``levels[i]`` (B, F, S, dim) -> (B, F, n_slots, C, h, w)."""
        b, f, _, _ = levels[0].shape
        gh, gw = self.grid
        c = self.channels
        x = sum(adapter(norm(level)) for adapter, norm, level in zip(self.adapters, self.norms, levels))
        x = F.silu(self.mid(F.silu(x))).reshape(b, f, gh, gw, -1)
        outs = []
        for r0, r1, c0, c1, s in self.slots:
            y = self.out[str(s)](x[:, :, r0:r1, c0:c1])  # (B, F, h, w, s*s*C)
            h, w = r1 - r0, c1 - c0
            y = y.reshape(b, f, h, w, s, s, c).permute(0, 1, 6, 2, 4, 3, 5)  # (B, F, C, h, s, w, s)
            outs.append(y.reshape(b, f, c, h * s, w * s))
        return torch.stack(outs, dim=2)


class DepthBranch(nn.Module):
    """Spatial register tokens, the depth blocks that update them and the GAE readout."""

    def __init__(
        self,
        video_dim: int,
        num_heads: int,
        head_dim: int,
        cfg: DepthBranchConfig,
        *,
        frames_per_latent: int = 4,
        slots: Sequence[Tuple[int, int, int, int, int]] = YAM_SLOTS,
        grid: Tuple[int, int] = (12, 10),
        action_dim: Optional[int] = None,
    ):
        super().__init__()
        cfg.validate()
        if cfg.read_action and action_dim is None:
            raise ValueError("depth branch: read_action needs action_dim, the width of the action tokens")
        self.cfg = cfg
        self.action_dim = int(action_dim) if cfg.read_action else None
        self.video_dim = int(video_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.frames_per_latent = int(frames_per_latent)
        self.grid = (int(grid[0]), int(grid[1]))
        self.registers = nn.Parameter(torch.zeros(self.grid[0] * self.grid[1], cfg.dim))
        nn.init.trunc_normal_(self.registers, std=0.02)
        self.blocks = nn.ModuleList(
            [
                DepthBlock(
                    cfg.dim, self.video_dim, self.num_heads, self.head_dim, cfg.ffn_dim, action_dim=self.action_dim
                )
                for _ in cfg.layers
            ]
        )
        self.readout = GAEReadout(cfg.dim, len(cfg.layers), cfg.head_hidden_dim, cfg.channels, slots, self.grid)

    def _layout(self, n_latent: int, device: torch.device, n_action: int = 0):
        """RoPE tables, the latent frame of each video frame and the attention mask, for ``n_latent`` latent frames.

        Time is counted in video frames: the register of future frame t (1-based) sits at t, and
        latent frame j (1-based among the future ones) at the last video frame it holds, j * K.
        The ``n_action`` action steps of the chunk span the same F future frames: step i (0-based)
        sits at the time it ends, (i + 1) * F / n_action, so the step that leads to frame t has the
        time of the register of frame t. Action tokens have no row or column.
        The tables are constants kept outside the state dict (a dtype cast of the module must not
        round them), built once per device.
        """
        cache = self.__dict__.setdefault("_layout_cache", {})
        key = (int(n_latent), str(device)) if not n_action else (int(n_latent), str(device), int(n_action))
        if key not in cache:
            k = self.frames_per_latent
            f = n_latent * k
            s = self.grid[0] * self.grid[1]
            t_reg = torch.arange(1, f + 1)
            t_lat = torch.arange(1, n_latent + 1) * k
            lat_of_frame = (t_reg - 1) // k
            mask = None
            if self.cfg.register_attention == "all":
                mask = torch.ones(f * s, f * s + n_latent * s + n_action, dtype=torch.bool)
                frame_of_query = torch.arange(f).repeat_interleave(s)
                lat_of_key = torch.arange(n_latent).repeat_interleave(s)
                mask[:, f * s : f * s + n_latent * s] = lat_of_frame[frame_of_query][:, None] == lat_of_key[None, :]
                mask = mask.to(device)
            rope_action = None
            if n_action:
                t_act = torch.arange(1, n_action + 1, dtype=torch.float64) * (f / n_action)
                rope_action = tuple(t.to(device) for t in _rope_time_table(self.head_dim, t_act))
            cache[key] = (
                tuple(t.to(device) for t in _rope_tables(self.head_dim, t_reg, self.grid)),
                tuple(t.to(device) for t in _rope_tables(self.head_dim, t_lat, self.grid)),
                lat_of_frame.to(device),
                mask,
                rope_action,
            )
        return cache[key]

    def forward(
        self,
        video_levels: Sequence[Tensor],
        action_levels: Optional[Sequence[Tensor]] = None,
        use_checkpoint: bool = False,
    ) -> Tensor:
        """``video_levels[i]`` (B, L, S, video_dim): video hidden states of the L future latent frames after
        ``cfg.layers[i]`` DiT blocks -> GAE latents (B, L * frames_per_latent, n_slots, C, h, w).

        ``action_levels[i]`` (B, A, action_dim): the action tokens after the same blocks; required with
        ``cfg.read_action`` and refused without it.
        ``use_checkpoint`` recomputes each depth block in the backward pass instead of storing
        its activations (training only).
        """
        if len(video_levels) != len(self.blocks):
            raise ValueError(f"depth branch: {len(video_levels)} video levels for {len(self.blocks)} depth blocks")
        if self.cfg.read_action != (action_levels is not None):
            raise ValueError(
                f"depth branch: read_action={self.cfg.read_action} but action levels were "
                f"{'not ' if action_levels is None else ''}given"
            )
        if action_levels is not None and len(action_levels) != len(self.blocks):
            raise ValueError(f"depth branch: {len(action_levels)} action levels for {len(self.blocks)} depth blocks")
        b, n_latent, s, _ = video_levels[0].shape
        if s != self.grid[0] * self.grid[1]:
            raise ValueError(f"depth branch: {s} tokens per latent frame, expected {self.grid[0]}x{self.grid[1]}")
        n_action = action_levels[0].shape[1] if action_levels is not None else 0
        rope_reg, rope_video, lat_of_frame, mask, rope_action = self._layout(n_latent, video_levels[0].device, n_action)
        dtype = self.registers.dtype
        reg = self.registers.view(1, 1, s, -1).expand(b, n_latent * self.frames_per_latent, s, -1)
        states = []
        for i, (block, video) in enumerate(zip(self.blocks, video_levels)):
            video = video.to(dtype)
            action = action_levels[i].to(dtype) if action_levels is not None else None

            def run(r: Tensor, z: Tensor, a: Optional[Tensor] = None, block: DepthBlock = block) -> Tensor:
                return block(r, z, rope_reg, rope_video, lat_of_frame, mask, a, rope_action)

            args = (reg, video) if action is None else (reg, video, action)
            if use_checkpoint and self.training:
                reg = torch.utils.checkpoint.checkpoint(run, *args, use_reentrant=False)
            else:
                reg = run(*args)
            states.append(reg)
        return self.readout(states)


def depth_branch_loss(
    pred: Tensor, target: Tensor, valid: Optional[Tensor], mode: str = "smooth_l1", beta: float = 1.0
) -> Dict[str, Tensor]:
    """Depth-branch loss and the cosine distance of the same prediction.

    pred    (B, T, S, C, h, w)    readout (any float dtype; compared in float32)
    target  (B, T, S, C, h0, w0)  cached GAE latents; each camera grid is resized to (h, w)
    valid   (B, T) bool or None   False for frames past the end of the episode

    Returns ``{"loss": ..., "cos": ...}``. ``loss`` follows ``mode``; ``cos`` is always
    ``1 - cosine similarity`` over the channels (the metric of ``training.gae_align``), for logging.
    Both are averaged inside each camera first, then over cameras, valid frames and samples.
    """
    b, t, s, c, h, w = pred.shape
    if target.shape[:4] != (b, t, s, c):
        raise ValueError(f"depth_branch_loss: prediction {tuple(pred.shape)} vs target {tuple(target.shape)}")
    if mode not in LOSS_MODES:
        raise ValueError(f"depth_branch_loss: mode must be one of {LOSS_MODES}, got {mode!r}")
    pred = pred.float()
    tgt = target.reshape(b * t * s, c, *target.shape[-2:]).float()
    if tgt.shape[-2:] != (h, w):
        tgt = F.interpolate(tgt, size=(h, w), mode="bilinear", align_corners=False)
    tgt = tgt.reshape(b, t, s, c, h, w)
    cos = 1.0 - F.cosine_similarity(pred, tgt, dim=3, eps=1e-6)  # (B, T, S, h, w)
    if mode == "smooth_l1":
        per = F.smooth_l1_loss(pred, tgt, beta=beta, reduction="none").mean(dim=3)
    elif mode == "mse":
        per = (pred - tgt).pow(2).mean(dim=3)
    elif mode == "cosine":
        per = cos
    else:  # cosine_mse
        per = cos + (pred - tgt).pow(2).mean(dim=3)

    def reduce(x: Tensor) -> Tensor:
        x = x.mean(dim=(3, 4))  # (B, T, S): mean over the locations of one camera
        if valid is None:
            return x.mean()
        wgt = valid.to(x.dtype)[:, :, None].expand_as(x)
        return (x * wgt).sum() / wgt.sum().clamp_min(1.0)

    return {"loss": reduce(per), "cos": reduce(cos.detach())}


def exclude_depth_branch_from_state_dict(state_dict: dict) -> dict:
    """Drop the training-only branch so checkpoints deploy and warm-start like any other."""
    return {k: v for k, v in state_dict.items() if not k.startswith(DEPTH_STATE_DICT_PREFIX)}


def depth_branch_path(output_dir: str, global_step: int) -> str:
    return str(Path(output_dir) / f"{DEPTH_FILE_PREFIX}{int(global_step)}.safetensors")


def save_depth_branch(path: str, state_dict: dict, model, global_step: int) -> int:
    """Write the branch weights of a gathered architecture ``state_dict`` to their own file.

    The safetensors metadata holds everything needed to rebuild the module
    (:func:`load_depth_branch`). Returns the number of tensors written.
    """
    from safetensors.torch import save_file

    branch = model.depth_branch
    tensors = {
        k[len(DEPTH_STATE_DICT_PREFIX) :]: v.detach().contiguous().cpu()
        for k, v in state_dict.items()
        if k.startswith(DEPTH_STATE_DICT_PREFIX)
    }
    expected = set(branch.state_dict().keys())
    if set(tensors) != expected:
        raise RuntimeError(
            f"save_depth_branch: state dict has branch keys {sorted(tensors)[:4]}..., expected {sorted(expected)[:4]}..."
        )
    meta = {
        "format": DEPTH_FORMAT,
        "global_step": str(int(global_step)),
        "video_dim": str(branch.video_dim),
        "action_dim": "" if branch.action_dim is None else str(branch.action_dim),
        "num_heads": str(branch.num_heads),
        "head_dim": str(branch.head_dim),
        "frames_per_latent": str(branch.frames_per_latent),
        "slots": json.dumps([list(s) for s in branch.readout.slots]),
        "grid": json.dumps(list(branch.grid)),
        "config": json.dumps(asdict(branch.cfg)),
        "note": "training-only depth branch of training.depth_branch; not part of the deploy checkpoint",
    }
    tmp = f"{path}.tmp"
    save_file(tensors, tmp, metadata=meta)
    Path(tmp).replace(path)
    return len(tensors)


def load_depth_branch(path: str, map_location: str = "cpu", dtype: Optional[torch.dtype] = None):
    """Rebuild a saved branch for analysis. Returns ``(DepthBranch, metadata dict)``."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(path, "pt") as f:
        meta = dict(f.metadata() or {})
    if meta.get("format") != DEPTH_FORMAT:
        raise ValueError(f"load_depth_branch: {path} is not a {DEPTH_FORMAT} file (format={meta.get('format')!r})")
    raw = json.loads(meta["config"])
    raw["layers"] = tuple(raw["layers"])
    cfg = DepthBranchConfig(**raw)
    branch = DepthBranch(
        video_dim=int(meta["video_dim"]),
        num_heads=int(meta["num_heads"]),
        head_dim=int(meta["head_dim"]),
        cfg=cfg,
        frames_per_latent=int(meta["frames_per_latent"]),
        slots=[tuple(s) for s in json.loads(meta["slots"])],
        grid=tuple(json.loads(meta["grid"])),
        action_dim=int(meta["action_dim"]) if meta.get("action_dim") else None,
    )
    branch.load_state_dict(load_file(path, device=map_location), strict=True)
    branch = branch.to(map_location)
    if dtype is not None:
        branch = branch.to(dtype)
    info = {
        "global_step": int(meta["global_step"]),
        "config": json.loads(meta["config"]),
        "grid": json.loads(meta["grid"]),
    }
    return branch.eval(), info
