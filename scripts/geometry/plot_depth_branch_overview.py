#!/usr/bin/env python3
"""Draws docs/depth_branch_overview.png and .pdf (the architecture of the WAM4D-style depth branch,
docs/depth_branch.md), in the style of plot_gae_alignment_overview.py.  Any env with matplotlib."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams["pdf.fonttype"] = 42  # text stays text in the PDF

INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
FROZEN, TRAIN, NEW, DATA = "#e9e8e4", "#d6e6f8", "#fbe0d4", "#ffffff"
E_FROZEN, E_TRAIN, E_NEW, E_DATA = "#8d8c86", "#2a78d6", "#eb6834", "#52514e"
DASH = (0, (4, 3))

W, H = 174, 110
fig, ax = plt.subplots(figsize=(W / 10, H / 10), facecolor=SURF)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, title, body="", fc=DATA, ec=E_DATA, lw=1.4, body_y=None, params=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
    ax.text(
        x + w / 2,
        y + h - 2.1 if body else y + h / 2,
        title,
        ha="center",
        va="top" if body else "center",
        fontsize=10.5,
        color=INK,
        fontweight="bold",
    )
    if body:
        ax.text(
            x + w / 2,
            y + h - 5.6 if body_y is None else body_y,
            body,
            ha="center",
            va="top" if body_y is None else "center",
            fontsize=8.8,
            color=MUTED,
            linespacing=1.35,
        )
    if params:  # parameter count, at the bottom of the box
        ax.text(
            x + w / 2,
            y + 1.0,
            params,
            ha="center",
            va="bottom",
            fontsize=8.8,
            color=INK,
            fontweight="bold",
            linespacing=1.3,
        )


def arrow(p, q, color=E_DATA, lw=1.6, style="-|>", rad=0.0, ls="-", shrink_a=1):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle=style,
            mutation_scale=13,
            lw=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            linestyle=ls,
            shrinkA=shrink_a,
            shrinkB=1,
            zorder=4,
        )
    )


def lane(y, h, label, note=None):
    ax.add_patch(
        FancyBboxPatch(
            (1, y),
            W - 2,
            h,
            boxstyle="round,pad=0.2,rounding_size=1.5",
            fc="none",
            ec="#cfcec9",
            lw=1.0,
            ls=(0, (5, 4)),
        )
    )
    ax.text(2.6, y + h - 1.6, label, ha="left", va="top", fontsize=11.5, color=INK, fontweight="bold")
    if note:
        ax.text(W - 2.8, y + h - 1.8, note, ha="right", va="top", fontsize=9.5, color=INK, fontweight="bold")


ax.text(
    1,
    H - 1.4,
    "WAM4D-style depth branch for OpenWAM: architecture",
    fontsize=15,
    color=INK,
    fontweight="bold",
    va="top",
)

# ---- lane 1: the model (video and action streams through the 30 blocks)
Y_ACT, Y_VID = 88.0, 75.0  # heights of the action and the video stream
lane(
    66.5,
    37,
    "1  Every training step: Video DiT + Action DiT, joint attention in each of the 30 blocks",
    "trainable: 1,353M (Video DiT 332M, Action DiT 1,021M)",
)
box(3, 83, 22, 10, "Action tokens", "noised action chunk:\n32 tokens × 1024")
box(3, 68.5, 22, 13, "Video tokens", "clean frame 0 + 2 noised\nfuture latent frames:\n3 × 12×10 tokens × 3072")
# block groups: (left edge, width, label); the gaps between them are centred on GAPS
GROUPS = [(31 + 24 * k, 16, f"Blocks {name}") for k, name in enumerate(("1–12", "13–14", "15–16", "17–18", "19–30"))]
GAPS = [51 + 24 * k for k in range(4)]
XR = 149  # left edge of the loss boxes
for x, w, name in GROUPS:
    box(x, 70, w, 26, name, "joint\nattention", TRAIN, E_TRAIN, body_y=81.5)
    for y in (Y_ACT, Y_VID):  # the streams pass through the block group
        ax.plot([x + 0.6, x + w - 0.6], [y, y], color=E_TRAIN, lw=1.0, ls=(0, (1, 2)), alpha=0.75, zorder=3)
edges = [25] + [v for x, w, _ in GROUPS for v in (x, x + w)] + [XR]
for a, b in zip(edges[0::2], edges[1::2]):
    arrow((a, Y_ACT), (b, Y_ACT))
    arrow((a, Y_VID), (b, Y_VID))
box(XR, 83.5, 22, 9, "Action loss", "flow matching, unchanged")
box(XR, 70.5, 22, 9, "Video loss", "flow matching, unchanged")

# ---- lane 2: the depth branch
lane(12, 51.5, "2  Depth branch (training only)", "total: 182.8M parameters (variant: 208.0M)")
ROW, ROW_H = 36, 18.5  # the row of the registers and the depth blocks
TOP = ROW + ROW_H
box(
    3,
    ROW,
    22,
    ROW_H,
    "Registers",
    "a learnable 12×10 grid,\nrepeated for each of the\n8 future video frames:\n960 tokens × 1024",
    NEW,
    E_NEW,
    params="0.12M parameters",
)
for k, gx in enumerate(GAPS):
    box(
        gx - 9,
        ROW,
        18,
        ROW_H,
        f"Depth block {k + 1}",
        f"after block {12 + 2 * k}:\nattention + FFN",
        NEW,
        E_NEW,
        params="39.9M parameters\n(variant: 46.2M)",
    )
    # what the depth block reads: video tokens (always), action tokens (variant)
    xv, xa = gx - 1.5, gx + 1.5
    ax.plot([xv], [Y_VID], marker="o", ms=4.5, color=E_NEW, zorder=6)
    arrow((xv, Y_VID), (xv, TOP), E_NEW, 2.2)
    ax.plot([xa], [Y_ACT], marker="o", ms=4.5, color=E_NEW, zorder=6)
    ax.plot([xa, xa], [Y_ACT, TOP + 2.2], color=E_NEW, lw=1.6, ls=DASH, zorder=5)
    arrow((xa, TOP + 2.4), (xa, TOP), E_NEW, 1.6, shrink_a=0)
    # register states to the readout
    arrow((gx, ROW), (gx, 31), E_NEW, 2.2)
ax.text(
    GAPS[0] - 3.0,
    TOP + 2.5,
    "future-frame\nvideo tokens",
    ha="right",
    va="center",
    fontsize=9,
    color=E_NEW,
    linespacing=1.2,
)
ax.text(
    GAPS[0] + 2.6,
    TOP + 2.5,
    "action tokens\n(variant)",
    ha="left",
    va="center",
    fontsize=9,
    color=E_NEW,
    linespacing=1.2,
)
ax.text(GAPS[0] - 1.0, 33.5, "register states", ha="right", va="center", fontsize=9, color=E_NEW)
arrow((25, ROW + ROW_H / 2), (GAPS[0] - 9, ROW + ROW_H / 2), E_NEW, 2.2)
for a, b in zip(GAPS[:-1], GAPS[1:]):
    arrow((a + 9, ROW + ROW_H / 2), (b - 9, ROW + ROW_H / 2), E_NEW, 2.2)
box(
    42,
    17.5,
    90,
    13.5,
    "Readout",
    "one linear adapter per depth block, summed → two-layer head → GAE latent of each of the 8 future frames:\n"
    "64 channels × 32×40 per camera (a head-view register predicts 4×4 GAE tokens, a wrist-view register 8×8)",
    NEW,
    E_NEW,
    params="23.1M parameters",
)
box(138, 17.5, 15, 16, "Depth loss", "SmoothL1,\nβ = 1,\nweight 1.0", NEW, E_NEW)
box(157, 17.5, 14, 16, "Targets", "GAE latents:\n8 future frames\n× 3 cameras,\n64 ch × 32×40")
box(
    138,
    ROW,
    33,
    ROW_H,
    "DA3-Giant + GAE encoder",
    "frozen; run once per dataset, cached\n(same targets as the GAE alignment)",
    FROZEN,
    E_FROZEN,
)
arrow((132, 25), (138, 25), E_NEW, 2.2)
arrow((157, 25.5), (153, 25.5))
arrow((164, ROW), (164, 33.5), E_DATA, 1.2, shrink_a=0)
ax.text(154.5, 14.6, "loss = video + action + 1.0 · depth", ha="center", va="center", fontsize=9.5, color=INK)
ax.text(
    3,
    33.6,
    "In a depth block the registers of video\nframe t attend to the registers of frame t\nand to the video tokens of the latent\n"
    "frame that holds frame t (in the variant,\nalso to the 32 action tokens). An FFN\nfollows. Nothing attends to a register.\n"
    "The depth loss also trains the model,\nthrough the tokens the registers read.",
    ha="left",
    va="top",
    fontsize=9,
    color=MUTED,
    linespacing=1.4,
)

# ---- lane 3: deployment
lane(1.5, 8, "3  Deployment")
ax.text(
    30,
    5.5,
    "The registers, the depth blocks and the readout are not used, and the model's outputs do not depend on them. The deploy checkpoint\n"
    "has the same keys as before; the branch is saved beside it in its own file (depth_branch_step_N.safetensors) for analysis only.",
    fontsize=10,
    color=INK,
    va="center",
)

# legend
for k, (fc, ec, t) in enumerate(
    [(FROZEN, E_FROZEN, "frozen"), (TRAIN, E_TRAIN, "fine-tuned"), (NEW, E_NEW, "new, training only")]
):
    ax.add_patch(
        FancyBboxPatch((90 + k * 16, H - 4.7), 3, 2.2, boxstyle="round,pad=0.1,rounding_size=0.5", fc=fc, ec=ec, lw=1.2)
    )
    ax.text(94 + k * 16, H - 3.6, t, fontsize=9.5, color=INK, va="center")
ax.plot([143.5, 148.5], [H - 3.6, H - 3.6], color=E_NEW, lw=1.6, ls=DASH)
ax.text(149.8, H - 3.6, "video + action variant only", fontsize=9.5, color=INK, va="center")

docs = Path(__file__).resolve().parents[2] / "docs"
for name, kw in (("depth_branch_overview.png", {"dpi": 130}), ("depth_branch_overview.pdf", {})):
    fig.savefig(docs / name, facecolor=SURF, bbox_inches="tight", pad_inches=0.15, **kw)
    print(docs / name)
