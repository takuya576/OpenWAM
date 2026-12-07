#!/usr/bin/env python3
"""Draws docs/rgf_gae_overview.png and .pdf (the architecture of Relational Geometry Forcing with the
GAE teacher, docs/rgf_baseline.md), in the style of plot_depth_branch_overview.py.  Any env with matplotlib."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams["pdf.fonttype"] = 42  # text stays text in the PDF

INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
FROZEN, TRAIN, NEW, DATA = "#e9e8e4", "#d6e6f8", "#fbe0d4", "#ffffff"
E_FROZEN, E_TRAIN, E_NEW, E_DATA = "#8d8c86", "#2a78d6", "#eb6834", "#52514e"

W, H = 174, 117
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


def columns(x, y, w, h, title, cols, fc, ec):
    """A wide box with one text column per relation: cols = [(left, right, heading, body), ...]."""
    box(x, y, w, h, title, " ", fc, ec)
    for k, (x0, x1, heading, body) in enumerate(cols):
        if k:
            ax.plot([x0, x0], [y + 0.8, y + h - 5.0], color=ec, lw=1.0, ls=(0, (1, 2)), alpha=0.75)
        xc = (x0 + x1) / 2
        ax.text(xc, y + h - 5.2, heading, ha="center", va="top", fontsize=9, color=INK, fontweight="bold")
        ax.text(xc, y + h - 7.6, body, ha="center", va="top", fontsize=8.8, color=MUTED, linespacing=1.35)


ax.text(
    1,
    H - 1.4,
    "Relational Geometry Forcing with the GAE teacher: architecture",
    fontsize=15,
    color=INK,
    fontweight="bold",
    va="top",
)

# ---- lane 1: the model (video and action streams through the 30 blocks)
Y_ACT, Y_VID = 94.5, 81.5  # heights of the action and the video stream
lane(
    73,
    37,
    "1  Every training step: Video DiT + Action DiT, joint attention in each of the 30 blocks",
    "trainable: 1,353M (Video DiT 332M, Action DiT 1,021M)",
)
box(3, 89.5, 22, 10, "Action tokens", "noised action chunk:\n32 tokens × 1024")
box(3, 75, 22, 13, "Video tokens", "clean frame 0 + 2 noised\nfuture latent frames:\n3 × 12×10 tokens × 3072")
GROUPS = [(31, 48, "Blocks 1–15"), (95, 48, "Blocks 16–30")]
XR = 149  # left edge of the loss boxes
X_VID, X_ACT = 83, 91  # where the heads read the two streams, between the block groups
for x, w, name in GROUPS:
    box(x, 76.5, w, 26, name, "joint\nattention", TRAIN, E_TRAIN, body_y=88.0)
    for y in (Y_ACT, Y_VID):  # the streams pass through the block group
        ax.plot([x + 0.6, x + w - 0.6], [y, y], color=E_TRAIN, lw=1.0, ls=(0, (1, 2)), alpha=0.75, zorder=3)
edges = [25] + [v for x, w, _ in GROUPS for v in (x, x + w)] + [XR]
for a, b in zip(edges[0::2], edges[1::2]):
    arrow((a, Y_ACT), (b, Y_ACT))
    arrow((a, Y_VID), (b, Y_VID))
box(XR, 90, 22, 9, "Action loss", "flow matching, unchanged")
box(XR, 77, 22, 9, "Video loss", "flow matching, unchanged")

# ---- lane 2: the projection heads, the relation matrices and the loss
lane(12, 58, "2  RGF heads and loss (training only)", "total: 16.8M parameters")
X0, X1, X2, X3 = 40, 66, 92, 136  # column edges: intra-frame | cross-view | action-temporal
HEAD_Y, HEAD_H = 51, 14
TOP = HEAD_Y + HEAD_H
box(
    X0,
    HEAD_Y,
    46,
    HEAD_H,
    "Video head",
    "g_vid: two-layer MLP with SiLU,\n3072 → 2048 → 2048",
    NEW,
    E_NEW,
    params="10.5M parameters",
)
box(
    88,
    HEAD_Y,
    X3 - 88,
    HEAD_H,
    "Action head",
    "g_act: two-layer MLP with SiLU,\n1024 → 2048 → 2048",
    NEW,
    E_NEW,
    params="6.3M parameters",
)
for x, y in ((X_VID, Y_VID), (X_ACT, Y_ACT)):
    ax.plot([x], [y], marker="o", ms=4.5, color=E_NEW, zorder=6)
    arrow((x, y), (x, TOP), E_NEW, 2.2)
ax.text(
    X_VID - 1.4,
    TOP + 2.5,
    "video tokens after block 15\n(all 3 latent frames)",
    ha="right",
    va="center",
    fontsize=9,
    color=E_NEW,
    linespacing=1.2,
)
ax.text(
    X_ACT + 1.4,
    TOP + 2.5,
    "action tokens\nafter block 15",
    ha="left",
    va="center",
    fontsize=9,
    color=E_NEW,
    linespacing=1.2,
)

STU_Y, STU_H = 33, 13.5
columns(
    X0,
    STU_Y,
    X3 - X0,
    STU_H,
    "Student relation matrices",
    [
        (X0, X1, "intra-frame", "tokens of one camera view\nin one latent frame"),
        (X1, X2, "cross-view", "tokens of two camera views\nin the same latent frame"),
        (X2, X3, "action-temporal", "the 32 action tokens\n(padded steps left out)"),
    ],
    NEW,
    E_NEW,
)
for x in ((X0 + X1) / 2, (X1 + X2) / 2, (X2 + X3) / 2):
    arrow((x, HEAD_Y), (x, STU_Y + STU_H), E_NEW, 2.2)

TEA_Y, TEA_H = 15, 13.5
columns(
    X0,
    TEA_Y,
    X3 - X0,
    TEA_H,
    "Teacher relation matrices",
    [
        (X0, X1, "intra-frame", "GAE latents of that view,\nresampled to its tokens"),
        (X1, X2, "cross-view", "GAE latents of both views,\nresampled likewise"),
        (
            X2,
            X3,
            "action-temporal",
            "scene vectors of the 32 steps: per-view means\nof the GAE latents of each step's observation",
        ),
    ],
    DATA,
    E_DATA,
)
box(
    3,
    TEA_Y,
    31,
    TEA_H,
    "DA3-Giant + GAE encoder",
    "frozen; run once per dataset,\ncached (same latents as the\nGAE alignment)",
    FROZEN,
    E_FROZEN,
)
arrow((34, TEA_Y + TEA_H / 2), (X0, TEA_Y + TEA_H / 2))

box(
    142,
    22,
    29,
    18,
    "RGF loss",
    "Huber (β = 1) between each\nstudent matrix and its\nteacher matrix; the three\nterms summed, weight 0.5",
    NEW,
    E_NEW,
)
arrow((X3, STU_Y + STU_H / 2), (142, 34.5), E_NEW, 2.2)
arrow((X3, TEA_Y + TEA_H / 2), (142, 27.5))
ax.text(156.5, 18.2, "loss = video + action + 0.5 · RGF", ha="center", va="center", fontsize=9.5, color=INK)
ax.text(
    3,
    63.5,
    "A relation matrix holds the cosine\nsimilarity of every pair in a set of\nvectors. The model's matrices are\n"
    "matched to the teacher's; features\nare never compared directly, so\ntheir widths differ (2048 and 64).\n"
    "The RGF loss also trains the model,\nthrough the tokens the heads read.",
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
    "The heads and the teacher cache are not used, and the model's outputs do not depend on them. The deploy checkpoint\n"
    "has the same keys as before; the heads are saved beside it in their own file (rgf_projector_step_N.safetensors) for analysis only.",
    fontsize=10,
    color=INK,
    va="center",
)

# legend
for k, (fc, ec, t) in enumerate(
    [(FROZEN, E_FROZEN, "frozen"), (TRAIN, E_TRAIN, "fine-tuned"), (NEW, E_NEW, "new, training only")]
):
    ax.add_patch(
        FancyBboxPatch(
            (118 + k * 16, H - 4.7), 3, 2.2, boxstyle="round,pad=0.1,rounding_size=0.5", fc=fc, ec=ec, lw=1.2
        )
    )
    ax.text(122 + k * 16, H - 3.6, t, fontsize=9.5, color=INK, va="center")

docs = Path(__file__).resolve().parents[2] / "docs"
for name, kw in (("rgf_gae_overview.png", {"dpi": 130}), ("rgf_gae_overview.pdf", {})):
    fig.savefig(docs / name, facecolor=SURF, bbox_inches="tight", pad_inches=0.15, **kw)
    print(docs / name)
