#!/usr/bin/env python3
"""GAE depth of the imagined vs the live frames of closed-loop rollouts, as contact sheets.

Reads ``ep<N>_imagined_vs_live.mp4`` (scripts/run_yam_policy.py): each video frame
is ``imagined | live | |difference|`` (three 320x384 canvases, 2-px gaps), 9 frames
per chunk, frame 0 being the VAE reconstruction of the chunk's input observation.

Every camera slot of both canvases is un-stretched to 4:3 (``--da3-hw``) and
encoded on its own (a one-view set) by the frozen DA3-Giant + GAE-64 codec; depth
is read from the GAE-decoded features by the frozen DPT head.

One PNG per (video, chunk, camera), columns = the chunk's 9 frames, rows:

    imagined RGB | live RGB | imagined GAE depth | live GAE depth | delta log depth

* Single-view depth has no fixed scale. The live map is divided by its own
  median; the imagined map is scaled onto the live one by the median of their
  per-pixel ratio (robust to a region whose depth flips). The colour range is
  shared by every sheet of a camera written in one run, so sheets of different
  rollouts can be compared.
* delta = log(imagined) - log(live) after that scaling: red where the imagined
  surface is nearer than the live one, blue where it is farther.
* AbsRel under each column is mean |imagined - live| / live after that scaling;
  "live vs previous live" is the same number between consecutive live frames
  (4 steps apart), i.e. how much the depth of a nearly unchanged view moves.
  Frame 0's imagined panel is the VAE reconstruction of the live input, so its
  AbsRel is also not a prediction error.
* The text burnt into the head slot's top-left corner is excluded from the
  scaling, the AbsRel and the delta map (drawn as a flat gray box).

``--da3-hw`` defaults to 252x336, about the head slot's own resolution (256x320).
The GAE target cache uses 378x504 on the original 640x480 frames; on these small
canvas slots (wrist: 128x160) that much upsampling made the depth less stable.

``--chunks`` are the 1-based numbers burnt into the video ("chunk 5/10").

Run in the ``gae`` conda env:
    CUDA_VISIBLE_DEVICES=4 python scripts/geometry/rollout_gae_depth_sheets.py \\
        --videos outputs/eval_out/<run>/<date>/checkpoint_step_4032/closed_loop/ep4_imagined_vs_live.mp4 \\
        --chunks 5 6 --out outputs/rollout_gae_depth
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gae_tools as G  # noqa: E402

PANEL_W, GAP, PER_CHUNK = 320, 2, 9
LABEL_BOX = (42, 250)  # canvas rows, cols of the burnt-in text in the head slot
CAMS = [G.CAMERA_SHORT[c] for c in G.CAMERAS]
INK, MUTED, MASK_GRAY = (25, 25, 25), (95, 95, 95), (176, 176, 176)
# blue <-> red around a neutral gray: sign of delta log depth.
DIVERGING = ["#8c2414", "#e07a5b", "#efefef", "#5b8fe0", "#14388c"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True, nargs="+", help="ep<N>_imagined_vs_live.mp4 files")
    p.add_argument("--chunks", required=True, type=int, nargs="+", help="1-based chunk numbers, as labelled in the video")
    p.add_argument("--out", required=True)
    p.add_argument("--cameras", nargs="+", default=CAMS, choices=CAMS)
    p.add_argument("--da3-hw", type=int, nargs=2, default=(252, 336), help="DA3 / GAE input size (multiples of 14)")
    p.add_argument("--tile-hw", type=int, nargs=2, default=(252, 336))
    p.add_argument("--delta-lim", type=float, default=0.3, help="colour limit of |delta log depth|")
    p.add_argument("--batch", type=int, default=18)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def run_name(video: Path) -> str:
    parts = video.resolve().parts
    return parts[parts.index("eval_out") + 1] if "eval_out" in parts else video.parent.name


def load_video(video: Path, chunks):
    """Meta and, per requested chunk, its 9 (imagined canvas, live canvas, executed) frames."""
    import av

    ep = int(re.match(r"ep(\d+)_imagined_vs_live\.mp4", video.name).group(1))
    summary = json.loads((video.parent / f"ep{ep}_summary.json").read_text())
    rollout = video.parent / f"ep{ep}_rollout.npz"
    starts = np.load(rollout)["chunk_starts"] if rollout.exists() else None
    with av.open(str(video)) as c:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    n_chunks = len(frames) // PER_CHUNK
    meta = {"run": run_name(video), "episode": ep, "success": summary.get("success"), "n_chunks": n_chunks,
            "delay": summary.get("settings", {}).get("live_video_delay", 0)}
    out = {}
    for chunk in chunks:
        if not 1 <= chunk <= n_chunks:
            print(f"  {video.name}: no chunk {chunk} (it has {n_chunks}); skipped")
            continue
        start = int(starts[chunk - 1]) if starts is not None else (chunk - 1) * 32
        rows = []
        for j in range(PER_CHUNK):
            a = frames[(chunk - 1) * PER_CHUNK + j]
            executed = float(a[45:, 2 * (PANEL_W + GAP) :].mean()) > 0.3
            rows.append((a[:, :PANEL_W], a[:, PANEL_W + GAP : 2 * PANEL_W + GAP], executed))
        out[chunk] = {"start": start, "frames": rows}
    return meta, out


def to_input(images, hw) -> torch.Tensor:
    """List of HxWx3 uint8 -> (N, 3, h, w) float in [0, 1]."""
    h, w = hw
    arr = [np.asarray(Image.fromarray(x).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) for x in images]
    return torch.from_numpy(np.stack(arr) / 255.0).permute(0, 3, 1, 2).contiguous()


def align(ld: torch.Tensor, ref: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Shift log depth ``ld`` onto ``ref`` by the median of their difference over ``valid``."""
    return ld + (ref - ld)[valid].median()


def abs_rel(ld: torch.Tensor, ref: torch.Tensor, valid: torch.Tensor) -> float:
    return float((torch.exp(align(ld, ref, valid) - ref)[valid] - 1).abs().mean())


def colorize(values: np.ndarray, cmap) -> np.ndarray:
    return (cmap(np.clip(values, 0, 1))[..., :3] * 255).astype(np.uint8)


def tile(arr: np.ndarray, hw, resample=Image.Resampling.BICUBIC) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(arr)).resize((hw[1], hw[0]), resample)


def colorbar(draw, img, xy, size, cmap, ticks, title, font):
    """Horizontal colour bar at ``xy`` with (position in [0, 1], text) ticks below and a title above."""
    x, y = xy
    w, h = size
    img.paste(Image.fromarray(np.repeat(colorize(np.linspace(0, 1, w)[None], cmap), h, axis=0)), (x, y))
    draw.text((x, y - 20), title, fill=INK, font=font)
    for pos, text in ticks:
        tx = x + int(round(pos * (w - 1)))
        draw.line([(tx, y + h), (tx, y + h + 4)], fill=MUTED)
        tw = draw.textlength(text, font=font)
        draw.text((min(max(tx - tw / 2, x), x + w - tw), y + h + 5), text, fill=MUTED, font=font)


def main():
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap

    args = parse_args()
    out_root = Path(args.out)
    device = torch.device(args.device)
    model = G.load_gae(device)
    th, tw = args.tile_hw
    dh, dw = args.da3_hw
    depth_cmap = matplotlib.colormaps["viridis"]
    delta_cmap = LinearSegmentedColormap.from_list("delta", DIVERGING)

    full = torch.ones((dh, dw), dtype=torch.bool, device=device)
    valid_head = full.clone()
    lab_h, lab_w = round(LABEL_BOX[0] * dh / 256), round(LABEL_BOX[1] * dw / 320)
    valid_head[:lab_h, :lab_w] = False
    valid_of = {cam: (valid_head if cam == "head" else full) for cam in CAMS}

    # Pass 1: GAE depth of every slot of every selected frame.
    episodes = []
    for video in (Path(v) for v in args.videos):
        meta, chunks = load_video(video, args.chunks)
        images, index = [], []
        for chunk, data in chunks.items():
            for j, (imagined, live, executed) in enumerate(data["frames"]):
                for kind, canvas in (("imagined", imagined), ("live", live)):
                    if kind == "live" and not executed:
                        continue
                    for cam, img in G.canvas_slots(canvas).items():
                        images.append(np.ascontiguousarray(img))
                        index.append((chunk, j, kind, cam))
        depth = []
        for b in range(0, len(images), args.batch):
            x = to_input(images[b : b + args.batch], (dh, dw)).to(device)
            _, mu = G.encode(model, x[:, None])
            depth.append(G.gae_depth(model, mu, dh, dw))
        log_depth = {key: torch.log(d.clamp_min(1e-4)) for key, d in zip(index, torch.cat(depth))}
        # Live: relative to its own median. Imagined: scaled onto its live frame (its own median without one).
        rel = {}
        for (chunk, j, kind, cam), ld in log_depth.items():
            valid = valid_of[cam]
            live = log_depth.get((chunk, j, "live", cam))
            anchor = ld if live is None else live
            aligned = ld if kind == "live" or live is None else align(ld, live, valid)
            rel[(chunk, j, kind, cam)] = aligned - anchor[valid].median()
        rgb = {key: images[k] for k, key in enumerate(index)}
        episodes.append((video, meta, chunks, rel, rgb))
        print(f"{meta['run']} ep{meta['episode']}: GAE depth of {len(images)} camera frames", flush=True)

    # Colour range of the normalized log depth: one per camera, shared by all sheets of this run.
    limits = {}
    for cam in args.cameras:
        vals = torch.cat([v[valid_of[cam]][::3] for _, _, _, rel, _ in episodes for key, v in rel.items() if key[3] == cam])
        lo, hi = torch.quantile(vals[:: max(1, vals.numel() // 2_000_000)].float(), torch.tensor([0.01, 0.99], device=device))
        limits[cam] = (float(lo), float(hi))

    from matplotlib import font_manager

    ttf = font_manager.findfont("DejaVu Sans")  # has the delta and minus glyphs PIL's default font lacks
    font, small, big = (ImageFont.truetype(ttf, s) for s in (14, 12, 17))
    gutter, pad, head_h, strip_h, foot_h = 150, 4, 100, 40, 78
    row_names = [("imagined", "RGB"), ("live", "RGB"), ("imagined", "GAE depth"), ("live", "GAE depth"),
                 ("Δ log depth", "imagined − live")]
    records = []
    for video, meta, chunks, rel, rgb in episodes:
        out_dir = out_root / meta["run"]
        out_dir.mkdir(parents=True, exist_ok=True)
        verdict = {True: "SUCCESS", False: "FAILURE"}.get(meta["success"], "unlabelled")
        tag = {True: "ok", False: "fail"}.get(meta["success"], "na")
        for chunk, data in chunks.items():
            for cam in args.cameras:
                lo, hi = limits[cam]
                valid = valid_of[cam]
                width = gutter + PER_CHUNK * (tw + pad)
                height = head_h + len(row_names) * (th + pad) + strip_h + foot_h
                sheet = Image.new("RGB", (width, height), "white")
                draw = ImageDraw.Draw(sheet)
                draw.text((8, 6), f"{meta['run']}   ep{meta['episode']}  {verdict}   chunk {chunk}/{meta['n_chunks']}"
                          f"   camera: {cam}", fill=INK, font=big)
                draw.text((8, 32), f"GAE-64 depth of each frame alone (camera slot of the saved 320x384 canvas resized to "
                          f"{dw}x{dh}). Depth has no fixed scale: live is divided by its median, imagined is scaled onto "
                          f"live by the median of their ratio.", fill=MUTED, font=small)
                for r, (a, b) in enumerate(row_names):
                    y = head_h + r * (th + pad)
                    draw.text((8, y + th // 2 - 18), a, fill=INK, font=font)
                    draw.text((8, y + th // 2 + 2), b, fill=MUTED, font=small)
                for j, (_, _, executed) in enumerate(data["frames"]):
                    x = gutter + j * (tw + pad)
                    step = data["start"] + j * 4
                    draw.text((x, head_h - 42), f"frame {j}   step {step}", fill=INK, font=font)
                    note = "input (imagined = VAE recon)" if j == 0 else (
                        f"live: {meta['delay']} steps later" if executed else "not executed")
                    draw.text((x, head_h - 22), note, fill=MUTED, font=small)
                    k_im, k_live = (chunk, j, "imagined", cam), (chunk, j, "live", cam)
                    cells = [tile(rgb[k_im], (th, tw)), None,
                             tile(colorize(((hi - rel[k_im]) / (hi - lo)).cpu().numpy(), depth_cmap), (th, tw)), None, None]
                    if executed:
                        delta = rel[k_im] - rel[k_live]
                        d_rgb = colorize((delta / (2 * args.delta_lim) + 0.5).cpu().numpy(), delta_cmap)
                        d_rgb[~valid.cpu().numpy()] = MASK_GRAY
                        cells[1] = tile(rgb[k_live], (th, tw))
                        cells[3] = tile(colorize(((hi - rel[k_live]) / (hi - lo)).cpu().numpy(), depth_cmap), (th, tw))
                        cells[4] = tile(d_rgb, (th, tw), Image.Resampling.BILINEAR)
                        err = float((torch.exp(delta[valid]) - 1).abs().mean())
                        prev = rel.get((chunk, j - 1, "live", cam))
                        drift = abs_rel(rel[k_live], prev, valid) if prev is not None else float("nan")
                        records.append({"run": meta["run"], "episode": meta["episode"], "success": meta["success"],
                                        "chunk": chunk, "frame": j, "step": step, "camera": cam, "abs_rel": err,
                                        "mean_abs_dlog": float(delta[valid].abs().mean()),
                                        "live_vs_prev_live_abs_rel": drift})
                        y = head_h + len(row_names) * (th + pad)
                        draw.text((x, y), f"AbsRel imagined vs live {100 * err:.1f}%", fill=INK, font=font)
                        if prev is not None:
                            draw.text((x, y + 19), f"live vs previous live {100 * drift:.1f}%", fill=MUTED, font=small)
                    for r, cell in enumerate(cells):
                        y = head_h + r * (th + pad)
                        if cell is None:
                            draw.rectangle([x, y, x + tw - 1, y + th - 1], fill=(238, 238, 238))
                        else:
                            sheet.paste(cell, (x, y))
                y = height - foot_h + 30
                colorbar(draw, sheet, (gutter, y), (300, 14), depth_cmap.reversed(),
                         [(0.0, f"{np.exp(lo):.2f}x"), ((0 - lo) / (hi - lo), "median"), (1.0, f"{np.exp(hi):.2f}x")],
                         "GAE depth / its median  (bright = near, dark = far)", small)
                lim = args.delta_lim
                colorbar(draw, sheet, (gutter + 420, y), (300, 14), delta_cmap,
                         [(0.0, f"-{lim:g} (x{np.exp(-lim):.2f})"), (0.5, "0"), (1.0, f"+{lim:g} (x{np.exp(lim):.2f})")],
                         "Δ log depth:  red = imagined nearer than live,  blue = imagined farther", small)
                if cam == "head":
                    bx = gutter + 420 + 300 + 120
                    draw.rectangle([bx, y, bx + 22, y + 14], fill=MASK_GRAY)
                    draw.text((bx + 30, y - 1), "burnt-in video text: left out of the scaling, AbsRel and Δ", fill=MUTED, font=small)
                path = out_dir / f"ep{meta['episode']:03d}_{tag}_chunk{chunk:02d}_{cam}.png"
                sheet.save(path)
                print(f"  wrote {path}", flush=True)

    if records:
        csv_path = out_root / "metrics.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"wrote {csv_path} ({len(records)} rows)")


if __name__ == "__main__":
    main()
