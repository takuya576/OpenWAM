# Relational Geometry Forcing (RGF) baseline

A re-implementation of *Relational Geometry Forcing for World Action Models* (arXiv 2610.29282,
Section 3.2 and Appendix A.2) for OpenWAM. It is a training-only auxiliary loss used as a published
baseline next to our pointwise GAE alignment (`docs/gae_alignment.md`). Nothing changes at deployment.

An optional fourth term on frame-to-frame differences, which is not in the paper, is described under
[Motion term](#motion-term-extension-not-in-the-paper). It is off unless switched on.

![Architecture of RGF with the GAE teacher](rgf_gae_overview.png)

The figure shows the run with the GAE teacher; with VGGT or DA3 only the teacher and the width of its
features change. `rgf_gae_overview.pdf` is the same figure as vector graphics.

## What the loss does

After block 15 of **both** experts (video DiT and action DiT), the hidden states pass through two small
projection heads. Their pairwise cosine similarities are made to match those of a frozen multi-view 3D
teacher:

| Term | Student relation | Teacher relation | Entries |
|---|---|---|---|
| intra-frame | tokens of one camera view in one latent frame, after `g_vid` | teacher patches of that view, resampled to the same tokens | all pairs except the diagonal |
| cross-view | tokens of view v vs view u (v < u), same latent frame | same for the teacher | all pairs |
| action-temporal | the 32 action tokens, after `g_act` | scene vectors `s_t` = per-view mean teacher features of the observation at each of the 32 steps, concatenated | all pairs except the diagonal and padded steps |

Each relation pair is compared with a Huber (smooth-L1, β = 1) loss averaged over the valid entries. The
intra and cross terms are averaged over views, view pairs, latent frames and samples; the temporal term
over samples.

    loss = video + action + 0.5 · (L_intra + L_cross + L_temporal)

On the YAM canvas the token sets are: head 8×10 tokens, each wrist 4×5 tokens, 3 latent frames.

## Faithful to the paper

- Cosine relation matrices with row-wise L2 normalisation and no temperature; Huber β = 1; the diagonal
  and padded steps are masked; the three terms are equally weighted; λ_RGF = 0.5 (paper App. A.2).
- Layer 15 in both experts (paper Table A5).
- Heads: separate two-layer MLPs with SiLU, video 3072 → 2048 and action 1024 → 2048 (paper App. B.1).
  They are trained, dropped at deployment, and saved separately for analysis as
  `rgf_projector_step_N.safetensors`.
- Teacher features are cached before training. The views of one time step are encoded together as one
  set. The final-layer patch grid is bilinearly resampled to each view's token grid. Scene vectors are
  spatial means of the full-resolution patches.
- The 32 action steps are paired with the observations at the same 32 steps, independent of the 9-frame
  video sampling.
- RGF is on for the whole fine-tune, with no warm-up.

## Differences, and why

| Point | Paper | Here | Reason |
|---|---|---|---|
| Teacher | VGGT-1B, last aggregator layer (2048-d) | three runs: **VGGT-1B** as in the paper (`RGF_TEACHER=vggt`); **DA3-Giant**, final block 39 of 40 (3072-d) (`RGF_TEACHER=da3`, the first run); and **GAE** (DA3-Giant + GAE-64, 64-d) (`RGF_TEACHER=gae`) | DA3 was used first because the VGGT weights were not yet available here. It is also a multi-view 3D foundation model and the backbone of our GAE teacher. For VGGT and DA3 the views of one time step are encoded as one set. The GAE run uses exactly the targets of the pointwise GAE alignment run (standardized GAE-64 posterior means, each view encoded on its own), so it differs from that run only in the loss. |
| Layer index | "layer 15" | hidden states after 15 of 30 blocks | same convention as our GAE alignment, so the two are comparable |
| RGB frame per latent frame | "frames corresponding to the VAE latent timesteps" | the last frame of each causal VAE group: clip frames 0, 4, 8 = episode offsets +0, +16, +32 | the paper does not say which frame of a 4-frame group |
| Resampling | bilinear | bilinear with antialiasing | 27×36 → 4×5 is a 7× downsampling; plain bilinear would sample only a few patches |
| Head hidden width | not stated | 2048 | |
| Fine-tuning | not stated (LoRA vs full) | LoRA rank 128 like our other runs; the heads are trained in full at the base learning rate | matched to the GAE run and its control |
| Which hidden states | not stated; implied by Algorithm A1: the normal training forward | the training forward pass, at the sampled noise levels; all 3 latent frames, including the clean first frame | |

## Commands

```bash
# 1. teacher cache (conda env gae); one process per GPU, about 25 min on 2 x A6000. TEACHER = vggt or da3
CUDA_VISIBLE_DEVICES=0 python scripts/geometry/rgf_cache.py --teacher $TEACHER \
    --dataset-dir assets/datasets/hang_ring --out assets/rgf_cache/hang_ring_$TEACHER --shard 0/2
CUDA_VISIBLE_DEVICES=1 python scripts/geometry/rgf_cache.py --teacher $TEACHER \
    --dataset-dir assets/datasets/hang_ring --out assets/rgf_cache/hang_ring_$TEACHER --shard 1/2
# TEACHER = gae instead: read from the GAE alignment cache (assets/gae_cache/hang_ring), CPU only, about 30 s
python scripts/geometry/rgf_cache.py --teacher gae --device cpu \
    --dataset-dir assets/datasets/hang_ring --out assets/rgf_cache/hang_ring_gae
python scripts/geometry/rgf_trivial_floors.py assets/rgf_cache/hang_ring_$TEACHER   # loss levels of trivial students

# 2. fine-tune (conda env openwam); same settings as the GAE run and its control
RGF=1 RGF_TEACHER=$TEACHER LORA=1 NPROC_PER_NODE=2 bash scripts/train_hang_ring.sh training.batch_size=8 \
    training.gradient_accumulation_steps=16 training.max_steps=10240 training.save_steps=2560
```

Runs are named `hang_ring_n50_delta_lora_rgf15` (DA3), `hang_ring_n50_delta_lora_rgf15vggt` (VGGT) and
`hang_ring_n50_delta_lora_rgf15gae` (GAE). The script refuses a cache whose `meta.json` names a different teacher.
Logged: `train/loss_rgf` (the unweighted sum of the three terms) and `train/loss_rgf_intra`, `_cross`, `_temporal`.

With the motion term (any task script that has `RGF=1`; same cache):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 LORA=1 RGF=1 RGF_TEACHER=gae RGF_MOTION=1 bash scripts/train_stack_blocks.sh
```

This run is named `stack_blocks_n60_delta_lora_rgf15gae_motion` and also logs `train/loss_rgf_motion`.

Cache size for `hang_ring`: `(T, 120, D)` + `(T, 3, D)` float16 per episode, D = 3072 (DA3, 12 GB), 2048
(VGGT, about 8 GB) or 64 (GAE, 254 MB).

### VGGT-1B checkpoint

- `assets/vggt/VGGT-1B/model.safetensors` and `config.json`, from Hugging Face `facebook/VGGT-1B` at revision
  `860abec7937da0a4c03c41d3c269c366e82abdf9`. The checkpoint's sha256 is
  `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`, matching the hash the Hub publishes.
- **License: CC-BY-NC-4.0, non-commercial.** The separately gated `facebook/VGGT-1B-Commercial` is the
  commercial checkpoint.
- Source code: `/data2/takuya/vggt` (also at `/home/takuya/vggt`), a clone of `https://github.com/takuya576/vggt`
  (fork of facebookresearch/vggt) at commit `a288dd0`. `rgf_cache.py --vggt-src` points at it.
- The cache script builds VGGT without its four heads and loads the checkpoint into the aggregator. Any
  missing weight is an error; the only keys allowed to be left over are the heads'. Input preprocessing is
  VGGT's own "crop" mode: 640×480 → 518×392, bicubic, then [0, 1]. On GPU it runs in bf16, as the VGGT README
  advises for compute capability 8 and up.

## Motion term (extension, not in the paper)

`training.rgf.w_motion` adds a fourth term that matches how the tokens **change** between adjacent latent
frames, instead of what they are in each frame. The idea of aligning frame differences is the Motion
Alignment of 4D-WAM (arXiv 2608.08023); here it is put in RGF's relational form, on the same teacher cache.

For every camera view and every pair of adjacent latent frames t → t+1 (rows +0 → +16 and +16 → +32):

1. L2-normalise each token (student: after `g_vid`; teacher: the cached features).
2. Difference at the same token position: `d_i = x̂_{t+1,i} − x̂_{t,i}`.
3. Remove the view's mean difference: `d_i ← d_i − mean_k d_k` (`motion_center`, on by default).
4. Cosine relation matrix of the differences, `R_ij = cos(d_i, d_j)`.
5. Huber loss between the student's and the teacher's matrix, diagonal excluded; mean over views, frame
   pairs whose two frames are both inside the episode, and samples.

    loss = video + action + 0.5 · (w_intra·L_intra + w_cross·L_cross + w_temporal·L_temporal + w_motion·L_motion)

The term is an opt-in switch of every task script that has `RGF=1`. It needs no new cache.

| Switch | What is trained | Weights | Run-name suffix |
|---|---|---|---|
| unset or `RGF_MOTION=0` | RGF as before | `w_motion=0` | none |
| `RGF_MOTION=1` | RGF **plus** the motion term | `w_motion=1`, others unchanged | `_motion` |
| `RGF_MOTION=only` | the motion term **instead of** the per-frame video terms | `w_motion=1`, `w_intra=0`, `w_cross=0` | `_motiononly` |

`RGF_MOTION_WEIGHT` sets `w_motion` (default 1.0). From Hydra: `training.rgf.w_motion`, `training.rgf.motion_center`.

- **Off means unchanged.** With `w_motion=0` the motion code is not run, and the three RGF terms are computed
  by the same statements as before.
- **On, the three RGF terms are still computed as before**; the motion term is computed next to them. For it
  the video head is evaluated a second time in float32 (`apply_head_fp32`): a bf16 output keeps 8 significant
  bits, which is a visible part of a frame-to-frame difference.
- A term with weight 0 is still computed and logged (`train/loss_rgf_intra`, `_cross`), so an `only` run shows
  whether the per-frame relations appear without being trained. `loss_rgf` is the weighted sum of the terms.

### What the teacher's differences look like

Measured on `assets/rgf_cache/stack_blocks_gae`, training episodes, 4 windows per episode (4 Dec 2026):

| | head | left wrist | right wrist |
|---|---|---|---|
| size of a 16-step difference, relative to the token norm | 0.25 | 0.10 | 0.40 |
| share of its energy that is one shift common to the whole view | 0.31 | 0.39 | 0.44 |
| spread of the difference relations, uncentred → centred | 0.23 → 0.30 | 0.21 → 0.31 | 0.22 → 0.33 |
| same matrix from rows (s, s+16) and (s+1, s+17): correlation of the entries | 0.86 | 0.84 | 0.91 |
| the same check for the per-frame relations (rows s+16, s+17) | 0.998 | 1.000 | 0.997 |

- **Centring.** A third or more of the difference energy is a shift shared by all tokens of a view. In the
  static head view nothing global moves, so this is the single-frame teacher's drift between frames. Uncentred,
  it gives every pair a relation near 0.4 and narrows the structure; hence step 3.
- **The target is noisier than RGF's.** One frame later the matrix correlates 0.84–0.91 with itself, against
  0.998 for the per-frame relations, and 0.78 in the windows where the view changes least. The motion loss
  therefore cannot fall as far below its trivial floor as the intra term does.
- **No cross-view counterpart.** Relations between the differences of two views have mean 0.000 and spread
  0.133; random 64-d vectors give 0.125. The per-view GAE teacher has no cross-view motion signal, so the term
  is intra-view only. In an `only` run the cross-view relations are not trained at all.
- **Trivial floors** (`rgf_trivial_floors.py`): relation mean −0.03, spread 0.31, floor of one constant
  relation per matrix 0.0485 (intra 0.0401, cross 0.0225, temporal 0.0003). Read `loss_rgf_motion` against 0.0485.

### Differences from 4D-WAM's Motion Alignment

| Point | 4D-WAM | Here |
|---|---|---|
| What is compared | each token's difference with the teacher's, cosine distance, through a frozen teacher projector | relation matrices of the differences (RGF's form), so no shared feature space is needed |
| Teacher | Trace Anything (frames encoded jointly) | GAE, each frame on its own; hence the centring |
| Frames | "adjacent frames"; the mapping to latent frames is not stated | adjacent latent frames, 16 steps apart, the cache rows RGF uses |
| Layer, weight | block 20, "below 0.1" | block 15, λ = 0.5, as in our RGF runs |
| Destination alignment | second objective | not implemented |

### What has been checked for the motion term (4 Dec 2026, 8 × L40S server)

- **Tests** (`tests/test_rgf_align.py`):
  - the loss is zero under a rotation and a scale of the feature space, and positive for a student whose
    per-frame relations are all correct but whose frames are rotated differently, which the intra and cross
    terms cannot see;
  - values match a hand computation in both Huber branches; centring removes a shift common to the view;
  - a frame pair counts only if both frames are valid;
  - end to end on a tiny architecture in the three modes: the total is `video + action + 0.5 · rgf`, and
    switching the motion term on leaves the video, action, intra, cross and temporal values bit-identical.
- **Smoke run**, 4 GPUs, 64 micro-steps at the full learning rate, `RGF_MOTION=only`, no checkpoint:
  - `loss = video + action + 0.5 · (motion + temporal)` holds in the logged values;
  - the motion loss starts at 0.0466, just under the trivial floor 0.0485, and is 0.0428 after 4 updates;
  - the gradient norm at the first update is 3.73, against 3.73 for the control run and 3.79 for plain RGF
    at the same step; 2.7 s per micro-step and 34 GB per GPU, as without the term.
- **Full run** `stack_blocks_n60_delta_lora_rgf15gae_motion` (`RGF_MOTION=1`): its saved `config.yaml` differs
  from that of `stack_blocks_n60_delta_lora_rgf15gae` only in the run name and the two motion keys, and at
  micro-steps 1 and 16 its video, action, intra, cross and temporal losses equal that run's to the four
  digits logged.

Not checked: any effect on imagination, open-loop error or task success.

## Code

| File | Change |
|---|---|
| `openwam/model/rgf_align.py` | New. Config, cache reader, heads, the three terms; `rgf_motion_loss` for the motion term |
| `scripts/geometry/rgf_cache.py` | New. Teacher cache (VGGT-1B or DA3-Giant) |
| `scripts/geometry/rgf_trivial_floors.py` | New. Loss of trivial students on a cache, with a `motion` row |
| `scripts/geometry/plot_rgf_gae_overview.py` | draws `docs/rgf_gae_overview.png` and `.pdf` |
| `openwam/dataloader/bases/lerobot_v3_reader.py` | `rgf_cache_dir`; samples carry `rgf_grid`, `rgf_pool` and their validity masks |
| `openwam/model/architectures/dual_system/mot_driver.py` | the block loop also keeps the action hidden states |
| `openwam/model/architectures/base.py` | `enable_rgf`, `_compute_rgf_loss` (adds the motion term when `w_motion > 0`), heads kept out of the deploy checkpoint |
| `openwam/train/...` | config wiring, LoRA treatment of the heads, logging, `rgf_projector_step_N` files |
| `configs/train.yaml`, `configs/dataloader/yam.yaml`, `scripts/train_hang_ring.sh` | `training.rgf`, `rgf_cache_dir`, `RGF=1` |
| `scripts/train_{hang_ring,insert_tube,put_cube_in_drawer,ranking_block_size,stack_blocks}.sh` | `RGF_MOTION`, `RGF_MOTION_WEIGHT` |
| `tests/test_rgf_align.py` | 17 tests, 8 of them for the motion term |

## What has been checked

On the workstation, 18 Nov 2026 (CPU only; the GPUs were training the control run):

- **Tests.** `tests/test_rgf_align.py`, 9 tests:
  - the slot layout covers the 12×10 grid exactly;
  - the loss is zero when the relations match, and invariant to feature scale;
  - invalid frames and padded steps do not change the loss;
  - values match a hand-computed Huber error in both branches;
  - cache indexing;
  - the heads are kept out of checkpoints and saved separately;
  - the block loop keeps the action state after the same block as a manual step-by-step run;
  - end to end on a tiny architecture: `loss = video + action + 0.5 · rgf`, and both heads receive gradients.

  The CI suite (`make test`) gives 2,234 passed and 21 skipped.
- **Dataset.** On the real `hang_ring` training set with a cache whose values are the frame index:
  samples carry frames offset + {0, 16, 32} and offset + 0…31, with correct validity at episode ends.
- **Teacher, on frames of episode 0.**
  - The features are finite, and the slot tokens equal a direct resample.
  - Encoding the 3 views together changes the head-view features (cosine 0.87 vs encoding the head view
    alone), so the views attend to each other.
  - The raw final-layer patches are strongly similar to one another: mean pairwise cosine 0.91–0.94 inside
    a view. The relation targets therefore vary in a narrow band. The paper does not centre features, and
    neither does this implementation.
- **Full cache** (`assets/rgf_cache/hang_ring_da3`, 12 GB): 54 of 54 episodes, all shapes correct, sampled
  rows finite and non-zero.
- **GPU smoke run**, 1 GPU, 20 micro-steps, 10 optimizer steps, LoRA:
  - `loss = video + action + 0.5 · rgf` holds in the logged values;
  - heads: 16.8M parameters, all trainable;
  - the checkpoint has exactly the control checkpoint's 2,089 keys, none from the heads;
  - `rgf_projector_step_20.safetensors` holds the 8 head tensors and the config;
  - about 2.3 s per micro-step, as in the control.

### How much of the loss is geometry

Loss of trivial students on 216 random windows of the cache (`outputs/gae_align_eval/summary_rgf_trivial.txt`),
using the training code's relation and Huber functions:

| Term | Teacher relations: mean, spread within a matrix | All vectors equal (every relation = 1) | One constant relation per matrix, set to the teacher's mean | Smoke run: start → after 10 steps |
|---|---|---|---|---|
| intra-frame | 0.90, std 0.065 | 0.0083 | 0.0024 | 0.065 → 0.0047 |
| cross-view | 0.68, std 0.071 | 0.0645 | 0.0029 | 0.029 → 0.0098 |
| action-temporal | 0.93, std 0.043 | 0.0037 | 0.0011 | 0.0047 → 0.0014 |

Most of the initial loss is the heads' overall similarity level, and the heads fix it within a few steps.
Only the part below the last trivial column, "one constant relation per matrix", is geometric structure. A
run's final RGF terms should be read against that column.

### VGGT-1B teacher, checked on CPU on 18 Nov 2026

The GPUs were busy with the DA3 run, so these checks ran on CPU.

- **Load.** The full model loads strictly: 1,797 tensors, 1.257B parameters, 0.909B of them in the
  aggregator. The cache script's aggregator-only load gives identical aggregator weights and leaves exactly
  the 587 head tensors over.
- **Depth.** The full model's depth maps on the three views of episode 0, step 100, match the scene: the ring
  stand stands out from the table, the gripper fingers are nearest, and the ring is just above the table in
  the right-wrist view.
- **Teacher features.** Output shape (T, 3, 28, 37, 2048), all finite. Encoding the three views together
  changes the head-view features (cosine 0.956 against the head view encoded alone).
- **Relations against DA3, episode 0.** Measured on steps 0, 100 and 200, and for the temporal term on
  steps 90–121:

  | Term | DA3-Giant: mean, std | VGGT-1B: mean, std |
  |---|---|---|
  | intra-frame | 0.895, 0.075 | 0.907, 0.076 |
  | cross-view | 0.691, 0.086 | 0.821, 0.095 |
  | action-temporal (scene vectors) | 0.852, 0.092 | **0.987, 0.009** |

  VGGT's per-view mean-pooled scene vectors barely change within 32 steps, so with VGGT the action-temporal
  target is close to flat. These numbers come from one window; `rgf_trivial_floors.py` on the full VGGT
  cache gives the dataset-wide values (`outputs/gae_align_eval/summary_rgf_trivial_vggt.txt`).

### The three teachers compared, 19 Nov 2026

The GAE cache (`assets/rgf_cache/hang_ring_gae`, 54 of 54 episodes) matches a direct resample and mean of the raw
GAE cache to within float16 rounding (episodes 0, 7, 53; first, middle and last step). Dataset-wide relations and
trivial floors, from `rgf_trivial_floors.py` (216 windows each; `summary_rgf_trivial{,_vggt,_gae}.txt`):

| Term | DA3: mean, spread, mean floor | VGGT: mean, spread, mean floor | GAE: mean, spread, mean floor |
|---|---|---|---|
| intra-frame | 0.90, 0.065, 0.0024 | 0.89, 0.086, 0.0042 | 0.34, 0.27, 0.037 |
| cross-view | 0.68, 0.071, 0.0029 | 0.80, 0.11, 0.0063 | 0.21, 0.21, 0.022 |
| action-temporal | 0.93, 0.043, 0.0011 | 0.98, 0.014, 0.0001 | 0.97, 0.021, 0.0003 |

The standardized 64-d GAE latents give spatial relation targets with 3–4 times the spread of the raw DA3 and VGGT
features, so the intra and cross terms carry much more structure. All three teachers give a nearly flat
action-temporal target. λ stays at 0.5 for all three, so the RGF loss is larger in absolute terms with GAE.
