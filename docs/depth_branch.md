# WAM4D-style depth branch (register tokens)

An adaptation of the register branch of *WAM4D: Fast 4D World Action Model via Spatial Register
Tokens* (arXiv 2606.14048, Sections 3.2 to 3.5) for OpenWAM. It is a training-only branch used as a
comparison arm next to the pointwise GAE alignment (`docs/gae_alignment.md`) and Relational
Geometry Forcing (`docs/rgf_baseline.md`). The branch is removed at deployment.

There are two configurations:

- **video only** (the default): the registers read video tokens and nothing else.
- **video and action** (`read_action: true`): the registers also read the action tokens. The paper has no
  such configuration; see "Reading the action tokens" below.

![Architecture of the depth branch](depth_branch_overview.png)

The dashed arrows exist in the video-and-action configuration only. `depth_branch_overview.pdf` is the same
figure as vector graphics.

## What the branch does

1. **Registers.** One learnable grid of 12×10 register tokens, the grid of the video tokens on the
   YAM canvas (head view 8×10, each wrist view 4×5). The grid is repeated for each of the 8 future
   video frames of a training window: 960 register tokens of width 1024.
2. **Depth blocks.** After DiT blocks 12, 14, 16 and 18 a depth block updates the registers. In a
   depth block the registers of video frame *t* attend to
   - the registers of frame *t*, and
   - the video tokens of the latent frame that holds frame *t* (frames 1–4 → latent frame 1,
     frames 5–8 → latent frame 2), taken from the video hidden states after that DiT block.

   An FFN follows. The registers do not attend to the text or to the clean first latent frame, and in
   the default configuration not to action tokens.
3. **Readout.** The register states after the four depth blocks pass through four linear adapters,
   are summed, and a two-layer head predicts the GAE latent of frame *t*: 64 channels on a 32×40
   grid for each of the 3 cameras (a head-view register predicts 4×4 GAE tokens, a wrist-view
   register 8×8).
4. **Loss.** SmoothL1 (β = 1) between the prediction and the cached GAE latent of the recorded
   frame, averaged inside each camera first and then over cameras, valid frames and samples.

       loss = video + action + 1.0 · depth

The targets are those of the GAE alignment: `dataloader.gae_cache_dir`, written by
`scripts/geometry/gae_cache.py` (standardized GAE-64 posterior means, 27×36 per camera, resized to
32×40 in the loss).

## Reading the action tokens

With `read_action: true` the registers of every frame also attend to the 32 action tokens of the chunk:
the hidden states of the action expert after the same DiT block (width 1024), through key and value
projections that each depth block owns. Everything else is the video-only configuration.

- **Which action tokens.** All 32, for the registers of every frame, including the steps after the frame.
  The action tokens are not masked by time: after 12 blocks of the model's own attention every action
  token already holds information from the whole chunk, so a mask by step would not make the reading
  causal.
- **Position.** The action tokens get a time position and no row or column. Action step *i* (from 0) sits
  at the time it ends, (*i* + 1) / 4 video frames, so the step that leads to frame *t* has the time of the
  register of frame *t*.
- **Gradient.** The depth loss flows through the action tokens into the action expert, which is trained in
  full (not through LoRA adapters), as well as through the video tokens into the DiT.
- **Noise.** The action tokens are those of the training step: the recorded actions at the noise level
  drawn for the action loss.
- **Size.** 25.2M more parameters (four pairs of 1024 → 3072 projections): 208.0M in total.
- **Deployment.** Unchanged: no video or action token attends to a register.

The paper keeps the registers away from the action tokens: "Registers attend only to valid history video
tokens and registers themselves, not to action tokens or future-video tokens" (Sec. 3.3), and its
ablations (Tab. 7) vary the readout, the layers and whether the main stream reads the registers, not
this. This configuration is ours.

## Why the model is unchanged at deployment

The branch only reads. It takes the video hidden states that the block loop already keeps for the
alignment losses and computes everything else outside the block loop. No video or action token
attends to a register, so the video and action predictions are the same function of the weights with
or without the branch. The depth loss does change the weights during training: its gradient flows
through the video tokens into the DiT (the LoRA adapters).

The branch is kept out of the deploy checkpoint, so a checkpoint trained with it has the key set of
any other checkpoint and loads without it. For analysis the branch is saved in its own file:

```
outputs/openwam_checkpoints/<run>/<time>/
    checkpoint_step_4032.safetensors     deploy weights (unchanged key set)
    depth_branch_step_4032.safetensors   registers, depth blocks and readout
```

```python
from openwam.model.depth_branch import load_depth_branch
branch, info = load_depth_branch("…/depth_branch_step_4032.safetensors", map_location="cuda")
# levels: 4 tensors (B, 2, 120, 3072), the future-frame video hidden states after blocks 12, 14, 16, 18
pred = branch(levels)    # (B, 8, 3, 64, 32, 40): GAE latents for 8 frames x 3 cameras
```

## Same as the paper

- One learnable register grid repeated for every future depth frame, told apart by position
  encoding only (3-D RoPE over time, row and column). 8 frames × 120 tokens = 960 registers, the
  paper's count for its three-view layout, which has the same 12×10 token grid as the YAM canvas.
- Depth blocks after layers 12, 14, 16 and 18.
- Queries are the registers only. Nothing attends to a register, and registers do not attend to
  action tokens (default configuration).
- One linear adapter per depth block in front of the head.
- The registers are regressed (no noise on them, no timestep input), with a SmoothL1 loss and
  λ_depth = 1.
- The depth loss also trains the backbone.
- Registers, depth blocks and head are removed at inference.

## Differences, and why

| Point | Paper | Here | Reason |
|---|---|---|---|
| Video tokens a register reads | the clean history frames (the model is autoregressive) | the tokens of the register's own frame: the noised future latent frame, at the noise level of the training step | the configuration asked for; OpenWAM has no history frames beyond the clean first frame |
| Register-to-register attention | all registers | registers of the same frame (`register_attention: frame`) | with `all`, a frame would receive the tokens of other frames through the registers; `register_attention: all` gives the paper's rule |
| Target | per-pixel depth | GAE latent of the frame | the same teacher as our other arms, so the arms differ in the method only |
| Head | pretrained DA3 DualDPT head, trained | two-layer MLP with a pixel-shuffle output, from scratch | a DPT head decodes depth, not GAE latents |
| Register width | not stated | 1024, attention width 24 × 128, FFN 4096 | the action expert's block sizes |
| Key / value projections of the video tokens | not stated | each depth block has its own, applied to the hidden states after the DiT block | keeps the branch outside the block loop |
| Initialization of registers and depth blocks | not stated | random | |
| Time positions in RoPE | not stated | in video frames: register of frame *t* at *t*, latent frame *j* at 4·*j* | the four frames of a latent frame need different positions |
| Fine-tuning | backbone trained | LoRA rank 128; the branch is trained in full at the base learning rate | matched to our other arms |
| Frame 0 | future frames only | future frames only | same |

In the paper the registers never read action tokens, in the default or in an ablation.

## Settings

`configs/train.yaml`, block `training.depth_branch`; the cache path is `dataloader.gae_cache_dir`.

| Setting | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Off by default; training is unchanged when off |
| `layers` | `[12, 14, 16, 18]` | A depth block after this many of the 30 DiT blocks |
| `weight` | `1.0` | λ_depth |
| `loss` | `smooth_l1` | `smooth_l1`, `mse`, `cosine` or `cosine_mse`, on the standardized GAE latent |
| `beta` | `1.0` | SmoothL1 threshold |
| `dim`, `ffn_dim` | `1024`, `4096` | Register width and depth-block FFN width |
| `head_hidden_dim` | `2048` | Width of the readout head |
| `register_attention` | `frame` | `frame` or `all` (see the table above) |
| `read_action` | `false` | `true`: the registers also read the action tokens ("Reading the action tokens") |

It cannot be combined with `training.gae_align` or `training.rgf`.

Logged: `train/loss_depth` (the loss, unweighted) and `train/loss_depth_cos` (1 − cosine similarity
of the same prediction, the measure of `train/loss_align` in the GAE alignment runs; not part of
the loss unless `loss` says so).

## Commands

```bash
# fine-tune (conda env openwam); the GAE cache of the task must exist
DEPTH_BRANCH=1 LORA=1 bash scripts/train_put_cube_in_drawer.sh
# variants: DEPTH_LAYERS=6,12,18,24  DEPTH_WEIGHT=0.5  DEPTH_LOSS=cosine  DEPTH_REG_ATTN=all
# registers that also read the action tokens:
DEPTH_BRANCH=1 DEPTH_READ_ACTION=1 LORA=1 bash scripts/train_put_cube_in_drawer.sh

# the bs1024 comparison run (4 GPUs, tmux)
tmux new-session -d -s pcd_wam4d_bs1024 \
    "bash outputs/logs/run_put_cube_in_drawer_wam4d_bs1024.sh 2>&1 | tee -a outputs/logs/pcd_wam4d_bs1024.log; exec bash"
```

Runs are named `put_cube_in_drawer_n50_delta_lora_wam4d_vid[_bs1024]`, or `…_wam4d_vidact[_bs1024]` with
`DEPTH_READ_ACTION=1`. The bs1024 runner takes `DEPTH_READ_ACTION=1` too. It keeps four checkpoints (every
1008 micro-steps); `CKPTS=2` in front of it keeps steps 3024 and 4032, and `CKPTS=1` (or `LAST_ONLY=1`)
step 4032 only.

## Code

| File | Change |
|---|---|
| `openwam/model/depth_branch.py` | New. Config, registers, depth blocks, readout, loss, save / load |
| `openwam/model/architectures/base.py` | `enable_depth_branch`, `_compute_depth_branch_loss`, branch kept out of the deploy checkpoint |
| `openwam/train/openwam_trainer.py`, `openwam/train/utils/training_utils.py` | config wiring, LoRA treatment (trained in full), logging |
| `openwam/train/utils/checkpointing.py` | writes `depth_branch_step_N.safetensors` and prunes it with its checkpoint |
| `configs/train.yaml`, `scripts/train_put_cube_in_drawer.sh` | `training.depth_branch`, `DEPTH_BRANCH=1` |
| `tests/test_depth_branch.py` | 18 tests |
| `scripts/geometry/plot_depth_branch_overview.py` | draws `docs/depth_branch_overview.png` and `.pdf` |

The block loop is not changed: the branch uses the hidden-state capture added for the GAE alignment
(`DualSystemMoTDriver.capture_layers`).

## What has been checked

On the 8 × L40S server, 5 Dec 2026:

- **Tests.** `tests/test_depth_branch.py`, 18 tests:
  - 120 registers give a prediction of shape `(B, 8, 3, 64, 32, 40)`;
  - with `register_attention: frame`, changing the tokens of latent frame 2 leaves the predictions for
    frames 1–4 bit-identical and changes those for frames 5–8, and the four frames of one latent frame get
    different predictions;
  - with `all`, frames exchange information through the registers from the second depth block on, and
    never read the other latent frame directly;
  - the batched per-frame attention equals the masked attention with the same visibility;
  - the checkpointed forward equals the plain one, every parameter of the branch gets a gradient, and
    the gradient reaches the video tokens;
  - loss values (hand-computed SmoothL1, zero for a perfect prediction, frames past the episode end ignored);
  - the branch is kept out of checkpoints, saved separately, reloaded with identical outputs, and its file
    is pruned with its checkpoint;
  - end to end on a tiny architecture: `loss = video + action + weight · depth`, and the video and action
    losses are those of the same step without the branch;
  - at the last layer read, the clean first frame gets no gradient from the depth loss; at earlier layers
    every token does;
  - with `read_action`: the registers of every frame depend on every action token and still read the video
    tokens of their own latent frame only; the action step that leads to frame *t* has the time position of
    the register of frame *t*; the batched and the masked attention agree; the checkpointed forward equals
    the plain one and the loss reaches the action tokens and every parameter; the branch file is reloaded
    with identical outputs, and a file written before the option existed still loads;
  - end to end with `read_action`: the video and action losses are those of the step without the branch,
    and at the last layer read the action tokens get a gradient from the depth loss only when the registers
    read them.

  The CI suite (`make test`) gives 2,300 passed and 14 skipped.
- **GPU smoke run**, 1 GPU, 16 per GPU, 20 micro-steps, 10 optimizer steps, LoRA, constant LR 1e-4
  (`outputs/logs/depth_branch_smoke_loss_history.csv`):
  - `loss = video + action + 1.0 · depth` holds in the logged values;
  - the branch has 182.8M parameters, all trainable (LoRA total 1,535.8M trainable of 12,917.6M);
  - `loss_depth` 0.331 → 0.275 and `loss_depth_cos` 1.006 → 0.590 over the 10 optimizer steps;
  - the checkpoint has exactly the foundation checkpoint's 2,089 keys with the same shapes and dtypes, none
    from the branch or the adapters;
  - `depth_branch_step_N.safetensors` holds the 123 branch tensors (366 MB, bf16) and the config;
  - about 2.7 s per micro-step without an optimizer update; peak 44.9 GiB on the single GPU, which then
    also holds the whole optimizer state.
- **Cost on 4 GPUs** (the bs1024 run below, 16 per GPU): 38.6 to 39.3 GiB per GPU, against 37.7 GiB
  without the branch, and about 3.1 to 3.2 s per micro-step.

### Loss levels of trivial predictors

On 253 random training windows of the `put_cube_in_drawer` GAE cache (episodes 0–49), with the training
code's loss function:

| Predictor | SmoothL1 | 1 − cosine | MSE |
|---|---|---|---|
| zero (the start of training) | 0.324 | 1.000 | 0.717 |
| dataset mean at each location of each camera | 0.081 | 0.130 | 0.168 |
| GAE latent of the window's first frame, copied to the 8 future frames | 0.091 | 0.135 | 0.199 |

Most of the initial loss is the static scene. A run's `loss_depth` should be read against the last two rows:
only the part below them is geometry the registers read from the future-frame tokens.

## The put_cube_in_drawer run, video only (5–6 Dec 2026)

`put_cube_in_drawer_n50_delta_lora_wam4d_vid_bs1024`, launched by
`outputs/logs/run_put_cube_in_drawer_wam4d_bs1024.sh` with the recipe of the two runs it is compared with
(`…_lora_bs1024`, no alignment, and `…_lora_rgf15gae_bs1024`, RGF with the GAE teacher): 4 GPUs × 16 per
GPU × 16 accumulation, 4,032 micro-steps (10.5 epochs), LoRA rank 128, seed 42, episodes 0–49.

- 3 h 37 min on 4 × L40S, exit code 0. wandb run `ubn4zqrf`.
- Kept: `checkpoint_step_4032.safetensors` and `depth_branch_step_4032.safetensors` in
  `outputs/openwam_checkpoints/put_cube_in_drawer_n50_delta_lora_wam4d_vid_bs1024/2026-12-05_22-06-12/`
  (on /data3 behind a symlink). The checkpoints of steps 1008, 2016 and 3024 were deleted after the run.
- The final checkpoint has the foundation checkpoint's 2,089 keys, shapes and dtypes, no key of the branch
  or of an adapter, and no non-finite value. It loads in the deploy path without the branch (the open-loop
  evaluation below).

### Training losses

Means over 252 micro-steps, from the training logs. "none" is the run without an alignment loss.

| Micro-steps | video, this run / none | action, this run / none | depth (SmoothL1) | 1 − cosine |
|---|---|---|---|---|
| 1–252 | 0.1758 / 0.1758 | 0.7784 / 0.7784 | 0.303 | 0.766 |
| 757–1008 | 0.1225 / 0.1225 | 0.0238 / 0.0241 | 0.100 | 0.162 |
| 1765–2016 | 0.1097 / 0.1095 | 0.0104 / 0.0109 | 0.064 | 0.098 |
| 2773–3024 | 0.1012 / 0.1012 | 0.0065 / 0.0066 | 0.052 | 0.078 |
| 3529–3780 | 0.0974 / 0.0972 | 0.0050 / 0.0051 | 0.048 | 0.071 |
| 3781–4032 | 0.0978 / 0.0975 | 0.0086 / 0.0060 | 0.047 | 0.069 |

- The depth loss ends at 0.047 (1 − cosine 0.069), against 0.081 (0.130) for the dataset mean and 0.091
  (0.135) for a copy of the first frame. These are training-set values at the noise levels of training. On
  16 windows of the held-out episodes the loss of the final checkpoint is 0.053 (0.078), against 0.046
  (0.069) on 16 training windows (table in "Do the registers use the action tokens?" below).
- The video loss stays within 0.001 of the run without alignment over the whole run.
- The action loss follows the run without alignment until micro-step 3824 and then rises to 0.017 per
  update at micro-steps 3857–3872, where the other two runs rise to 0.008–0.009. At the last update it is
  0.0062, against 0.0050 (none) and 0.0049 (RGF). The rise starts in all three runs after the epoch
  boundary at micro-step 3849. The final checkpoint was written 11 updates after the peak.

In all three runs the trainer makes one more optimizer update from a single micro-step at each epoch
boundary (micro-steps 385, 770, …, 3850): 261 updates, not 252. This is the trainer's behaviour with or
without the branch.

### How strongly the depth loss pulls on the backbone

Norm of the gradient of the weighted auxiliary loss over all weight matrices of the 30 DiT blocks, as a
share of the norm of the gradient of the video and action losses. One batch of 8 training windows, one
draw of noise, fp32 on the CPU, on the saved (merged) checkpoints; the gradient is taken on the full weight
matrices, not on the LoRA adapters.

| Auxiliary loss | step 1008 | step 4032 |
|---|---|---|
| depth branch, weight 1.0 | 1.4% | 11.4% |
| RGF with the GAE teacher, weight 0.5 | 1.7% | 1.8% |

- The depth loss reaches blocks 0–17 and RGF blocks 0–14; later blocks get none.
- On the hidden states the branch reads, the share at step 4032 is 10.8%, 6.0%, 2.8% and 1.2% after blocks
  12, 14, 16 and 18 (1.0%, 0.3%, 0.2% and 0.1% at step 1008).
- Cosine between the depth gradient and the main gradient, per block: −0.04 to 0.10 at step 1008; 0.27 to
  0.60 in blocks 0–12 at step 4032. For RGF: 0.02 to 0.29 at step 1008 and 0.19 to 0.48 in blocks 0–12 at
  step 4032.

Scripts and outputs: `outputs/logs/depth_branch_diag/` (`depth_grad_diag.py`, `rgf_grad_diag.py`, the
`*_step1008` and `*_step4032` logs and JSON files, `bins.py` for the loss table, `wandb_history.py` for the
gradient norms, `verify_ckpt.py` for the checkpoint check, `depth_action_use_diag.py` for the swap test of
the next section).

### Open-loop evaluation on the held-out episodes

`scripts/open_loop_eval.py` with its defaults (episodes 50–54, chunk of 32 actions, 10 denoising steps,
seed 42), on `checkpoint_step_4032` of each run. Mean absolute error in the action's units; "hold" is
holding the start state.

| | none | RGF (GAE) | depth branch | hold |
|---|---|---|---|---|
| right joints | 0.0603 | 0.0593 | 0.0661 | 0.1378 |
| grippers | 0.0217 | 0.0221 | 0.0204 | 0.0620 |
| left joints | 0.0017 | 0.0019 | 0.0017 | 0.0045 |
| video PSNR at +4 / +16 / +32 frames (dB) | 26.6 / 21.9 / 20.3 | 26.7 / 21.7 / 20.2 | 26.8 / 21.6 / 20.0 | |

- The right-joint error of the depth-branch checkpoint is 10% above the run without alignment and 11% above
  RGF. It is higher than the run without alignment in 4 of the 5 episodes, and the gap is in the first half
  of the chunk (chunk step 4, counted from 0: 0.043 against 0.030 and 0.029; chunk step 28: 0.091 against
  0.090 and 0.086).
- The cause is not established. The gap may come from the rise of the action loss just before the final
  checkpoint, or from the depth loss itself. The checkpoints of this run from before the rise no longer
  exist. The run with action reading (next section) has the smaller rise of the other runs and no gap.
- For scale, RGF checkpoints of the same run: right joints 0.0772 (step 2016), 0.0605 (step 3024), 0.0593
  (step 4032); grippers 0.0227, 0.0253, 0.0221.
- One seed, 5 episodes, 74 chunks.

Results: `outputs/eval_out/<run>/<time>/checkpoint_step_N/open_loop/`.

## The put_cube_in_drawer run with action reading (6 Dec 2026)

`put_cube_in_drawer_n50_delta_lora_wam4d_vidact_bs1024`: the run above with `read_action: true` and nothing
else changed (`DEPTH_READ_ACTION=1 CKPTS=2` in front of the same runner).

- 3 h 31 min on 4 × L40S (38.5 GiB per GPU), exit code 0. wandb run `e3do1lzm`.
- Kept: `checkpoint_step_3024`, `checkpoint_step_4032` and their `depth_branch_step_N` files in
  `outputs/openwam_checkpoints/put_cube_in_drawer_n50_delta_lora_wam4d_vidact_bs1024/2026-12-06_06-42-46/`
  (on /data3 behind a symlink).
- Both checkpoints have the foundation checkpoint's 2,089 keys, shapes and dtypes, no key of the branch or
  of an adapter, and no non-finite value. Both branch files load (151 tensors, 208.0M parameters).

### Training losses

Means over 252 micro-steps. "video only" is the run of the previous section, "none" the run without an
alignment loss.

| Micro-steps | video: this run / video only / none | action: this run / video only / none | depth: this run / video only | 1 − cosine: this run / video only |
|---|---|---|---|---|
| 1–252 | 0.1758 / 0.1758 / 0.1758 | 0.7784 / 0.7784 / 0.7784 | 0.301 / 0.303 | 0.758 / 0.766 |
| 757–1008 | 0.1229 / 0.1225 / 0.1225 | 0.0259 / 0.0238 / 0.0241 | 0.098 / 0.100 | 0.158 / 0.162 |
| 1765–2016 | 0.1098 / 0.1097 / 0.1095 | 0.0107 / 0.0104 / 0.0109 | 0.063 / 0.064 | 0.096 / 0.098 |
| 2773–3024 | 0.1015 / 0.1012 / 0.1012 | 0.0070 / 0.0065 / 0.0066 | 0.052 / 0.052 | 0.077 / 0.078 |
| 3529–3780 | 0.0975 / 0.0974 / 0.0972 | 0.0052 / 0.0050 / 0.0051 | 0.047 / 0.048 | 0.070 / 0.071 |
| 3781–4032 | 0.0975 / 0.0978 / 0.0975 | 0.0058 / 0.0086 / 0.0060 | 0.046 / 0.047 | 0.068 / 0.069 |

- The depth loss is 0.4% to 2.1% below the video-only run's in every row: reading the action tokens adds
  almost nothing to what the registers predict.
- The rise of the action loss after the epoch boundary at micro-step 3849 is the size of the runs without
  the branch, not of the video-only run. Mean action loss per optimizer update:

| Micro-steps | this run | video only | none | RGF (GAE) |
|---|---|---|---|---|
| 3809–3824 | 0.0045 | 0.0046 | 0.0044 | 0.0045 |
| 3857–3872 | 0.0089 | 0.0167 | 0.0081 | 0.0077 |
| 3921–3936 | 0.0057 | 0.0094 | 0.0063 | 0.0057 |
| 4017–4032 | 0.0048 | 0.0062 | 0.0050 | 0.0049 |

### How strongly the depth loss pulls on the backbone and on the action expert

Measured as in the previous section (8 training windows, one draw of noise, fp32 on the CPU). The action
expert's share is the same ratio over its 307 weight matrices.

| | this run, step 3024 | this run, step 4032 | video only, step 4032 |
|---|---|---|---|
| DiT blocks, depth / main | 7.0% | 13.5% | 11.4% |
| action expert, depth / main | 0.43% | 0.43% | 0.19% |
| action tokens after blocks 12 / 14 / 16 / 18, depth / main | 0.68 / 0.39 / 0.28 / 0.17% | 0.72 / 0.46 / 0.34 / 0.19% | 0.07 / 0.03 / 0.01 / 0% |
| video hidden states after blocks 12 / 14 / 16 / 18, depth / main | 7.7 / 5.1 / 3.6 / 2.7% | 12.7 / 7.6 / 4.6 / 2.9% | 10.8 / 6.0 / 2.8 / 1.2% |

- The depth loss does reach the action expert directly now, but its gradient there is 0.4% of the main
  gradient and nearly orthogonal to it (cosine 0.03 at step 3024, 0.04 at step 4032). In the video-only run
  it arrives only through the video tokens (0.19%).
- On the DiT the pull is that of the video-only run: 13.5% against 11.4% at step 4032, cosine with the main
  gradient 0.26 to 0.50 in blocks 0–12.

### Do the registers use the action tokens?

Depth loss of the final checkpoint and its branch (SmoothL1 / 1 − cosine) on 16 training windows and 16
windows of the held-out episodes 50–54, at the noise levels of training, from one forward pass per window.
"Another window's" gives the registers the action tokens of another window of the batch of 8 (a different
episode on the training windows; at least 125 steps away on the held-out windows); "zeros" gives them
zeros. The last row is the video-only run's checkpoint on the same windows and noise.

| Action tokens given to the registers | training windows | held-out windows |
|---|---|---|
| the window's own | 0.0457 / 0.0684 | 0.0519 / 0.0769 |
| another window's (shifted by 1 in the batch) | 0.0459 / 0.0687 | 0.0520 / 0.0771 |
| another window's (shifted by 4) | 0.0457 / 0.0684 | 0.0520 / 0.0772 |
| zeros | 0.0521 / 0.0785 | 0.0581 / 0.0867 |
| video-only run (no action tokens) | 0.0459 / 0.0687 | 0.0526 / 0.0782 |

- Giving the registers the action tokens of a different window changes the loss by at most 0.0002. They
  depend on the action tokens being there (zeros cost 0.006) but not on which actions they hold: the branch
  was trained to read the action tokens and still predicts the GAE latents from the video tokens.
- The loss equals the video-only run's on the training windows and is 0.0007 lower on the held-out windows
  (16 windows; the two runs differ by less than the spread between windows).
- Held-out loss is 0.052 to 0.053 against 0.046 on the training windows in both runs. The trivial
  predictors of "Loss levels of trivial predictors" were computed on training episodes only.

### Open-loop evaluation on the held-out episodes

Same evaluation as in the previous section.

| | none, 4032 | RGF (GAE), 3024 | RGF (GAE), 4032 | video only, 4032 | this run, 3024 | this run, 4032 | hold |
|---|---|---|---|---|---|---|---|
| right joints | 0.0603 | 0.0605 | 0.0593 | 0.0661 | 0.0628 | 0.0589 | 0.1378 |
| grippers | 0.0217 | 0.0253 | 0.0221 | 0.0204 | 0.0247 | 0.0226 | 0.0620 |
| left joints | 0.0017 | 0.0015 | 0.0019 | 0.0017 | 0.0014 | 0.0013 | 0.0045 |
| video PSNR at +4 / +16 / +32 frames (dB) | 26.6 / 21.9 / 20.3 | 26.2 / 21.5 / 20.3 | 26.7 / 21.7 / 20.2 | 26.8 / 21.6 / 20.0 | 26.3 / 21.4 / 20.2 | 26.7 / 21.6 / 20.3 | |

- At step 4032 the right-joint error is 0.0589: 2% below the run without alignment, 1% below RGF and 11%
  below the video-only run. Against the run without alignment it is lower in 2 of the 5 episodes and higher
  in 3. By chunk step (from 0): 0.034 at step 4 (none 0.030, RGF 0.029, video only 0.043) and 0.082 at step
  28 (0.090, 0.086, 0.091).
- Without the video-only run, the three arms are within 0.0014 of each other on the right joints. The last
  two checkpoints of one run differ by as much or more (RGF 0.0605 → 0.0593, this run 0.0628 → 0.0589).
- The two depth-branch runs pull on the backbone about equally and their registers predict equally well,
  yet they differ by 11% on the right joints. The video-only run is also the one whose action loss rose
  twice as much before the final checkpoint. This points to that rise, not to the depth loss, as the source
  of the video-only run's gap; one run of each configuration does not establish it.
- One seed, 5 episodes, 74 chunks.
