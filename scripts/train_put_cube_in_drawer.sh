#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# put_cube_in_drawer α fine-tune: episodes 0-49 train (and
# fit the normalization stats), 50-54 are held out for open-loop eval
# (configs/dataloader/yam_put_cube_in_drawer.yaml).
#
# The recipe is hang_ring's (scripts/train_hang_ring.sh): global batch 256
# (16 per GPU x 2 GPUs x 8 accumulation), LR 1e-4, 5% warmup then constant, arm
# joints as delta actions (DELTA=0 trains absolute joints). The step budget is
# scaled to the same number of epochs: hang_ring's 50 train episodes hold 15548
# windows and train for 640 optimizer steps (10.54 epochs); the 50 here hold
# 24590 windows, so the budget is 8096 micro-steps = 1012 optimizer steps
# (10.54 epochs). Checkpoints land every 2024 micro-steps = 253 optimizer steps
# (2.64 epochs apart, as hang_ring's).
#
# LORA=1 fine-tunes with LoRA (32 / NPROC_PER_NODE per GPU, adapter LR LORA_LR,
# default 5e-4) and WAIT_FOR_GPUS=1 waits for free GPUs; both, and the GPU
# memory notes, are as described in scripts/train_hang_ring.sh. Run names get
# a _lora suffix.
#
# The hang_ring LoRA runs on the 2x A6000 workstation used 8 per GPU x
# accumulation 16 (same global batch, twice the micro-steps); the same launch here:
#   LORA=1 NPROC_PER_NODE=2 bash scripts/train_put_cube_in_drawer.sh \
#       training.batch_size=8 training.gradient_accumulation_steps=16 \
#       training.max_steps=16192 training.save_steps=4048
#
# GAE_ALIGN=1 (pointwise GAE alignment, docs/gae_alignment.md) and RGF=1 (Relational Geometry
# Forcing, docs/rgf_baseline.md) add an alignment loss exactly as in scripts/train_hang_ring.sh,
# with the same variables (GAE_LAYER / GAE_LOSS / GAE_WEIGHT / GAE_CACHE, RGF_LAYER / RGF_WEIGHT /
# RGF_TEACHER / RGF_CACHE) and run-name suffixes (_gae<layer><loss>, _rgf<layer>[<teacher>]). The
# caches default to assets/gae_cache/put_cube_in_drawer and assets/rgf_cache/put_cube_in_drawer_<teacher>
# (scripts/geometry/gae_cache.py, rgf_cache.py). RUN_SUFFIX is appended to the run name as given.
#
# RGF_MOTION=1 (with RGF=1; docs/rgf_baseline.md "Motion term") adds the motion term to RGF: the relations of
# the differences between adjacent latent frames are matched to the teacher's, on the same cache. Weight
# RGF_MOTION_WEIGHT (default 1.0), run-name suffix _motion. RGF_MOTION=only trains it instead of the per-frame
# video terms (w_intra = w_cross = 0; suffix _motiononly). Unset or 0 = RGF as before.
#
# DEPTH_BRANCH=1 adds the WAM4D-style depth branch (docs/depth_branch.md): training-only register
# tokens that read the video tokens of their frame and predict its GAE latent. It uses the GAE
# cache (GAE_CACHE, as above) and cannot be combined with GAE_ALIGN=1 or RGF=1. DEPTH_LAYERS
# (default "12,14,16,18"), DEPTH_WEIGHT (1.0), DEPTH_LOSS (smooth_l1) and DEPTH_REG_ATTN (frame)
# set training.depth_branch.*. DEPTH_READ_ACTION=1 lets the registers also read the action tokens.
# Run-name suffix: _wam4d_vid (_wam4d_vidact with DEPTH_READ_ACTION=1), then one tag per
# non-default setting (_l<layers>, _w<weight>, _<loss>, _regall).
#
# Checkpoints: outputs/openwam_checkpoints/put_cube_in_drawer_n50[_delta][_lora][_gae...|_rgf...|_wam4d_vid[act]...]/<launch time>/
# wandb run:   put_cube_in_drawer_n50[_delta][_lora][_gae...|_rgf...|_wam4d_vid[act]...]_<launch time>
#
# Usage:
#   bash scripts/train_put_cube_in_drawer.sh
#   WAIT_FOR_GPUS=1 bash scripts/train_put_cube_in_drawer.sh
#   bash scripts/train_put_cube_in_drawer.sh training.debug=true   # args go to Hydra
# ──────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

batch_size=16
lora_args=()
if [[ "${LORA:-0}" == "1" ]]; then
    export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
    if (( 32 % NPROC_PER_NODE != 0 )); then
        echo "LORA=1: NPROC_PER_NODE=${NPROC_PER_NODE} must divide 32 (global batch 256 = per-GPU x GPUs x 8)" >&2
        exit 1
    fi
    batch_size=$(( 32 / NPROC_PER_NODE ))
    lora_args=(
        training.lora.enabled=true
        "training.lora.lr=${LORA_LR:-5e-4}"
        training.text_encoder_offload=true
    )
fi
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
FOUNDATION="${FOUNDATION:-$PWD/assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model}"

run_name="put_cube_in_drawer_n50"
delta_args=()
if [[ "${DELTA:-1}" == "1" ]]; then
    run_name+="_delta"
    delta_args=('dataloader.delta_action_dims=["0-5","7-12"]')
fi
if [[ "${LORA:-0}" == "1" ]]; then run_name+="_lora"; fi
gae_args=()
if [[ "${GAE_ALIGN:-0}" == "1" ]]; then
    GAE_CACHE="${GAE_CACHE:-$PWD/assets/gae_cache/put_cube_in_drawer}"
    if [[ ! -f "${GAE_CACHE}/meta.json" ]]; then
        echo "GAE_ALIGN=1: no GAE cache at ${GAE_CACHE} (run scripts/geometry/gae_cache.py first)" >&2
        exit 1
    fi
    gae_args=(
        training.gae_align.enabled=true
        "training.gae_align.layer=${GAE_LAYER:-15}"
        "training.gae_align.loss=${GAE_LOSS:-cosine}"
        "training.gae_align.weight=${GAE_WEIGHT:-0.5}"
        "dataloader.gae_cache_dir=${GAE_CACHE}"
    )
    run_name+="_gae${GAE_LAYER:-15}${GAE_LOSS:-cosine}"
fi
rgf_args=()
if [[ "${RGF:-0}" == "1" ]]; then
    if [[ "${GAE_ALIGN:-0}" == "1" ]]; then
        echo "RGF=1 and GAE_ALIGN=1 cannot be combined" >&2
        exit 1
    fi
    RGF_TEACHER="${RGF_TEACHER:-da3}"
    RGF_CACHE="${RGF_CACHE:-$PWD/assets/rgf_cache/put_cube_in_drawer_${RGF_TEACHER}}"
    if [[ ! -f "${RGF_CACHE}/meta.json" ]]; then
        echo "RGF=1: no teacher cache at ${RGF_CACHE} (run scripts/geometry/rgf_cache.py first)" >&2
        exit 1
    fi
    cache_teacher=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['teacher'])" "${RGF_CACHE}/meta.json")
    if [[ "${cache_teacher}" != "${RGF_TEACHER}" ]]; then
        echo "RGF=1: RGF_TEACHER=${RGF_TEACHER} but ${RGF_CACHE} holds ${cache_teacher} features" >&2
        exit 1
    fi
    rgf_args=(
        training.rgf.enabled=true
        "training.rgf.layer=${RGF_LAYER:-15}"
        "training.rgf.weight=${RGF_WEIGHT:-0.5}"
        "dataloader.rgf_cache_dir=${RGF_CACHE}"
    )
    run_name+="_rgf${RGF_LAYER:-15}"
    if [[ "${RGF_TEACHER}" != "da3" ]]; then run_name+="${RGF_TEACHER}"; fi
    case "${RGF_MOTION:-0}" in
        0) ;;
        1 | add)
            rgf_args+=("training.rgf.w_motion=${RGF_MOTION_WEIGHT:-1.0}")
            run_name+="_motion"
            ;;
        only)
            rgf_args+=(
                "training.rgf.w_motion=${RGF_MOTION_WEIGHT:-1.0}"
                training.rgf.w_intra=0.0
                training.rgf.w_cross=0.0
            )
            run_name+="_motiononly"
            ;;
        *)
            echo "RGF_MOTION=${RGF_MOTION}: expected 0, 1 or only" >&2
            exit 1
            ;;
    esac
elif [[ "${RGF_MOTION:-0}" != "0" ]]; then
    echo "RGF_MOTION needs RGF=1" >&2
    exit 1
fi
depth_args=()
if [[ "${DEPTH_BRANCH:-0}" == "1" ]]; then
    if [[ "${GAE_ALIGN:-0}" == "1" || "${RGF:-0}" == "1" ]]; then
        echo "DEPTH_BRANCH=1 cannot be combined with GAE_ALIGN=1 or RGF=1" >&2
        exit 1
    fi
    GAE_CACHE="${GAE_CACHE:-$PWD/assets/gae_cache/put_cube_in_drawer}"
    if [[ ! -f "${GAE_CACHE}/meta.json" ]]; then
        echo "DEPTH_BRANCH=1: no GAE cache at ${GAE_CACHE} (run scripts/geometry/gae_cache.py first)" >&2
        exit 1
    fi
    DEPTH_LAYERS="${DEPTH_LAYERS:-12,14,16,18}"
    DEPTH_WEIGHT="${DEPTH_WEIGHT:-1.0}"
    DEPTH_LOSS="${DEPTH_LOSS:-smooth_l1}"
    DEPTH_REG_ATTN="${DEPTH_REG_ATTN:-frame}"
    DEPTH_READ_ACTION="${DEPTH_READ_ACTION:-0}"
    if [[ "${DEPTH_READ_ACTION}" != "0" && "${DEPTH_READ_ACTION}" != "1" ]]; then
        echo "DEPTH_READ_ACTION must be 0 or 1, got ${DEPTH_READ_ACTION}" >&2
        exit 1
    fi
    depth_read_action=false
    depth_tag=_wam4d_vid
    if [[ "${DEPTH_READ_ACTION}" == "1" ]]; then
        depth_read_action=true
        depth_tag=_wam4d_vidact
    fi
    depth_args=(
        training.depth_branch.enabled=true
        "training.depth_branch.layers=[${DEPTH_LAYERS}]"
        "training.depth_branch.weight=${DEPTH_WEIGHT}"
        "training.depth_branch.loss=${DEPTH_LOSS}"
        "training.depth_branch.register_attention=${DEPTH_REG_ATTN}"
        "training.depth_branch.read_action=${depth_read_action}"
        "dataloader.gae_cache_dir=${GAE_CACHE}"
    )
    run_name+="${depth_tag}"
    if [[ "${DEPTH_LAYERS}" != "12,14,16,18" ]]; then run_name+="_l${DEPTH_LAYERS//,/-}"; fi
    if [[ "${DEPTH_WEIGHT}" != "1.0" ]]; then run_name+="_w${DEPTH_WEIGHT}"; fi
    if [[ "${DEPTH_LOSS}" != "smooth_l1" ]]; then run_name+="_${DEPTH_LOSS}"; fi
    if [[ "${DEPTH_REG_ATTN}" != "frame" ]]; then run_name+="_reg${DEPTH_REG_ATTN}"; fi
fi
run_name+="${RUN_SUFFIX:-}"

if [[ "${WAIT_FOR_GPUS:-0}" == "1" ]]; then
    echo "[$(date '+%F %T')] waiting until no other compute process is on the GPUs..."
    free_checks=0
    while (( free_checks < 2 )); do
        if apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) && [[ -z "$apps" ]]; then
            free_checks=$((free_checks + 1))
        else
            free_checks=0
        fi
        (( free_checks >= 2 )) || sleep 60
    done
    echo "[$(date '+%F %T')] GPUs free; launching ${run_name}."
fi

bash scripts/train.sh \
    dataloader=yam_put_cube_in_drawer \
    ${delta_args[@]+"${delta_args[@]}"} \
    training.finetune_ckpt_path="${FOUNDATION}" \
    training.run_name="${run_name}" \
    training.num_epochs=null \
    training.max_steps=8096 \
    training.batch_size="${batch_size}" \
    training.gradient_accumulation_steps=8 \
    training.learning_rate=1e-4 \
    training.lr_scheduler=constant \
    training.warmup_ratio=0.05 \
    training.save_steps=2024 \
    training.keep_last_k_ckpts=4 \
    ${lora_args[@]+"${lora_args[@]}"} \
    ${gae_args[@]+"${gae_args[@]}"} \
    ${rgf_args[@]+"${rgf_args[@]}"} \
    ${depth_args[@]+"${depth_args[@]}"} \
    "$@"
