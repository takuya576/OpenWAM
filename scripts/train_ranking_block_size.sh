#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# ranking_block_size α fine-tune: episodes 0-59 train (and fit the
# normalization stats); the dataset has no further episode, so nothing is held
# out for open-loop eval (configs/dataloader/yam_ranking_block_size.yaml).
#
# The recipe is hang_ring's (scripts/train_hang_ring.sh) at four times the
# global batch: 1024 (16 per GPU x 4 GPUs x 16 accumulation) instead of 256,
# LR 1e-4, 5% warmup then constant, arm joints as delta actions (DELTA=0 trains
# absolute joints). The step budget is scaled to the same number of epochs:
# hang_ring's 50 train episodes hold 15548 windows and train for 640 optimizer
# steps at batch 256 (10.54 epochs); the 60 here hold 38722 windows, so the
# budget is 6400 micro-steps = 400 optimizer steps (10.58 epochs). Only the
# final checkpoint is saved.
#
# The per-GPU batch is 64 / NPROC_PER_NODE (default 4 GPUs, 16 each), so the
# global batch stays 1024 for any GPU count that divides 64.
#
# LORA=1 fine-tunes with LoRA (adapter LR LORA_LR, default 5e-4), as described
# in scripts/train_hang_ring.sh; the batch and step counts are unchanged. Run
# names get a _lora suffix. A full fine-tune does not fit 46 GB GPUs (L40S).
#
# GAE_ALIGN=1 (pointwise GAE alignment, docs/gae_alignment.md) and RGF=1 (Relational Geometry
# Forcing, docs/rgf_baseline.md) add an alignment loss exactly as in scripts/train_hang_ring.sh,
# with the same variables (GAE_LAYER / GAE_LOSS / GAE_WEIGHT / GAE_CACHE, RGF_LAYER / RGF_WEIGHT /
# RGF_TEACHER / RGF_CACHE) and run-name suffixes (_gae<layer><loss>, _rgf<layer>[<teacher>]). The
# caches default to assets/gae_cache/ranking_block_size and assets/rgf_cache/ranking_block_size_<teacher>
# (scripts/geometry/gae_cache.py, rgf_cache.py). RUN_SUFFIX is appended to the run name as given.
#
# RGF_MOTION=1 (with RGF=1; docs/rgf_baseline.md "Motion term") adds the motion term to RGF: the relations of
# the differences between adjacent latent frames are matched to the teacher's, on the same cache. Weight
# RGF_MOTION_WEIGHT (default 1.0), run-name suffix _motion. RGF_MOTION=only trains it instead of the per-frame
# video terms (w_intra = w_cross = 0; suffix _motiononly). Unset or 0 = RGF as before.
#
# DATASET_DIR is the dataset (default assets/datasets/ranking_block_size of this checkout).
#
# OPENWAM_DS_HOOK_COUNT_CACHE defaults to 1 here (openwam/train/utils/runtime_tuning.py): without it
# DeepSpeed 0.18.5 spends about 12 s of host time in every backward of the LoRA recipe (14.3 s per
# micro-step instead of 2.5 on 4 L40S, same losses). Set it to 0 for DeepSpeed's stock behaviour.
#
# Checkpoints: outputs/openwam_checkpoints/ranking_block_size_n60[_delta][_lora][_gae...|_rgf...]/<launch time>/
# wandb run:   ranking_block_size_n60[_delta][_lora][_gae...|_rgf...]_<launch time>
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 LORA=1 bash scripts/train_ranking_block_size.sh
#   CUDA_VISIBLE_DEVICES=0,1,2,3 LORA=1 RGF=1 RGF_TEACHER=gae bash scripts/train_ranking_block_size.sh
#   LORA=1 bash scripts/train_ranking_block_size.sh training.debug=true   # args go to Hydra
# ──────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

export OPENWAM_DS_HOOK_COUNT_CACHE="${OPENWAM_DS_HOOK_COUNT_CACHE:-1}"

export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
if (( 64 % NPROC_PER_NODE != 0 )); then
    echo "NPROC_PER_NODE=${NPROC_PER_NODE} must divide 64 (global batch 1024 = per-GPU x GPUs x 16)" >&2
    exit 1
fi
batch_size=$(( 64 / NPROC_PER_NODE ))
lora_args=()
if [[ "${LORA:-0}" == "1" ]]; then
    lora_args=(
        training.lora.enabled=true
        "training.lora.lr=${LORA_LR:-5e-4}"
        training.text_encoder_offload=true
    )
fi
FOUNDATION="${FOUNDATION:-$PWD/assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model}"
DATASET_DIR="${DATASET_DIR:-$PWD/assets/datasets/ranking_block_size}"

run_name="ranking_block_size_n60"
delta_args=()
if [[ "${DELTA:-1}" == "1" ]]; then
    run_name+="_delta"
    delta_args=('dataloader.delta_action_dims=["0-5","7-12"]')
fi
if [[ "${LORA:-0}" == "1" ]]; then run_name+="_lora"; fi
gae_args=()
if [[ "${GAE_ALIGN:-0}" == "1" ]]; then
    GAE_CACHE="${GAE_CACHE:-$PWD/assets/gae_cache/ranking_block_size}"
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
    RGF_CACHE="${RGF_CACHE:-$PWD/assets/rgf_cache/ranking_block_size_${RGF_TEACHER}}"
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
run_name+="${RUN_SUFFIX:-}"

bash scripts/train.sh \
    dataloader=yam_ranking_block_size \
    "dataloader.dataset_dir=${DATASET_DIR}" \
    ${delta_args[@]+"${delta_args[@]}"} \
    training.finetune_ckpt_path="${FOUNDATION}" \
    training.run_name="${run_name}" \
    training.num_epochs=null \
    training.max_steps=6400 \
    training.batch_size="${batch_size}" \
    training.gradient_accumulation_steps=16 \
    training.learning_rate=1e-4 \
    training.lr_scheduler=constant \
    training.warmup_ratio=0.05 \
    training.save_steps=6400 \
    training.keep_last_k_ckpts=1 \
    ${lora_args[@]+"${lora_args[@]}"} \
    ${gae_args[@]+"${gae_args[@]}"} \
    ${rgf_args[@]+"${rgf_args[@]}"} \
    "$@"
