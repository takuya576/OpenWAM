#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# insert_tube α fine-tune (no alignment loss): episodes 0-49 train (and fit the
# normalization stats), 50-54 are held out for open-loop eval
# (configs/dataloader/yam_insert_tube.yaml).
#
# The recipe is hang_ring's (scripts/train_hang_ring.sh): global batch 256
# (16 per GPU x 2 GPUs x 8 accumulation), LR 1e-4, 5% warmup then constant, arm
# joints as delta actions (DELTA=0 trains absolute joints). The step budget is
# scaled to the same number of epochs: hang_ring's 50 train episodes hold 15548
# windows and train for 640 optimizer steps (10.54 epochs); the 50 here hold
# 27382 windows, so the budget is 9024 micro-steps = 1128 optimizer steps
# (10.55 epochs). Checkpoints land every 2256 micro-steps = 282 optimizer steps
# (2.64 epochs apart, as hang_ring's).
#
# LORA=1 fine-tunes with LoRA (32 / NPROC_PER_NODE per GPU, adapter LR LORA_LR,
# default 5e-4) and WAIT_FOR_GPUS=1 waits for free GPUs; both, and the GPU
# memory notes, are as described in scripts/train_hang_ring.sh. Run names get
# a _lora suffix.
#
# The hang_ring LoRA runs on the 2x A6000 workstation used 8 per GPU x
# accumulation 16 (same global batch, twice the micro-steps); the same launch here:
#   LORA=1 NPROC_PER_NODE=2 bash scripts/train_insert_tube.sh \
#       training.batch_size=8 training.gradient_accumulation_steps=16 \
#       training.max_steps=18048 training.save_steps=4512
#
# Checkpoints: outputs/openwam_checkpoints/insert_tube_n50[_delta][_lora]/<launch time>/
# wandb run:   insert_tube_n50[_delta][_lora]_<launch time>
#
# Usage:
#   bash scripts/train_insert_tube.sh
#   WAIT_FOR_GPUS=1 bash scripts/train_insert_tube.sh
#   bash scripts/train_insert_tube.sh training.debug=true   # args go to Hydra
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

run_name="insert_tube_n50"
delta_args=()
if [[ "${DELTA:-1}" == "1" ]]; then
    run_name+="_delta"
    delta_args=('dataloader.delta_action_dims=["0-5","7-12"]')
fi
if [[ "${LORA:-0}" == "1" ]]; then run_name+="_lora"; fi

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
    dataloader=yam_insert_tube \
    ${delta_args[@]+"${delta_args[@]}"} \
    training.finetune_ckpt_path="${FOUNDATION}" \
    training.run_name="${run_name}" \
    training.num_epochs=null \
    training.max_steps=9024 \
    training.batch_size="${batch_size}" \
    training.gradient_accumulation_steps=8 \
    training.learning_rate=1e-4 \
    training.lr_scheduler=constant \
    training.warmup_ratio=0.05 \
    training.save_steps=2256 \
    training.keep_last_k_ckpts=4 \
    ${lora_args[@]+"${lora_args[@]}"} \
    "$@"
