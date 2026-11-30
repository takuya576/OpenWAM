#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# put_cube_in_drawer α fine-tune (no alignment loss): episodes 0-49 train (and
# fit the normalization stats), 50-54 are held out for open-loop eval
# (configs/dataloader/yam_put_cube_in_drawer.yaml).
#
# The recipe is hang_ring's (scripts/train_hang_ring.sh): global batch 256
# (16 per GPU x 2 GPUs x 8 accumulation), LR 1e-4, 5% warmup then constant, arm
# joints as delta actions (DELTA=0 trains absolute joints). The step budget is
# scaled to the same number of epochs: hang_ring's 50 train episodes hold 15548
# windows and train for 640 optimizer steps (10.54 epochs); the 50 here hold
# 24578 windows, so the budget is 8096 micro-steps = 1012 optimizer steps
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
# Checkpoints: outputs/openwam_checkpoints/put_cube_in_drawer_n50[_delta][_lora]/<launch time>/
# wandb run:   put_cube_in_drawer_n50[_delta][_lora]_<launch time>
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
    "$@"
