#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/data/lis/xabgen_v2
SUITE="$ROOT/scripts/abweave_ablation_suite_v1"
OUTROOT="$ROOT/outputs/abweave_nmi_ablation_v1"

LOGDIR="$OUTROOT/_remaining_training_logs"
mkdir -p "$LOGDIR"

cd "$SUITE"

# 单 GPU 顺序训练
VARIANTS=(
    recycle1
    no_oas
    no_interface
    no_pairdist
)

STAGES=(
    02_joint_sabdab2
    03_graph_dev4
    04_oas_dev4
    05_thera_dev4
)

for VARIANT in "${VARIANTS[@]}"; do

    echo "=========================================="
    echo "[START] $VARIANT"
    date
    echo "=========================================="

    RUNROOT="$OUTROOT/$VARIANT/seed_42"
    FINAL="$RUNROOT/final_selected_checkpoint.txt"

    # 已完成的实验直接跳过
    if [[ -s "$FINAL" ]]; then
        CKPT="$(head -n 1 "$FINAL")"

        if [[ -f "$CKPT" ]]; then
            echo "[SKIP] $VARIANT already completed"
            echo "[CKPT] $CKPT"
            continue
        else
            echo "[ERROR] Invalid final checkpoint: $CKPT"
            exit 1
        fi
    fi

    # 处理此前中断的训练阶段
    for STAGE in "${STAGES[@]}"; do

        # no_oas 按原协议跳过 OAS dev4
        if [[ "$VARIANT" == "no_oas" &&
              "$STAGE" == "04_oas_dev4" ]]; then
            continue
        fi

        STAGEDIR="$RUNROOT/$STAGE"
        SELECTED="$STAGEDIR/epoch_selection/selected_checkpoint.txt"

        [[ -d "$STAGEDIR" ]] || continue

        # 已完成的阶段保留
        if [[ -s "$SELECTED" ]]; then
            CKPT="$(head -n 1 "$SELECTED")"

            if [[ ! -f "$CKPT" ]]; then
                echo "[ERROR] Selected checkpoint missing: $CKPT"
                exit 1
            fi

            echo "[KEEP] $VARIANT / $STAGE"
            continue
        fi

        # 仅备份已有内容的未完成阶段
        if [[ -n "$(find "$STAGEDIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then

            STAMP="$(date +%Y%m%d_%H%M%S)_$$"
            BACKUP="${STAGEDIR}__incomplete_backup_${STAMP}"

            mv "$STAGEDIR" "$BACKUP"

            echo "[BACKUP] $STAGE"
            echo "         $BACKUP"
        fi

    done

    TRAINLOG="$LOGDIR/${VARIANT}.seed42.train.log"

    echo "[RUN] bash run_one_ablation.sh $VARIANT 42 0"
    echo "[LOG] $TRAINLOG"

    if bash run_one_ablation.sh "$VARIANT" 42 0 \
        > "$TRAINLOG" 2>&1; then

        echo "[PASS] Training command finished: $VARIANT"

    else
        RC=$?
        echo "[FAILED] $VARIANT exit code=$RC"
        echo "[STOP] Remaining queue paused"
        exit "$RC"
    fi

    if [[ ! -s "$FINAL" ]]; then
        echo "[ERROR] No final selected checkpoint for $VARIANT"
        exit 1
    fi

    CKPT="$(head -n 1 "$FINAL")"

    if [[ ! -f "$CKPT" ]]; then
        echo "[ERROR] Final checkpoint does not exist: $CKPT"
        exit 1
    fi

    echo "[COMPLETE] $VARIANT"
    echo "[FINAL CKPT] $CKPT"

done

echo "=========================================="
echo "[ALL COMPLETE] Remaining seed42 ablations"
date
echo "=========================================="
