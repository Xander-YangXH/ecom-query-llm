#!/usr/bin/env bash
# N6：32B QLoRA（DEVLOG S36）。在登录节点运行，只提交作业：4 卡训练 → 调参集与测试集打分（4bit 基座 + 适配器）。
#   SEED=42 bash scripts/pbs/run_n6.sh       # RUN 默认 n6-32b-s42
#   SMOKE=1 bash scripts/pbs/run_n6.sh       # 只训练 30 步，看显存和速度，不打分
#   PER_DEVICE=2 SEED=42 bash scripts/pbs/run_n6.sh   # 显存不够时：每卡 2 × 累积 4，全局 batch 仍是 32
# 打分协议与 N5 / NSCC E2a 相同（4bit、不开 double quantization）。32B 打分比 14B 慢约 2 倍，打分作业时限放宽到 2 小时（仍在 gdev）。
set -eo pipefail
cd "$(dirname "$0")/../.."
set -a; source .env; set +a
SEED="${SEED:-42}"
MODEL="${MODEL:-Qwen2.5-32B-Instruct}"
CONFIG=configs/sft/n6_qwen32b_qlora_4gpu.yaml
[ -s "$MODEL_ROOT/$MODEL/config.json" ] || { echo "先下载模型：bash scripts/download_model.sh Qwen/$MODEL" >&2; exit 1; }
BATCH=""
if [ "${PER_DEVICE:-4}" != 4 ]; then
  BATCH="per_device_train_batch_size=$PER_DEVICE gradient_accumulation_steps=$((8 / PER_DEVICE)) per_device_eval_batch_size=$PER_DEVICE"
fi
if [ -n "${SMOKE:-}" ]; then
  RUN="${RUN:-n6-smoke}"
  export TRAIN_OVERRIDES="seed=$SEED max_steps=30 eval_steps=15 save_steps=15 $BATCH"
  scripts/pbs/submit.sh train_full TRAIN_OVERRIDES CONFIG=$CONFIG MODEL="$MODEL" RUN="$RUN"
  exit
fi
RUN="${RUN:-n6-32b-s$SEED}"
export TRAIN_OVERRIDES="seed=$SEED $BATCH"
T=$(scripts/pbs/submit.sh train_full TRAIN_OVERRIDES CONFIG=$CONFIG MODEL="$MODEL" RUN="$RUN")
echo "train        $T"
for part in tune test; do
  case $part in tune) F="$DATA_ROOT/esci_tune/splits/tune.jsonl";; test) F="$DATA_ROOT/esci_test2500/splits/test.jsonl";; esac
  S=$(AFTER=$T QSUB_ARGS="-l walltime=02:00:00" scripts/pbs/submit.sh label_scores MODEL="$MODEL" RUN="$RUN" LOAD_4BIT=1 TEST="$F" NAME="$RUN-$part")
  echo "score $part   $S"
done
