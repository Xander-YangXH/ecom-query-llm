#!/usr/bin/env bash
# N7：32B QLoRA × 200k 训练数据（DEVLOG S37）。在登录节点运行，只提交作业：4 卡训练 → 调参集与测试集打分。
# 先生成数据：scripts/pbs/submit.sh prepare_grow（输出 $DATA_ROOT/esci_train200k，并核对 sha256）。
#   SEED=42 bash scripts/pbs/run_n7.sh       # RUN 默认 n7-32b-200k-s42
# 训练约 6,250 步，4 卡约 5 小时，超过 gdev 的 2 小时上限，时限设 9 小时（进 g3，每人同时只能跑 1 个）。
# 打分协议与 N6 相同（4bit、不开 double quantization，单卡 2 小时，进 gdev）。
set -eo pipefail
cd "$(dirname "$0")/../.."
set -a; source .env; set +a
SEED="${SEED:-42}"
MODEL="${MODEL:-Qwen2.5-32B-Instruct}"
CONFIG=configs/sft/n7_qwen32b_qlora_200k_4gpu.yaml
DATA="$DATA_ROOT/esci_train200k/llamafactory"
[ -s "$MODEL_ROOT/$MODEL/config.json" ] || { echo "先下载模型：bash scripts/download_model.sh Qwen/$MODEL" >&2; exit 1; }
[ -s "$DATA/dataset_info.json" ] || { echo "先生成数据：scripts/pbs/submit.sh prepare_grow" >&2; exit 1; }
RUN="${RUN:-n7-32b-200k-s$SEED}"
export TRAIN_OVERRIDES="seed=$SEED"
T=$(QSUB_ARGS="-l walltime=${WALLTIME:-09:00:00}" scripts/pbs/submit.sh train_full TRAIN_OVERRIDES CONFIG=$CONFIG MODEL="$MODEL" RUN="$RUN" DATASET_DIR="$DATA")
echo "train        $T"
for part in tune test; do
  case $part in tune) F="$DATA_ROOT/esci_tune/splits/tune.jsonl";; test) F="$DATA_ROOT/esci_test2500/splits/test.jsonl";; esac
  S=$(AFTER=$T QSUB_ARGS="-l walltime=02:00:00" scripts/pbs/submit.sh label_scores MODEL="$MODEL" RUN="$RUN" LOAD_4BIT=1 TEST="$F" NAME="$RUN-$part")
  echo "score $part   $S"
done
