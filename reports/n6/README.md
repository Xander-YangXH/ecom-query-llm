# N6：32B QLoRA（NSCC ASPIRE2A，3 个种子）

过程、预注册与结论见 [DEVLOG S36](../../docs/DEVLOG.md)。对照组：N5 14B QLoRA（[`reports/n5/`](../n5/)，S35）与 N3 7B 全参数（[`reports/n3/`](../n3/)，S32/S34）。

- 设定：`configs/sft/n6_qwen32b_qlora_4gpu.yaml`，Qwen2.5-32B-Instruct，除基座外与 N5 完全相同（4bit NF4 + double quantization，LoRA r16 全部线性层，学习率 1e-4，1 个 epoch，全局 batch 32，4 × A100 40GB 数据并行，每卡 4 × 累积 2，按验证损失选 checkpoint）；打分 4bit（不开 double quantization）。种子 42–44。
- 结果（bagged 偏置，先验调整后 full 宏 F1）：单模型 0.5712 [0.5701, 0.5729]，14B 单模型 0.5635 [0.5551, 0.5674]，范围不重叠，稳定提升（单次搜偏置下不成立）；与 N3 6 种子集成（0.5703）打平；3 种子集成 0.5742。

文件：

- `n6-32b-s<种子>-prior.json`：每个种子的 `ecomq.eval.prior_adjust` 报告（单次搜偏置）。
- `s36-n6-bagged.json`（主口径）/ `s36-n6.json`（单次搜偏置）：`ecomq.eval.ensemble_study --s36` 的输出，含 N3 / N5 / N6 单模型范围、各 6 种子集成、32B 3 种子集成与预注册判定。

复现：

```bash
SEED=42 bash scripts/pbs/run_n6.sh          # NSCC 登录节点，只提交作业（训练 + 调参集/测试集打分）
REMOTE_HOST=<user>@<host> REMOTE_ROOT=scratch/ecomq bash scripts/local_cache.sh n6-32b-s42
PYTHONPATH=src python -m ecomq.eval.ensemble_study --s36 --n-bag 50 --output reports/n6/s36-n6-bagged.json
```
