# N5：14B QLoRA（NSCC ASPIRE2A，6 个种子）

过程、预注册与结论见 [DEVLOG S35](../../docs/DEVLOG.md)。对照组：NSCC 上的 E2a（[`reports/nscc/`](../nscc/)，S31）与 N3 7B 全参数（[`reports/n3/`](../n3/)，S32/S34）。

- 设定：`configs/sft/n5_qwen14b_qlora_4gpu.yaml`，Qwen2.5-14B-Instruct，4bit NF4 + double quantization，LoRA r16 全部线性层，学习率 1e-4，1 个 epoch，全局 batch 32（4 × A100 数据并行，每卡 4 × 累积 2），按验证损失选 checkpoint；打分 4bit（不开 double quantization），与 NSCC E2a 对照组相同。种子 42–47。
- 结果（bagged 偏置，先验调整后 full 宏 F1）：单模型 0.5635 [0.5551, 0.5674]，NSCC E2a 0.5473 [0.5438, 0.5525]，范围不重叠，稳定提升；3 种子集成 0.5661，与 N3 的 3 种子集成（0.5660）打平；6 种子集成 0.5672。

文件：

- `n5-14b-s<种子>-prior.json`：每个种子的 `ecomq.eval.prior_adjust` 报告（单次搜偏置）。
- `s35-n5-bagged.json`（主口径）/ `s35-n5.json`（单次搜偏置）：`ecomq.eval.ensemble_study --s35` 的输出，含所有单模型、E2a / N3 / N5 各池子的 k 种子组合范围、全部 3 种子组合明细与预注册判定。

复现：

```bash
SEED=42 bash scripts/pbs/run_n5.sh          # NSCC 登录节点，只提交作业（训练 + 调参集/测试集打分）
REMOTE_HOST=<user>@<host> REMOTE_ROOT=scratch/ecomq bash scripts/local_cache.sh n5-14b-s42
PYTHONPATH=src python -m ecomq.eval.ensemble_study --s35 --n-bag 50 --output reports/n5/s35-n5-bagged.json
```
