# Nuosu 训练代码

这里是 Nuosu-27B 的训练代码。模型以 Qwen3.8-27B 为底座，主要做汉语和凉山规范彝语（诺苏语）互译，也支持彝文图片转写。

训练分三个阶段。先用彝文单语文本继续预训练（CPT），再用双向翻译和图片转写指令做监督微调（SFT）。在此基础上，DAPO 对同一道题采样多次，用规则奖励训练模型。**预发布版 Nuosu-27B 用的是 SFT 第 125 步的权重**。

## 评测结果

这次训练从 CPT 第 400 步接着做 SFT。下表是 SFT 第 125 步用 vLLM 生成的结果，测试集包含 12,011 条翻译和 146 张图片。

| 任务 | 样本数 | chrF | chrF++ | BLEU | 平均字符准确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 汉译彝 | 6,279 | 36.40 | 28.62 | 41.68 | 38.17% |
| 彝译汉 | 5,732 | 39.24 | 31.43 | 44.83 | 38.95% |
| 双向翻译合计 | 12,011 | 37.61 | 29.85 | — | 38.54% |
| 图片转写 | 146 | 82.86 | 72.83 | — | 90.95% |

chrF 和 chrF++ 使用 SacreBLEU 2.5.1 按语料计算。汉译彝 BLEU 按字符切分，彝译汉用 `zh` 分词器。每条样本的字符准确率为 1 减去编辑距离与较长文本长度的比值，表中报告样本均值。合并翻译与转写后，12,157 条样本的 chrF 为 52.31，chrF++ 为 43.79。

## 运行环境

训练用的是单机 8 卡海光 DCU。代码用到了 DTK 的 HIP 算子和 `vllm_hcu`，运行环境为 DTK 26.04、PyTorch 2.10.0、Triton 3.6.0、FlashAttention 2.8.3、vLLM 和 vLLM-HCU 0.21.0。先准备好配套的厂商环境，再安装 [Python 依赖](requirements.txt)。

```bash
python -m pip install -r requirements.txt
```

如果厂商环境用的是 Python 3.10，DAPO 还需要 TRL 1.16.0。我们用 Python 3.11 单独安装它的纯 Python 包，再从训练环境加载。

```bash
python3.11 -m pip install --no-deps --target .cache/trl trl==1.16.0
export PYTHONPATH="$PWD/.cache/trl:${PYTHONPATH}"
```

TRL 导入时会提示 vLLM 版本偏低。[DAPOTrainer](rl/trainer.py) 关闭了 TRL 自带的 vLLM 生成接口，采样由项目里的 [RolloutBackend](rl/rollout.py) 接管。

## 准备数据

仓库不包含训练数据、测试集或权重。把底座模型和分词器放在 `model/Qwen3.8-27B/` 下。默认从 `data/` 读取以下文件。

| 文件 | 格式 |
| --- | --- |
| `cpt.jsonl` | 每行一篇文档，正文放在 `text` 字段 |
| `train.json`、`test.json` | JSON 数组，每条有 `instruction`、`input`、`output` 和 `images`。纯文本的 `images` 为 `[]`，图片路径相对于 JSON 所在目录 |
| `system_prompt.txt` | SFT 和 DAPO 共用的系统提示词，不使用时留空 |

[出题脚本](rl/build_data.py) 按指令中“汉语”和“彝文”的先后顺序判断翻译方向。测试集的两种翻译指令要与 [BLEU_DIRECTIONS](qwen_lora/metrics.py) 一致，才能分别统计 BLEU。

## 开始训练

在仓库根目录执行。启动脚本会按可见卡数拉起训练进程，默认关闭 SwanLab 上报。

```bash
# 1. 彝文继续预训练
python train.py --config config.cpt.json

# 2. 汉彝互译和图片转写
python train.py --config config.sft.json

# 3. 在本地构造题目，然后做 DAPO
python -m rl.build_data
python -m rl.train --config config.dapo.json
```

[CPT](config.cpt.json) 默认用 PiSSA 初始化 LoRA，秩为 256，每卡每批 8,192 个 token，累积 8 次梯度。每 100 步保存一次检查点，默认保留最近两份。要沿用预发布版的第 400 步，可在该步保存后指定这个检查点启动 SFT。

[SFT](config.sft.json) 默认从 `outputs/cpt/latest-checkpoint` 接着训练。要指定某一步，修改 `model.adapter_name_or_path`。每 5 步在 `test.json` 上生成一次，按整体 chrF++ 保存最佳检查点。评分和生成的 token ID 保存在检查点的 `evaluation.json` 中。

[DAPO](config.dapo.json) 从 `outputs/sft/latest-checkpoint` 加载适配器，需保留训练检查点里的 `pissa/`。出题脚本在本地生成 `data/dapo.jsonl` 和评分词表 `data/slot_terms.json`。题型包括单选、多选、判断、填空、排序、翻译和图片转写。每题采样 6 次，重要性比率的裁剪区间为 [0.80, 1.28]，最终适配器导出到 `outputs/dapo/adapter/`。

中断后分别用以下命令续训。

```bash
python train.py --config config.cpt.json --resume-from-checkpoint outputs/cpt
python train.py --config config.sft.json --resume-from-checkpoint outputs/sft
python -m rl.train --config config.dapo.json --resume
```

## 训推优化

- [长短样本混排](qwen_lora/batching.py)按 token 预算组批，短文本拼在同一个窗口里。注意力计算和线性注意力中的卷积按样本边界分段，避免相邻文本串在一起。SFT 只对回答部分计算损失，重复的系统提示词在批内共享。视觉编码器冻结后，[图片特征](qwen_lora/vision.py)只需提取一次。

- 训练用 BF16 和 DeepSpeed ZeRO-3，配合激活重算。[融合算子](qwen_lora/kernels.py)处理旋转位置编码、归一化和 LoRA 残差。输出层分块计算交叉熵，减少长序列在大词表上产生的临时张量。

- SFT 评测和 DAPO 采样都走[同一套 vLLM 接口](qwen_lora/training.py)。切换到生成阶段时，推理引擎从训练参数分片取权重，按需分配 KV 缓存。生成结束后释放缓存，显存留给下一轮反向传播。

- DAPO 采样时，如果同一道题的回答得分全部相同，[采样队列](rl/rollout_queue.py)会从同类题中补采，最多 24 轮。队列提前调度候选题，减少等最后几组生成完的时间。更新策略时，[共享前缀](rl/step_prefix.py)只计算一次，损失用 Liger 分块计算。
