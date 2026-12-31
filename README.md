<h1 align="center">Nuosu</h1>

<p align="center">
  <strong>基于 Qwen3.8-27B 的汉彝多模态训练与推理</strong><br>
  <sub>继续预训练 CPT　→　监督微调 SFT　→　强化学习 DAPO</sub>
</p>

<p align="center">
  <img alt="Python 3.10.12" src="https://img.shields.io/badge/Python-3.10.12-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.10.0" src="https://img.shields.io/badge/PyTorch-2.10.0-EE4C2C?style=for-the-badge&amp;logo=pytorch&amp;logoColor=white">
  <img alt="DTK 26.04" src="https://img.shields.io/badge/DTK-26.04-087F78?style=for-the-badge">
  <img alt="vLLM HCU 0.21.0" src="https://img.shields.io/badge/vLLM_HCU-0.21.0-7055BB?style=for-the-badge">
</p>

<p align="center">
  <a href="#framework">训练环境与框架</a>　·　
  <a href="#optimization">算子与训推优化</a>　·　
  <a href="#throughput">实测吞吐</a>　·　
  <a href="#start">启动训练</a>　·　
  <a href="#inference">独立推理</a>
</p>

<a name="framework"></a>

## 🧩 训练环境与框架

Nuosu 在单机多卡上完成三个阶段的训练。CPT 从底座初始化 LoRA，SFT 接着训练同一组参数，DAPO 再用 SFT 权重采样和更新策略。三个阶段默认只训练语言模型中注意力层和 MLP 的 LoRA 参数。

### 运行环境

| 组件 | 实际配置 |
| --- | --- |
| 加速卡 | **8 × 海光 K100_AI DCU**，每卡 64 GB 显存 |
| CPU · 内存 | 海光 C86 7375，64 个物理核，约 1 TB 内存 |
| 系统 · 通信 | Linux · DTK 26.04 · HIP · RCCL |
| Python | **3.10.12** 运行训练与推理，**3.11.9** 用于单独安装 TRL |
| 计算框架 | PyTorch 2.10.0 · Triton 3.6.0 · DeepSpeed 0.19.8 |
| 训练组件 | Transformers 5.20.2 · PEFT 0.20.0 · Accelerate 1.14.0 · TRL 1.16.0 |
| 算子库 | FlashAttention 2.8.3 · Flash Linear Attention 0.5.2 · Liger Kernel 0.8.5 |
| 推理引擎 | vLLM 0.21.0 · vLLM-HCU 0.21.0 |

启动器为每张可见卡创建一个进程。模型以 BF16 计算，DeepSpeed ZeRO-3 将参数、梯度和优化器状态分片，梯度通信使用 FP32。CPT 和 SFT 根据每张卡的 PCI 地址，将对应进程绑定到同一 NUMA 节点的 CPU 核心。

### 三个阶段如何衔接

| 阶段 | 默认批次或采样设置 | 梯度累积 | 学习率 | 训练入口 |
| --- | --- | ---: | ---: | --- |
| [CPT](config.cpt.json) | 每卡 8,192 token | 8 次 | `8e-5` | [train.py](train.py) |
| [SFT](config.sft.json) | 每卡 30,720 token | 1 次 | `5e-5` | [train.py](train.py) |
| [DAPO](config.dapo.json) | 每题生成 6 条回答 | 10 次 | `1e-6` | [rl/train.py](rl/train.py) |

**CPT · 初始化适配器**  
PiSSA 从底座权重中提取主奇异分量，用来初始化 LoRA。默认 `r=256`、`alpha=512`。当投影矩阵的输入或输出维度小于 256 时，按较小的维度调整秩，并保持 `alpha / r = 2`。[分解结果](qwen_lora/checkpoints.py)缓存在底座目录旁，后续启动可以复用。

**SFT · 训练文本和图像指令**  
从 CPT 检查点恢复适配器。系统提示词、用户输入和图像提供上下文，模型只在回答位置计算损失。视觉编码器保持冻结，图像特征在多个训练轮次间复用。

**DAPO · 采样和策略更新**  
[RolloutBackend](rl/rollout.py) 调度 vLLM 为同一道题生成多条回答，[DAPOTrainer](rl/trainer.py) 按组归一化奖励并更新策略。重要性比率的裁剪区间为 `[0.80, 1.28]`，默认 `beta=0`。

<a name="optimization"></a>

## ⚡ 算子与训推优化

<a name="throughput"></a>

### 实测吞吐

Qwen3.8-27B 在 **8 张 K100_AI** 上进行 CPT，前 400 步共处理 **209,026,153 个有效 token**。每步预算为 `8,192 × 8 卡 × 8 次累积 = 524,288` 个 token，平均使用了预算的 **99.67%**。

| 工作负载 | 卡数 | 统计范围 | 有效 token / 步 | 秒 / 步 | 整机 token/s |
| --- | ---: | --- | ---: | ---: | ---: |
| CPT | 8 | 第 1–400 步 | 522,565 | 203.07 | **2,573** |
| CPT | 8 | 同一次运行的第 301–400 步 | 523,583 | 200.86 | **2,607** |
| LoRA SFT | 6 | 每卡 80 条，前 100 步 | 27,322 | 146.77 | **186** |
| vLLM 批量生成 | 6 | 3 个双卡副本，连续 3 轮 | — | — | **105.5** |

> [!NOTE]
> **各阶段统计的 token 不同。** CPT 统计参与预测的正文 token。表中 SFT 使用固定样本数的配置，只统计回答中参与损失计算的 token。两者均按有效 token 总数除以累计训练步耗时计算。vLLM 统计输出 token，耗时包括预填充和解码，三轮分别为 104.9、110.5 和 100.9 token/s。

### 序列打包与前缀共享

Qwen3.8-27B 的语言模型共有 64 层，其中 48 层使用 Gated DeltaNet 线性注意力，16 层使用全注意力。把多篇文档拼进一个窗口时，两类注意力都要识别文档边界。

- **窗口打包**　[数据加载器](qwen_lora/datasets.py)将分词结果写入内存映射文件。[采样器](qwen_lora/batching.py)先将长片段分散到不同窗口，再用短片段填补空隙，最后按样本数和注意力计算量把窗口分配给各卡。
- **样本隔离**　FlashAttention 通过累计序列长度识别边界，因果卷积和线性注意力状态也按相同边界分段。每段的首个标签置为 `-100`，避免用上一篇文档的末尾预测下一篇的开头。
- **前缀共享**　开启 [`data.shared_system_prefix`](qwen_lora/shared_prefix.py) 后，批内只保留一份系统提示词，后续各分支独立计算。例如 32 条指令共用 512 个 token 的提示词，就能省下 15,872 个重复位置。
- **图像缓存**　[视觉缓存](qwen_lora/vision.py)按图片内容、预处理配置和视觉权重生成缓存键。命中时直接读取 BF16 特征，跳过视觉编码器的前向计算。

### 融合算子与反向传播

| 计算环节 | 实现方式 |
| --- | --- |
| RMSNorm 与门控 | [Triton 内核](qwen_lora/kernels.py)在一次调用中完成 RMSNorm 和 SiLU 门控，归约使用 FP32，减少中间张量的显存读写。 |
| MLP 与 LoRA | 融合 LoRA 缩放、加法和残差连接，门控投影与上投影走融合的 SwiGLU 路径。 |
| 冻结的下投影 | `compile_scope=mlp_down` 只编译 [down_proj 的矩阵运算](qwen_lora/projections.py)。反向只求输入梯度，ZeRO 的参数收集留在编译区域外。 |
| 词表投影与交叉熵 | 先按 `loss_positions` 选出参与监督的隐藏状态，再分块计算投影与交叉熵，省去提示词位置上 248,320 维的 logits。 |
| 激活重算 | `checkpointing.layer_interval=1` 时逐层重算。线性注意力由 `optimization.fla_mode` 控制中间状态的保存和重算。 |
| DAPO 损失 | 裁掉微批次中多余的回答填充，再由 Liger 分块计算策略损失，默认 `liger_loss_chunk_size=1024`。 |

### 训练和推理如何共用显存

```mermaid
flowchart LR
    A["ZeRO-3 训练分片"] -->|重排权重| B["vLLM 并行推理"]
    B -->|分配 KV 缓存| C["批量生成"]
    C -->|释放 KV 缓存| D["恢复训练布局"]
    D -->|反向传播与更新| A
```

[共享推理引擎](qwen_lora/training.py)直接把 ZeRO-3 参数分片转换为 vLLM 的张量并行布局，按投影的切分方向收集 LoRA 的 A、B 矩阵。每轮生成复用已收集的因子，切换时省去整套模型的磁盘写入和重新加载。

进入生成阶段后，引擎根据可用显存、工作区和激活峰值确定 KV 缓存预算，同时启用分块预填充和前缀缓存。生成结束后，引擎释放 KV 缓存，把显存留给下一轮反向传播。

#### DAPO 的补采与前缀复用

1. [采样队列](rl/rollout_queue.py)提前调度同类候选题。遇到一组回答得分全相同的情况，队列可以直接使用已生成的候选结果，取消多余请求。默认 `tail_lookahead=3`，同一位置最多采样 24 轮。
2. [前缀模块](rl/step_prefix.py)在关闭 dropout 后，找出各卡在同一梯度累积窗口内共有的前缀。前缀只做一次前向，各回答分支分别反传，再将累积梯度传回前缀计算图。

<a name="start"></a>

## 🚀 启动训练与推理

### 1 · 安装依赖

在配好 DTK、PyTorch、Triton、FlashAttention 和 vLLM-HCU 的厂商环境中打开仓库根目录。以下命令中的 `python` 对应训练解释器，本文使用 **Python 3.10.12**。

```bash
python --version
hy-smi
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.device_count())'
```

> [!IMPORTANT]
> **仅在 Python 3.10 环境运行 DAPO 时需要这一步。** TRL 1.16.0 要求安装时使用 Python 3.11 或更高版本，因此 [requirements.txt](requirements.txt) 在 Python 3.10 下会跳过 TRL。这里用 Python 3.11.9 单独安装 TRL，训练进程仍使用 Python 3.10.12。

```bash
python3.11 --version
python3.11 -m pip install --no-deps --target .cache/trl trl==1.16.0
export PYTHONPATH="$PWD/.cache/trl:${PYTHONPATH}"
python -c 'import sys, trl; print(sys.version.split()[0], trl.__version__)'
```

在新终端启动 DAPO 前，重新执行上面的 `export PYTHONPATH`。如果训练环境已使用 Python 3.11 或更高版本，`pip install -r requirements.txt` 会直接安装 TRL。

<details>
<summary>为什么导入 TRL 时会出现 vLLM 版本提示？</summary>

TRL 的内置生成接口推荐更高版本的 vLLM。这里的 [DAPOTrainer](rl/trainer.py) 关闭了该接口，通过 [RolloutBackend](rl/rollout.py) 调用配套的 vLLM-HCU 0.21.0。

</details>

### 2 · 准备本地路径

| 默认路径 | 内容 |
| --- | --- |
| `model/Qwen3.8-27B/` | 底座权重、模型配置、分词器、图像处理器和对话模板 |
| `data/cpt.jsonl` | 每行一个 JSON 对象，`text` 存放一篇文档 |
| `data/train.json`、`data/test.json` | JSON 数组。每条包含 `instruction`、`input`、`output` 和 `images`。图片路径相对于 JSON 所在目录，纯文本的 `images` 为 `[]` |
| `data/system_prompt.txt` | SFT 和 DAPO 共用的系统提示词。不使用时保留空文件 |

> [!TIP]
> 启动器会自动调用 `torch.distributed.run`，默认使用全部可见卡。可在启动前用 `HIP_VISIBLE_DEVICES` 选择设备，用 `NUOSU_MODEL_CACHE` 修改 CPT 和 SFT 的底座暂存目录，默认路径为 `/tmp/nuosu-model-cache`。

### 3 · 启动训练

#### CPT · 继续预训练

```bash
python train.py --config config.cpt.json
```

默认每 100 步保存一次，保留最近两份检查点。`outputs/cpt/latest-checkpoint` 指向最新一次保存的目录。改变卡数时，可调整 `training.gradient_accumulation_steps`，保持每次更新的 token 预算。

#### SFT · 监督微调

```bash
python train.py --config config.sft.json
```

默认从 `outputs/cpt/latest-checkpoint` 继续训练。要固定起点，将 [config.sft.json](config.sft.json) 中的 `model.adapter_name_or_path` 设为具体目录，例如 `./outputs/cpt/checkpoint-400`。显存紧张时可调低 `training.max_tokens_per_batch`，同时为系统提示词、图像和回答留足空间。

#### DAPO · 强化学习

```bash
python -m rl.build_data
python -m rl.train --config config.dapo.json
```

[出题脚本](rl/build_data.py)按指令中“汉语”和“彝文”的先后顺序识别翻译方向，在本地生成 `data/dapo.jsonl` 和 `data/slot_terms.json`。已有这两个文件时可直接执行第二条命令。

> [!IMPORTANT]
> **从 SFT 接续训练时保留 `pissa/adapter_config.json`。** DAPO 默认从 `outputs/sft/latest-checkpoint` 恢复原始低秩参数。首次启动会将适配器复制到 `outputs/dapo/sft/`。更换 SFT 起点时，一并修改 `model.adapter_path` 和 `training.output_dir`，避免沿用旧副本。

<details>
<summary>调整 DAPO 上下文长度与采样显存</summary>

| [config.dapo.json](config.dapo.json) 参数 | 默认值 | 用途 |
| --- | ---: | --- |
| `data.max_prompt_length` | 32,768 | 单条提示词的 token 上限 |
| `training.max_completion_length` | 8,192 | 每条回答的生成上限 |
| `rollout.max_model_len` | 40,960 | 上下文窗口，需覆盖提示词和回答长度之和 |
| `rollout.max_num_seqs` | 200 | 引擎的最大并发序列数 |
| `rollout.max_num_batched_tokens` | 16,384 | 单轮调度的 token 预算 |

采样阶段显存紧张时，先降低并发序列数，再调小单轮调度预算。

</details>

<details>
<summary>从检查点续训 · CPT / SFT / DAPO</summary>

按当前阶段选择一条命令。CPT 和 SFT 从指定目录查找最新检查点。DAPO 的 `--resume` 默认读取当前输出目录，也可在参数后指定具体检查点。

```bash
python train.py --config config.cpt.json --resume-from-checkpoint outputs/cpt
python train.py --config config.sft.json --resume-from-checkpoint outputs/sft
python -m rl.train --config config.dapo.json --resume
```

</details>

<a name="inference"></a>

### 4 · 独立推理

推理时加载底座和导出的标准 LoRA。适配器目录需要包含 `adapter_config.json` 与 `adapter_model.safetensors`。下面默认使用 SFT 权重，使用 DAPO 权重时把 `ADAPTER` 改为 `outputs/dapo/adapter`。

```bash
export ADAPTER=outputs/sft/latest-checkpoint
```

先从下面两种输入中选一种，再运行共用的推理代码。

**汉彝翻译**

```bash
unset IMAGE
export PROMPT='请将以下汉语翻译成彝文，只输出译文。'
export TEXT='今天的天气怎么样？'
```

**图片转写**

```bash
unset TEXT
export PROMPT='请按阅读顺序逐行转写图片中的彝文，保留标点和换行。'
export IMAGE="$PWD/page.png"
```

**加载模型并生成**  
在同一个终端执行以下命令。长页面可以调高 `max_new_tokens`。

```bash
python - <<'PY'
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base = "model/Qwen3.8-27B"
processor = AutoProcessor.from_pretrained(base, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(
    base, dtype=torch.bfloat16, device_map="auto", local_files_only=True
)
model = PeftModel.from_pretrained(model, os.environ["ADAPTER"]).eval()

messages = []
path = Path("data/system_prompt.txt")
if path.exists() and (system := path.read_text(encoding="utf-8-sig").strip()):
    messages.append({"role": "system", "content": system})

text = os.environ["PROMPT"]
if os.getenv("TEXT"):
    text += "\n\n" + os.environ["TEXT"]
content = [{"type": "text", "text": text}]
if os.getenv("IMAGE"):
    content.append({"type": "image", "image": os.environ["IMAGE"]})
messages.append({"role": "user", "content": content})

inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    enable_thinking=False, return_dict=True, return_tensors="pt"
).to(model.device)

with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=512, do_sample=False)

answer = output[0, inputs.input_ids.shape[1]:]
print(processor.tokenizer.decode(answer, skip_special_tokens=True))
PY
```
