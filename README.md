# Nuosu 训练与推理

## 1. 训练环境与框架

Nuosu 使用 Qwen3.8-27B，语言模型有 64 层，其中 48 层使用 Gated DeltaNet 线性注意力，16 层使用全注意力。CPT、SFT 和 DAPO 共用同一套底座和 LoRA 适配器，默认配置只更新语言模型的注意力投影和 MLP 投影中的 LoRA 参数。

### 硬件与软件

| 组件 | 训练节点配置 |
| --- | --- |
| 加速卡 | 单机 8 张海光 K100_AI DCU，每卡 64 GB 显存，部分任务使用其中 6 张 |
| CPU 与内存 | 海光 C86 7375，64 个物理核，约 1 TB 内存 |
| 计算环境 | Linux、DTK 26.04、HIP、RCCL、PyTorch 2.10.0、Triton 3.6.0 |
| 训练框架 | Transformers 5.20.2、PEFT 0.20.0、Accelerate 1.14.0、DeepSpeed 0.19.8、TRL 1.16.0 |
| 算子库 | FlashAttention 2.8.3、Flash Linear Attention 0.5.2、Liger Kernel 0.8.5 |
| 生成引擎 | vLLM 0.21.0 和配套的 vLLM-HCU 0.21.0 |

启动器按可见卡数创建进程，每张卡运行一个进程。训练用 BF16，DeepSpeed ZeRO-3 在各卡间切分参数、梯度和优化器状态，梯度通信使用 FP32。CPT 和 SFT 根据加速卡的 PCI 地址绑定同一 NUMA 节点上的 CPU 核心。

### 三个训练阶段

| 阶段 | 入口与配置 | 默认参数 |
| --- | --- | --- |
| 继续预训练（CPT） | [train.py](train.py) · [config.cpt.json](config.cpt.json) | 每卡 8,192 token，梯度累积 8 次，学习率 `8e-5` |
| 监督微调（SFT） | [train.py](train.py) · [config.sft.json](config.sft.json) | 每卡 30,720 token，梯度累积 1 次，学习率 `5e-5` |
| 强化学习（DAPO） | [rl/train.py](rl/train.py) · [config.dapo.json](config.dapo.json) | 每题生成 6 条回答，梯度累积 10 次，学习率 `1e-6` |

CPT 用 PiSSA 初始化 LoRA，默认秩为 256，`alpha=512`。对输入或输出维度小于 256 的窄投影，按矩阵实际维度下调秩，同时保持 `alpha / r` 不变。首次分解后，[检查点模块](qwen_lora/checkpoints.py)把分解结果缓存在底座目录旁，后续可直接复用。

SFT 继承 CPT 的适配器，只在回答位置计算损失。DAPO 继承 SFT 的适配器，使用 [TRL 训练器](rl/trainer.py)更新策略，由 [RolloutBackend](rl/rollout.py) 调度 vLLM 采样。默认按组归一化奖励，重要性比率裁剪区间为 `[0.80, 1.28]`，`beta=0`。

## 2. 算子、训推优化与吞吐

### 序列打包与前缀共享

- **CPT 按长度装箱。** [数据加载器](qwen_lora/datasets.py)将分词结果写成内存映射文件。长文档按窗口切分，打包时先把长片段分散到不同窗口，再用短片段填补剩余空间。[采样器](qwen_lora/batching.py)再把长短片段分配到各卡，平衡每步的样本数和注意力计算量。
- **同一窗口内隔离样本。** FlashAttention 用累计序列长度标记边界。线性注意力的因果卷积和状态更新也按相同边界分段。每段首个标签置为 `-100`，避免用上一篇文档的末尾预测下一篇的开头。
- **SFT 批内共享系统提示词。** 设一个批次有 `B` 条样本，公共前缀长 `P`。开启 `data.shared_system_prefix` 后，前缀只占 `P` 个位置，节省 `(B - 1) × P` 个重复位置。[各条回答](qwen_lora/shared_prefix.py)可以读取同一前缀，后续状态相互独立。
- **冻结视觉编码器。** [视觉缓存](qwen_lora/vision.py)按图片内容、预处理配置和视觉权重区分特征。首次训练集中编码图片，后续批次直接读取 BF16 特征，省去重复的视觉前向计算。

### 融合算子与反向传播

| 计算环节 | 实现 |
| --- | --- |
| 归一化与门控 | [Triton 算子](qwen_lora/kernels.py)将 RMSNorm 和 SiLU 门控放在同一内核中，归约使用 FP32，减少中间结果的显存读写。 |
| MLP 与 LoRA | 将 LoRA 的缩放、加法与残差相加结合，并对门控投影和上投影使用融合的 SwiGLU 路径。 |
| 冻结的下投影 | `compile_scope=mlp_down` 只编译 [down_proj 的矩阵运算](qwen_lora/projections.py)。反向只求输入梯度，ZeRO 参数收集留在编译区域外。 |
| 语言模型输出层 | 先按 `loss_positions` 取出参与监督的隐藏状态，再分块计算词表投影与交叉熵，避免为整段提示词生成 248,320 维的 logits。 |
| 激活重算 | `checkpointing.layer_interval=1` 时逐层重算。线性注意力通过 `optimization.fla_mode` 控制中间状态的保存和重算。 |
| DAPO 损失 | 先裁掉当前微批次多余的回答填充，再用 Liger 分块计算策略损失，默认 `liger_loss_chunk_size=1024`。 |

### 训练与生成切换

1. **切换权重布局。** [共享推理引擎](qwen_lora/training.py)把 ZeRO-3 参数分片转换为 vLLM 需要的张量并行布局。按投影的切分方向收集 LoRA 的 A、B 矩阵，缓存本轮生成需要重复使用的因子。这样可以跳过整套模型的落盘和重载。
2. **按阶段分配显存。** 进入生成阶段后，根据可用显存、工作区和激活峰值计算 KV 缓存预算。启用分块预填充和前缀缓存。生成结束后释放 KV 缓存，恢复训练参数布局，显存重新用于反向传播。
3. **减少补采等待。** DAPO 遇到组内回答得分全相同的题目时，从同类题中补采，最多 24 轮。[采样队列](rl/rollout_queue.py)在其他请求仍在生成时预取候选题，默认 `tail_lookahead=3`。命中就复用，未采用的请求会被取消。
4. **复用策略更新中的前缀。** 关闭 dropout 后，[前缀模块](rl/step_prefix.py)在各卡和梯度累积窗口内找出共同前缀。前缀只做一次前向，各回答分支分别反传，再把累积梯度传回前缀计算图。

### 实测吞吐

下表来自 Qwen3.8-27B 的多卡运行日志，吞吐均为整机合计。训练按总有效 token 数除以累计训练步耗时计算，批量生成按输出 token 数除以整轮耗时计算。

| 工作负载 | 配置与统计范围 | 平均每步有效 token | 平均步耗时 | 吞吐（token/s） |
| --- | --- | ---: | ---: | ---: |
| CPT | 8 卡，前 400 步 | 522,565 | 203.07 秒 | 2,573 |
| CPT | 同一次运行，第 301–400 步 | 523,583 | 200.86 秒 | 2,607 |
| LoRA SFT | 6 卡，固定每卡 80 条，前 100 步 | 27,322 | 146.77 秒 | 186 |
| vLLM 批量生成 | 6 卡，3 个双卡副本，连续 3 轮 | — | — | 105.5 |

CPT 每步的 token 预算为 `8,192 × 8 × 8 = 524,288`。前 400 步共训练 209,026,153 个有效 token，占预算的 **99.67%**。SFT 这组记录采用固定样本数组批，只计入参与损失计算的回答 token。生成吞吐只计输出，三轮分别为 104.9、110.5 和 100.9 token/s。

## 3. 启动训练与推理

### 安装环境

在配好 DTK、PyTorch、Triton、FlashAttention 和 vLLM-HCU 的环境中执行。以下命令都以仓库根目录为工作目录。

```bash
hy-smi
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.device_count())'
```

厂商环境使用 Python 3.10 时，另用 Python 3.11 把 TRL 安装到项目目录。每次启动 DAPO 前让训练进程能访问这个目录。

```bash
python3.11 -m pip install --no-deps --target .cache/trl trl==1.16.0
export PYTHONPATH="$PWD/.cache/trl:${PYTHONPATH}"
```

TRL 导入时会提示 vLLM 版本偏低。这里由项目的 `RolloutBackend` 调用厂商版 vLLM，`DAPOTrainer` 关闭了 TRL 内置的 vLLM 接口。

### 准备本地路径

| 默认路径 | 内容 |
| --- | --- |
| `model/Qwen3.8-27B/` | 底座权重、模型配置、分词器、图像处理器和对话模板 |
| `data/cpt.jsonl` | 每行一个 JSON 对象，`text` 存放一篇文档 |
| `data/train.json`、`data/test.json` | JSON 数组。每条包含 `instruction`、`input`、`output` 和 `images`，图片路径相对于 JSON 所在目录，纯文本用空数组 |
| `data/system_prompt.txt` | SFT 和 DAPO 的系统提示词。不使用时保留空文件 |

启动器会自动调用 `torch.distributed.run`，无需额外套一层 `torchrun`。默认使用全部可见卡。要限制卡数，在启动前设置 `HIP_VISIBLE_DEVICES`。CPT 和 SFT 会将底座暂存到本机磁盘，默认目录为 `/tmp/nuosu-model-cache`，可用 `NUOSU_MODEL_CACHE` 修改。

### 依次启动三个阶段

**CPT**

```bash
python train.py --config config.cpt.json
```

默认每 100 步保存一次，保留最近两份检查点。`outputs/cpt/latest-checkpoint` 指向最新一次保存的目录。更改卡数时，可通过 `training.gradient_accumulation_steps` 调整每次更新的 token 预算。

**SFT**

```bash
python train.py --config config.sft.json
```

默认沿用 `outputs/cpt/latest-checkpoint`。要固定起点，把 `config.sft.json` 的 `model.adapter_name_or_path` 改成具体目录，例如 `./outputs/cpt/checkpoint-400`。显存紧张时优先调低 `training.max_tokens_per_batch`，并给系统提示词、图像和回答留足空间。

**DAPO**

```bash
python -m rl.build_data
python -m rl.train --config config.dapo.json
```

[出题脚本](rl/build_data.py)按指令中“汉语”和“彝文”的先后顺序识别翻译方向，在本地生成 `data/dapo.jsonl` 和 `data/slot_terms.json`。已有这两个文件时可直接执行第二条命令。

`model.adapter_path` 默认指向 `outputs/sft/latest-checkpoint`。这里要保留 `pissa/adapter_config.json`，训练器用它恢复原始低秩参数。首次启动会把适配器复制到 `outputs/dapo/sft/`。更换 SFT 起点时，同时修改 `training.output_dir`，避免继续使用旧副本。

默认提示词上限为 32,768 token，回答上限为 8,192 token，`rollout.max_model_len` 为 40,960。调整长度时让上下文窗口覆盖两者之和。要降低采样阶段的显存占用，可先下调并发序列数 `rollout.max_num_seqs` 和单轮调度预算 `rollout.max_num_batched_tokens`。

### 从检查点续训

按当前阶段选择一条命令。CPT 和 SFT 会在指定目录查找最新检查点，DAPO 的 `--resume` 默认读取当前输出目录，也可在参数后指定具体检查点。

```bash
python train.py --config config.cpt.json --resume-from-checkpoint outputs/cpt
python train.py --config config.sft.json --resume-from-checkpoint outputs/sft
python -m rl.train --config config.dapo.json --resume
```

### 独立推理

推理使用底座和导出的标准 LoRA。适配器目录中需要 `adapter_config.json` 与 `adapter_model.safetensors`。下例加载 SFT 权重，使用 DAPO 权重时把 `ADAPTER` 换成 `outputs/dapo/adapter`。

```bash
export ADAPTER=outputs/sft/latest-checkpoint
export PROMPT='请将以下汉语翻译成彝文，只输出译文。'
export TEXT='今天的天气怎么样？'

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

转写图片时，在运行上面的 Python 代码前改用以下环境变量。长页面可相应调高 `max_new_tokens`。

```bash
export PROMPT='请按阅读顺序逐行转写图片中的彝文，保留标点和换行。'
unset TEXT
export IMAGE="$PWD/page.png"
```
