"""汉彝互译和彝文图片转写。"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYSTEM_PROMPT = ROOT / "data/system_prompt.txt"
PROMPTS = {
    "zh_to_yi": "请将以下汉语翻译成彝文，只输出译文。",
    "yi_to_zh": "请将以下彝文翻译成汉语，只输出译文。",
    "image": "请按图片中的阅读顺序转写所有可见文字，保留原有字符和换行，只输出转写结果。",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--zh-to-yi", nargs="+", metavar="TEXT", help="汉译彝")
    task.add_argument("--yi-to-zh", nargs="+", metavar="TEXT", help="彝译汉")
    task.add_argument("--image", nargs="+", metavar="PATH", help="转写本地图片")
    parser.add_argument("--base-model", type=Path, default=ROOT / "model/Qwen3.8-27B", help="本地底座目录")
    parser.add_argument("--adapter", type=Path, default=ROOT / "outputs/sft/latest-checkpoint",
                        help="SFT 或 DAPO 导出的 LoRA 目录")
    parser.add_argument("--system-prompt-file", type=Path, default=SYSTEM_PROMPT if SYSTEM_PROMPT.is_file() else None,
                        help="系统提示词文件，默认读取 data/system_prompt.txt（如有）")
    parser.add_argument("--prompt", help="替换当前任务的默认指令")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="每条输入最多生成的 token 数")
    return parser.parse_args()


class Nuosu:
    def __init__(self, base_model, adapter, system_prompt=""):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.system_prompt = system_prompt
        self.processor = AutoProcessor.from_pretrained(base_model, local_files_only=True)
        base = AutoModelForImageTextToText.from_pretrained(
            base_model, dtype=torch.bfloat16, device_map="auto", local_files_only=True
        )
        self.model = PeftModel.from_pretrained(
            base, str(adapter), local_files_only=True, autocast_adapter_dtype=False
        ).eval()

    def generate(self, instruction, *, text="", image=None, max_new_tokens=512):
        import torch
        from qwen_lora.datasets import make_messages

        record = {"instruction": instruction, "input": text, "images": [str(image)] if image else []}
        messages = make_messages(record, self.system_prompt)
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        answer = output[0, inputs.input_ids.shape[1]:]
        return self.processor.tokenizer.decode(answer, skip_special_tokens=True)


def main():
    args = parse_args()
    task = next(name for name in PROMPTS if getattr(args, name))
    system = args.system_prompt_file.read_text(encoding="utf-8-sig").strip() if args.system_prompt_file else ""
    model = Nuosu(args.base_model, args.adapter, system)
    for item in getattr(args, task):
        source = {"image": item} if task == "image" else {"text": item}
        answer = model.generate(args.prompt or PROMPTS[task], **source, max_new_tokens=args.max_new_tokens)
        print(answer, flush=True)


if __name__ == "__main__":
    main()
