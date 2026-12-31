"""Prepare the Qwen language model for full or LoRA training."""

from contextlib import nullcontext
from os import environ
from pathlib import Path
from types import MethodType

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from peft.tuners.lora.layer import Linear
from peft.tuners.tuners_utils import check_target_module_exists
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, set_seed

from .config import AppConfig


TEXT_TARGETS = (
    r".*\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj))"
)


def load_base_model(cfg: AppConfig, *, keep_visual=False):
    from .kernels import install_llvm17_compat, install_packing
    from .runtime import local_model_path
    install_llvm17_compat()
    install_packing(cfg)
    model = AutoModelForImageTextToText.from_pretrained(
        local_model_path(cfg.model.path), dtype=torch.bfloat16, attn_implementation="flash_attention_2",
        local_files_only=cfg.model.local_files_only,
    )
    model.name_or_path = cfg.model.path
    model.config._name_or_path = cfg.model.path
    if not keep_visual and (cfg.finetuning_type == 'full' or cfg.vision.mode == 'cached_frozen'):
        model.model.visual = None
    return model


def attach_lora(model, cfg, checkpoint=None):
    from .checkpoints import keep_pissa_initial_weights, load_pissa_trained_weights, pissa_svd_cache

    settings = cfg.lora
    adapter_path = checkpoint or cfg.model.adapter_name_or_path
    source = Path(adapter_path) if adapter_path else None
    pissa = (source / 'pissa').is_dir() if source else settings.pissa_init
    if source and not checkpoint and not pissa:
        model = PeftModel.from_pretrained(model, source, is_trainable=True,
                                          autocast_adapter_dtype=False)
    else:
        if source:
            adapter = LoraConfig.from_pretrained(source / 'pissa' if pissa else source)
            adapter.inference_mode = False
        else:
            targets = TEXT_TARGETS if settings.target_modules is None else settings.target_modules
            adapter = LoraConfig(task_type=TaskType.CAUSAL_LM, r=settings.r, lora_alpha=settings.alpha,
                lora_dropout=settings.dropout, target_modules=targets, init_lora_weights='pissa' if pissa else True)
            # Match PiSSA's rank and scaling on narrow projections in both arms.
            if pissa or cfg.ablation:
                for name, layer in model.named_modules():
                    if check_target_module_exists(adapter, name):
                        rank = min(layer.in_features, layer.out_features)
                        if rank < settings.r:
                            adapter.rank_pattern[name] = rank
                            adapter.alpha_pattern[name] = settings.alpha * rank / settings.r
        cache = nullcontext()
        total = 0
        if pissa and str(adapter.init_lora_weights).startswith('pissa'):
            targets = {layer: name for name, layer in model.named_modules()
                       if check_target_module_exists(adapter, name)}
            # Vocabulary expansion leaves all PiSSA target projections unchanged.
            cache = pissa_svd_cache(cfg.vocab.base_model or cfg.model.path, adapter, targets, cfg.data.seed)
            total = len(targets) if environ.get('RANK', '0') == '0' else 0
        with (
            cache as cached,
            open(environ.get('NUOSU_PROGRESS_LOG', '/dev/stderr'), 'a') as log,
            tqdm(total=total, desc='PiSSA 缓存加载' if cached else 'PiSSA 初始化',
                 file=log, disable=not total) as bar,
            torch.nn.modules.module.register_module_module_registration_hook(
                lambda _parent, _name, child: (bar.update(), None)[1] if isinstance(child, Linear) else None),
        ):
            model = get_peft_model(model, adapter, autocast_adapter_dtype=False)
        if pissa:
            keep_pissa_initial_weights(model, source)
            if source and not checkpoint:
                load_pissa_trained_weights(model, source)
    return model


def add_lora(model, cfg, checkpoint=None):
    from .kernels import compile_lora_add
    model = attach_lora(model, cfg, checkpoint)
    compile_lora_add(model, cfg)
    if cfg.distributed.backend == 'zero3' and cfg.distributed.zero3_tuned:
        from deepspeed.utils import set_z3_leaf_modules
        set_z3_leaf_modules(model.get_base_model().model.language_model.layers[1:], [Linear], False)
    return model


def _vocab_embedding(module, input_ids):
    index = input_ids - module.vocab_start
    rows = module.vocab_rows
    added = torch.nn.functional.embedding(index.clamp(0, rows.size(0) - 1), rows)
    original = torch.nn.functional.embedding(input_ids, module.weight, module.padding_idx)
    return torch.where(((index >= 0) & (index < rows.size(0))).unsqueeze(-1), added, original)


def train_vocab_rows(model, start, count):
    from peft.utils.integrations import gather_params_ctx

    embedding = model.get_input_embeddings()
    for module in (embedding, model.get_output_embeddings()):
        # Only these parameters enter AdamW. The reserved rows follow the new IDs.
        module.weight.requires_grad_(False)
        with gather_params_ctx(module.weight):
            module.vocab_rows = torch.nn.Parameter(module.weight[start:start + count].detach().clone())
        module.vocab_start = start
    embedding.forward = MethodType(_vocab_embedding, embedding)


def prepare_training_model(cfg, checkpoint=None):
    from .kernels import apply_optimizations, configure_checkpointing
    model = load_base_model(cfg)
    model.config.text_config.use_cache = False
    apply_optimizations(model, cfg)
    if cfg.finetuning_type == 'lora':
        set_seed(cfg.data.seed)
        # ZeRO restores the trainable parameters over the same frozen PiSSA residual.
        model = add_lora(model, cfg, None if cfg.ablation else checkpoint)
        if cfg.vocab.added_tokens:
            if cfg.model.adapter_name_or_path and not checkpoint:
                from .checkpoints import load_vocab_rows
                load_vocab_rows(model, cfg.model.adapter_name_or_path)
            train_vocab_rows(model, cfg.vocab.start_id, cfg.vocab.added_tokens)
    configure_checkpointing(model, cfg)
    return model
