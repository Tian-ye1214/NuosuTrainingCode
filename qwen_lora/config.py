"""Typed settings. All local paths are relative to the JSON file, not the shell."""

import json
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path


@dataclass
class ModelSettings:
    path: str = "./model/Qwen3.8-27B"
    local_files_only: bool = True
    adapter_name_or_path: str | None = None


@dataclass
class DataSettings:
    train_file: str = "./data/train.json"
    test_file: str = "./data/test.json"
    validation_ratio: float = 0.05
    cache_dir: str | None = "./.cache/tokenized"
    system_prompt: str = ""
    system_prompt_file: str | None = None
    shared_system_prefix: bool = False
    seed: int = 42
    window_order: str | None = None


@dataclass
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    pissa_init: bool = False
    target_modules: list[str] | None = None


@dataclass
class VocabularySettings:
    corpus_file: str | None = None
    base_model: str | None = None
    batches_file: str | None = None
    algorithm: str = 'baseline'
    start_id: int = 0
    added_tokens: int = 0
    vocab_init: str = 'mean'
    semantic_cache: str | None = None


@dataclass
class OptimizerSettings:
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.01
    amsgrad: bool = False


@dataclass
class TrainingSettings:
    output_dir: str = "./outputs/qwen3.8-27b-lora"
    per_device_train_batch_size: int | None = None
    num_train_epochs: float = 3
    gradient_accumulation_steps: int = 4
    cpt_windows_per_step: int | None = None
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    max_steps: int = -1
    dataloader_num_workers: int = 0
    max_tokens_per_batch: int = 30720
    dataloader_prefetch_factor: int = 2
    allocator_max_split_size_mb: int = 1024


SAMPLING_KEYS = ('temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty', 'repetition_penalty')


def sampling_parameters(settings):
    return {name: settings[name] for name in SAMPLING_KEYS}


@dataclass
class EvaluationSettings:
    eval_steps: int | None = 10
    eval_count: int | None = None
    max_tokens_per_batch: int = 16384
    batch_size: int = 384
    max_num_batched_tokens: int = 39936
    kv_cache_memory_bytes: int | None = None
    max_new_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repetition_penalty: float = 1.0
    reuse_inference_parameters: bool = False
    cache_lora_factors: bool = True
    cache_vectors: bool = True
    single_replica: bool = False
    async_scheduling: bool = False
    independent_replicas: bool = True
    tune_attention: bool = True
    balance_replicas: bool = False

    @property
    def sampling(self):
        return sampling_parameters(vars(self))


@dataclass
class DistributedSettings:
    backend: str = "zero3"
    zero3_tuned: bool = False
    zero_hpz_partition_size: int = 1
    frozen_mlp_cache_mib: int = 0
    bucket_mib: int | None = None
    prefetch_mib: int | None = None


@dataclass
class CheckpointSettings:
    enabled: bool = True
    layer_interval: int = 1
    attention_cache_mib: int | None = None
    save_steps: int = 0
    save_total_limit: int = 2


@dataclass
class OptimizationSettings:
    compile_scope: str = "lora"
    gemm_backends: str = "ATEN"
    fla_mode: str = "auto"
    merge_mode: str = "precise"
    fused_rope: bool = True
    fused_residual: bool = True
    loss_chunk_mem_const: int = 1


@dataclass
class VisionSettings:
    mode: str = "cached_frozen"
    cache_dir: str = "./.cache/vision"
    dtype: str = "bfloat16"


@dataclass
class MonitoringSettings:
    mode: str = "disabled"
    workspace: str | None = None
    project: str = "Nuosu"
    experiment_name: str | None = None
    activation_layers: list[int] = field(default_factory=lambda: [0, 15, 31, 47, 63])
    progress_only: bool = False
    charts: list[str] | None = None

    def tracks(self, metric):
        return self.mode != 'disabled' and (self.charts is None or metric in self.charts)


@dataclass
class AppConfig:
    model: ModelSettings = field(default_factory=ModelSettings)
    data: DataSettings = field(default_factory=DataSettings)
    lora: LoraSettings = field(default_factory=LoraSettings)
    vocab: VocabularySettings = field(default_factory=VocabularySettings)
    optimizer: OptimizerSettings = field(default_factory=OptimizerSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    distributed: DistributedSettings = field(default_factory=DistributedSettings)
    checkpointing: CheckpointSettings = field(default_factory=CheckpointSettings)
    optimization: OptimizationSettings = field(default_factory=OptimizationSettings)
    vision: VisionSettings = field(default_factory=VisionSettings)
    monitoring: MonitoringSettings = field(default_factory=MonitoringSettings)
    stage: str = "sft"
    finetuning_type: str = "lora"
    ablation: str = ""

    @property
    def split_sampling(self):
        model = Path(self.vocab.base_model or self.model.path).name
        return model == 'Qwen3-8B-VL' and self.evaluation.repetition_penalty > 1

    @property
    def fixed_sft(self):
        return self.stage == 'sft' and self.vocab.batches_file is not None

    @property
    def task_evaluation(self):
        return bool(self.ablation)


def config_from_dict(values):
    cfg = AppConfig()
    for name, section in vars(cfg).items():
        if is_dataclass(section):
            options = values.get(name, {})
            # Saved experiments can contain fields no longer used by the trainer.
            vars(section).update((key, options[key]) for key in vars(section).keys() & options.keys())
        elif name in values:
            setattr(cfg, name, values[name])
    cfg.optimizer.betas = tuple(cfg.optimizer.betas)
    if cfg.evaluation.eval_count:
        cfg.evaluation.eval_steps = None
    if cfg.stage != 'pt':
        cfg.data.window_order = None
    return cfg


def load_config(path):
    path = Path(path).expanduser().resolve()
    cfg = config_from_dict(json.loads(path.read_bytes()))
    for obj, name in [(cfg.model, 'path'), (cfg.model, 'adapter_name_or_path'), (cfg.vocab, 'base_model'),
                      (cfg.vocab, 'corpus_file'), (cfg.vocab, 'batches_file'), (cfg.vocab, 'semantic_cache'),
                      (cfg.data, 'train_file'),
                      (cfg.data, 'test_file'), (cfg.data, 'cache_dir'), (cfg.data, 'system_prompt_file'),
                      (cfg.training, 'output_dir'), (cfg.vision, 'cache_dir')]:
        value = getattr(obj, name)
        if value is not None:
            setattr(obj, name, str((path.parent / Path(value).expanduser()).resolve()))
    if cfg.stage in ("sft", "eval") and cfg.data.system_prompt_file:
        cfg.data.system_prompt = Path(cfg.data.system_prompt_file).read_text(encoding='utf-8-sig')
    return cfg


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')
