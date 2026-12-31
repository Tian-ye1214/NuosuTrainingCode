"""Native multimodal positions and the existing frozen-vision feature cache."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace
from uuid import uuid4

import torch
from PIL import Image


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def load_processor(cfg):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(cfg.model.path, local_files_only=cfg.model.local_files_only)
    # Deliberately preserve the checkpoint's native resize bounds and patch sizes.
    return processor


def processor_identity(processor):
    return {'class': type(processor).__name__, 'image_processor': processor.image_processor.to_dict()}


@lru_cache(maxsize=8192)
def _image_grid(path, mtime_ns, size, processor_json):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    settings = json.loads(processor_json)
    with Image.open(path) as image:
        width, height = image.size
    patch, merge = settings['patch_size'], settings['merge_size']
    if settings.get('do_resize', True):
        bounds = settings['size']
        height, width = smart_resize(height, width, factor=patch*merge,
            min_pixels=bounds['shortest_edge'], max_pixels=bounds['longest_edge'])
    return (1, height // patch, width // patch)


def image_grid(path, processor):
    """Return the exact native [T,H,W] grid from an image header, without decoding."""
    path = Path(path).resolve()
    stat = path.stat()
    settings = json.dumps(processor.image_processor.to_dict(), sort_keys=True, default=str)
    return list(_image_grid(str(path), stat.st_mtime_ns, stat.st_size, settings))


@lru_cache(maxsize=8)
def _rope_helper(model_path):
    import ast
    import itertools
    import transformers
    from transformers import AutoConfig

    # Importing the whole model also loads FLA/FA2; DTK's FA2 constructor queries
    # a GPU even for CPU metadata preparation. Execute only the two unmodified
    # native position methods from the installed Transformers source instead.
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    family = config.model_type
    model_class = 'Qwen3VLModel' if family == 'qwen3_vl' else 'Qwen3_5Model'
    source = Path(transformers.__file__).parent / 'models' / family / f'modeling_{family}.py'
    tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
    model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == model_class)
    names = ('get_vision_position_ids', 'get_rope_index')
    methods = {node.name: node for node in model.body if isinstance(node, ast.FunctionDef)}

    namespace = {'torch': torch, 'itertools': itertools, '__name__': __name__}
    module = ast.Module(body=[methods[name] for name in names], type_ignores=[])
    exec(compile(module, str(source), 'exec'), namespace)
    helper = SimpleNamespace(config=config)
    for name in names:
        setattr(helper, name, namespace[name].__get__(helper))
    return helper


def native_positions(input_ids, mm_token_type_ids, grids, model_config_path):
    """Independent sample positions: text/reset axis plus three native MRoPE axes."""
    if not grids:
        return torch.arange(len(input_ids)).expand(4, -1).tolist()
    ids = torch.tensor([input_ids], dtype=torch.long)
    helper = _rope_helper(str(Path(model_config_path).resolve()))
    positions, _ = helper.get_rope_index(ids, torch.tensor([mm_token_type_ids]),
        image_grid_thw=torch.tensor(grids, dtype=torch.long))
    return torch.cat((torch.arange(len(input_ids))[None], positions[:, 0]), dim=0).tolist()


@lru_cache(maxsize=8192)
def _content_sha(path, mtime_ns, size):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def image_sha(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _content_sha(str(path), stat.st_mtime_ns, stat.st_size)


def vision_weight_map(model_path):
    root = Path(model_path)
    index = root / 'model.safetensors.index.json'
    if index.exists():
        weight_map = json.loads(index.read_text())['weight_map']
        return {k:v for k,v in weight_map.items() if k.startswith('model.visual.')}
    return {k:'model.safetensors' for k in _safetensor_header(root/'model.safetensors')[0]
            if k.startswith('model.visual.')}


def _safetensor_header(path):
    with Path(path).open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        return json.loads(stream.read(length)), 8 + length


@lru_cache(maxsize=8)
def _vision_weight_identity(model_path, shard_stats):
    """Hash only the vision tensor content and metadata, never the text weights."""
    root = Path(model_path)
    mapping = vision_weight_map(root)


    digest = hashlib.sha256()
    for shard in sorted(set(mapping.values())):
        header, offset = _safetensor_header(root/shard)
        with (root/shard).open('rb') as stream:
            for key in sorted(k for k,v in mapping.items() if v == shard):
                metadata = header[key]
                digest.update(json.dumps([key, metadata], sort_keys=True).encode())
                start, end = metadata['data_offsets']
                stream.seek(offset + start)
                remaining = end-start
                for position in range(0, remaining, 4*1024*1024):
                    block = stream.read(min(remaining, 4*1024*1024))


                    digest.update(block)
                    remaining -= len(block)
    return digest.hexdigest()


def vision_weight_identity(model_path):
    root = Path(model_path).resolve()
    shards = sorted(set(vision_weight_map(root).values()))
    stats = tuple((s, (root/s).stat().st_size, (root/s).stat().st_mtime_ns) for s in shards)
    return _vision_weight_identity(str(root), stats)


class VisionCache:
    """Prepare and read frozen vision features for training and generation."""
    version = 1

    def __init__(self, cache_dir, processor, model_config_path, dtype='bfloat16', *, attention_backend='flash_attention_2'):
        self.root = Path(cache_dir)
        self.attention_backend = attention_backend
        self.model_path = Path(model_config_path).resolve()
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        config_file = self.model_path/'config.json'
        self.vision_config = json.loads(config_file.read_text()).get('vision_config', {}) if config_file.exists() else {}
        self.identity = {'version':self.version, 'vision_weights':vision_weight_identity(self.model_path),
                         'processor':processor_identity(processor), 'dtype':str(self.dtype),
                         'vision_config':self.vision_config, 'attention_backend':self.attention_backend}

    def key(self, image_path):
        return _digest({**self.identity, 'image_sha256':image_sha(image_path)})

    def path(self, image_path):
        key = self.key(image_path)
        return self.root/key[:2]/(key+'.pt')

    @torch.inference_mode()
    def prepare(self, image_paths, processor, device):
        missing = {}
        for image in image_paths:
            path = self.path(image)
            if not path.is_file():
                missing[path] = image
        if not missing:
            return

        from accelerate import init_empty_weights
        from safetensors import safe_open
        if self.vision_config['model_type'] == 'qwen3_vl':
            from transformers.models.qwen3_vl.modeling_qwen3_vl import (
                Qwen3VLVisionConfig as VisionConfig, Qwen3VLVisionModel as VisionModel)
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import (
                Qwen3_5VisionConfig as VisionConfig, Qwen3_5VisionModel as VisionModel)

        config = VisionConfig.from_dict(self.vision_config)
        config.dtype = self.dtype
        config._attn_implementation = self.attention_backend
        with init_empty_weights(include_buffers=False):
            encoder = VisionModel(config)
        weights = vision_weight_map(self.model_path)
        state = {}
        for shard in set(weights.values()):
            with safe_open(self.model_path / shard, framework='pt') as tensors:
                for name, filename in weights.items():
                    if filename == shard:
                        state[name.removeprefix('model.visual.')] = tensors.get_tensor(name)
        encoder.load_state_dict(state, assign=True)
        encoder.to(device=device, dtype=self.dtype).eval()
        del state

        for path, image in missing.items():
            with Image.open(image) as source:
                inputs = processor.image_processor(images=source.convert('RGB'), return_tensors='pt')
            grid = inputs.image_grid_thw
            output = encoder(inputs.pixel_values.to(device, self.dtype), grid_thw=grid.to(device))
            features = output.pooler_output
            # vLLM consumes the merged output followed by the DeepStack levels.
            if getattr(output, 'deepstack_features', None):
                features = torch.cat([features, *output.deepstack_features], dim=-1)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f'.{uuid4().hex}.tmp')
            torch.save(dict(features=features.cpu(), image_grid_thw=grid, key=path.stem), temporary)
            temporary.replace(path)

    def get(self, image_path):
        path = self.path(image_path)
        value = torch.load(path, map_location='cpu', weights_only=True)
        with path.open('rb') as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return value
