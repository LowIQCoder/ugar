from collections.abc import Collection
from dataclasses import dataclass
from itertools import groupby
import json
import os
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from huggingface_hub import try_to_load_from_cache
import torch
from torch import nn
from torch.ao.nn.quantized.dynamic import Linear
from torch.ao.quantization import per_channel_dynamic_qconfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
)

from .traces import (
    MODEL_ID, MODEL_REVISION, TRACE_FEATURES, TransformersExtractor,
    normalize_features,
)

if TYPE_CHECKING:
    from gguf import GGUFReader

PROJECT_MODEL_CACHE = Path(__file__).resolve().parents[1] / "models" / "hub"
DEEPSEEK_MODEL_ID = "deepseek-ai/deepseek-coder-1.3b-instruct"
DEEPSEEK_REVISION = "e063262dac8366fc1f28a4da0ff3c50ea66259ca"


def model_cache_dir(model_id: str, revision: str | None = None) -> Path | None:
    if Path(model_id).is_dir():
        return None
    for cache in (PROJECT_MODEL_CACHE, None):
        config = try_to_load_from_cache(
            model_id, "config.json", revision=revision, cache_dir=cache,
        )
        if isinstance(config, str):
            return cache
    if any(
        name in os.environ
        for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")
    ):
        return None
    return PROJECT_MODEL_CACHE


@dataclass(frozen=True)
class GGUFCheckpoint:
    repo_id: str
    filename: str
    revision: str
    download_bytes: int
    conversion_bytes: int


@dataclass(frozen=True)
class ModelConfig:
    model_id: str = DEEPSEEK_MODEL_ID
    revision: str | None = None
    quantize: bool = False
    cache_dir: Path | None = None
    device_map: str | dict = "auto"
    max_memory: dict[int | str, str] | None = None
    enable_thinking: bool | None = None
    gguf: GGUFCheckpoint | None = None
    dtype: torch.dtype | None = None
    cpu_int8: bool = False

    @property
    def checkpoint_revision(self) -> str | None:
        defaults = {DEEPSEEK_MODEL_ID: DEEPSEEK_REVISION, MODEL_ID: MODEL_REVISION}
        return self.revision or defaults.get(self.model_id)

    @property
    def uses_archive_tokens(self) -> bool:
        return (
            self.model_id == MODEL_ID
            and self.checkpoint_revision == MODEL_REVISION
        )

    @property
    def inference_dtype(self) -> torch.dtype:
        if self.dtype is not None:
            return self.dtype
        if self.gguf is not None or torch.cuda.is_available():
            return torch.float16
        return torch.float32

    @property
    def precision(self) -> str:
        if self.cpu_int8:
            return "dynamic-int8-onednn"
        dtype = str(self.inference_dtype).removeprefix("torch.")
        name = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}
        scalar = name.get(dtype, dtype)
        if self.gguf is not None:
            return f"gguf-{scalar}"
        if self.quantize:
            return "nf4" if scalar == "fp16" else f"nf4-{scalar}"
        return scalar


def agent_model() -> ModelConfig:
    if torch.cuda.is_available():
        return ModelConfig(quantize=True)
    if "onednn" not in torch.backends.quantized.supported_engines:
        return ModelConfig(device_map={"": "cpu"})
    return ModelConfig(
        device_map={"": "cpu"}, dtype=torch.bfloat16, cpu_int8=True,
    )


def load_model(
    config: ModelConfig,
    *,
    features: Collection[str] = TRACE_FEATURES,
) -> TransformersExtractor:
    features = normalize_features(features)
    if config.quantize and config.gguf is not None:
        raise ValueError("Choose NF4 or GGUF for the model checkpoint.")
    if config.cpu_int8 and (config.quantize or config.gguf is not None):
        raise ValueError("Choose dynamic CPU INT8 alone.")
    if config.quantize and not torch.cuda.is_available():
        raise RuntimeError("Use quantize=False for CPU inference.")
    revision = config.checkpoint_revision
    cache_dir = config.cache_dir
    if cache_dir is not None:
        cache_dir = cache_dir.expanduser().resolve()
    if config.gguf is not None and cache_dir is None:
        raise ValueError("Set cache_dir for the GGUF checkpoint.")
    hub = (
        cache_dir / "hub" if cache_dir is not None
        else model_cache_dir(config.model_id, revision)
    )
    download = {"revision": revision, "cache_dir": hub}
    options = {}
    if config.quantize:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=config.inference_dtype,
            bnb_4bit_use_double_quant=True,
        )
    checkpoint = config.model_id
    model_options = download | options
    if config.gguf is not None:
        checkpoint = _prepare_gguf(config, config.gguf, cache_dir, hub)
        model_options = {}
    tokenizer = AutoTokenizer.from_pretrained(config.model_id, **download)
    if not tokenizer.is_fast:
        raise ValueError("The model needs a fast tokenizer for token offsets.")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        device_map={"": "cpu"} if config.cpu_int8 else config.device_map,
        max_memory=config.max_memory,
        dtype=config.inference_dtype,
        attn_implementation="eager",
        **model_options,
    )
    if config.cpu_int8:
        _quantize_cpu(model)
    return TransformersExtractor(
        tokenizer, model, features=features,
        enable_thinking=config.enable_thinking,
    )


def _quantize_cpu(model: PreTrainedModel) -> None:
    torch.backends.quantized.engine = "onednn"
    names = [
        name for name, layer in model.named_modules() if isinstance(layer, nn.Linear)
    ]
    for name in names:
        layer = model.get_submodule(name).to(dtype=torch.float32)
        layer.qconfig = per_channel_dynamic_qconfig
        parent, _, attribute = name.rpartition(".")
        setattr(model.get_submodule(parent), attribute, Linear.from_float(layer))
    model.to(dtype=torch.float32)


def _prepare_gguf(
    config: ModelConfig, spec: GGUFCheckpoint, cache_dir: Path, hub: Path,
) -> Path:
    from accelerate import init_empty_weights
    from filelock import FileLock
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from transformers import AutoConfig, GenerationConfig

    cache_dir.mkdir(parents=True, exist_ok=True)
    output = cache_dir / f"{spec.filename}-{spec.revision[:12]}-fp16"
    with FileLock(str(output) + ".lock"):
        if (output / "model.safetensors.index.json").is_file():
            return output
        try:
            from gguf import GGUFReader
        except ImportError as error:
            raise ImportError("Install gguf==0.19.0 for GGUF.") from error
        download = {"cache_dir": hub, "revision": spec.revision}
        cached = try_to_load_from_cache(
            spec.repo_id, spec.filename, **download
        )
        needed = spec.conversion_bytes
        if not isinstance(cached, str):
            needed += spec.download_bytes
        if disk_usage(cache_dir).free < needed:
            raise OSError(
                f"GGUF loading needs {needed // 10**9} GB free under {cache_dir}."
            )

        path = hf_hub_download(spec.repo_id, spec.filename, **download)
        reader = GGUFReader(path)
        source = {"revision": config.checkpoint_revision, "cache_dir": hub}
        hf_config = AutoConfig.from_pretrained(config.model_id, **source)
        with init_empty_weights():
            skeleton = AutoModelForCausalLM.from_config(hf_config)
        with TemporaryDirectory(dir=cache_dir) as folder:
            stage = Path(folder) / "model"
            stage.mkdir()
            _convert_gguf(reader, skeleton, stage)
            hf_config.save_pretrained(stage)
            generation = GenerationConfig.from_pretrained(
                config.model_id, **source
            )
            generation.save_pretrained(stage)
            stage.rename(output)
    return output


def _convert_gguf(
    reader: "GGUFReader", model: PreTrainedModel, target: Path
) -> None:
    from gguf import dequantize
    from safetensors.torch import save_file
    from transformers.modeling_gguf_pytorch_utils import (
        TENSOR_PROCESSORS,
        TensorProcessor,
        get_gguf_hf_weights_map,
        read_field,
    )

    architecture, = read_field(reader, "general.architecture")
    processor = TENSOR_PROCESSORS.get(architecture, TensorProcessor)(
        config=model.config.to_dict()
    )
    mapping = get_gguf_hf_weights_map(model)
    expected = {
        name: tensor.shape for name, tensor in model.state_dict().items()
    }
    weight_map = {}
    groups = groupby(
        reader.tensors, key=lambda tensor: tensor.name.split(".")[:2]
    )
    for index, (_, tensors) in enumerate(groups):
        shard = {}
        for tensor in tensors:
            if tensor.name not in mapping:
                continue
            parsed = {"tensors": {}}
            result = processor.process(
                weights=dequantize(tensor.data, tensor.tensor_type),
                name=tensor.name,
                tensor_key_mapping=mapping,
                parsed_parameters=parsed,
            )
            converted = parsed["tensors"]
            if result.name is not None:
                converted[mapping[result.name]] = torch.from_numpy(
                    result.weights.copy()
                )
            for name, value in converted.items():
                if value.shape != expected.get(name) or name in weight_map:
                    raise ValueError(f"Invalid GGUF weight: {name}")
                shard[name] = value.to(dtype=torch.float16).contiguous()
        if shard:
            filename = f"model-{index:05d}.safetensors"
            save_file(shard, target / filename, metadata={"format": "pt"})
            weight_map.update(dict.fromkeys(shard, filename))
    missing = expected.keys() - weight_map.keys()
    if model.config.tie_word_embeddings:
        missing.discard("lm_head.weight")
    if missing:
        raise ValueError(f"The GGUF checkpoint lacks {len(missing)} weights.")
    (target / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )
