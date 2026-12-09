from collections.abc import Collection, Sequence
from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import (
    AttentionInterface,
    AttentionMaskInterface,
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)
from transformers.masking_utils import eager_mask
from transformers.models.llama.modeling_llama import eager_attention_forward

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
MODEL_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
MAX_EAGER_TOKENS = 1024
ATTENTION_FEATURES = frozenset({"lookback", "recent_attention", "icr"})
TRACE_FEATURES = ATTENTION_FEATURES | {"saplma", "haloscope"}
OPTIONAL_TRACE_FEATURES = frozenset({"prediction_hidden"})
CHUNKED_MODELS = {"llama", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe"}
type Trace = dict[str, Tensor]


def normalize_features(features: Collection[str]) -> frozenset[str]:
    selected = frozenset(features)
    available = TRACE_FEATURES | OPTIONAL_TRACE_FEATURES
    if not selected or selected - available:
        raise ValueError(f"Select features from {sorted(available)}.")
    return selected


def chunked_attention(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor,
    trace_start: int,
    **kwargs,
) -> tuple[Tensor, Tensor]:
    outputs, retained = [], []
    length = query.shape[-2]
    for start in range(0, length, 256):
        stop = min(start + 256, length)
        output, weights = eager_attention_forward(
            module,
            query[..., start:stop, :],
            key[..., :stop, :],
            value[..., :stop, :],
            attention_mask[..., start:stop, :stop],
            **kwargs,
        )
        outputs.append(output)
        if stop > trace_start:
            suffix = weights[..., max(0, trace_start - start):, :]
            retained.append(F.pad(suffix, (0, length - stop)))
    return torch.cat(outputs, dim=1), torch.cat(retained, dim=-2)


AttentionInterface.register("ugar_chunked_eager", chunked_attention)
AttentionMaskInterface.register("ugar_chunked_eager", eager_mask)


def lookback_ratios(attention: Tensor, prompt_length: int) -> Tensor:
    prompt_mean = attention[..., :prompt_length].mean(dim=-1)
    lengths = torch.arange(attention.shape[1], device=attention.device)
    reply_mean = attention[..., prompt_length:].sum(dim=-1)
    reply_mean = reply_mean / lengths.clamp_min(1)
    return (prompt_mean / (prompt_mean + reply_mean).clamp_min(1e-8)).T


def recent_attention(
    attention: Tensor, prompt_length: int, history: int = 8
) -> Tensor:
    positions = torch.arange(attention.shape[1], device=attention.device)
    positions = positions[:, None] + prompt_length - 1
    indices = positions - torch.arange(history, device=attention.device)
    weights = attention.gather(
        -1, indices.clamp_min(0).expand(attention.shape[0], -1, -1)
    )
    return (weights * (indices >= 0)).transpose(0, 1).flatten(1)


def icr_scores(
    attention: Tensor, before: Tensor, after: Tensor, start: int
) -> Tensor:
    positions = torch.arange(start, after.shape[0], device=after.device)
    keys = torch.arange(after.shape[0], device=after.device)
    causal = keys <= positions[:, None]
    weights = attention.float().mean(dim=0).masked_fill(~causal, -torch.inf)
    values, indices = weights.topk(min(20, after.shape[0]), dim=-1)
    valid = torch.isfinite(values)
    delta = after[start:].float() - before[start:].to(after.device).float()
    normalized = F.normalize(after.float(), dim=-1)
    projections = torch.bmm(normalized[indices], delta.unsqueeze(-1))
    projections = projections.squeeze(-1)
    supports = valid.sum(dim=-1, keepdim=True)

    def distribution(scores: Tensor) -> Tensor:
        scores = scores.masked_fill(~valid, 0)
        mean = scores.sum(dim=-1, keepdim=True) / supports
        centered = (scores - mean) * valid
        variance = centered.square().sum(dim=-1, keepdim=True) / (
            supports - 1
        ).clamp_min(1)
        standardized = centered / variance.sqrt().clamp_min(1e-8)
        return standardized.masked_fill(~valid, -torch.inf).softmax(dim=-1)

    projection = distribution(projections)
    attended = distribution(values)
    midpoint = (projection + attended) / 2
    log_mid = midpoint.clamp_min(1e-12).log()
    first = projection * (projection.clamp_min(1e-12).log() - log_mid)
    second = attended * (attended.clamp_min(1e-12).log() - log_mid)
    return ((first + second).sum(dim=-1) / 2).clamp_min(0)


class TransformersExtractor:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        model: PreTrainedModel,
        *,
        features: Collection[str] = TRACE_FEATURES,
        enable_thinking: bool | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.model = model.eval()
        self.features = normalize_features(features)
        self.enable_thinking = enable_thinking
        base = self.model.base_model
        self.layers = getattr(getattr(base, "decoder", base), "layers", None)
        if self.layers is None:
            self.layers = getattr(base, "h", None)
        if self.layers is None or len(self.layers) == 0:
            raise ValueError("The model must expose a supported decoder layer stack.")
        self.saplma_layer = max(0, len(self.layers) - 5)
        self.haloscope_layer = (len(self.layers) - 1) // 2

    @classmethod
    def from_pretrained(
        cls, model_id: str | None = None, quantize: bool | None = None
    ) -> "TransformersExtractor":
        from .model_loader import DEEPSEEK_MODEL_ID, ModelConfig, agent_model, load_model

        if model_id is None and quantize is None:
            return load_model(agent_model())
        return load_model(ModelConfig(
            model_id or DEEPSEEK_MODEL_ID, quantize=bool(quantize),
        ))

    def feature_dim(self) -> int:
        return self.model.config.hidden_size

    def output_attention(self) -> bool:
        return bool(self.features & ATTENTION_FEATURES)

    def format_prompt(self, prompt: str) -> str:
        if not self.tokenizer.chat_template:
            return prompt
        options = {}
        if self.enable_thinking is not None:
            options["enable_thinking"] = self.enable_thinking
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            **options,
        )

    def _prompt(self, prompt: str) -> BatchEncoding:
        return self.tokenizer(
            self.format_prompt(prompt),
            add_special_tokens=False,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        inputs = self._prompt(prompt)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(
            outputs[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

    def __call__(self, prompt: str, reply: str) -> Trace:
        ids, boundary = self._encode(prompt, reply)
        return self.extract_ids(ids, boundary)

    def _encode(self, prompt: str, reply: str) -> tuple[list[int], int]:
        prefix = self._prompt(prompt)["input_ids"][0].tolist()
        suffix = self.tokenizer.encode(reply, add_special_tokens=False)
        if not prefix or not suffix:
            raise ValueError("The prompt and reply must both contain tokens.")
        return prefix + suffix, len(prefix)

    @torch.no_grad()
    def hidden_states(
        self, prompt: str, reply: str, layers: Sequence[int] = (-1,)
    ) -> Tensor:
        ids, boundary = self._encode(prompt, reply)
        outputs = self.model.base_model(
            input_ids=torch.tensor([ids], device=self.model.device),
            use_cache=False,
            output_hidden_states=True,
        )
        return torch.cat(
            [outputs.hidden_states[layer][0, boundary - 1:-1].cpu()
             for layer in layers],
            dim=-1,
        )

    @torch.no_grad()
    def extract_ids(
        self, input_ids: Sequence[int], prompt_length: int
    ) -> Trace:
        if not 0 < prompt_length < len(input_ids):
            raise ValueError("The prompt and reply must both contain tokens.")
        prompt_end = prompt_length - 1
        query_count = len(input_ids) - prompt_end
        attention_features = self.features & ATTENTION_FEATURES
        captured: dict[str, list[Tensor]] = {
            name: [] for name in sorted(attention_features)
        }
        hidden: Trace = {}
        current_attention: Tensor | None = None

        def capture_attention(
            module: nn.Module, args: tuple, result: tuple[Tensor, Tensor]
        ) -> None:
            nonlocal current_attention
            if (
                not isinstance(result, tuple)
                or len(result) < 2
                or result[1] is None
            ):
                raise RuntimeError("The methods require eager attention.")
            current_attention = result[1][0, :, -query_count:, :]

        def capture_layer(
            index: int,
            module: nn.Module,
            args: tuple,
            kwargs: dict,
            result: Tensor | tuple,
        ) -> None:
            nonlocal current_attention
            after = (result if isinstance(result, Tensor) else result[0])[0]
            if attention_features:
                if current_attention is None:
                    raise RuntimeError("The model must expose attention.")
                attention = current_attention.to(after.device)
                prediction_attention = attention[:, :-1]
                if "lookback" in captured:
                    scores = lookback_ratios(
                        prediction_attention.float(), prompt_length
                    )
                    captured["lookback"].append(scores.cpu())
                if "recent_attention" in captured:
                    scores = recent_attention(
                        prediction_attention, prompt_length
                    )
                    captured["recent_attention"].append(scores.float().cpu())
                if "icr" in captured:
                    before = (args[0] if args else kwargs["hidden_states"])[0]
                    scores = icr_scores(
                        attention[:, 1:], before, after, prompt_length
                    )
                    captured["icr"].append(scores.cpu())
            hidden_dtype = (
                torch.bfloat16 if after.dtype == torch.bfloat16
                else torch.float16
            )
            if "saplma" in self.features and index == self.saplma_layer:
                hidden["saplma"] = after[prompt_length:].to(
                    "cpu", hidden_dtype
                )
            if (
                "prediction_hidden" in self.features and index == self.saplma_layer
            ):
                hidden["prediction_hidden"] = after[prompt_end:-1].to(
                    "cpu", hidden_dtype,
                )
            if "haloscope" in self.features and index == self.haloscope_layer:
                hidden["haloscope"] = after[prompt_length:].to(
                    "cpu", hidden_dtype
                )
            current_attention = None

        hooks = []
        options = {}
        original_attention = self.model.config._attn_implementation
        chunked = (
            bool(attention_features)
            and self.model.config.model_type in CHUNKED_MODELS
            and len(input_ids) > MAX_EAGER_TOKENS
        )
        try:
            if chunked:
                self.model.set_attn_implementation("ugar_chunked_eager")
                options["trace_start"] = prompt_end
            hidden_layers = {
                self.saplma_layer
                if self.features & {"saplma", "prediction_hidden"} else -1,
                self.haloscope_layer if "haloscope" in self.features else -1,
            }
            for index, layer in enumerate(self.layers):
                if attention_features:
                    attention = next(
                        (
                            getattr(layer, name)
                            for name in ("self_attn", "attn", "attention")
                            if hasattr(layer, name)
                        ),
                        None,
                    )
                    if attention is None:
                        raise ValueError("Decoder self-attention is required.")
                    hooks.append(
                        attention.register_forward_hook(capture_attention)
                    )
                if attention_features or index in hidden_layers:
                    hooks.append(layer.register_forward_hook(
                        partial(capture_layer, index), with_kwargs=True,
                    ))
            ids = torch.tensor([input_ids], device=self.model.device)
            self.model.base_model(input_ids=ids, use_cache=False, **options)
        finally:
            for hook in hooks:
                hook.remove()
            if chunked:
                self.model.set_attn_implementation(original_attention)

        for name, values in captured.items():
            if name == "lookback":
                hidden[name] = torch.cat(values, dim=-1)
            elif name == "recent_attention":
                hidden[name] = torch.stack(values).amax(dim=0)
            else:
                hidden[name] = torch.stack(values, dim=-1)
        return hidden
