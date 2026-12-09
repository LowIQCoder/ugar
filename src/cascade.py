from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from datasets.benchmarks import IGNORE, Example
from src.agent_loop import LineScore, extract_code
from src.evaluation import (
    TraceStore, _reply_trace, best_f1_threshold, binary_metrics, reply_code_lines,
)

FEATURE = "prediction_hidden"
LEVELS = ("token", "line", "sample")


class CascadeExample(NamedTuple):
    features: Tensor
    lines: Tensor
    labels: Tensor


class Prediction(NamedTuple):
    token: Tensor
    line: Tensor
    sample: Tensor
    line_numbers: Tensor
    line_index: Tensor


@dataclass(frozen=True)
class Thresholds:
    token: float
    line: float
    sample: float


def _code_lines(code: str, lines: Tensor) -> Tensor:
    nonblank = torch.tensor(
        [bool(line.strip()) for line in code.split("\n")], device=lines.device,
    )
    inside = lines.ge(0) & lines.lt(len(nonblank))
    usable = inside & nonblank[lines.clamp(0, len(nonblank) - 1)]
    return lines.masked_fill(~usable, -1)


def archive_example(store: TraceStore, example: Example) -> CascadeExample | None:
    row = store.load(example)
    tokens = store.extractor.tokenizer(
        example.reply, add_special_tokens=False, return_offsets_mapping=True,
    )
    relative = reply_code_lines(example.reply, tokens["offset_mapping"])
    lines = _code_lines(extract_code(example.reply), relative)
    labels = row["labels"].masked_fill(lines < 0, IGNORE)
    if not labels.ge(0).any():
        return None
    return CascadeExample(row["trace"][FEATURE], lines, labels)


def _group_max(values: Tensor, groups: Tensor, size: int, initial: float) -> Tensor:
    return values.new_full((size,), initial).scatter_reduce(
        0, groups, values, reduce="amax",
    )


class QueryPool(nn.Module):
    def __init__(self, width: int, queries: int = 2, key_size: int = 16) -> None:
        super().__init__()
        self.keys = nn.Linear(width, key_size)
        self.values = nn.Linear(width, key_size)
        self.query = nn.Parameter(torch.randn(queries, key_size) * key_size ** -0.5)
        self.scale = key_size ** -0.5
        self.size = queries * key_size
        self.norm = nn.LayerNorm(self.size)

    def forward(self, values: Tensor, groups: Tensor, count: int) -> Tensor:
        logits = self.query @ self.keys(values).T * self.scale
        mask = torch.arange(count, device=groups.device)[:, None] == groups
        weights = logits.unsqueeze(0).masked_fill(~mask[:, None, :], -torch.inf)
        pooled = weights.softmax(dim=-1) @ self.values(values)
        return self.norm(pooled.flatten(1))


class CascadeHead(nn.Module):
    def __init__(self, features: int, pooling: str, width: int = 64) -> None:
        super().__init__()
        if pooling not in {"attention", "max"}:
            raise ValueError("Choose attention or max pooling.")
        self.pooling = pooling
        self.project = nn.Sequential(
            nn.Linear(features, width), nn.GELU(), nn.LayerNorm(width),
        )
        self.token_classifier = nn.Linear(width, 1)
        if pooling == "attention":
            self.line_pool = QueryPool(width)
            self.sample_pool = QueryPool(self.line_pool.size)
            self.line_classifier = nn.Linear(self.line_pool.size, 1)
            self.sample_classifier = nn.Linear(self.sample_pool.size, 1)

    def forward(self, features: Tensor, lines: Tensor) -> Prediction:
        inside = lines >= 0
        numbers, groups = lines[inside].unique(sorted=True, return_inverse=True)
        if not len(numbers):
            raise ValueError("The cascade needs at least one code line.")
        index = torch.full_like(lines, -1)
        index[inside] = groups
        latent = self.project(features.float())
        token = self.token_classifier(latent).squeeze(-1)
        if self.pooling == "attention":
            line_vectors = self.line_pool(latent[inside], groups, len(numbers))
            line = self.line_classifier(line_vectors).squeeze(-1)
            groups = torch.zeros_like(numbers)
            sample = self.sample_classifier(
                self.sample_pool(line_vectors, groups, 1)
            ).squeeze(-1)
        else:
            line = _group_max(token[inside], groups, len(numbers), -torch.inf)
            sample = line.amax().reshape(1)
        return Prediction(token, line, sample, numbers, index)

    @torch.inference_mode()
    def probabilities(self, features: Tensor, lines: Tensor) -> Prediction:
        scores = self(features, lines)
        return Prediction(
            scores.token.sigmoid(), scores.line.sigmoid(), scores.sample.sigmoid(),
            scores.line_numbers, scores.line_index,
        )


def _labels(example: CascadeExample, prediction: Prediction) -> tuple[Tensor, ...]:
    mapped = prediction.line_index >= 0
    labels = example.labels
    line = _group_max(
        labels[mapped], prediction.line_index[mapped],
        len(prediction.line_numbers), IGNORE,
    )
    return labels, line, line.amax().reshape(1)


def fit_head(
    examples: Sequence[CascadeExample], pooling: str, epochs: int, seed: int,
) -> CascadeHead:
    if not examples or epochs < 1:
        raise ValueError("Training needs labeled examples and at least one epoch.")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = CascadeHead(examples[0].features.shape[-1], pooling)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        progress = tqdm(
            range(epochs), desc=f"{pooling} cascade", unit="epoch", leave=False,
        )
        for _ in progress:
            losses = []
            for batch in torch.randperm(len(examples)).split(8):
                optimizer.zero_grad()
                batch_losses = []
                for index in batch.tolist():
                    row = examples[index]
                    logits = model(row.features, row.lines)
                    targets = _labels(row, logits)
                    task_losses = []
                    for values, labels in zip(logits[:3], targets, strict=True):
                        mask = labels >= 0
                        task_losses.append(F.binary_cross_entropy_with_logits(
                            values[mask], labels[mask].float(),
                        ))
                    batch_losses.append(torch.stack(task_losses).mean())
                loss = torch.stack(batch_losses).mean()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            progress.set_postfix(loss=f"{np.mean(losses):.4f}")
    return model.eval()


type AnnotatedPredictions = Sequence[tuple[CascadeExample, Prediction]]


def predict_archive(
    head: CascadeHead, examples: Sequence[CascadeExample],
) -> list[tuple[CascadeExample, Prediction]]:
    return [
        (row, head.probabilities(row.features, row.lines))
        for row in examples
    ]


def _flatten(
    predictions: AnnotatedPredictions, level: int,
) -> tuple[np.ndarray, np.ndarray]:
    labels, scores = [], []
    for example, prediction in predictions:
        targets = _labels(example, prediction)[level]
        active = targets >= 0
        labels.append(targets[active])
        scores.append(prediction[level][active])
    return torch.cat(labels).numpy(), torch.cat(scores).numpy()


def _token_views(
    prediction: Prediction,
) -> tuple[Tensor, Tensor, Tensor]:
    index = prediction.line_index
    return (
        prediction.token,
        prediction.line[index.clamp_min(0)].masked_fill(index < 0, -1.0),
        prediction.sample.expand_as(index),
    )


def calibrate(predictions: AnnotatedPredictions) -> Thresholds:
    if not predictions:
        raise ValueError("Calibration requires validation predictions.")
    ends = []
    for level in range(3):
        labels, scores = _flatten(predictions, level)
        threshold = (
            best_f1_threshold(labels, scores) if len(np.unique(labels)) == 2 else 0.5
        )
        ends.append(threshold)
    views = [[], [], []]
    for example, prediction in predictions:
        for collected, values in zip(views, _token_views(prediction), strict=True):
            collected.append(values[example.labels >= 0])
    token, line, sample = (torch.cat(parts).numpy() for parts in views)
    target, _ = _flatten(predictions, 0)
    grids = [sorted(set(np.linspace(0, 1, 9)) | {value}) for value in ends]
    best = (-1.0, -float("inf"))
    thresholds = Thresholds(*ends)
    for t_token, t_line, t_sample in product(*grids):
        predicted = (token >= t_token) & (line >= t_line) & (sample >= t_sample)
        total = int(predicted.sum() + target.sum())
        f1 = (2 * np.count_nonzero(predicted & (target == 1))) / total if total else 0.0
        distance = sum(
            abs(value - start) for value, start in zip(
                (t_token, t_line, t_sample), ends, strict=True,
            )
        )
        if (f1, -distance) > best:
            best = (f1, -distance)
            thresholds = Thresholds(float(t_token), float(t_line), float(t_sample))
    return thresholds


def spans(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.pad(mask.astype(np.int8), (1, 1))))
    return [
        (int(start), int(stop))
        for start, stop in zip(edges[::2], edges[1::2], strict=True)
    ]


def span_matches(
    gold: list[tuple[int, int]], predicted: list[tuple[int, int]], overlap: bool,
) -> int:
    if not overlap:
        return len(set(gold) & set(predicted))
    used = set()
    for left, right in gold:
        for index, (start, stop) in enumerate(predicted):
            intersection = min(right, stop) - max(left, start)
            union = max(right, stop) - min(left, start)
            if index not in used and 2 * intersection >= union:
                used.add(index)
                break
    return len(used)


def evaluate_cascade(
    predictions: AnnotatedPredictions, thresholds: Thresholds,
) -> dict[str, dict[str, float | None]]:
    metrics = {}
    for level, (name, threshold) in enumerate(zip(
        LEVELS, (thresholds.token, thresholds.line, thresholds.sample), strict=True,
    )):
        labels, scores = _flatten(predictions, level)
        metrics[name] = binary_metrics(labels, scores, scores >= threshold)
    gated = []
    gated_scores = []
    span_counts = {"exact": [0, 0, 0], "overlap": [0, 0, 0]}
    for example, prediction in predictions:
        token, line, sample = _token_views(prediction)
        active = example.labels >= 0
        gate = (line >= thresholds.line) & (sample >= thresholds.sample)
        decisions = (token >= thresholds.token) & gate & active
        gated.append(decisions[active])
        gated_scores.append(token.masked_fill(~gate, 0.0)[active])
        gold, found = spans((example.labels == 1).numpy()), spans(decisions.numpy())
        for key, counts in span_counts.items():
            matches = span_matches(gold, found, overlap=key == "overlap")
            counts[0] += matches
            counts[1] += len(found) - matches
            counts[2] += len(gold) - matches
    labels, _ = _flatten(predictions, 0)
    metrics["gated_token"] = binary_metrics(
        labels, torch.cat(gated_scores).numpy(), torch.cat(gated).numpy(),
    )
    for key, (tp, fp, fn) in span_counts.items():
        metrics[f"span_{key}"] = {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "tp": tp, "fp": fp, "fn": fn,
        }
    return metrics


def infer_lines(
    store: TraceStore, head: CascadeHead, context: str, code: str,
) -> tuple[float, list[LineScore]]:
    trace, relative = _reply_trace(
        store.extractor, context, f"```python\n{code}\n```",
    )
    scores = head.probabilities(trace[FEATURE], _code_lines(code, relative))
    source = code.split("\n")
    by_line = zip(scores.line_numbers.tolist(), scores.line.tolist(), strict=True)
    lines = [
        LineScore(index + 1, source[index], score)
        for index, score in by_line
    ]
    return float(scores.sample.item()), lines
