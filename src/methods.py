from abc import ABC, abstractmethod
from collections.abc import Sequence
import logging
from typing import TypedDict

import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm

from .traces import Trace

DEFAULT_EPOCHS = 15
logger = logging.getLogger(__name__)
type ValidationData = tuple[Sequence[Trace], Sequence[Tensor]]


class EpochMetrics(TypedDict):
    epoch: int
    train_loss: float
    validation_loss: float | None
    validation_token_pr_auc: float | None
    validation_token_roc_auc: float | None


class UncertaintyEstimator(ABC):
    uses_labels = True
    required_features: frozenset[str] = frozenset()

    @abstractmethod
    def fit(
        self, traces: Sequence[Trace], labels: Sequence[Tensor] | None = None
    ) -> "UncertaintyEstimator":
        raise NotImplementedError

    @abstractmethod
    def predict_uncertainty(self, traces: Sequence[Trace]) -> list[Tensor]:
        raise NotImplementedError


def labeled_features(
    features: Sequence[Tensor], labels: Sequence[Tensor] | None
) -> tuple[Tensor, Tensor]:
    if labels is None:
        raise ValueError("This estimator requires token labels.")
    values = torch.cat(list(features))
    targets = torch.cat(list(labels))
    labeled = targets >= 0
    if targets[labeled].unique().numel() != 2:
        raise ValueError("Training requires both clean and defective tokens.")
    return values[labeled].float(), targets[labeled]


class LookbackLens(UncertaintyEstimator):
    required_features = frozenset({"lookback"})

    def __init__(self) -> None:
        self.classifier = LogisticRegression(max_iter=500)

    def fit(
        self, traces: Sequence[Trace], labels: Sequence[Tensor] | None = None
    ) -> "LookbackLens":
        features, targets = labeled_features(
            [trace["lookback"] for trace in traces], labels
        )
        self.classifier.fit(features.numpy(), targets.numpy())
        return self

    def predict_uncertainty(self, traces: Sequence[Trace]) -> list[Tensor]:
        return [
            torch.from_numpy(
                self.classifier.predict_proba(trace["lookback"])[:, 1]
            )
            for trace in traces
        ]


class EpochEstimator(UncertaintyEstimator):
    default_epochs = DEFAULT_EPOCHS

    def __init__(self, epochs: int | None = None, seed: int = 42) -> None:
        self.epochs = self.default_epochs if epochs is None else epochs
        if self.epochs < 1:
            raise ValueError("Training requires at least one epoch.")
        self.seed = seed
        self.model: nn.Module
        self.training_history: list[EpochMetrics] = []

    @abstractmethod
    def fit(
        self,
        traces: Sequence[Trace],
        labels: Sequence[Tensor] | None = None,
        *,
        validation: ValidationData | None = None,
    ) -> "EpochEstimator":
        raise NotImplementedError

    @abstractmethod
    def _predict_logits(self, traces: Sequence[Trace]) -> list[Tensor]:
        raise NotImplementedError

    @torch.inference_mode()
    def predict_uncertainty(self, traces: Sequence[Trace]) -> list[Tensor]:
        return [logits.sigmoid() for logits in self._predict_logits(traces)]

    @torch.inference_mode()
    def _record_epoch(
        self, epoch: int, train_loss: float, validation: ValidationData | None
    ) -> None:
        metrics: EpochMetrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": None,
            "validation_token_pr_auc": None,
            "validation_token_roc_auc": None,
        }
        if validation is not None and len(validation[1]):
            traces, labels = validation
            targets = torch.cat(list(labels))
            labeled = targets >= 0
            if labeled.any():
                self.model.eval()
                logits = torch.cat(self._predict_logits(traces))[labeled]
                targets = targets[labeled]
                loss = F.binary_cross_entropy_with_logits(
                    logits, targets.float()
                )
                metrics["validation_loss"] = loss.item()
                if targets.unique().numel() == 2:
                    y = targets.numpy()
                    scores = logits.sigmoid().numpy()
                    precision, recall, _ = precision_recall_curve(y, scores)
                    metrics["validation_token_pr_auc"] = float(
                        auc(recall, precision)
                    )
                    metrics["validation_token_roc_auc"] = float(
                        roc_auc_score(y, scores)
                    )
        self.training_history.append(metrics)
        logger.info(
            "%s epoch %d/%d %s",
            type(self).__name__,
            epoch,
            self.epochs,
            " ".join(
                f"{key}={value:.4f}"
                for key, value in metrics.items()
                if key != "epoch" and value is not None
            ),
        )


class _MLPProbe(EpochEstimator):
    feature: str
    widths: tuple[int, ...]

    def fit(
        self,
        traces: Sequence[Trace],
        labels: Sequence[Tensor] | None = None,
        *,
        validation: ValidationData | None = None,
    ) -> "_MLPProbe":
        features, targets = labeled_features(
            [trace[self.feature] for trace in traces], labels
        )
        self.training_history.clear()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            layers = []
            widths = (features.shape[1], *self.widths)
            for width_in, width_out in zip(widths, widths[1:]):
                layers.extend((nn.Linear(width_in, width_out), nn.ReLU()))
            self.model = nn.Sequential(*layers, nn.Linear(widths[-1], 1))
            optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
            loss_fn = nn.BCEWithLogitsLoss()
            progress = tqdm(
                range(1, self.epochs + 1), desc=type(self).__name__,
                unit="epoch", leave=False,
            )
            for epoch in progress:
                self.model.train()
                loss_sum = 0.0
                for batch in torch.randperm(len(features)).split(256):
                    optimizer.zero_grad()
                    logits = self.model(features[batch]).squeeze(-1)
                    loss = loss_fn(logits, targets[batch].float())
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.item() * len(batch)
                train_loss = loss_sum / len(features)
                self._record_epoch(epoch, train_loss, validation)
                progress.set_postfix(loss=f"{train_loss:.4f}", refresh=False)
        self.model.eval()
        return self

    def _predict_logits(self, traces: Sequence[Trace]) -> list[Tensor]:
        return [
            self.model(trace[self.feature].float()).squeeze(-1)
            for trace in traces
        ]


class ICRProbe(_MLPProbe):
    feature = "icr"
    required_features = frozenset({feature})
    widths = (128, 64, 32)


class SAPLMA(_MLPProbe):
    default_epochs = 3
    feature = "saplma"
    required_features = frozenset({feature})
    widths = (256, 128, 64)


class HaloScope(UncertaintyEstimator):
    uses_labels = False
    required_features = frozenset({"haloscope"})

    def __init__(
        self, rank: int = 5, quantile: float = 0.8, seed: int = 42
    ) -> None:
        if rank < 1 or not 0 < quantile < 1:
            raise ValueError("Use rank >= 1 and a quantile between 0 and 1.")
        self.rank = rank
        self.quantile = quantile
        self.seed = seed
        self.classifier = LogisticRegression(max_iter=500)

    def fit(
        self, traces: Sequence[Trace], labels: Sequence[Tensor] | None = None
    ) -> "HaloScope":
        features = torch.cat([trace["haloscope"] for trace in traces]).float()
        if features.shape[0] < 2:
            raise ValueError("HaloScope needs at least two training tokens.")
        self.pca = PCA(
            n_components=min(self.rank, *features.shape),
            svd_solver="randomized",
            random_state=self.seed,
        )
        vectors = features.numpy()
        projections = self.pca.fit_transform(vectors)
        membership = (projections**2 * self.pca.singular_values_).mean(axis=1)
        membership = torch.from_numpy(membership)
        pseudo_labels = membership > membership.quantile(self.quantile)
        if pseudo_labels.unique().numel() != 2:
            raise ValueError("HaloScope membership scores cannot be split.")
        self.classifier.fit(vectors, pseudo_labels.numpy())
        return self

    def predict_uncertainty(self, traces: Sequence[Trace]) -> list[Tensor]:
        return [
            torch.from_numpy(
                self.classifier.predict_proba(trace["haloscope"].float())[:, 1]
            )
            for trace in traces
        ]


class _TokenHead(nn.Module):
    def __init__(self, feature_dim: int, width: int) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(feature_dim, width * 2),
            nn.LayerNorm(width * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width * 2, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width, 4, width * 4, activation="gelu", batch_first=True
            ),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.classifier = nn.Linear(width, 1)

    def forward(self, values: Tensor, padding: Tensor | None = None) -> Tensor:
        projected = self.project(values)
        features = self.encoder(projected, src_key_padding_mask=padding)
        return self.classifier(features).squeeze(-1)


class UncertaintyQuantificationHead(EpochEstimator):
    default_epochs = 10
    required_features = frozenset({"lookback", "recent_attention"})
    model: _TokenHead

    @staticmethod
    def _features(trace: Trace) -> Tensor:
        attention = (trace["lookback"], trace["recent_attention"])
        return torch.cat(attention, dim=-1)

    def fit(
        self,
        traces: Sequence[Trace],
        labels: Sequence[Tensor] | None = None,
        *,
        validation: ValidationData | None = None,
    ) -> "UncertaintyQuantificationHead":
        if labels is None:
            raise ValueError("This estimator requires token labels.")
        features = [self._features(trace) for trace in traces]
        targets = torch.cat(list(labels))
        labeled_targets = targets[targets >= 0]
        if labeled_targets.unique().numel() != 2:
            raise ValueError("Training needs clean and defective tokens.")
        self.training_history.clear()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.model = _TokenHead(features[0].shape[1], width=64)
            optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
            loss_fn = nn.BCEWithLogitsLoss()
            progress = tqdm(
                range(1, self.epochs + 1), desc=type(self).__name__,
                unit="epoch", leave=False,
            )
            for epoch in progress:
                self.model.train()
                loss_sum = 0.0
                for batch in torch.randperm(len(features)).split(8):
                    values = [features[index] for index in batch]
                    padded = pad_sequence(values, batch_first=True)
                    length = torch.tensor([len(row) for row in values])
                    padding = torch.arange(padded.shape[1]) >= length[:, None]
                    target = pad_sequence(
                        [labels[index] for index in batch],
                        batch_first=True,
                        padding_value=-100,
                    )
                    labeled = target >= 0
                    if labeled.any():
                        optimizer.zero_grad()
                        logits = self.model(padded, padding)
                        actual = target[labeled].float()
                        loss = loss_fn(logits[labeled], actual)
                        loss.backward()
                        optimizer.step()
                        loss_sum += loss.item() * actual.numel()
                train_loss = loss_sum / labeled_targets.numel()
                self._record_epoch(epoch, train_loss, validation)
                progress.set_postfix(loss=f"{train_loss:.4f}", refresh=False)
        self.model.eval()
        return self

    def _predict_logits(self, traces: Sequence[Trace]) -> list[Tensor]:
        return [
            self.model(self._features(trace).unsqueeze(0))[0]
            for trace in traces
        ]


METHODS = {
    "UQ Head": UncertaintyQuantificationHead,
    "SAPLMA": SAPLMA,
    "Lookback Lens": LookbackLens,
    "ICR Probe": ICRProbe,
    "HaloScope": HaloScope,
}


def select_methods(
    names: Sequence[str],
) -> dict[str, type[UncertaintyEstimator]]:
    if not names or isinstance(names, str) or len(set(names)) != len(names):
        raise ValueError("Select one or more distinct method names.")
    unknown = set(names) - METHODS.keys()
    if unknown:
        raise ValueError(
            f"Unknown methods: {', '.join(sorted(unknown))}. "
            f"Choose from {', '.join(METHODS)}."
        )
    return {name: METHODS[name] for name in names}


def required_features(names: Sequence[str]) -> frozenset[str]:
    selected = select_methods(names)
    return frozenset().union(
        *(method.required_features for method in selected.values())
    )
