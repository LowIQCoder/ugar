from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory, TemporaryFile
from typing import TYPE_CHECKING
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from pyarrow import Table, ipc
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast

ARCHIVE_REVISION = "4681508aeec9c7aa491f42308f6090417118a818"
ARCHIVE_URL = (
    "https://raw.githubusercontent.com/datapaf/CodeHallucinationDetection/"
    f"{ARCHIVE_REVISION}/datasets.zip"
)
CACHE = Path.home() / ".cache" / "ugar"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ARCHIVE_DIR = DATA_DIR / "archive" / ARCHIVE_REVISION[:7]
ARCHIVE_DATASET = "line_diff_l38b_instruct_dataset"
DATASETS = ("mbpp", "humaneval", "humaneval_java", "defects4j")
SPLITS = ("train", "validation", "test")
PILOT_LIMITS = {"train": 48, "validation": 16, "test": 24}
SEED = 42
IGNORE = -100


@dataclass(frozen=True)
class Example:
    idx: int
    benchmark: str
    task_id: str
    question: str
    reply: str
    context: str
    input_ids: list[int]
    labels: list[int]
    archived_hallucination: int

    @property
    def defect(self) -> int:
        return int(1 in self.labels)

    def align(
        self, tokenizer: PreTrainedTokenizerFast
    ) -> tuple[int, list[int], list[int]]:
        prompt_ids = tokenizer.encode(self.context, add_special_tokens=False)
        reply = tokenizer(
            self.reply, add_special_tokens=False, return_offsets_mapping=True
        )
        if prompt_ids + reply["input_ids"] != self.input_ids:
            raise ValueError(f"Tokenizer mismatch in archived row {self.idx}.")
        boundary = len(prompt_ids)
        if len(self.labels) != len(self.input_ids):
            raise ValueError(f"Label length mismatch in row {self.idx}.")
        newlines = [i for i, char in enumerate(self.reply) if char == "\n"]
        line_ids = []
        for start, end in reply["offset_mapping"]:
            content = self.reply[start:end]
            text = content.lstrip()
            anchor = end - len(text) if text else start
            line_ids.append(bisect_right(newlines, anchor - 1))
        return boundary, self.labels[boundary:], line_ids

    def retokenize(
        self,
        source_tokenizer: PreTrainedTokenizerFast,
        tokenizer: PreTrainedTokenizerFast,
        context: str,
    ) -> Example:
        _, labels, _ = self.align(source_tokenizer)
        source = source_tokenizer(
            self.reply, add_special_tokens=False, return_offsets_mapping=True
        )
        target = tokenizer(
            self.reply, add_special_tokens=False, return_offsets_mapping=True
        )
        characters = [IGNORE] * len(self.reply)
        for (start, end), label in zip(source["offset_mapping"], labels, strict=True):
            for index in range(start, end):
                characters[index] = max(characters[index], label)
        projected = [
            max(characters[start:end], default=IGNORE)
            for start, end in target["offset_mapping"]
        ]
        prefix = tokenizer.encode(context, add_special_tokens=False)
        return replace(
            self, context=context, input_ids=prefix + target["input_ids"],
            labels=[IGNORE] * len(prefix) + projected,
        )


def archive_directory() -> Path:
    if ARCHIVE_DIR.is_dir():
        return ARCHIVE_DIR

    filename = f"{ARCHIVE_REVISION[:7]}-datasets.zip"
    legacy = (Path(__file__).with_name(filename), CACHE / filename)
    source = next((path for path in legacy if path.is_file()), None)
    ARCHIVE_DIR.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ARCHIVE_DIR.parent) as directory:
        if source is None:
            with TemporaryFile() as download, urlopen(
                ARCHIVE_URL, timeout=120,
            ) as response:
                copyfileobj(response, download)
                with ZipFile(download) as archive:
                    archive.extractall(directory)
        else:
            with ZipFile(source) as archive:
                archive.extractall(directory)

        content = Path(directory) / "Datasets" / "data"
        if not (content / ARCHIVE_DATASET / "dataset_dict.json").is_file():
            raise ValueError("The download is missing the expected dataset.")
        try:
            content.rename(ARCHIVE_DIR)
        except OSError:
            if not ARCHIVE_DIR.is_dir():
                raise
    return ARCHIVE_DIR


def archive_tables() -> Iterator[Table]:
    root = archive_directory() / ARCHIVE_DATASET
    for split in ("train", "val", "test"):
        path = root / split / "data-00000-of-00001.arrow"
        with path.open("rb") as source:
            table = ipc.open_stream(source).read_all()
        yield table


def load_examples(benchmark: str) -> list[Example]:
    if benchmark not in DATASETS:
        raise ValueError(f"Unknown benchmark {benchmark!r}.")
    fields = [
        "idx", "dataset", "task_id", "question", "reply",
        "templated_question", "input_ids", "uncertainty_labels", "hallucinated",
    ]
    rows = []
    for table in archive_tables():
        for row in table.select(fields).to_pylist():
            if row["dataset"] == benchmark:
                rows.append(
                    Example(
                        row["idx"],
                        row["dataset"],
                        str(row["task_id"]),
                        row["question"],
                        row["reply"],
                        row["templated_question"],
                        row["input_ids"],
                        row["uncertainty_labels"],
                        row["hallucinated"],
                    )
                )
    return rows


def split_examples(
    examples: Sequence[Example],
    limits: Mapping[str, int] | None = None,
    seed: int = SEED,
) -> dict[str, list[Example]]:
    labels = [example.defect for example in examples]
    groups = [example.task_id for example in examples]
    kfold = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [test for _, test in kfold.split(labels, labels, groups)]
    indices = (np.concatenate(folds[2:]), folds[1], folds[0])
    result = {}
    for split, members in zip(SPLITS, indices, strict=True):
        limit = (limits or {}).get(split, len(members))
        if limit < len(members):
            members, _ = train_test_split(
                members,
                train_size=limit,
                stratify=[labels[index] for index in members],
                random_state=seed,
            )
        result[split] = [examples[index] for index in sorted(members)]
    return result


def summarize(splits: Mapping[str, Sequence[Example]]) -> list[dict]:
    rows = []
    for split, examples in splits.items():
        counts = Counter(
            label for example in examples for label in example.labels
        )
        defects = sum(example.defect for example in examples)
        rows.append(
            {
                "split": split,
                "examples": len(examples),
                "tasks": len({example.task_id for example in examples}),
                "defective_examples": defects,
                "archived_hallucinations": sum(
                    example.archived_hallucination for example in examples
                ),
                "clean_tokens": counts[0],
                "defective_tokens": counts[1],
                "ignored_tokens": counts[IGNORE],
            }
        )
    return rows
