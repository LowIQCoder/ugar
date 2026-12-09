import argparse
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path
from time import monotonic

from langsmith import tracing_context
import torch
from torch import Tensor
from tqdm.auto import tqdm

from datasets.benchmarks import (
    ARCHIVE_REVISION, CACHE, DATASETS, load_examples, split_examples,
)
from datasets.repair import (
    PYTHON_BENCHMARKS, RepairCase, python_tests, repair_cases,
)
from src.agent_loop import (
    LineScore, Revision, create_agent, extract_code, score_code_lines,
)
from src.evaluation import (
    TraceStore,
    _fit_estimator,
    _reply_trace,
    code_tokens,
    passes_python_tests,
)
from src.methods import UncertaintyEstimator, required_features, select_methods
from src.model_loader import agent_model
from src.traces import Trace

METHODS = ("UQ Head", "SAPLMA")
LIMITS = {"train": 48, "validation": 16}
CASES = 4
ROUNDS = 2
TOKENS = 160
OUTPUT = CACHE / "deepseek-line-uncertainty"


def run_benchmark(store: TraceStore, benchmark: str) -> dict:
    started = monotonic()
    tests = python_tests(benchmark) if benchmark in PYTHON_BENCHMARKS else {}

    def eligible(case: RepairCase) -> bool:
        if benchmark not in PYTHON_BENCHMARKS:
            return True
        checks = tests.get(case.draft.idx)
        return bool(checks and passes_python_tests(extract_code(case.reference), checks))

    _, cases = repair_cases(benchmark, CASES, eligible=eligible)
    splits = split_examples(load_examples(benchmark), LIMITS)
    train, validation = (
        [
            store.load(example)
            for example in tqdm(
                splits[split], desc=f"{benchmark} {split}", unit="reply", leave=False,
            )
        ]
        for split in ("train", "validation")
    )
    probes = {name: factory() for name, factory in select_methods(METHODS).items()}
    for probe in tqdm(probes.values(), desc=f"{benchmark} probes", leave=False):
        _fit_estimator(probe, train, validation)

    rows = []
    tasks = tqdm(cases, desc=f"{benchmark} reviews", unit="task", leave=False)
    fitted = [(name, None, probe) for name, probe in probes.items()]
    for case in tasks:
        def progress(condition: str) -> None:
            tasks.set_postfix(task=case.draft.task_id, condition=condition)

        rows.extend(review_case(
            store, benchmark, case, tests.get(case.draft.idx), fitted, progress,
        ))

    assert len(rows) == CASES * (2 + 2 * len(METHODS))
    return {
        "benchmark": benchmark,
        "seconds": monotonic() - started,
        "archive_revision": ARCHIVE_REVISION,
        "model_id": store.model.model_id,
        "revision": store.model.checkpoint_revision,
        "precision": store.model.precision,
        "limits": LIMITS,
        "round_limit": ROUNDS,
        "token_limit": TOKENS,
        "training_examples": len(train),
        "validation_examples": len(validation),
        "outcomes": rows,
    }


def review_case(
    store: TraceStore, benchmark: str, case: RepairCase, checks: str | None,
    probes: Sequence[tuple[str, int | None, UncertaintyEstimator]],
    progress: Callable[[str], None],
) -> list[dict]:
    @lru_cache(maxsize=256)
    def generate(prompt: str) -> str:
        return store.extractor.generate(prompt, max_new_tokens=TOKENS)

    plain = create_agent(generate, max_rounds=ROUNDS)
    rows = []
    example = case.draft
    draft_code = extract_code(example.reply)
    reference = code_tokens(extract_code(case.reference), benchmark)
    context = store.replay_context(example)

    @lru_cache(maxsize=12)
    def replay(reply: str) -> tuple[Trace, Tensor]:
        return _reply_trace(store.extractor, context, reply)

    @lru_cache(maxsize=24)
    def line_scores(probe: UncertaintyEstimator, reply: str) -> list[LineScore]:
        code = extract_code(reply)
        if not code.strip():
            return []
        trace, lines = replay(reply)
        scores, = probe.predict_uncertainty([trace])
        return score_code_lines(code, scores, lines.tolist())

    def record(
        condition: str, reply: str, history: list[Revision] | None = None,
        probe: UncertaintyEstimator | None = None,
        seed: int | None = None,
    ) -> None:
        code = extract_code(reply)
        tokens = code_tokens(code, benchmark)
        rows.append({
            "task": example.task_id,
            "condition": condition,
            "seed": seed,
            "passed": passes_python_tests(code, checks) if checks else None,
            "similarity": SequenceMatcher(
                None, reference, tokens, autojunk=False,
            ).ratio(),
            "exact": tokens == reference,
            "changed": code.strip() != draft_code.strip(),
            "reply": reply,
            "history": history or [],
            "final_line_scores": line_scores(probe, reply) if probe else [],
        })

    initial = {"task": example.question, "draft": example.reply}
    record("Archived draft", example.reply)
    progress("Plain review")
    result = plain.invoke(initial)
    record("Plain review", result["draft"], result["history"])
    for name, seed, probe in probes:
        for include in (False, True):
            condition = f"{name} {'scores' if include else 'lines'}"
            progress(condition if seed is None else f"{condition} (seed {seed})")
            agent = create_agent(
                generate, max_rounds=ROUNDS,
                score_lines=lambda reply: line_scores(probe, reply),
                include_scores=include,
            )
            result = agent.invoke(initial)
            record(condition, result["draft"], result["history"], probe, seed)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="append", choices=DATASETS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    store = TraceStore(model=agent_model(), features=required_features(METHODS))
    with tracing_context(enabled=False):
        for benchmark in tqdm(
            args.benchmark or DATASETS, desc="Benchmarks", unit="benchmark",
        ):
            result = run_benchmark(store, benchmark)
            output = args.output / f"{benchmark}.json"
            temporary = output.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n")
            temporary.replace(output)
            tqdm.write(f"Saved {output}")


if __name__ == "__main__":
    main()
