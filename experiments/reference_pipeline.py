import argparse
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile, mkdtemp
from time import monotonic

import torch
from tqdm.auto import tqdm

from datasets.benchmarks import (
    ARCHIVE_REVISION, CACHE, DATASETS, PILOT_LIMITS, SEED, load_examples,
    split_examples,
)
from datasets.official import OFFICIAL_DATA, OfficialTask, load_official_tasks
from src.agent_loop import (
    LinePolicy, LineScore, RepairGenerator, RepairResult, RepairScorer,
    line_risk, repair_marked_code,
)
from src.cascade import (
    FEATURE, CascadeExample, CascadeHead, Thresholds, archive_example,
    calibrate, evaluate_cascade, fit_head, infer_lines, predict_archive,
)
from src.evaluation import TraceStore, passes_python_tests
from src.model_loader import agent_model

OUTPUT = CACHE / "reference-pipeline"
POOLINGS = ("max", "attention")
DIRECT, PLAIN, LINE, GATED = CONDITIONS = ("direct", "plain", "line", "sample+line")
TRIGGER, ROUTE, ROLLBACK, BEST = LINE_VARIANTS = (
    "line-trigger", "line-route", "line-rollback", "line-best",
)
POLICY_CONTROLS = {TRIGGER: PLAIN, ROUTE: LINE, ROLLBACK: LINE, BEST: LINE}
LINE_POLICIES: dict[str, LinePolicy] = {
    TRIGGER: "trigger", ROUTE: "route", ROLLBACK: "rollback",
}


@dataclass(frozen=True)
class Settings:
    epochs: int = 5
    rounds: int = 2
    max_new_tokens: int = 384
    repair_limit: int = 8
    full: bool = False
    detection_only: bool = False
    line_variants: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if min(self.epochs, self.rounds, self.max_new_tokens, self.repair_limit) < 1:
            raise ValueError("Epochs, rounds, tokens, and repair limit must be positive.")
        selected = set(self.line_variants)
        if selected - set(LINE_VARIANTS) or len(selected) != len(self.line_variants):
            raise ValueError("Select each supported line variant at most once.")
        if self.detection_only and self.line_variants:
            raise ValueError("Line variants require the repair stage.")


def write_json(path: Path, value: object) -> None:
    content = json.dumps(value, indent=2, allow_nan=False)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(content + "\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_archive(
    store: TraceStore, benchmark: str, full: bool,
) -> dict[str, list[CascadeExample]]:
    rows = split_examples(load_examples(benchmark), None if full else PILOT_LIMITS)
    splits: dict[str, list[CascadeExample]] = {}
    for name, examples in rows.items():
        traces = (
            archive_example(store, example) for example in tqdm(
                examples, desc=f"{benchmark} {name} traces", unit="reply",
                leave=False,
            )
        )
        splits[name] = [trace for trace in traces if trace is not None]
        if not splits[name]:
            raise ValueError(f"{benchmark} has no labeled code in {name}.")
    return splits


def run_detection(
    store: TraceStore, benchmark: str, settings: Settings, output: Path,
) -> tuple[dict, CascadeHead, Thresholds]:
    splits = load_archive(store, benchmark, settings.full)
    result = {"sizes": {name: len(rows) for name, rows in splits.items()}, "heads": {}}
    heads: dict[str, tuple[CascadeHead, Thresholds]] = {}
    for pooling in POOLINGS:
        head = fit_head(splits["train"], pooling, settings.epochs, SEED)
        thresholds = calibrate(predict_archive(head, splits["validation"]))
        test = evaluate_cascade(predict_archive(head, splits["test"]), thresholds)
        checkpoint = {
            "state_dict": head.state_dict(), "feature": FEATURE,
            "features": splits["train"][0].features.shape[-1],
            "pooling": pooling, "thresholds": asdict(thresholds),
        }
        torch.save(checkpoint, output / f"{benchmark}-{pooling}.pt")
        result["heads"][pooling] = {"thresholds": asdict(thresholds), "test": test}
        heads[pooling] = head, thresholds
    head, thresholds = heads["attention"]
    return result, head, thresholds


def run_repair_task(
    task: OfficialTask,
    generate: RepairGenerator,
    score: RepairScorer,
    grade: Callable[[str, str], bool],
    thresholds: Thresholds,
    settings: Settings,
) -> dict:
    started = monotonic()
    reply = generate(task.prompt, settings.max_new_tokens)
    initial = task.draft(reply)
    direct_passed = bool(
        task.code(initial) and grade(task.program(initial), task.tests)
    )
    outcomes = {
        DIRECT: {
            "passed": direct_passed, "code": initial, "history": [],
            "stop": "direct", "calls": 1, "scored_drafts": 0,
            "seconds": monotonic() - started,
        }
    }

    shared_scores = lru_cache(maxsize=None)(score)
    shared_generation = (
        lru_cache(maxsize=None)(generate) if settings.line_variants else generate
    )
    line_trajectory: RepairResult | None = None
    line_scored: set[str] = set()

    for name in (*CONDITIONS[1:], *settings.line_variants):
        started = monotonic()
        calls = 0
        scored: set[str] = set()
        details = {}

        def suggest(prompt: str, max_new_tokens: int) -> str:
            nonlocal calls
            calls += 1
            return shared_generation(prompt, max_new_tokens)

        def assess(code: str) -> tuple[float, list[LineScore]]:
            scored.add(code)
            return shared_scores(code)

        if name == BEST:
            assert line_trajectory is not None
            calls = outcomes[LINE]["calls"] - 1
            scored.update(line_scored)
            result, details = select_best_draft(task, initial, line_trajectory, assess)
        else:
            result = repair_marked_code(
                task.prompt, initial, suggest, task.code,
                score=None if name == PLAIN else assess,
                line_threshold=thresholds.line,
                sample_threshold=thresholds.sample if name == GATED else None,
                rounds=settings.rounds, max_new_tokens=settings.max_new_tokens,
                line_policy=LINE_POLICIES.get(name),
            )
        if name == LINE:
            line_trajectory, line_scored = result, scored
        passed = direct_passed
        if result.code != initial:
            passed = bool(grade(task.program(result.code), task.tests))
        history = []
        for step in result.history:
            record = {
                **step, "line_scores": [line._asdict() for line in step["line_scores"]],
            }
            if "candidate_line_scores" in step:
                record["candidate_line_scores"] = [
                    line._asdict() for line in step["candidate_line_scores"]
                ]
            history.append(record)
        outcomes[name] = {
            **details, "passed": passed, "code": result.code, "history": history,
            "stop": result.stop, "calls": calls + 1, "scored_drafts": len(scored),
            "seconds": monotonic() - started,
        }
    return {"task": task.task_id, "initial_reply": reply, "conditions": outcomes}


def select_best_draft(
    task: OfficialTask, initial: str, trajectory: RepairResult, score: RepairScorer,
) -> tuple[RepairResult, dict]:
    revisions = [
        (index, step["accepted_code"])
        for index, step in enumerate(trajectory.history, 1) if "accepted_code" in step
    ]
    candidates = []
    selected_round, selected_code, lowest = None, trajectory.code, float("inf")
    for index, draft in [(0, initial), *revisions]:
        valid = task.code(draft)
        if not valid:
            continue
        _, lines = score(valid)
        risk = line_risk(lines)
        candidates.append({
            "round": index, "risk": risk,
            "line_scores": [line._asdict() for line in lines],
        })
        if risk is not None and risk < lowest:
            selected_round, selected_code, lowest = index, valid, risk
    return trajectory._replace(code=selected_code), {
        "candidate_risks": candidates, "selected_round": selected_round,
        "changed_from_last": selected_code != trajectory.code,
    }


def summarize_repair(rows: Sequence[dict]) -> dict:
    if not rows:
        return {}
    names = tuple(rows[0]["conditions"])
    if any(set(row["conditions"]) != set(names) for row in rows):
        raise ValueError("Each task must include all repair conditions.")
    by_condition = {name: [row["conditions"][name] for row in rows] for name in names}
    result = {}
    for name, outcomes in by_condition.items():
        passed = [row["passed"] for row in outcomes]
        comparisons = {}
        baselines = (DIRECT, PLAIN)
        if name == GATED or name in POLICY_CONTROLS:
            baselines += (LINE,)
        for baseline in baselines:
            if baseline == name or name == DIRECT:
                continue
            matched = list(zip(passed, by_condition[baseline], strict=True))
            wins = sum(left and not right["passed"] for left, right in matched)
            losses = sum(not left and right["passed"] for left, right in matched)
            comparisons[baseline] = {
                "wins": wins, "losses": losses, "delta": (wins - losses) / len(rows),
            }
        result[name] = {
            "pass_at_1": mean(passed), "passes": sum(passed), "tasks": len(rows),
            "mean_calls": mean(row["calls"] for row in outcomes),
            "mean_scored_drafts": mean(row.get("scored_drafts", 0) for row in outcomes),
            "attempted_tasks": sum(row["calls"] > 1 for row in outcomes),
            "changed_tasks": sum(
                attempt["code"] != direct["code"] for attempt, direct in zip(
                    outcomes, by_condition[DIRECT], strict=True,
                )
            ),
            "stops": dict(Counter(row["stop"] for row in outcomes)),
            "comparisons": comparisons,
        }
        if name == ROUTE:
            result[name]["routed_rewrites"] = sum(
                step.get("route") == "rewrite"
                for row in outcomes for step in row["history"]
            )
        if name == BEST:
            result[name]["changed_from_last"] = sum(
                row["changed_from_last"] for row in outcomes
            )
    return result


def run_repairs(
    store: TraceStore,
    benchmark: str,
    head: CascadeHead,
    thresholds: Thresholds,
    settings: Settings,
    output: Path,
) -> dict:
    tasks = load_official_tasks(benchmark)
    limit = len(tasks) if settings.full else settings.repair_limit
    outcomes, rejected = [], []
    extractor = store.extractor
    path = output / f"{benchmark}-tasks.jsonl"
    with path.open("w", encoding="utf-8") as log, tqdm(
        total=limit, desc=f"{benchmark} repairs", unit="task",
    ) as progress:
        for task in tasks:
            progress.set_postfix(task=task.task_id)
            if not passes_python_tests(task.program(task.reference), task.tests):
                rejected.append(task.task_id)
                continue
            context = extractor.format_prompt(task.prompt)

            def score(code: str) -> tuple[float, list[LineScore]]:
                return infer_lines(store, head, context, code)

            row = run_repair_task(
                task, extractor.generate, score, passes_python_tests,
                thresholds, settings,
            )
            outcomes.append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            progress.update()
            if len(outcomes) == limit:
                break
    if not outcomes or (not settings.full and len(outcomes) < limit):
        raise ValueError(
            f"{benchmark} has {len(outcomes)} tasks with executable references "
            f"for the requested limit of {limit}."
        )
    return {
        "eligible_by_id": len(tasks), "rejected_references": rejected,
        "summary": summarize_repair(outcomes),
    }


def report_text(result: dict) -> str:
    lines = [
        "# Reference-aligned uncertainty experiments", "",
        "Detection uses held-out annotated drafts and validation-fitted thresholds.",
        "",
    ]
    if result["repair"]:
        lines.extend((
            "The repair conditions share one greedy DeepSeek draft per task. "
            "Each repair task has a canonical solution that passes the official "
            "tests in a sandbox.", "",
        ))
    for benchmark, detection in result["detection"].items():
        lines.extend((
            f"## {benchmark}", "",
            "| Head | Level | PR-AUC | Precision | Recall | F1 | Accuracy | "
            "TN | FP | FN | TP |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: |",
        ))
        for pooling, head in detection["heads"].items():
            for level, metrics in head["test"].items():
                pr_auc = metrics.get("pr_auc")
                auc = f"{pr_auc:.3f}" if pr_auc is not None else "—"
                accuracy = metrics.get("accuracy")
                acc = f"{accuracy:.3f}" if accuracy is not None else "—"
                counts = " | ".join(str(metrics.get(key, "—")) for key in (
                    "tn", "fp", "fn", "tp",
                ))
                lines.append(
                    f"| {pooling} | {level} | {auc} | {metrics['precision']:.3f} | "
                    f"{metrics['recall']:.3f} | {metrics['f1']:.3f} | "
                    f"{acc} | {counts} |"
                )
        lines.append("")
        repair = result["repair"].get(benchmark)
        if repair is None:
            continue
        lines.extend((
            "| Condition | Passed | Pass@1 | Changed drafts | Mean model calls | "
            "Mean scored drafts | Wins / losses vs direct | "
            "Wins / losses vs plain repair |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ))
        summary = repair["summary"]
        for name, metrics in summary.items():
            matched = metrics["comparisons"]
            pairs = [
                f"{pair['wins']} / {pair['losses']}" if pair else "—"
                for pair in (matched.get(base) for base in (DIRECT, PLAIN))
            ]
            lines.append(
                f"| {name} | {metrics['passes']} / {metrics['tasks']} | "
                f"{metrics['pass_at_1']:.1%} | {metrics['changed_tasks']} | "
                f"{metrics['mean_calls']:.2f} | {metrics['mean_scored_drafts']:.2f} | "
                f"{' | '.join(pairs)} |"
            )
        line_effect = summary[LINE]["comparisons"][PLAIN]["delta"] * 100
        gate = summary[GATED]["comparisons"][LINE]
        lines.extend((
            "",
            f"Line guidance changed pass@1 by {line_effect:+.1f} percentage "
            "points relative to plain repair. The sample gate changed "
            f"pass@1 by {gate['delta'] * 100:+.1f} points relative to line guidance "
            f"alone, with {gate['wins']} wins and {gate['losses']} losses.",
            "",
        ))
        variants = [name for name in summary if name in POLICY_CONTROLS]
        if variants:
            lines.extend((
                "| Variant | Matched control | Pass@1 change (pp) | "
                "Paired wins / losses | Model calls change | Scored drafts change |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ))
        for name in variants:
            control_name = POLICY_CONTROLS[name]
            variant, control = summary[name], summary[control_name]
            comparison = variant["comparisons"][control_name]
            calls = variant["mean_calls"] - control["mean_calls"]
            scored = variant["mean_scored_drafts"] - control["mean_scored_drafts"]
            pairs = f"{comparison['wins']} / {comparison['losses']}"
            lines.append(
                f"| {name} | {control_name} | {comparison['delta'] * 100:+.1f} | "
                f"{pairs} | {calls:+.2f} | {scored:+.2f} |"
            )
        if variants:
            lines.append("")
            if ROUTE in summary:
                rewrites = summary[ROUTE]["routed_rewrites"]
                lines.append(f"The router chose a full rewrite in {rewrites} rounds.")
            if ROLLBACK in summary:
                stops = summary[ROLLBACK]["stops"].get("uncertainty_not_reduced", 0)
                lines.append(f"Rollback kept the current draft on {stops} tasks.")
            if BEST in summary:
                selections = summary[BEST]["changed_from_last"]
                lines.append(f"Selection returned an earlier draft on {selections} tasks.")
            lines.append("")
    if result["repair"]:
        lines.append(
            "Wins are newly passing tasks. Losses are previously passing tasks "
            "that now fail. A difference of one task changes the default "
            "eight-task sample's pass rate by 12.5 percentage points."
        )
    return "\n".join(lines) + "\n"


def run_pipeline(
    settings: Settings = Settings(),
    *,
    benchmarks: Sequence[str] = DATASETS,
    output: Path | str = OUTPUT,
) -> dict:
    if not benchmarks or set(benchmarks) - set(DATASETS):
        raise ValueError("Select at least one of the archived benchmarks.")
    if settings.line_variants and not set(benchmarks).intersection(OFFICIAL_DATA):
        raise ValueError("Line variants require MBPP or HumanEval.")
    store = TraceStore(model=agent_model(), features={FEATURE})
    metadata = {
        "model": store.model.model_id, "revision": store.model.checkpoint_revision,
        "precision": store.model.precision, "archive_revision": ARCHIVE_REVISION,
        "official_revisions": {name: spec[1] for name, spec in OFFICIAL_DATA.items()},
        "settings": {**asdict(settings), "line_variants": list(settings.line_variants)},
        "benchmarks": list(benchmarks), "seed": SEED,
    }
    key = sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:12]
    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{key}-", dir=root))
    result = {"run": metadata, "output": str(directory), "detection": {}, "repair": {}}
    for benchmark in tqdm(benchmarks, desc="Benchmarks", unit="benchmark"):
        detection, head, thresholds = run_detection(
            store, benchmark, settings, directory,
        )
        result["detection"][benchmark] = detection
        write_json(directory / "metrics.json", result)
        if benchmark in OFFICIAL_DATA and not settings.detection_only:
            result["repair"][benchmark] = run_repairs(
                store, benchmark, head, thresholds, settings, directory,
            )
        write_json(directory / "metrics.json", result)
        (directory / "RESULTS.md").write_text(report_text(result), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the DeepSeek cascade.",
    )
    parser.add_argument("--benchmark", choices=DATASETS, action="append")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--repair-limit", type=int, default=8)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--detection-only", action="store_true")
    parser.add_argument(
        "--line-variants", nargs="*", choices=LINE_VARIANTS,
        help="Compare all four line policies, or name a subset after the flag.",
    )
    args = parser.parse_args()
    if args.detection_only and args.line_variants is not None:
        parser.error("--line-variants requires repair.")
    variants = ()
    if args.line_variants is not None:
        variants = tuple(args.line_variants or LINE_VARIANTS)
    settings = Settings(
        epochs=args.epochs, rounds=args.rounds, max_new_tokens=args.max_new_tokens,
        repair_limit=args.repair_limit, full=args.full,
        detection_only=args.detection_only,
        line_variants=variants,
    )
    result = run_pipeline(
        settings, benchmarks=args.benchmark or DATASETS, output=args.output,
    )
    print(Path(result["output"]) / "RESULTS.md")


if __name__ == "__main__":
    main()
