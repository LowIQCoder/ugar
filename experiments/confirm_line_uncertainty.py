import argparse
from collections.abc import Sequence
import json
from os.path import relpath
from pathlib import Path
from statistics import mean
from time import monotonic
from typing import NamedTuple

from langsmith import tracing_context
from scipy.stats import binomtest
import torch
from tqdm.auto import tqdm

from datasets.benchmarks import (
    ARCHIVE_REVISION, CACHE, SEED, load_examples, split_examples,
)
from datasets.repair import RepairCase, python_tests, repair_cases
from experiments.line_uncertainty import LIMITS, ROUNDS, TOKENS, review_case
from src.agent_loop import extract_code
from src.evaluation import TraceStore, _fit_estimator, passes_python_tests
from src.methods import SAPLMA, required_features
from src.model_loader import agent_model

OUTPUT = CACHE / "deepseek-line-confirmation"
REPORT = Path(__file__).resolve().parents[1] / "results" / "RESULTS_DEEPSEEK_CONFIRMATION.md"
SEEDS = (42, 43, 44)
PLAIN = "Plain review"
RANKED = "SAPLMA lines"
NUMERIC = "SAPLMA scores"
PILOT_TASKS = {
    "mbpp": ("569", "391", "268", "723"),
    "humaneval": ("129", "127", "64", "115"),
}
type OutcomeKey = tuple[str, int | None]
type TaskOutcomes = dict[OutcomeKey, dict]


class PairedComparison(NamedTuple):
    wins: int
    losses: int
    ties: int
    difference: float
    lower: float
    upper: float
    p_value: float


def compare_passes(
    control: Sequence[bool], treatment: Sequence[bool],
) -> PairedComparison:
    pairs = list(zip(control, treatment, strict=True))
    if not pairs:
        raise ValueError("The comparison needs at least one paired task.")
    wins = sum(not before and after for before, after in pairs)
    losses = sum(before and not after for before, after in pairs)
    count = len(pairs)
    win_ci = binomtest(wins, count).proportion_ci(
        confidence_level=0.975, method="exact",
    )
    loss_ci = binomtest(losses, count).proportion_ci(
        confidence_level=0.975, method="exact",
    )
    discordant = wins + losses
    p_value = binomtest(wins, discordant).pvalue if discordant else 1.0
    return PairedComparison(
        wins, losses, count - discordant, (wins - losses) / count,
        win_ci.low - loss_ci.high, win_ci.high - loss_ci.low, p_value,
    )


def confirmation_cases(
    benchmark: str, tests: dict[int, str],
) -> list[RepairCase]:
    excluded = PILOT_TASKS[benchmark]

    def eligible(case: RepairCase) -> bool:
        checks = tests.get(case.draft.idx)
        return bool(
            case.draft.task_id not in excluded and checks
            and passes_python_tests(extract_code(case.reference), checks)
        )

    _, cases = repair_cases(benchmark, None, eligible=eligible)
    if not cases:
        raise ValueError(f"No fresh repair cases available on {benchmark}.")
    return cases


def validate_outcomes(rows: list[dict], task: str) -> TaskOutcomes:
    expected = {
        ("Archived draft", None), (PLAIN, None),
        *((condition, seed) for seed in SEEDS for condition in (RANKED, NUMERIC)),
    }
    outcomes = {(row["condition"], row["seed"]): row for row in rows}
    if (
        len(rows) != len(expected)
        or outcomes.keys() != expected
        or any(
            row["task"] != task or not isinstance(row["passed"], bool)
            for row in rows
        )
    ):
        raise ValueError(f"Incomplete or invalid outcomes for task {task}.")
    for seed in SEEDS:
        ranked = outcomes[RANKED, seed]["history"][0]
        numeric = outcomes[NUMERIC, seed]["history"][0]
        if ranked["hints"] != numeric["hints"]:
            raise ValueError(f"Mismatched initial hints for task {task}, seed {seed}.")
    return outcomes


def write_json(path: Path, content: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_benchmark(
    store: TraceStore, benchmark: str, cases: Sequence[RepairCase],
    tests: dict[int, str], output: Path,
) -> list[TaskOutcomes]:
    completed = []
    missing = []
    output.mkdir(exist_ok=True, parents=True)
    for case in cases:
        path = output / f"{case.draft.idx}.json"
        if path.is_file():
            completed.append(validate_outcomes(
                json.loads(path.read_text()), case.draft.task_id,
            ))
        else:
            missing.append(case)
    if not missing:
        return completed

    splits = split_examples(load_examples(benchmark), LIMITS)
    train, validation = (
        [
            store.load(example) for example in tqdm(
                splits[split], desc=f"{benchmark} {split}",
                unit="reply", leave=False,
            )
        ]
        for split in ("train", "validation")
    )
    probes = [("SAPLMA", seed, SAPLMA(seed=seed)) for seed in SEEDS]
    for _, _, probe in tqdm(probes, desc=f"{benchmark} fits", leave=False):
        _fit_estimator(probe, train, validation)

    tasks = tqdm(
        missing, initial=len(completed), total=len(cases),
        desc=benchmark, unit="task",
    )
    for case in tasks:
        def progress(condition: str) -> None:
            tasks.set_postfix(task=case.draft.task_id, condition=condition)

        rows = review_case(
            store, benchmark, case, tests[case.draft.idx], probes, progress,
        )
        completed.append(validate_outcomes(rows, case.draft.task_id))
        write_json(output / f"{case.draft.idx}.json", rows)
    return completed


def report_text(
    results: dict[str, list[TaskOutcomes]], plan: dict, output: Path,
    report: Path = REPORT,
) -> str:
    paired = [task for tasks in results.values() for task in tasks]
    primary = SEEDS[0]

    def passes(tasks: list[TaskOutcomes], key: OutcomeKey) -> list[bool]:
        return [task[key]["passed"] for task in tasks]

    def paired_result(
        tasks: list[TaskOutcomes], control: OutcomeKey, seed: int,
    ) -> PairedComparison:
        return compare_passes(passes(tasks, control), passes(tasks, (NUMERIC, seed)))

    plain = sum(passes(paired, (PLAIN, None)))
    numeric = sum(passes(paired, (NUMERIC, primary)))
    sentence = (
        f"Numeric SAPLMA passed **{numeric}/{len(paired)}** fresh Python tasks "
        f"at seed {primary}. Plain review passed **{plain}/{len(paired)}** "
        "on the same tasks."
    )
    lines = [
        "# DeepSeek line-uncertainty confirmation", "",
        sentence, "", "## Design", "",
        f"DeepSeek revision `{plan['revision']}` used `{plan['precision']}` "
        "with greedy decoding. Each condition started from the same archived "
        f"draft and had up to {ROUNDS} rounds with {TOKENS} new tokens per round.",
        "", "Each benchmark fitted SAPLMA on 48 training replies and monitored "
        "16 validation replies. The task split used seed 42. The eight "
        "tasks from the pilot were excluded. Each fresh task used one plain "
        "review and both SAPLMA conditions at three probe seeds. Numeric "
        "and rank-only reviews used the same first-round line selection "
        "for a given seed. The primary comparison was numeric SAPLMA at "
        "seed 42 against plain review.",
        "", "## Functional results at the primary seed", "",
        "| Benchmark | Tasks | Archived draft | Plain review | Ranked SAPLMA | Numeric SAPLMA |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    keys = [("Archived draft", None), (PLAIN, None), (RANKED, primary), (NUMERIC, primary)]
    for name, tasks in [*results.items(), ("Pooled", paired)]:
        cells = " | ".join(f"{sum(passes(tasks, key))}/{len(tasks)}" for key in keys)
        lines.append(f"| {name} | {len(tasks)} | {cells} |")

    lines.extend([
        "", "## Paired comparisons", "",
        "A win is a task that goes from failing to passing with numeric scores. "
        "A loss goes from passing to failing. The 95% interval subtracts "
        "Bonferroni-adjusted exact binomial bounds for the paired win and loss "
        "rates. Exact McNemar p-values use the discordant tasks. "
        "Differences and interval bounds are percentage points (pp).",
        "", "| Numeric SAPLMA at seed 42 versus | Wins | Losses | Ties | Difference (pp) | 95% interval (pp) | Exact p |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ])
    for name, key in (("Plain review", (PLAIN, None)), ("Ranked SAPLMA", (RANKED, primary))):
        pair = paired_result(paired, key, primary)
        lines.append(
            f"| {name} | {pair.wins} | {pair.losses} | {pair.ties} | "
            f"{pair.difference * 100:+.1f} | "
            f"[{pair.lower * 100:+.1f}, {pair.upper * 100:+.1f}] | "
            f"{pair.p_value:.4g} |"
        )

    lines.extend([
        "", "## Probe-seed sensitivity", "",
        "The seeds reuse the same tasks. Each row reports a separate fitted "
        "probe, and the plain control is shared.",
        "", "| Seed | Ranked passes | Numeric passes | Numeric versus plain (pp) | Numeric versus ranked (pp) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for seed in SEEDS:
        ranked = sum(passes(paired, (RANKED, seed)))
        scored = sum(passes(paired, (NUMERIC, seed)))
        lines.append(
            f"| {seed} | {ranked}/{len(paired)} | {scored}/{len(paired)} | "
            f"{(scored - plain) * 100 / len(paired):+.1f} | "
            f"{(scored - ranked) * 100 / len(paired):+.1f} |"
        )

    lines.extend([
        "", "## Review behavior at the primary seed", "",
        "| Condition | Complete first revisions | Changed drafts | Reached round two | Mean reference similarity |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for key in keys[1:]:
        outcomes = [task[key] for task in paired]
        complete = sum(row["history"][0]["accepted"] for row in outcomes)
        changed = sum(row["changed"] for row in outcomes)
        second = sum(len(row["history"]) == 2 for row in outcomes)
        similarity = mean(row["similarity"] for row in outcomes)
        lines.append(
            f"| {key[0]} | {complete}/{len(paired)} | {changed}/{len(paired)} | "
            f"{second}/{len(paired)} | {similarity:.4f} |"
        )
    headline = paired_result(paired, (PLAIN, None), primary)
    seed_deltas = [paired_result(paired, (PLAIN, None), seed).difference for seed in SEEDS]
    lines.extend([
        "", "## Interpretation", "",
        f"At seed {primary}, numeric SAPLMA gained {headline.wins} Python "
        f"passes and lost {headline.losses} relative to plain review. The "
        f"effect across the three probe fits ranged from "
        f"{100 * min(seed_deltas):+.1f} to {100 * max(seed_deltas):+.1f} pp.",
    ])
    if headline.lower <= 0 <= headline.upper:
        lines.append(
            "The primary interval includes zero, so the observed result leaves "
            "the direction of the population effect uncertain."
        )
    report_dir = report.resolve().parent
    pilot = Path(relpath(REPORT.with_name("RESULTS_DEEPSEEK_LINES.md"), report_dir))
    source = Path(relpath(Path(__file__).resolve(), report_dir))
    lines.extend([
        "", "`passed` records real Python assertions. Complete first "
        "revisions measure fence and content acceptance, and reference "
        "similarity measures token overlap.",
        "", f"[Pilot results]({pilot.as_posix()}) · "
        f"[Experiment code]({source.as_posix()}) · "
        f"[Per-task records]({output.resolve()})", "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    store = TraceStore(model=agent_model(), features=required_features(("SAPLMA",)))
    tests = {name: python_tests(name) for name in PILOT_TASKS}
    cases = {name: confirmation_cases(name, checks) for name, checks in tests.items()}
    plan = {
        "protocol": 1,
        "model": store.model.model_id,
        "revision": store.model.checkpoint_revision,
        "precision": store.model.precision,
        "archive_revision": ARCHIVE_REVISION,
        "split_seed": SEED,
        "probe_seeds": list(SEEDS),
        "limits": LIMITS,
        "rounds": ROUNDS,
        "tokens": TOKENS,
        "tasks": {name: [case.draft.task_id for case in rows] for name, rows in cases.items()},
    }
    manifest = args.output / "plan.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("The output directory belongs to a different run.")
    else:
        write_json(manifest, plan)
    print({name: len(rows) for name, rows in cases.items()}, flush=True)
    started = monotonic()
    with tracing_context(enabled=False):
        results = {
            name: run_benchmark(store, name, rows, tests[name], args.output / name)
            for name, rows in cases.items()
        }
    args.report.write_text(
        report_text(results, plan, args.output, args.report), encoding="utf-8",
    )
    print(f"Saved {args.report} in {monotonic() - started:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
