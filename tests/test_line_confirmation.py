from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from torch import tensor

from datasets.benchmarks import Example
from datasets.repair import RepairCase
from experiments.confirm_line_uncertainty import (
    NUMERIC, PLAIN, RANKED, SEEDS, compare_passes, report_text, validate_outcomes,
)
from experiments.line_uncertainty import review_case


class PairedComparisonTest(TestCase):
    def test_differences_use_matched_tasks(self) -> None:
        paired = compare_passes([False, True, False, True], [True, False, True, True])
        self.assertEqual((paired.wins, paired.losses, paired.ties), (2, 1, 1))
        self.assertEqual(paired.difference, 0.25)
        self.assertEqual(paired.p_value, 1.0)

    def test_all_ties_have_nonzero_interval(self) -> None:
        paired = compare_passes([True, False], [True, False])
        self.assertLess(paired.lower, 0)
        self.assertGreater(paired.upper, 0)
        self.assertEqual(paired.p_value, 1.0)

    def test_unmatched_tasks_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compare_passes([True], [False, True])


class ReviewConfirmationTest(TestCase):
    def test_one_plain_control_and_seeded_pairs(self) -> None:
        draft = "```python\nx = 1\n```"
        reply = "```python\nx = 2\n```"
        case = RepairCase(
            Example(0, "mbpp", "example", "Assign two to x.", draft, "", [], [1], 1),
            reply,
        )
        store = SimpleNamespace(
            replay_context=lambda _: "prompt",
            extractor=SimpleNamespace(generate=lambda prompt, max_new_tokens: reply),
        )

        class Probe:
            def predict_uncertainty(self, _traces: list) -> list:
                return [tensor([0.5])]

        probes = [("SAPLMA", seed, Probe()) for seed in SEEDS]
        with (
            patch("experiments.line_uncertainty._reply_trace", return_value=({}, tensor([0]))),
            patch("experiments.line_uncertainty.passes_python_tests", return_value=True),
        ):
            rows = review_case(
                store, "mbpp", case, "assert x == 2", probes, lambda _: None,
            )
        result = validate_outcomes(rows, case.draft.task_id)
        self.assertEqual(sum(row["condition"] == PLAIN for row in rows), 1)
        self.assertEqual(len(rows), 2 + 2 * len(SEEDS))
        for seed in SEEDS:
            self.assertEqual(result[RANKED, seed]["reply"], reply)
            self.assertEqual(result[NUMERIC, seed]["reply"], reply)
        report = report_text(
            {"mbpp": [result]}, {"revision": "test", "precision": "fixture"},
            Path("/tmp"),
        )
        self.assertIn("**1/1** fresh Python tasks", report)
        self.assertIn("| Plain review | 0 | 0 | 1 | +0.0 |", report)

        result[NUMERIC, SEEDS[0]]["history"][0]["hints"] = [(2, "wrong line")]
        with self.assertRaisesRegex(ValueError, "Mismatched initial hints"):
            validate_outcomes(rows, case.draft.task_id)
