import json
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import Mock, patch

from datasets.official import OfficialTask
from experiments.reference_pipeline import (
    BEST, LINE, LINE_VARIANTS, PLAIN, ROLLBACK, ROUTE, TRIGGER, Settings,
    main, report_text, run_repair_task, select_best_draft, summarize_repair,
)
from src.agent_loop import LineScore, RepairResult, line_risk, repair_marked_code
from src.cascade import Thresholds

INITIAL = "def increment(x):\n    value = x\n    return value"
FIXED = "def increment(x):\n    value = x + 1\n    return value"
REGRESSED = "def increment(x):\n    value = x + 2\n    return value"
TASK = OfficialTask("12", "Write increment(x).", "increment", FIXED, "hidden check")


def scores(code: str, probabilities: tuple[float, ...]) -> list[LineScore]:
    return [
        LineScore(index, line, probability)
        for index, (line, probability) in enumerate(
            zip(code.split("\n"), probabilities, strict=True), 1,
        )
    ]


class LinePolicyTest(TestCase):
    def test_cli_enables_all_variants_or_an_explicit_subset(self) -> None:
        for selected in ((), (TRIGGER, BEST)):
            args = [
                "reference_pipeline", "--benchmark", "mbpp", "--line-variants",
                *selected,
            ]
            with (
                self.subTest(selected=selected), patch.object(sys, "argv", args),
                patch("experiments.reference_pipeline.run_pipeline", return_value={
                    "output": Path("/example"),
                }) as run,
                patch("builtins.print"),
            ):
                main()
                settings = run.call_args.args[0]
                self.assertEqual(settings.line_variants, selected or LINE_VARIANTS)
                self.assertEqual(run.call_args.kwargs["benchmarks"], ["mbpp"])

    def test_trigger_controls_calls_and_preserves_plain_prompt(self) -> None:
        unguided = Mock(side_effect=["2\nOff by one.", "value = x + 1"])
        guided = Mock(side_effect=["2\nOff by one.", "value = x + 1"])
        plain = repair_marked_code(TASK.prompt, INITIAL, unguided, TASK.code, rounds=1)
        triggered = repair_marked_code(
            TASK.prompt, INITIAL, guided, TASK.code, rounds=1, line_policy="trigger",
            score=lambda code: (0.1, scores(code, (0.1, 0.9, 0.2))),
        )
        self.assertEqual(triggered.code, plain.code)
        self.assertEqual(triggered.history[0]["flagged"], [2])
        self.assertEqual(triggered.history[0]["marked"], [])
        self.assertEqual(guided.call_args_list, unguided.call_args_list)

        guided.reset_mock()
        stopped = repair_marked_code(
            TASK.prompt, INITIAL, guided, TASK.code, rounds=1, line_policy="trigger",
            score=lambda code: (0.9, scores(code, (0.1, 0.4, 0.2))),
        )
        self.assertEqual(stopped.stop, "no_marked_lines")
        self.assertEqual(stopped.code, INITIAL)
        guided.assert_not_called()

    def test_routing_switches_from_line_edit_to_single_rewrite(self) -> None:
        for probabilities in ((0.1, 0.9, 0.2), (0.1, 0.9, 0.8)):
            with self.subTest(probabilities=probabilities):
                rewrite = probabilities[-1] > 0.5
                replies = [FIXED] if rewrite else ["Off by one.", "value = x + 1"]
                generate = Mock(side_effect=replies)
                result = repair_marked_code(
                    TASK.prompt, INITIAL, generate, TASK.code, rounds=1,
                    line_policy="route",
                    score=lambda code: (0.6, scores(code, probabilities)),
                )
                self.assertEqual(result.code, FIXED)
                expected = "rewrite" if rewrite else "line_edit"
                self.assertEqual(result.history[0]["accepted"], expected)
                self.assertEqual(generate.call_count, 1 if rewrite else 2)
                if rewrite:
                    self.assertIn(
                        "<BUG>\n    value = x\n    return value\n</BUG>",
                        generate.call_args.args[0],
                    )
                    self.assertIsNone(result.history[0]["target"])

    def test_rollback_rejects_higher_risk_and_allows_syntax_fixes(self) -> None:
        before = scores(INITIAL, (0.1, 0.9, 0.2))
        worse = scores(FIXED, (0.5, 0.9, 0.4))
        score = Mock(side_effect=[(0.9, before), (0.1, worse)])
        generate = Mock(side_effect=["Off by one.", "value = x + 1"])
        result = repair_marked_code(
            TASK.prompt, INITIAL, generate, TASK.code,
            score=score, line_policy="rollback",
        )
        step = result.history[0]
        self.assertEqual(result.code, INITIAL)
        self.assertEqual(result.stop, "uncertainty_not_reduced")
        self.assertEqual(step["candidate_line_scores"], worse)
        self.assertGreater(step["candidate_risk"], step["draft_risk"])
        self.assertIsNone(step["accepted"])

        invalid = "def increment(x)\n    value = x\n    return value"
        fixed = "def increment(x):\n    value = x\n    return value"
        generate = Mock(side_effect=["Missing colon.", "def increment(x):"])
        repair = repair_marked_code(
            TASK.prompt, invalid, generate,
            TASK.code, score=Mock(side_effect=[
                (0.5, scores(invalid, (0.6, 0.1, 0.2))),
                (0.5, scores(fixed, (0.9, 0.4, 0.4))),
            ]), line_policy="rollback", rounds=1,
        )
        self.assertEqual(repair.code, fixed)
        self.assertEqual(repair.history[0]["accepted"], "line_edit")

    def test_risk_uses_top_three_lines(self) -> None:
        data = scores("a\nb\nc\nd", (0.2, 0.9, 0.6, 0.3))
        self.assertAlmostEqual(line_risk(data), 0.6)
        self.assertEqual(line_risk(data[:1]), 0.2)
        self.assertIsNone(line_risk([]))

    def test_best_draft_skips_invalid_code_and_prefers_earliest_tie(self) -> None:
        invalid = "def increment(x)"
        trajectory = RepairResult(REGRESSED, [
            {"accepted_code": FIXED}, {"accepted_code": REGRESSED},
        ], "round_limit")
        score = Mock(side_effect=[
            (0.8, scores(FIXED, (0.5, 0.5, 0.5))),
            (0.1, scores(REGRESSED, (0.5, 0.5, 0.5))),
        ])
        result, details = select_best_draft(TASK, invalid, trajectory, score)
        self.assertEqual(result.code, FIXED)
        self.assertEqual(details["selected_round"], 1)
        self.assertTrue(details["changed_from_last"])
        scored = [call.args[0] for call in score.call_args_list]
        self.assertEqual(scored, [FIXED, REGRESSED])

    def test_variants_share_a_draft_and_report_matched_effects(self) -> None:
        def generate(prompt: str, max_new_tokens: int) -> str:
            self.assertNotIn(TASK.tests, prompt)
            if prompt == TASK.prompt:
                return INITIAL
            if "Identify the most likely defect" in prompt:
                return "2\nOff by one."
            if "Review the marked lines together" in prompt:
                return FIXED
            if "Replace line 2" in prompt:
                return "value = x + 2" if "value = x + 1" in prompt else "value = x + 1"
            return "Off by one."

        def score(code: str) -> tuple[float, list[LineScore]]:
            return 0.8, scores(code, {
                INITIAL: (0.1, 0.9, 0.8),
                FIXED: (0.1, 0.7, 0.1),
                REGRESSED: (0.5, 0.9, 0.1),
            }[code])

        model, probe = Mock(side_effect=generate), Mock(side_effect=score)
        row = run_repair_task(
            TASK, model, probe, lambda code, tests: code == FIXED,
            Thresholds(0.5, 0.6, 0.5), Settings(line_variants=LINE_VARIANTS),
        )
        conditions = row["conditions"]
        self.assertEqual(conditions[PLAIN]["code"], conditions[TRIGGER]["code"])
        self.assertEqual(conditions[LINE]["code"], REGRESSED)
        self.assertEqual(conditions[ROLLBACK]["code"], FIXED)
        self.assertEqual(conditions[BEST]["code"], FIXED)
        self.assertEqual(conditions[BEST]["calls"], conditions[LINE]["calls"])
        self.assertEqual(conditions[BEST]["scored_drafts"], 3)
        self.assertEqual(conditions[LINE]["scored_drafts"], 2)
        self.assertEqual(conditions[ROLLBACK]["stop"], "uncertainty_not_reduced")
        candidate = conditions[ROLLBACK]["history"][1]["candidate_line_scores"]
        self.assertEqual(candidate[1]["line"], 2)
        self.assertEqual(conditions[BEST]["selected_round"], 1)
        self.assertEqual(probe.call_count, 3)
        initial_calls = sum(call.args[0] == TASK.prompt for call in model.call_args_list)
        self.assertEqual(initial_calls, 1)
        json.dumps(row, allow_nan=False)

        metrics = summarize_repair([row])
        self.assertEqual(metrics[BEST]["comparisons"][LINE]["wins"], 1)
        self.assertEqual(metrics[BEST]["comparisons"][LINE]["delta"], 1.0)
        self.assertEqual(metrics[TRIGGER]["comparisons"][PLAIN]["delta"], 0.0)
        self.assertEqual(metrics[ROUTE]["routed_rewrites"], 1)
        report = report_text({
            "detection": {"mbpp": {"heads": {}}},
            "repair": {"mbpp": {"summary": metrics}},
        })
        self.assertIn("| line-best | line | +100.0 | 1 / 0 | +0.00 | +1.00 |", report)
        self.assertIn("| line-trigger | plain | +0.0 |", report)
