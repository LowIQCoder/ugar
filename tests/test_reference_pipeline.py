import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from torch import nn

from datasets.benchmarks import IGNORE, Example
from datasets.official import _humaneval_task, _mbpp_task
from experiments.reference_pipeline import (
    DIRECT, GATED, LINE, PLAIN, Settings, report_text, run_pipeline,
    run_repair_task, summarize_repair,
)
from src.agent_loop import LineScore, mark_defective_lines, repair_marked_code
from src.cascade import (
    FEATURE, CascadeExample, CascadeHead, Prediction, Thresholds, archive_example,
    calibrate, evaluate_cascade, infer_lines, span_matches,
)
from src.traces import TransformersExtractor


def annotated(scores: list[float], labels: list[int], sample: float) -> tuple:
    index = torch.tensor([0, 0, -1, 1])
    example = CascadeExample(torch.zeros(4, 3), index, torch.tensor(labels))
    prediction = Prediction(
        torch.tensor(scores), torch.tensor([scores[0], scores[-1]]),
        torch.tensor([sample]), torch.tensor([0, 1]), index,
    )
    return example, prediction


def task_fixture():
    return _mbpp_task({
        "task_id": 12, "text": "Increment x.",
        "code": "def increment(x):\n    return x + 1",
        "test_list": ["assert increment(0) == 1", "assert increment(23) == 24"],
    })


class CascadeTest(TestCase):
    def test_hidden_features_are_shifted_to_prediction_positions(self) -> None:
        class FakeDecoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([nn.Identity()])

            def forward(self, input_ids: torch.Tensor, **options) -> torch.Tensor:
                return self.layers[0](input_ids.unsqueeze(-1))

        model = Mock()
        model.eval.return_value = model
        model.base_model = FakeDecoder()
        model.device = torch.device("cpu")
        model.config._attn_implementation = "eager"
        extractor = TransformersExtractor(
            Mock(), model, features={FEATURE, "saplma"},
        )
        trace = extractor.extract_ids([10, 11, 12, 13, 14], 3)
        self.assertEqual(trace[FEATURE].flatten().tolist(), [12, 13])
        self.assertEqual(trace["saplma"].flatten().tolist(), [13, 14])

    def test_max_and_attention_shapes(self) -> None:
        features = torch.arange(15).reshape(5, 3).float()
        lines = torch.tensor([-1, 0, 0, 2, -1])
        for pooling in ("max", "attention"):
            with self.subTest(pooling=pooling):
                result = CascadeHead(3, pooling).probabilities(features, lines)
                self.assertEqual(result.token.shape, (5,))
                self.assertEqual(result.line.shape, (2,))
                self.assertEqual(result.sample.shape, (1,))
                self.assertEqual(result.line_numbers.tolist(), [0, 2])
                self.assertEqual(result.line_index.tolist(), [-1, 0, 0, 1, -1])
                self.assertTrue(((result.token >= 0) & (result.token <= 1)).all())
                if pooling == "max":
                    self.assertEqual(
                        result.line[0].item(), result.token[1:3].max().item(),
                    )
                    self.assertEqual(result.sample.item(), result.line.max().item())

    def test_calibration_and_spans_ignore_unlabeled_tokens(self) -> None:
        validation = [
            annotated([0.90, 0.80, 0.99, 0.2], [1, 1, IGNORE, 0], 0.95),
            annotated([0.6, 0.5, 0.99, 0.3], [0, 0, IGNORE, 0], 0.1),
        ]
        thresholds = calibrate(validation)
        metrics = evaluate_cascade(validation, thresholds)
        self.assertEqual(metrics["gated_token"]["f1"], 1.0)
        self.assertEqual(metrics["token"]["n"], 6)
        self.assertEqual(metrics["line"]["n"], 4)
        self.assertEqual(metrics["sample"]["tp"], 1)
        self.assertEqual(metrics["span_exact"]["f1"], 1.0)
        self.assertEqual(span_matches([(0, 3)], [(1, 3)], overlap=True), 1)
        self.assertEqual(span_matches([(0, 3)], [(1, 3)], overlap=False), 0)
        self.assertIsNone(evaluate_cascade(validation[1:], thresholds)["line"]["pr_auc"])

    def test_archive_markup_and_blank_lines_are_ignored(self) -> None:
        reply = "Explanation\n```python\na = 1\n\nb = 2\n```"
        example = Example(0, "mbpp", "1", "question", reply, "", [], [], 1)
        store = Mock()
        offsets = []
        start = 0
        for line in reply.splitlines(keepends=True):
            offsets.append((start, start + len(line)))
            start += len(line)
        store.extractor.tokenizer.return_value = {"offset_mapping": offsets}
        store.load.return_value = {
            "trace": {FEATURE: torch.zeros(6, 3)},
            "lines": torch.arange(6),
            "labels": torch.tensor([1, 1, 1, 1, 0, 1]),
        }
        trace = archive_example(store, example)
        self.assertEqual(trace.lines.tolist(), [-1, -1, 0, -1, 2, -1])
        self.assertEqual(trace.labels.tolist(), [IGNORE, IGNORE, 1, IGNORE, 0, IGNORE])

    def test_inference_emits_one_score_per_nonblank_line(self) -> None:
        store = SimpleNamespace(extractor=object())
        code = "def increment(x):\n\n    return x + 1"
        with patch("src.cascade._reply_trace", return_value=(
            {FEATURE: torch.zeros(6, 3)}, torch.tensor([-1, 0, 0, 2, 2, -1]),
        )) as replay:
            sample, lines = infer_lines(store, CascadeHead(3, "attention"), "task", code)
        self.assertEqual(replay.call_args.args[2], f"```python\n{code}\n```")
        self.assertEqual([row.line for row in lines], [1, 3])
        self.assertTrue(all(0 <= row.uncertainty <= 1 for row in lines))
        self.assertTrue(0 <= sample <= 1)


class OfficialTaskTest(TestCase):
    def test_only_public_example_enters_mbpp_prompt(self) -> None:
        task = task_fixture()
        self.assertIn("increment(0)", task.prompt)
        self.assertNotIn("increment(23)", task.prompt)
        self.assertIn("increment(23)", task.tests)
        self.assertEqual(task.draft("```python\ndef increment(x)\n```"), "def increment(x)")
        self.assertEqual(task.code("def increment(x)"), "")

    def test_humaneval_checks_entry_point_and_accepts_body(self) -> None:
        task = _humaneval_task({
            "task_id": "HumanEval/12", "entry_point": "increment",
            "prompt": "from typing import List\n\ndef increment(x: int) -> int:\n"
                      "    \"\"\"Increment x.\"\"\"\n",
            "canonical_solution": "    return x + 1\n",
            "test": "def check(candidate):\n    assert candidate(23) == 24",
        })
        self.assertTrue(task.tests.endswith("check(increment)"))
        self.assertNotIn("candidate(23)", task.prompt)
        self.assertEqual(task.task_id, "12")
        self.assertEqual(task.code("    return x + 1"), task.reference.rstrip())
        full = "from __future__ import annotations\ndef increment(x):\n    return x + 1"
        self.assertTrue(task.program(full).startswith(
            "from __future__ import annotations\nfrom typing import List\n",
        ))


class RepairPipelineTest(TestCase):
    def test_adjacent_markers_preserve_line_text(self) -> None:
        self.assertEqual(
            mark_defective_lines("a\n b\n c\nd", [2, 3]),
            "a\n<BUG>\n b\n c\n</BUG>\nd",
        )

    def test_invalid_local_edit_falls_back_and_rescores(self) -> None:
        task = task_fixture()
        initial = "def increment(x):\n    return x"
        repaired = task.reference
        generate = Mock(side_effect=["Missing addition.", "return (", repaired])
        score = Mock(side_effect=[
            (0.9, [LineScore(2, "    return x", 0.9)]),
            (0.2, [LineScore(2, "    return x + 1", 0.3)]),
        ])
        result = repair_marked_code(task.prompt, initial, generate, task.code, score=score)
        self.assertEqual(result.code, repaired)
        self.assertEqual(result.history[0]["accepted"], "rewrite")
        self.assertEqual(result.stop, "no_marked_lines")
        self.assertEqual([call.args[0] for call in score.call_args_list], [initial, repaired])
        self.assertIn("<BUG>\n    return x\n</BUG>", generate.call_args_list[0].args[0])

    def test_shared_draft_and_sample_gating(self) -> None:
        task = task_fixture()
        initial = "def increment(x):\n    return x"
        replies = [
            initial, "2\nMissing addition.", "return x + 1",
            "Missing addition.", "return x + 1",
        ]
        generate = Mock(side_effect=replies)
        score = Mock(return_value=(0.3, [LineScore(2, "    return x", 0.9)]))
        grade = Mock(side_effect=lambda code, tests: code == task.reference)
        row = run_repair_task(
            task, generate, score, grade, Thresholds(0.5, 0.5, 0.5), Settings(rounds=1),
        )
        self.assertEqual(generate.call_count, len(replies))
        self.assertEqual(generate.call_args_list[0].args[0], task.prompt)
        score.assert_called_once_with(initial)
        self.assertTrue(all(
            "increment(23)" not in call.args[0] for call in generate.call_args_list
        ))
        outcomes = row["conditions"]
        self.assertFalse(outcomes[DIRECT]["passed"])
        self.assertTrue(outcomes[PLAIN]["passed"])
        self.assertTrue(outcomes[LINE]["passed"])
        self.assertEqual(outcomes[GATED]["stop"], "sample_below_threshold")
        self.assertEqual(outcomes[GATED]["history"][0]["line_scores"][0]["line"], 2)
        metrics = summarize_repair([row])
        self.assertEqual(metrics[LINE]["comparisons"][DIRECT]["wins"], 1)
        self.assertEqual(metrics[LINE]["comparisons"][PLAIN]["delta"], 0.0)
        self.assertEqual(metrics[GATED]["comparisons"][LINE]["losses"], 1)
        text = report_text({
            "detection": {"mbpp": {"heads": {}}},
            "repair": {"mbpp": {"summary": metrics}},
        })
        self.assertIn("| line | 1 / 1 | 100.0% |", text)
        self.assertIn("-100.0 points relative to line guidance", text)

    def test_pipeline_writes_reports_with_stubbed_stages(self) -> None:
        detection = {
            "sizes": {"test": 1},
            "heads": {"max": {"test": {"token": {
                "pr_auc": 0.75, "precision": 0.75, "recall": 1.0,
                "f1": 0.85, "accuracy": 0.5, "tn": 0, "fp": 1, "fn": 0, "tp": 3,
            }}}},
        }
        settings = Settings(detection_only=True)
        with TemporaryDirectory() as directory, patch(
            "experiments.reference_pipeline.run_detection",
            return_value=(detection, object(), Thresholds(0.5, 0.5, 0.5)),
        ), patch("experiments.reference_pipeline.run_repairs") as repairs:
            result = run_pipeline(settings, benchmarks=("mbpp",), output=directory)
            repairs.assert_not_called()
            output = Path(result["output"])
            self.assertEqual(json.loads((output / "metrics.json").read_text()), result)
            report = (output / "RESULTS.md").read_text()
            self.assertEqual(report, report_text(result))
            self.assertIn("| max | token | 0.750 |", report)
            self.assertNotIn("Pass@1", report)
