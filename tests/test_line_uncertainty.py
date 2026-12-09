from unittest import TestCase

from torch import tensor

from src.agent_loop import LineScore, create_agent, rank_lines, score_code_lines


class LineUncertaintyTest(TestCase):
    def test_one_score_per_code_line(self) -> None:
        scores = score_code_lines(
            "a = 1\n\nb = 2\n",
            tensor([0.25, 0.5, 0.75, 1.0]),
            [0, 0, 2, -1],
        )
        self.assertEqual(scores, [
            LineScore(1, "a = 1", 0.5),
            LineScore(3, "b = 2", 0.75),
        ])

    def test_invalid_and_unmapped_scores(self) -> None:
        for value in (float("nan"), -0.25, 1.25):
            with self.subTest(value=value), self.assertRaises(ValueError):
                score_code_lines("x", tensor([value]), [0])
        with self.assertRaises(ValueError):
            score_code_lines("x\ny", tensor([0.5]), [0])

    def test_scores_recomputed_for_each_revision(self) -> None:
        original = "```python\nx = 1\ny = 3\nz = 4\n```"
        revision = "```python\nx = 2\n```"
        prompts = []
        drafts = []

        def generate(prompt: str) -> str:
            prompts.append(prompt)
            return revision

        def score(reply: str) -> list[LineScore]:
            drafts.append(reply)
            if reply == original:
                return [
                    LineScore(1, "x = 1", 0.75),
                    LineScore(2, "y = 3", 0.5),
                    LineScore(3, "z = 4", 0.25),
                ]
            return [LineScore(1, "x = 2", 0.125)]

        initial = {"task": "Assign two to x.", "draft": original}
        result = create_agent(
            generate, max_rounds=2, score_lines=score, include_scores=True,
        ).invoke(initial)
        self.assertEqual(drafts, [original, revision])
        self.assertIn("Line 1 (uncertainty 0.7500): x = 1", prompts[0])
        self.assertIn("Line 2 (uncertainty 0.5000): y = 3", prompts[0])
        self.assertNotIn("Line 3 (uncertainty", prompts[0])
        self.assertIn("Line 1 (uncertainty 0.1250): x = 2", prompts[1])
        self.assertEqual(len(result["history"][0]["line_scores"]), 3)
        self.assertEqual(result["draft"], revision)

        prompts.clear()
        control = create_agent(generate, score_lines=score).invoke(initial)
        self.assertIn("Line 1: x = 1", prompts[0])
        self.assertNotIn("0.7500", prompts[0])
        self.assertEqual(control["history"][0]["hints"], result["history"][0]["hints"])

    def test_existing_line_ranker_handles_fences(self) -> None:
        hints = rank_lines(
            "Review\n```python\na = 1\nb = 2\n```",
            tensor([1.0, 0.25, 0.75, 1.0]), [0, 2, 3, 4],
        )
        self.assertEqual(hints, [(2, "b = 2"), (1, "a = 1")])
