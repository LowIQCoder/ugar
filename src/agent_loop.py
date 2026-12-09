from collections.abc import Callable, Sequence
from math import isfinite
import re
from statistics import mean
from typing import Literal, NamedTuple, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from torch import Tensor

FENCE = re.compile(
    r"^[ \t]*```[^\n]*\n(?P<code>.*?)^[ \t]*```[ \t]*\r?(?:\n|$)",
    re.MULTILINE | re.DOTALL,
)
type Hint = tuple[int, str]
type Scorer = Callable[[str], list[Hint]]
type RepairScorer = Callable[[str], tuple[float, list[LineScore]]]
type RepairGenerator = Callable[[str, int], str]
type LinePolicy = Literal["trigger", "route", "rollback"]


class LineScore(NamedTuple):
    line: int
    code: str
    uncertainty: float


class RepairRound(TypedDict):
    sample_score: float | None
    line_scores: list[LineScore]
    marked: list[int]
    target: int | None
    accepted: str | None
    diagnosis: NotRequired[str]
    proposal: NotRequired[str]
    flagged: NotRequired[list[int]]
    route: NotRequired[str]
    accepted_code: NotRequired[str]
    candidate_line_scores: NotRequired[list[LineScore]]
    draft_risk: NotRequired[float | None]
    candidate_risk: NotRequired[float | None]


class RepairResult(NamedTuple):
    code: str
    history: list[RepairRound]
    stop: str


class Revision(TypedDict):
    review: str
    hints: list[Hint]
    accepted: bool
    line_scores: NotRequired[list[LineScore]]


class AgentState(TypedDict, total=False):
    task: str
    draft: str
    hints: list[Hint]
    line_scores: list[LineScore]
    history: list[Revision]
    stopped: bool


def code_block(reply: str) -> re.Match[str] | None:
    return next(reversed(list(FENCE.finditer(reply))), None)


def extract_code(reply: str) -> str:
    block = code_block(reply)
    return block["code"] if block else reply


def mark_defective_lines(code: str, marked: Sequence[int]) -> str:
    selected = set(marked)
    rendered = []
    for number, line in enumerate(code.split("\n"), 1):
        if number in selected and number - 1 not in selected:
            rendered.append("<BUG>")
        rendered.append(line)
        if number in selected and number + 1 not in selected:
            rendered.append("</BUG>")
    return "\n".join(rendered)


def line_risk(scores: Sequence[LineScore]) -> float | None:
    worst = sorted((row.uncertainty for row in scores), reverse=True)[:3]
    return mean(worst) if worst else None


def repair_marked_code(
    task: str,
    code: str,
    generate: RepairGenerator,
    normalize: Callable[[str], str],
    *,
    score: RepairScorer | None = None,
    line_threshold: float = 0.5,
    sample_threshold: float | None = None,
    rounds: int = 2,
    max_new_tokens: int = 384,
    line_policy: LinePolicy | None = None,
) -> RepairResult:
    if rounds < 1 or max_new_tokens < 1:
        raise ValueError("Use a positive round and token budget.")
    if score is None and (sample_threshold is not None or line_policy is not None):
        raise ValueError("The sample gate and line policies need a scorer.")
    history: list[RepairRound] = []
    if not code.strip():
        return RepairResult(code, history, "empty_draft")

    for _ in range(rounds):
        source = code.split("\n")
        sample, scores = score(code) if score is not None else (None, [])
        flagged = sorted(
            (row for row in scores if row.uncertainty >= line_threshold),
            key=lambda row: (-row.uncertainty, row.line),
        )[:8]
        marked = sorted(row.line for row in flagged)
        target = flagged[0].line if flagged else None
        step: RepairRound = {
            "sample_score": sample, "line_scores": scores, "marked": [],
            "target": None, "accepted": None,
        }
        history.append(step)
        if sample_threshold is not None and sample is not None:
            if sample < sample_threshold:
                return RepairResult(code, history, "sample_below_threshold")
        if score is not None and target is None:
            return RepairResult(code, history, "no_marked_lines")

        if line_policy == "trigger":
            step["flagged"] = marked
            marked, target = [], None
        step["marked"] = marked
        draft = mark_defective_lines(code, marked)
        intro = f"{task}\n\nCurrent draft:\n```python\n{draft}\n```\n\n"
        whole_draft = line_policy == "route" and len(marked) > 1
        diagnosis = ""
        if whole_draft:
            step["route"] = "rewrite"
        elif target is None:
            numbered = "\n".join(
                f"{number}: {line}" for number, line in enumerate(source, 1)
            )
            diagnosis = generate(
                f"{task}\n\nNumbered draft:\n{numbered}\n\n"
                "Identify the most likely defect. Start with its line number "
                "on a line by itself, then give a brief diagnosis. Reply 0 "
                "if the code looks correct.", min(96, max_new_tokens),
            ).strip()
            first = diagnosis.split("\n", 1)[0].strip()
            match = re.fullmatch(r"(?:line\s+)?(\d{1,6})[.:]?", first, re.I)
            if match is not None:
                number = int(match[1])
                if number == 0:
                    step["diagnosis"] = diagnosis
                    return RepairResult(code, history, "no_defect_reported")
                if 1 <= number <= len(source) and source[number - 1].strip():
                    target = number
        else:
            diagnosis = generate(
                intro + f"The markers flag possible defects. Diagnose line {target} "
                f"of the unmarked draft in one or two sentences:\n{source[target - 1]}",
                min(96, max_new_tokens),
            ).strip()
        proposal = ""
        updated = ""
        action = "line_edit"
        if not whole_draft:
            step["diagnosis"] = diagnosis
            step["target"] = target
        if not whole_draft and target is not None:
            proposal = extract_code(generate(
                intro + f"Diagnosis: {diagnosis}\n\n"
                f"Replace line {target} of the unmarked draft only. Return "
                f"exactly one Python line.\nCurrent line: {source[target - 1]}",
                min(96, max_new_tokens),
            )).strip()
            step["proposal"] = proposal
            if proposal and len(proposal.splitlines()) == 1:
                original = source[target - 1]
                indentation = original[:len(original) - len(original.lstrip())]
                source[target - 1] = indentation + proposal
                updated = normalize("\n".join(source))
        if not updated or updated == code:
            guidance = (
                "Review the marked lines together and correct any defects.\n\n"
                if whole_draft else
                f"Diagnosis: {diagnosis}\nProposed edit: {proposal}\n\n"
            )
            updated = normalize(generate(
                intro + guidance
                + "Return the complete repaired solution in one Python code block. "
                "Remove the defect markers and preserve the required function name.",
                max_new_tokens,
            ))
            action = "rewrite"
        if not updated or updated == code:
            return RepairResult(code, history, "invalid_or_unchanged")
        if line_policy == "rollback" and score is not None:
            _, candidate_scores = score(updated)
            before, after = line_risk(scores), line_risk(candidate_scores)
            step["draft_risk"] = before
            step["candidate_risk"] = after
            step["candidate_line_scores"] = candidate_scores
            if normalize(code) and (
                before is None or after is None or after >= before
            ):
                return RepairResult(code, history, "uncertainty_not_reduced")
        code = updated
        step["accepted"] = action
        step["accepted_code"] = code
    return RepairResult(code, history, "round_limit")


def _line_maxima(
    lines: Sequence[str], scores: Tensor, line_ids: Sequence[int],
) -> dict[int, float]:
    best: dict[int, float] = {}
    for index, score in zip(line_ids, scores.tolist(), strict=True):
        if 0 <= index < len(lines) and lines[index].strip():
            best[index] = max(score, best.get(index, -float("inf")))
    return best


def score_code_lines(
    code: str, scores: Tensor, line_ids: Sequence[int],
) -> list[LineScore]:
    if not ((scores >= 0) & (scores <= 1)).all().item():
        raise ValueError("Token uncertainty scores must be in [0, 1].")
    lines = code.split("\n")
    best = _line_maxima(lines, scores, line_ids)
    if any(
        line.strip() and index not in best for index, line in enumerate(lines)
    ):
        raise ValueError("Every nonblank code line needs aligned tokens.")
    return [
        LineScore(index + 1, lines[index].strip(), best[index])
        for index in sorted(best)
    ]


def rank_lines(
    reply: str, scores: Tensor, line_ids: Sequence[int], limit: int = 2
) -> list[Hint]:
    block = code_block(reply)
    start = reply.count("\n", 0, block.start("code")) if block else 0
    lines = extract_code(reply).splitlines()
    best = _line_maxima(lines, scores, [line - start for line in line_ids])
    ranked = sorted(best, key=lambda index: (-best[index], index))
    return [(index + 1, lines[index].strip()) for index in ranked[:limit]]


def create_agent(
    generate: Callable[[str], str],
    score: Scorer | None = None,
    max_rounds: int = 1,
    *,
    score_lines: Callable[[str], list[LineScore]] | None = None,
    include_scores: bool = False,
) -> CompiledStateGraph:
    if max_rounds < 1:
        raise ValueError("Use at least one review round.")
    if score is not None and score_lines is not None:
        raise ValueError("Choose one line scoring callback.")
    if include_scores and score_lines is None:
        raise ValueError("A line scoring callback is required for numeric hints.")

    def inspect(state: AgentState) -> AgentState:
        if score_lines is not None:
            lines = score_lines(state["draft"])
            ranked = sorted(lines, key=lambda row: (-row.uncertainty, row.line))
            return {
                "line_scores": lines,
                "hints": [(row.line, row.code) for row in ranked[:2]],
            }
        return {"hints": score(state["draft"]) if score else []}

    def reflect_and_revise(state: AgentState) -> AgentState:
        draft = state["draft"]
        hints = state["hints"]
        feedback = "\n".join(f"Line {line}: {code}" for line, code in hints)
        if hints and include_scores:
            scores = {row.line: row.uncertainty for row in state["line_scores"]}
            feedback = (
                "Scores range from 0 to 1. Higher means higher estimated "
                "defect risk.\n"
                + "\n".join(
                    f"Line {line} (uncertainty {scores[line]:.4f}): {code}"
                    for line, code in hints
                )
            )
        prompt = (
            f"Task:\n{state['task']}\n\nCurrent draft:\n{draft}\n\n"
            "Review the current draft against the task. Check any suggested "
            "lines and verify the surrounding logic. Give a one-sentence "
            "review, then one fenced code block with the complete requested "
            "solution or replacement fragment. Preserve the draft if correct."
        )
        if feedback:
            prompt += (
                "\n\nEstimated uncertainty, highest first. Line numbers "
                f"refer to the code inside the draft fence.\n{feedback}"
            )
        response = generate(prompt)
        block = code_block(response)
        accepted = block is not None and bool(block["code"].strip())
        revised = block.group().strip() if accepted else draft
        revision: Revision = {
            "review": response[:block.start()].strip() if block else "",
            "hints": hints,
            "accepted": accepted,
        }
        if score_lines is not None:
            revision["line_scores"] = state["line_scores"]
        history = [*state.get("history", []), revision]
        stopped = (
            not accepted or len(history) >= max_rounds
            or extract_code(revised).strip() == extract_code(draft).strip()
        )
        return {"draft": revised, "history": history, "stopped": stopped}

    def route(state: AgentState) -> str:
        return END if state["stopped"] else "inspect"

    return (
        StateGraph(AgentState)
        .add_node("inspect", inspect)
        .add_node("reflect_and_revise", reflect_and_revise)
        .add_edge(START, "inspect")
        .add_edge("inspect", "reflect_and_revise")
        .add_conditional_edges("reflect_and_revise", route, ["inspect", END])
        .compile()
    )


class CandidateState(TypedDict, total=False):
    task: str
    draft: str
    variants: list[str]
    uncertainties: list[float]
    selected: int | None


def create_agent_candidates(
    generate: Callable[[str], str],
    score: Callable[[str], float],
    max_candidates: int = 3,
) -> CompiledStateGraph:
    if not 1 <= max_candidates <= 3:
        raise ValueError("Use between one and three candidates.")

    def propose(state: CandidateState) -> CandidateState:
        prompt = (
            f"Task:\n{state['task']}\n\nCurrent draft:\n{state['draft']}\n\n"
            f"Propose up to {max_candidates} distinct corrected code variants. "
            "Put each complete solution or replacement fragment in its own "
            "fenced code block. Output only the code blocks."
        )
        variants = {}
        for block in FENCE.finditer(generate(prompt)):
            code = block["code"].rstrip()
            if code:
                variants.setdefault(code, block.group().strip())
            if len(variants) == max_candidates:
                break
        return {"variants": list(variants.values())}

    def select(state: CandidateState) -> CandidateState:
        variants = state["variants"]
        uncertainties = [score(reply) for reply in variants]
        usable = [
            index for index, value in enumerate(uncertainties)
            if isfinite(value)
        ]
        selected = min(usable, key=uncertainties.__getitem__, default=None)
        draft = state["draft"] if selected is None else variants[selected]
        return {
            "draft": draft,
            "uncertainties": uncertainties,
            "selected": selected,
        }

    return (
        StateGraph(CandidateState)
        .add_node("propose", propose)
        .add_node("select", select)
        .add_edge(START, "propose")
        .add_edge("propose", "select")
        .add_edge("select", END)
        .compile()
    )
