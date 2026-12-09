import ast
from dataclasses import dataclass
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from textwrap import dedent, indent

from huggingface_hub import hf_hub_download
from pyarrow import parquet

from datasets.benchmarks import DATA_DIR, SEED, load_examples, split_examples
from src.agent_loop import FENCE

OFFICIAL_DATA = {
    "mbpp": (
        "google-research-datasets/mbpp",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "full/test-00000-of-00001.parquet",
    ),
    "humaneval": (
        "openai/openai_humaneval",
        "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "openai_humaneval/test-00000-of-00001.parquet",
    ),
}
OFFICIAL_DIR = DATA_DIR / "official"


def parse_code(code: str) -> ast.Module | None:
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError):
        return None


def functions(tree: ast.Module | None) -> set[str]:
    if tree is None:
        return set()
    return {
        node.name for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def mbpp_entry_point(assertion: str, canonical: str) -> str:
    defined = functions(parse_code(canonical))
    tree = parse_code(assertion)
    calls = [
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ] if tree is not None else []
    for name in calls:
        if name in defined:
            return name
    if calls:
        return calls[0]
    raise ValueError("The first MBPP assertion must call a function.")


@dataclass(frozen=True)
class OfficialTask:
    task_id: str
    prompt: str
    entry_point: str
    reference: str
    tests: str
    prefix: str = ""
    setup: str = ""

    def code(self, reply: str) -> str:
        fences = [block["code"] for block in FENCE.finditer(reply)]
        for snippet in reversed(fences or [reply]):
            snippet = dedent(snippet).strip("\n")
            if self.entry_point in functions(parse_code(snippet)):
                return snippet
        if self.prefix and (fences or reply.strip()):
            body = dedent((fences or [reply])[-1]).strip("\n")
            if body:
                completion = self.prefix.rstrip() + "\n" + indent(body, "    ")
                tree = parse_code(completion)
                if tree is not None and not any(
                    name != self.entry_point for name in functions(parse_code(body))
                ):
                    return completion
        return ""

    def draft(self, reply: str) -> str:
        candidate = self.code(reply)
        fences = [block["code"] for block in FENCE.finditer(reply)]
        return candidate or dedent((fences or [reply])[-1]).strip("\n")

    def program(self, code: str) -> str:
        imports = []
        prefix_tree = parse_code(self.prefix)
        code_tree = parse_code(code)
        if prefix_tree is not None and code_tree is not None:
            imported = {
                ast.dump(node) for node in code_tree.body
                if isinstance(node, (ast.Import, ast.ImportFrom))
            }
            imports = [
                ast.unparse(node) for node in prefix_tree.body
                if isinstance(node, (ast.Import, ast.ImportFrom))
                and ast.dump(node) not in imported
            ]
        lines = code.splitlines(keepends=True)
        boundary = 0
        if code_tree is not None:
            for index, node in enumerate(code_tree.body):
                is_docstring = (
                    index == 0 and isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                )
                is_future = (
                    isinstance(node, ast.ImportFrom) and node.module == "__future__"
                )
                if not is_docstring and not is_future:
                    break
                boundary = node.end_lineno or 0
        parts = [
            "".join(lines[:boundary]).rstrip("\n"), self.setup,
            *imports, "".join(lines[boundary:]),
        ]
        return "\n".join(part for part in parts if part)


def _mbpp_task(row: dict) -> OfficialTask:
    assertion = row["test_list"][0]
    name = mbpp_entry_point(assertion, row["code"])
    return OfficialTask(
        task_id=str(row["task_id"]),
        prompt=(
            f"{row['text'].strip()}\n\nWrite a Python function named `{name}`. "
            f"It should satisfy this example:\n{assertion}\n\n"
            "Reply with one Python code block containing the function."
        ),
        entry_point=name,
        reference=row["code"],
        tests="\n".join(row["test_list"]),
        setup=row.get("test_setup_code") or "",
    )


def _humaneval_task(row: dict) -> OfficialTask:
    prefix = row["prompt"]
    return OfficialTask(
        task_id=row["task_id"].rsplit("/", 1)[-1],
        prompt=(
            "Complete the following Python function. Reply with one Python "
            "code block containing the complete function and any imports.\n\n"
            f"```python\n{prefix.rstrip()}\n```"
        ),
        entry_point=row["entry_point"],
        reference=prefix + row["canonical_solution"],
        tests=f"{row['test']}\ncheck({row['entry_point']})",
        prefix=prefix,
    )


def official_path(benchmark: str) -> Path:
    repo, revision, filename = OFFICIAL_DATA[benchmark]
    path = OFFICIAL_DIR / f"{benchmark}-{revision[:12]}.parquet"
    if path.is_file():
        return path
    legacy = Path(__file__).with_name("official") / path.name
    source = legacy if legacy.is_file() else hf_hub_download(
        repo, filename, repo_type="dataset", revision=revision, token=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        parquet.write_table(
            parquet.read_table(source), temporary,
            compression="NONE", use_compliant_nested_type=False,
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_official_tasks(
    benchmark: str, limit: int | None = None,
) -> list[OfficialTask]:
    if limit is not None and limit < 1:
        raise ValueError("Use at least one task per benchmark.")
    build = _mbpp_task if benchmark == "mbpp" else _humaneval_task
    splits = split_examples(load_examples(benchmark))
    excluded = {
        example.task_id for split in ("train", "validation") for example in splits[split]
    }
    rows = [
        build(row) for row in parquet.read_table(official_path(benchmark)).to_pylist()
        if str(row["task_id"]).rsplit("/", 1)[-1] not in excluded
    ]
    Random(SEED).shuffle(rows)
    return rows[:limit]
