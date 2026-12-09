# UGAR uncertainty experiments

The detector notebooks score defects in archived code from MBPP,
HumanEval, HumanEval-Java, and Defects4J. Each probe is fitted separately
for each benchmark. The experiments use DeepSeek Coder 1.3B Instruct.

## Reference-aligned detection and repair

The [pipeline notebook](08_reference_pipeline.ipynb) and command-line runner
use the cascade and repair design from the neighboring
`llm-uncertainty-layer` checkout at commit `2cfb5d9`.

1. Replay archived replies with frozen DeepSeek and record the hidden state
   used to predict each code token. Train a separate head on each benchmark.
   The max-pooling head takes the maximum token and line scores. The attention
   head learns two pooling queries per stage and a classifier at each level.
   Both heads are small enough to train on CPU using the cached traces.
2. Choose token, line, and sample thresholds jointly on validation using
   gated token F1. Use those thresholds on the held-out archive split.
   The report includes PR-AUC, precision, recall, F1, accuracy, and confusion
   counts by level. It also reports gated token metrics and defect span
   precision, recall, and F1 for exact matches and matches with at least 0.5 IoU.
3. Generate one fresh greedy draft for each selected official Python task.
   The attention head assigns a score from 0 to 1 to each nonblank code line.
   The repair loop flags up to eight lines, merges adjacent markers, and asks
   DeepSeek to diagnose and edit the highest-scored line. If the line edit
   fails validation, the loop asks for a complete rewrite. It rescans the
   revised draft before another round.
4. Compare the draft with plain repair, line-guided repair, and guided repair
   with an additional sample gate. All conditions start from the same draft.
   Grade the resulting code with the official tests in the Python sandbox.
   The report counts passes, changed drafts, model calls, and paired wins and
   losses against direct generation and plain repair.

The detector reuses UGAR's task-grouped archive split. Each sample's line and
sample labels are positive if any of their labeled tokens is positive. The
heads train locally on frozen DeepSeek activations. The repair loader uses
the full MBPP test configuration and the HumanEval test split. It excludes
official task IDs present in the archive training or validation splits and
checks each chosen canonical solution in the sandbox. The first MBPP assertion
is shown as a prompt example. HumanEval prompts include the published function
signature and docstring. The grader runs HumanEval's `check(entry_point)`.
[MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) ·
[HumanEval](https://huggingface.co/datasets/openai/openai_humaneval)

```bash
.venv/bin/python -m experiments.reference_pipeline
```

The default uses up to 48/16/24 archive replies per benchmark for training,
validation, and detection testing, plus eight official repair tasks each for
MBPP and HumanEval. Use `--full` for all eligible tasks, `--benchmark` to select
benchmarks, `--repair-limit` for a larger sampled repair run, or
`--detection-only` to skip generation and repair. The pinned official parquet
files are stored uncompressed in `data/official/`. Results go under
`~/.cache/ugar/reference-pipeline/<run-id>/` and include `RESULTS.md`,
`metrics.json`, head checkpoints, and per-task JSON Lines with repair histories.

### Line-score repair variants

Each variant uses the same DeepSeek draft and attention head as the reference
repair conditions. The trigger and router use the line cutoff fitted on the
archive validation split. Rollback and best-draft selection use the mean of
the three highest line scores, or all scores when the draft has fewer lines.

| Variant | How line scores guide the loop | Matched control |
| --- | --- | --- |
| `line-trigger` | Start a plain review round only when a line reaches the cutoff. The reviewer chooses the line. | `plain` |
| `line-route` | Use the usual line edit when one line reaches the cutoff. When two or more do, request a full rewrite of the marked draft in one call. | `line` |
| `line-rollback` | Score a proposed revision before committing it. Keep the current valid draft and end the loop if risk stays flat or rises. A valid revision can replace a syntactically invalid draft. | `line` |
| `line-best` | Return the valid draft with the lowest risk from the initial draft and all revisions produced by `line`. Break ties in favor of the earlier draft. | `line`, using the same revisions |

```bash
.venv/bin/python -m experiments.reference_pipeline \
  --benchmark mbpp --benchmark humaneval --line-variants
```

Name a subset after `--line-variants`, such as
`--line-variants line-rollback line-best`. In notebook 08, set
`compare_line_variants = True` to enable the suite on MBPP and HumanEval.
The report shows pass@1, paired wins and losses, and changes in model calls
and scored drafts relative to each variant's matched control. Call counts
include the shared initial generation and count each condition's logical
calls even when the runner reuses a result. Scored drafts count distinct code
per condition. The JSON Lines logs include
round-level scores, routing decisions, and which draft `line-best` selected.
The sandbox checks final answers after the loop. Line scores can guide a
repair decision, while official tests determine whether the repair passed.

## Setup

Use Python 3.12-3.14 in the project's `.venv` and select the
**Python (UGAR)** kernel. On CPU the default uses dynamic INT8 linear
layers when oneDNN is available. The CUDA default uses 4-bit NF4 weights.
The pinned DeepSeek checkpoint is cached under `models/hub`.
[DeepSeek Coder 1.3B Instruct](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct)

The dataset loader reads the extracted Arrow files in `data/archive/4681508/`.
On a fresh checkout it downloads the pinned upstream ZIP into a temporary
file and extracts it to that directory. The tokenizer in
`data/archive_tokenizer/` checks archived token IDs before projecting labels
onto DeepSeek tokens. To prepare it in a fresh checkout, download these three
files with access to the archive's tokenizer repository.

```bash
.venv/bin/hf download meta-llama/Llama-3.1-8B-Instruct \
  tokenizer.json tokenizer_config.json special_tokens_map.json \
  --revision 0e9e39f249a16976918f6564b8830bc894c89659 \
  --local-dir data/archive_tokenizer
```

### Numeric line uncertainty

The new experiment compares plain review against ranked line hints with
and without numeric scores. Each nonblank code line gets the maximum
score of its tokens. The loop recalculates scores after a revision and
passes up to two high-scoring lines per round.

```bash
.venv/bin/python -m experiments.line_uncertainty
```

The script writes per-task outcomes and line scores to JSON. Use
`--output` to choose the destination or repeat `--benchmark` to select
benchmarks. [DeepSeek results](../results/RESULTS_DEEPSEEK_LINES.md)

### Paired confirmation on fresh Python tasks

The confirmation run evaluates every eligible MBPP and HumanEval task in
the held-out split after excluding the eight Python tasks from the pilot.
It runs plain review once per task and compares ranked SAPLMA hints with
numeric hints at seeds 42, 43, and 44. The report includes paired Python
pass differences, confidence intervals, and first-round revision counts.

```bash
.venv/bin/python -m experiments.confirm_line_uncertainty
```

Each completed task is saved under `~/.cache/ugar/deepseek-line-confirmation`.
Rerunning with the same `--output` resumes the same study. The results file
defaults to `results/RESULTS_DEEPSEEK_CONFIRMATION.md`.

## Run the notebooks

| Notebook | Contents |
| --- | --- |
| [MBPP](dataset_notebooks/data_mbpp.ipynb), [HumanEval](dataset_notebooks/data_humaneval.ipynb), [HumanEval-Java](dataset_notebooks/data_humaneval_java.ipynb), [Defects4J](dataset_notebooks/data_defects4j.ipynb) | Dataset examples and split counts |
| [Lookback Lens](01_lookback_lens.ipynb) | Logistic regression on prompt lookback ratios |
| [Uncertainty Quantification Head](02_uq_head.ipynb) | Two-layer Transformer on lookback and recent attention |
| [ICR Probe](03_icr_probe.ipynb) | MLP on layerwise divergence between attention and residual updates |
| [SAPLMA](04_saplma.ipynb) | MLP on activations near the end of the decoder |
| [HaloScope](05_haloscope.ipynb) | Weighted SVD and a binary classifier trained on pseudo-labels from the middle of the decoder |
| [Review and candidate selection](06_agent_loop.ipynb) | Compare selected estimators with direct generation |
| [Threshold-guided regeneration](07_agent_threshold.ipynb) | Compare selected estimators as retry gates |
| [Reference-aligned pipeline](08_reference_pipeline.ipynb) | Train the cascade and compare fresh Python repairs |

The saved outputs in notebooks 01–05 use all 1,198 responses in the Llama 3 subset.
Run all cells to reproduce the tables. Set `pilot = True` for a shorter run
with up to 48 training, 16 validation, and 24 test responses per benchmark.
All five detector methods reuse the model traces in `~/.cache/ugar`.

### Python benchmark checks

The agent experiments run MBPP and HumanEval assertions in Docker when the
daemon is available and `python:3.11-slim` is installed. On Linux they can
also use Bubblewrap with the same Python image unpacked into a root
filesystem. The evaluator looks for `~/.cache/ugar/python311-image` by
default. Set `UGAR_PYTHON_ROOTFS` to use a different root filesystem.

## Agent evaluation

The review notebooks use four held-out repair tasks per benchmark. The
direct baseline sends the original task to the notebook's model. Plain
review and line-guided review both get the archived draft and one
revision round. Candidate selection gets the same draft and generates
up to three variants in one call. The direct and review calls allow 256
new tokens. The candidate generation call allows 768.

The evaluator applies the same fitted probe to the direct and guided
outputs. Line-level PR-AUC and F1 use a diff against the canonical
solution to label unmatched output lines. The F1 threshold comes from the
archived validation split. The uncertainty score delta averages the
per-task maximum code-token score of the guided output minus that of the
direct output. A negative delta means lower estimated uncertainty.
Python pass counts use archived assertions when Python checks are enabled.

Each threshold notebook starts all conditions with the same direct
answer and evaluates UQ Head, SAPLMA, Lookback Lens, ICR Probe, and
HaloScope. It calibrates a separate threshold for each estimator and
aggregation on canonical validation answers. The default is the 75th percentile.
The agent accepts the first answer below the threshold or returns the
lowest-scoring answer after three attempts. The tables report attempts,
threshold hits, average initial and final gate scores, uncertainty deltas,
mean token scores, line-level PR-AUC and F1, and Python pass counts.
[Threshold experiment](07_agent_threshold.ipynb)

## Data and evaluation

The pinned companion archive pairs Llama 3 8B Instruct generations with
canonical solutions and supplies binary token annotations derived from
diffs. The evaluator validates the archived IDs with the source
tokenizer, renders the task in DeepSeek's prompt format, and maps the
archived token labels by character overlap. Some archived failing
generations have zero positive diff labels and count as clean under the
token-level definition.
The results measure defect detection on replayed text.
[Code Hallucination Detection dataset](https://github.com/datapaf/CodeHallucinationDetection/tree/4681508aeec9c7aa491f42308f6090417118a818)

Each benchmark uses a seeded split by task with roughly 60/20/20
proportions. All five methods
use the same examples. A line or sample is defective if it contains any
positive token annotation. Its score is the maximum annotated token
score. The notebooks report trapezoidal PR-AUC, average precision,
ROC-AUC, precision, recall, and F1. The F1 threshold for each level is
selected on validation and applied to the held-out test split.

All methods use the same interface, `fit(traces, labels)` and
`predict_uncertainty(traces)`. HaloScope fits without annotation labels.
The validation thresholds use annotations for every method. The methods
are adapted to token-level defect detection and use one fixed seed.

## Training logs

UQ Head defaults to 10 epochs, ICR Probe to 15, and SAPLMA to 3. The
agent notebook uses each estimator's default. Set `epochs` in an
estimator notebook to override its budget. Each fit records its history in
`estimator.training_history`.
The notebooks show progress bars for benchmarks, traces, and training epochs.
The agent notebooks also show the current task and condition. After training,
the notebooks display the history as a table.
Training and validation loss are mean binary cross-entropy over labeled
tokens. Validation token PR-AUC and ROC-AUC measure how well the probe
ranks defective tokens. Held-out evaluation uses the final epoch.

## Transformers interface

An extractor instance is callable with a prompt and reply and returns
one row per reply token in each feature tensor. Lookback
and recent-attention features come from the token's prediction position.
ICR and the hidden-state probes use activations after the token is read.
`hidden_states` concatenates selected decoder layers at the prediction
positions. The extractor uses the Transformers checkpoint from the
requested example.

```python
from src.model_loader import agent_model, load_model

extractor = load_model(agent_model(), features={"saplma"})
reply = extractor.generate("Who are you?", max_new_tokens=256)
trace = extractor("Who are you?", reply)
hidden = extractor.hidden_states("Who are you?", reply, layers=(-2, -1))
print(reply, trace["saplma"].shape, hidden.shape)
```

`src/traces.py`, `src/methods.py`, and `src/evaluation.py` adapt the neighboring
`llm-uncertainty-layer` repository at commit `811b48a`. The dataset
archive and method papers are linked in the notebooks and this guide.

## Earlier experiment results

See [RESULTS.md](../results/RESULTS.md) and [the numeric line-score pilot](../results/RESULTS_DEEPSEEK_LINES.md)
for earlier detector, review, and regeneration results.
