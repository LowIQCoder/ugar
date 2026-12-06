# Experiment results

## Five-epoch detector baseline

SAPLMA had the highest line-level PR-AUC on MBPP, HumanEval, and
HumanEval-Java. Lookback Lens the best on Defects4J and achieved the highest
token-level PR-AUC on three of the four benchmarks.

## Line-level

| Benchmark | Defective lines | Positive rate | Lookback Lens | UQ Head | ICR Probe | SAPLMA | HaloScope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MBPP | 54 / 509 | 10.61% | 0.7021 | 0.3892 | 0.1429 | **0.7372** | 0.0718 |
| HumanEval | 55 / 484 | 11.36% | 0.5595 | 0.2270 | 0.3562 | **0.5976** | 0.0862 |
| HumanEval-Java | 15 / 155 | 9.68% | 0.2903 | 0.3446 | 0.1435 | **0.3469** | 0.0662 |
| Defects4J | 148 / 448 | 33.04% | **0.8959** | 0.8180 | 0.5807 | 0.8633 | 0.2083 |

On HumanEval-Java, SAPLMA and UQ Head differed by just 0.0023 in
line-level PR-AUC, with 15 positive lines in the test set. On HumanEval,
SAPLMA ranked lines best by PR-AUC, while ICR Probe achieved the highest
line F1 at the validation-selected threshold (0.3929 versus 0.2880 for
SAPLMA). SAPLMA caught all 55 positive lines at that threshold, with
16.82% precision.

## Token and response results

| Benchmark | Test responses | Token-level leader | Response-level leader |
| --- | ---: | --- | --- |
| MBPP | 74 | SAPLMA (0.6876) | SAPLMA (0.8115) |
| HumanEval | 46 | Lookback Lens (0.5354) | SAPLMA (0.6066) |
| HumanEval-Java | 36 | Lookback Lens (0.3021) | UQ Head (0.4484) |
| Defects4J | 86 | Lookback Lens (0.9413) | Lookback Lens (0.6586) |

HumanEval-Java shows how the choice of scoring unit can change the
ranking. A line or response takes the maximum score of its annotated
tokens, so one high-scoring token can raise the entire unit's score.
The full notebooks also report ROC-AUC, average precision, precision,
recall, F1, and the chosen thresholds.

## DIsscusion

The run used a single fixed seed and 242 held-out responses in total.
Each benchmark was split by task, and each method's F1 thresholds were
chosen on validation data. The labels come from diffs between archived
generations and canonical solutions. Some archived failing generations
have zero positive diff labels and count as clean under this definition.

The scores describe defect detection on archived text replayed through
4-bit Llama 3.1 8B Instruct. They support comparisons within each benchmark
and scoring level under this setup. Positive rates vary across benchmarks
and levels, and the single run leaves small gaps uncertain.

## Fifteen-epoch detector training

This earlier run trained UQ Head, ICR Probe, and SAPLMA for fifteen epochs
on the full training splits. The table shows the final epoch.
Training and validation loss are mean
binary cross-entropy over labeled tokens. The AUC columns measure
validation token ranking and held-out line ranking. The estimator
notebooks show the histories for their current epoch settings.
[UQ Head](experiments/02_uq_head.ipynb),
[ICR Probe](experiments/03_icr_probe.ipynb), [SAPLMA](experiments/04_saplma.ipynb)

| Estimator | Benchmark | Train loss | Validation loss | Validation token PR-AUC | Validation token ROC-AUC | Test line PR-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| UQ Head | MBPP | 0.4498 | 0.3630 | 0.4858 | 0.8534 | 0.4516 |
| UQ Head | HumanEval | 0.3835 | 0.5803 | 0.3034 | 0.5298 | 0.2969 |
| UQ Head | HumanEval-Java | 0.4662 | 0.3467 | 0.3113 | 0.7015 | 0.3088 |
| UQ Head | Defects4J | 0.4047 | 0.4091 | 0.8414 | 0.8852 | 0.8769 |
| ICR Probe | MBPP | 0.5235 | 0.4502 | 0.1266 | 0.4053 | 0.1614 |
| ICR Probe | HumanEval | 0.4056 | 0.5919 | 0.4055 | 0.6857 | 0.3306 |
| ICR Probe | HumanEval-Java | 0.4639 | 0.3642 | 0.1535 | 0.6209 | 0.1393 |
| ICR Probe | Defects4J | 0.6486 | 0.6089 | 0.4990 | 0.6793 | 0.5941 |
| SAPLMA | MBPP | 0.0214 | 0.7332 | 0.6106 | 0.9145 | 0.7213 |
| SAPLMA | HumanEval | 0.0529 | 2.7960 | 0.3249 | 0.5440 | 0.6990 |
| SAPLMA | HumanEval-Java | 0.0907 | 0.9625 | 0.2006 | 0.6912 | 0.4379 |
| SAPLMA | Defects4J | 0.0754 | 1.3443 | 0.6715 | 0.8018 | 0.8253 |

On Defects4J, UQ Head's validation loss fell from 0.6443 at epoch 5 to
0.4091 at epoch 15. On HumanEval, SAPLMA's validation loss rose from
1.7897 to 2.7960 over the same interval. The rise indicates worse
validation probability estimates, even though its held-out line PR-AUC
increased from 0.5976 to 0.6990.

## Uncertainty-guided agent review

The LangGraph pilot used four held-out tasks per benchmark. Each review
condition started from the same archived draft and had one revision round.
The direct model received the original task and generated one answer.
SAPLMA trained for 3 epochs and UQ Head for 10. Each estimator put up to
two lines ranked by token uncertainty into the review prompt. The
plain-review control used the same generation budget.
[Executed agent notebook](experiments/06_agent_loop.ipynb)

| Review condition | MBPP passed | HumanEval passed | HumanEval-Java similarity | Defects4J similarity |
| --- | ---: | ---: | ---: | ---: |
| Direct model | 2/4 | 1/4 | 0.3738 | 0.1560 |
| Archived draft | 0/4 | 0/4 | 0.5843 | 0.2808 |
| Plain review | 1/4 | 0/4 | 0.5318 | 0.2453 |
| UQ Head | 2/4 | 0/4 | 0.6399 | 0.3148 |
| SAPLMA | 2/4 | 0/4 | 0.6399 | 0.3076 |

Direct generation passed 3 of 8 Python tasks. UQ Head and SAPLMA each
passed 2 of 8 with line-guided review. Plain review passed 1 of 8.
The Python pass counts use archived assertions
checked in Docker. Both guided conditions improved mean Java code-token
similarity over plain review. Java scores measure similarity to the
reference patch, so functional correctness on those tasks remains unverified.
The four-task samples make these pilot results sensitive to individual tasks.

### Agent pipeline

```mermaid
flowchart TD
    input["Task and archived draft"] --> inspect["Inspect current draft"]
    inspect --> mode{"Uncertainty estimator enabled?"}
    mode -->|Yes| rank["Rank lines with SAPLMA or UQ Head"]
    mode -->|No| review["Review and propose a revision"]
    rank -->|Top two lines| review
    review --> valid{"Complete, nonempty code block?"}
    valid -->|No| keep["Keep current draft"]
    valid -->|Yes| stop{"Draft unchanged or round limit reached?"}
    stop -->|No| inspect
    stop -->|Yes| picked["Return revised draft"]
    keep --> grade["Benchmark evaluation"]
    picked --> grade
    reference["Canonical code and available Python assertions"] --> grade
```

The benchmark runs one review round per condition. The graph can repeat
inspection when given a larger round budget. Evaluation uses the returned
draft for code-token comparison and checks the archived Python assertions
where available.

### Candidate selection

On the same 16 held-out tasks, the new agent proposed up to three distinct
code variants in one call. SAPLMA and UQ Head scored the same pool
independently and each selected the variant with the lowest maximum
token defect score. Both approaches trained SAPLMA for 3 epochs and
UQ Head for 10. Candidate selection had a 768-token generation cap.
Line-guided review had a 256-token cap. [Notebook comparison](experiments/06_agent_loop.ipynb)

| Estimator | Python passes, review | Python passes, selection | HumanEval-Java similarity, review → selection | Defects4J similarity, review → selection |
| --- | ---: | ---: | ---: | ---: |
| UQ Head | 2/8 | 1/8 | 0.6399 → 0.4096 | 0.3148 → 0.1587 |
| SAPLMA | 2/8 | 2/8 | 0.6399 → 0.4923 | 0.3076 → 0.1538 |

With UQ Head, line-guided review passed one more Python task. With
SAPLMA, both approaches passed two. Line-guided review produced higher
mean reference similarity on both Java benchmarks with either estimator.
Candidate pools averaged three distinct variants on MBPP and 1.5 on
Defects4J. Java functional correctness was unverified in both approaches.

### Uncertainty metrics against the direct model

The same fitted estimator scores both replies after generation. PR-AUC
and F1 use nonblank output lines, with unmatched lines labeled positive
by a diff against the reference. The F1 threshold is selected on the
archived validation split. Each delta averages four paired differences
in maximum code-token score, guided minus direct. Negative values
indicate lower estimated uncertainty. [Agent evaluation protocol](experiments/README#agent-evaluation)

| Benchmark | Estimator | Direct PR-AUC / F1 | Review PR-AUC / F1 | Selection PR-AUC / F1 | Review delta | Selection delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MBPP | UQ Head | 0.9953 / 0.0377 | 1.0000 / 0.1333 | 1.0000 / 0.8571 | +0.0389 | +0.0744 |
| MBPP | SAPLMA | 0.9805 / 0.0377 | 1.0000 / 0.3529 | 1.0000 / 0.0000 | +0.0916 | -0.1339 |
| HumanEval | UQ Head | 0.9217 / 0.8571 | 0.7612 / 0.7308 | 0.8948 / 0.8395 | +0.0003 | ≈0 |
| HumanEval | SAPLMA | 0.9459 / 0.8542 | 0.7062 / 0.7059 | 0.9479 / 0.8533 | -0.0137 | -0.0922 |
| HumanEval-Java | UQ Head | 0.9168 / 0.0000 | 0.8166 / 0.0000 | 0.8422 / 0.0000 | +0.0004 | +0.0002 |
| HumanEval-Java | SAPLMA | 0.9549 / 0.5797 | 0.9856 / 0.8000 | 0.9349 / 0.4390 | -0.1311 | -0.1191 |
| Defects4J | UQ Head | 0.9558 / 0.9861 | 0.9563 / 0.9756 | 0.9996 / 0.9520 | +0.0572 | -0.1471 |
| Defects4J | SAPLMA | 0.9904 / 0.9185 | 0.9915 / 0.9457 | 0.9967 / 0.8784 | -0.0313 | -0.0034 |

Unmatched lines are common, especially on Defects4J where 71 of 73
direct-model lines were positive. Interpret PR-AUC with these class
counts and F1 with the fixed validation threshold. On MBPP, SAPLMA
candidate selection reduced uncertainty by 0.1339 and passed 2 of 4
tasks, the same count as direct generation.

## Regeneration with an uncertainty threshold

Notebook 7 starts every condition with the direct-model answer. All five
estimators test separate mean, sum, and max thresholds calibrated on
canonical validation answers. Each condition can make up to three
attempts, including the direct answer. [Executed threshold experiment](experiments/07_agent_threshold.ipynb)

| Method | Gate | Mean attempts | Threshold hits | MBPP passes | HumanEval passes |
| --- | --- | ---: | ---: | ---: | ---: |
| Direct model | — | 1.00 | — | 2/4 | 1/4 |
| UQ Head | Mean | 1.75 | 10/16 | 2/4 | 1/4 |
| UQ Head | Sum | 2.63 | 3/16 | 2/4 | 1/4 |
| UQ Head | Max | 1.75 | 10/16 | 1/4 | 1/4 |
| SAPLMA | Mean | 1.56 | 12/16 | 2/4 | 1/4 |
| SAPLMA | Sum | 2.31 | 6/16 | 2/4 | 1/4 |
| SAPLMA | Max | 2.00 | 9/16 | 2/4 | 1/4 |
| Lookback Lens | Mean | 2.19 | 7/16 | 2/4 | 1/4 |
| Lookback Lens | Sum | 2.63 | 3/16 | 2/4 | 1/4 |
| Lookback Lens | Max | 2.63 | 3/16 | 2/4 | 1/4 |
| ICR Probe | Mean | 2.13 | 7/16 | 2/4 | 1/4 |
| ICR Probe | Sum | 2.63 | 3/16 | 2/4 | 1/4 |
| ICR Probe | Max | 2.13 | 7/16 | 2/4 | 1/4 |
| HaloScope | Mean | 1.31 | 14/16 | 2/4 | 1/4 |
| HaloScope | Sum | 2.50 | 4/16 | 2/4 | 1/4 |
| HaloScope | Max | 1.56 | 12/16 | 2/4 | 1/4 |

HaloScope's mean gate reached its threshold most often, on 14 of 16 tasks
with 1.31 attempts per task. Fourteen guided conditions tied direct
generation at 3 of 8 Python tasks. UQ Head's max gate passed 2 of 8.
On HumanEval-Java, Lookback Lens's mean gate lowered the average token
score from 0.2263 to 0.1744. The notebook reports initial and final
scores, paired deltas, and line-level PR-AUC and F1 for every condition.

### Analysis of threshold-guided regeneration

The mean gate reached its cutoff most often and used the fewest
attempts when pooled across the five estimators. The 80 runs per gate
reuse the same 16 tasks with five estimators. Attempt counts include the
initial direct answer and count each condition's retries, including
generations shared across conditions.

| Gate | Threshold hits | Mean attempts per task |
| --- | ---: | ---: |
| Mean | 50/80 (62.5%) | 1.79 |
| Sum | 19/80 (23.8%) | 2.54 |
| Max | 41/80 (51.3%) | 2.01 |

HaloScope's mean gate accepted the initial answer on all 12 tasks
across MBPP, HumanEval, and Defects4J. Its remaining two hits came from
HumanEval-Java. Defects4J had just 7 hits in 60 guided runs, all from
HaloScope. The sum gate can assign higher scores to longer answers
even when their average token uncertainty is low.

The selection rule keeps the direct answer available, so each final
gate score is at most its initial score. On Defects4J, Lookback Lens's
mean gate lowered average token uncertainty from 0.8526 to 0.7505,
missed its cutoff on all four tasks, and reduced line-level F1 from 0.9104 to
0.8472. On HumanEval-Java, its mean gate lowered average uncertainty
from 0.2263 to 0.1744. All 54 scored lines in that condition were
unmatched, leaving PR-AUC unavailable. Unmatched lines can
include valid rewrites. Functional checks covered the eight Python
tasks, where the best guided pass count tied direct generation at
3 of 8. [Notebook 7 output tables](experiments/07_agent_threshold.ipynb#Held-out-results)

## Earlier three-model agent pilot

This pilot uses the line-guided review and candidate-selection workflows
from Notebook 6. It uses two held-out tasks per benchmark and up to 48
training and 16 validation examples per benchmark. Every model uses
the same task split and fits fresh UQ Head and SAPLMA probes for 10 and 3
epochs, respectively. Direct generation answers the task from scratch.
The two agent workflows start from the benchmark's archived draft.
Line-guided review flags the two highest-scoring lines before asking
for a revision. Candidate selection requests up to three variants in
one call and selects the one with the lowest maximum uncertainty.
The token limits are 192 for direct generation and review, and 576 for
candidate selection.

Python passes come from archived assertions run in Docker. Line-level
PR-AUC and F1 use reference-diff labels. F1 thresholds are set separately
on each model and benchmark's validation split. Uncertainty delta is the
change in maximum code-token score from the direct answer to the guided
answer, scored by the same probe. The pilot ran sequentially on the
detected RTX 4060 with 8 GB VRAM and 32 GB system RAM.

The Llama run uses the public Llama 3.2 1B Instruct distribution from
Unsloth. Its weight SHA-256 matches Meta's published file. Llama and
DeepSeek Coder 1.3B Instruct ran in FP16. Qwen2.5 Coder 1.5B Instruct
uses BF16 because its FP16 trace files contained non-finite features.
The three checkpoints are pinned to their repository revisions.
[Llama checkpoint](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct),
[DeepSeek checkpoint](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct),
[Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)

### Python pass counts

The same two tasks from MBPP and two from HumanEval are used across
conditions and models. The direct baseline is shared by both probes.

| Model | Probe | Direct | Line-guided review | Candidate selection |
| --- | --- | ---: | ---: | ---: |
| Llama 3.2 1B | UQ Head | 1/4 | 0/4 | 0/4 |
| Llama 3.2 1B | SAPLMA | 1/4 | 0/4 | 0/4 |
| DeepSeek Coder 1.3B | UQ Head | 1/4 | 1/4 | 1/4 |
| DeepSeek Coder 1.3B | SAPLMA | 1/4 | 1/4 | 1/4 |
| Qwen2.5 Coder 1.5B | UQ Head | 1/4 | 0/4 | 1/4 |
| Qwen2.5 Coder 1.5B | SAPLMA | 1/4 | 0/4 | 1/4 |

### Line-level uncertainty metrics

Each cell gives macro PR-AUC and F1 across benchmarks. The PR-AUC
average uses benchmarks with both line-label classes. Delta
averages the paired differences in maximum token uncertainty.

| Model | Probe | Direct PR-AUC / F1 | Review PR-AUC / F1 | Selection PR-AUC / F1 | Review delta | Selection delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Llama 3.2 1B | UQ Head | 0.9279 / 0.4375 | 0.9414 / 0.6954 | 0.9599 / 0.4016 | -0.0029 | +0.0004 |
| Llama 3.2 1B | SAPLMA | 0.9250 / 0.4966 | 0.9345 / 0.5783 | 0.9513 / 0.4837 | +0.0095 | +0.0367 |
| DeepSeek Coder 1.3B | UQ Head | 0.9900 / 0.5980 | 0.9805 / 0.5000 | 0.9796 / 0.4964 | +0.0110 | +0.0113 |
| DeepSeek Coder 1.3B | SAPLMA | 0.9780 / 0.2708 | 0.9190 / 0.3667 | 0.9609 / 0.0000 | -0.0896 | -0.1923 |
| Qwen2.5 Coder 1.5B | UQ Head | 0.9493 / 0.4976 | 0.9099 / 0.1667 | 0.9174 / 0.1667 | -0.1180 | -0.1218 |
| Qwen2.5 Coder 1.5B | SAPLMA | 0.9076 / 0.3056 | 0.8952 / 0.5000 | 0.9057 / 0.5833 | +0.0121 | +0.0649 |

Among the three small checkpoints, DeepSeek matched direct generation
with both workflows, and Qwen matched it with candidate selection.
DeepSeek with SAPLMA had the largest reduction in estimated uncertainty
with candidate selection, at 0.1923, while retaining one Python pass.
DeepSeek produced multiple complete candidates on six of eight tasks.
Qwen did so on two tasks and Llama on one. When a run produced a single
candidate, the probe had no alternative to rank against it.
The four-case Python sample makes each pass worth 25 percentage points.

Per-task results, scores, and training logs are saved under
`E:\UGAR-models\agent-pilot-2026-11-20\results`.

## All-method agent experiments

Experiments 6 and 7 use UQ Head, SAPLMA, Lookback Lens, ICR Probe, and
HaloScope. This run uses the same two held-out tasks on each benchmark
for every checkpoint, with up to 24 training and 12 validation examples.
The generation limit is 128 tokens for direct answers, review, and
regeneration. Candidate selection allows 384 tokens for up to three
variants. Archived Docker assertions cover four Python tasks per model.
Each Python pass changes the pass rate by 25 percentage points in this pilot.

| Model | Experiment 6 | Experiment 7 |
| --- | --- | --- |
| Llama 3.2 1B Instruct | [Review and selection](llama-3.2-1b-instruct_experiment6.md) | [Threshold regeneration](llama-3.2-1b-instruct_experiment7.md) |
| DeepSeek Coder 1.3B Instruct | [Review and selection](deepseek-coder-1.3b-instruct_experiment6.md) | [Threshold regeneration](deepseek-coder-1.3b-instruct_experiment7.md) |
| Qwen2.5 Coder 1.5B Instruct | [Review and selection](qwen2.5-coder-1.5b-instruct_experiment6.md) | [Threshold regeneration](qwen2.5-coder-1.5b-instruct_experiment7.md) |
| Kimi-VL-A3B Instruct | [Review and selection](kimi-vl-a3b-instruct_experiment6.md) | [Threshold regeneration](kimi-vl-a3b-instruct_experiment7.md) |

### Python correctness

The best columns show the highest pass count across the five estimators.
Threshold regeneration also compares three score aggregations.

| Model | Direct | Plain review | Best line-guided review | Best candidate selection | Best threshold regeneration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama 3.2 1B | 0/4 | 1/4 | 1/4 | 0/4 | 0/4 |
| DeepSeek Coder 1.3B | 1/4 | 0/4 | 0/4 | 1/4 | 1/4 |
| Qwen2.5 Coder 1.5B | 1/4 | 0/4 | 1/4 | 1/4 | 1/4 |
| Kimi-VL-A3B | 1/4 | 1/4 | 1/4 | 2/4 | 1/4 |

Kimi passed two of four Python tasks in candidate selection with every
estimator, compared with one pass in direct generation. It produced one
complete candidate on each Python task, so the change came from the candidate
generation workflow. The estimators all selected the same answer.
The best threshold gate tied direct generation on each model.

Per-task results and the runner are under
`E:\UGAR-models\all-methods-2026-11-29`.
