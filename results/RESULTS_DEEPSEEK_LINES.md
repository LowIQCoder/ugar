# DeepSeek Coder line-uncertainty experiments

## Setup

The run used DeepSeek Coder 1.3B Instruct at revision
`e063262dac8366fc1f28a4da0ff3c50ea66259ca` on CPU with oneDNN dynamic INT8
linear layers. Generation was greedy with a 160-token limit per review.
The dataset was the UGAR archive pinned at
`4681508aeec9c7aa491f42308f6090417118a818`.
[Checkpoint](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct)

The pilot used four held-out tasks each from MBPP, HumanEval, HumanEval-Java,
and Defects4J. Each benchmark fitted separate UQ Head and SAPLMA probes
on 48 training replies and monitored 16 validation replies. UQ Head used
10 epochs and SAPLMA used 3. Every condition on a task started from the
same archived draft.

- **Plain review** gave DeepSeek the task and draft.
- **Ranked lines** also showed the two highest-scoring line numbers and
  their code.
- **Numeric scores** showed the same ranked hints with a score per hint
  and a short explanation of the scale.

Each nonblank code line received one score in `[0, 1]`, the maximum of its
token scores. The agent recomputed scores on a revised draft before round
two. It stopped after two reviews, an unchanged revision, or a reply
without a complete nonempty fenced revision. The archived draft provided
a baseline.

The Python results count available benchmark assertions passed by the final
answers. The Java results measure token similarity to the reference.
Similarity ranges from 0 to 1 and is included for all four benchmarks.
Exact matches are measured after code tokenization.
[Experiment code](../experiments/line_uncertainty.py)

## Results

The run completed on December 8, 2026, in 27 minutes 40 seconds. It
produced 96 outcomes across 16 tasks and six conditions. Each benchmark
column gives the mean token similarity over four tasks.

| Condition | MBPP passes | HumanEval passes | MBPP | HumanEval | HumanEval-Java | Defects4J | Overall similarity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived draft | 0/4 | 0/4 | 0.6357 | 0.4115 | 0.5843 | 0.2808 | 0.4781 |
| Plain review | 0/4 | 0/4 | 0.6337 | 0.4115 | 0.4618 | 0.2808 | 0.4470 |
| UQ Head ranked lines | 0/4 | 0/4 | 0.6357 | 0.4115 | 0.4182 | 0.2808 | 0.4365 |
| UQ Head numeric scores | 0/4 | 0/4 | 0.6039 | 0.4115 | 0.4049 | 0.2808 | 0.4253 |
| SAPLMA ranked lines | 0/4 | 0/4 | 0.6357 | 0.4115 | 0.4049 | 0.2808 | 0.4332 |
| SAPLMA numeric scores | **1/4** | 0/4 | 0.7261 | 0.4115 | 0.4452 | 0.2808 | 0.4659 |

Exact reference matches were zero in every condition.

| Review condition | Complete first revisions | Changed final drafts | Reached round two |
| --- | ---: | ---: | ---: |
| Plain review | 4/16 | 4/16 | 4/16 |
| UQ Head ranked lines | 3/16 | 2/16 | 2/16 |
| UQ Head numeric scores | 8/16 | 5/16 | 5/16 |
| SAPLMA ranked lines | 3/16 | 2/16 | 2/16 |
| SAPLMA numeric scores | 7/16 | 5/16 | 5/16 |

## Interpretation

**SAPLMA produced the only new Python pass.** Showing its numeric scores
repaired MBPP task 569 and raised overall similarity by 0.0327 relative
to its ranked-line condition. The same prompt change for UQ Head produced
zero Python passes and lowered overall similarity by 0.0112.

**Finding a flagged line was common.** The first two hints included at
least one archive-labeled defect line on 16 of 16 drafts for UQ Head and
14 of 16 for SAPLMA. Numeric hints increased complete first revisions for
both probes. The extra revisions translated into one additional Python
pass across the paired score-versus-rank comparisons. The numeric prompts
included both the values and the scale explanation, so the measured
effect applies to that prompt change as a whole.

**The results varied by benchmark.** Every condition returned the
archived code on HumanEval and Defects4J. On HumanEval-Java, all review
conditions lowered mean token similarity relative to the archived drafts.
The Java comparison measures textual agreement with a reference, so it
can penalize an alternative patch. Each Python task accounts for 12.5
percentage points of the pooled pass rate in this pilot.

## Example line scores

For MBPP task 569, SAPLMA scored the two nonblank lines of the initial draft
as follows. Both SAPLMA conditions highlighted line 3 first. The numeric
condition passed the Python assertions on this task.

| Draft line | Code | Uncertainty |
| ---: | --- | ---: |
| 1 | `def sort_sublists(list1):` | 0.000005 |
| 3 | `return sorted(list1, key=lambda x: sorted(x))` | 0.571205 |

## Reproduction

Run from the repository root with the project environment and the
isolated Python assertions runner configured. The JSON records hold the
final replies and review histories. Each line score is stored as
`[line_number, code, uncertainty]`.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 \
  taskset -c 0,2,4,6 .venv/bin/python -m experiments.line_uncertainty
```

[Measured per-task JSON files](/home/liqc/.cache/ugar/deepseek-line-uncertainty-2026-12-08)
