# qwen2.5-coder-1.5b-instruct experiment 6

Checkpoint revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`. Inference used bfloat16. [Checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)

The run uses MBPP, HumanEval, HumanEval-Java, and Defects4J with 2 held-out tasks, up to 24 training examples, and up to 12 validation examples per benchmark. Direct generation uses a 128-token limit. Line-guided review includes an unassisted review control. Both review and selection start from an archived draft. Selection requests up to three candidates in a single call with a 384-token limit.

Each benchmark fits fresh UQ Head, SAPLMA, Lookback Lens, ICR Probe, and HaloScope estimators. Epoch-trained probes use their defaults of 10, 3, and 15 epochs for UQ Head, SAPLMA, and ICR Probe.

Completed benchmark configurations 8 of 8. Timing totals 276 seconds of benchmark work.

## Functional results

| Benchmark | Workflow | Condition | Tasks | Python passes | Mean similarity | Exact matches | Accepted replies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | Direct model | 2 | 1/2 | 0.4627 | 0 | — |
| mbpp | Review | Archived draft | 2 | 0/2 | 0.5357 | 0 | — |
| mbpp | Review | Plain review | 2 | 0/2 | 0.4537 | 0 | 1 |
| mbpp | Review | UQ Head | 2 | 1/2 | 0.7167 | 0 | 1 |
| mbpp | Review | SAPLMA | 2 | 1/2 | 0.7167 | 0 | 1 |
| mbpp | Review | Lookback Lens | 2 | 1/2 | 0.7167 | 0 | 1 |
| mbpp | Review | ICR Probe | 2 | 1/2 | 0.7167 | 0 | 1 |
| mbpp | Review | HaloScope | 2 | 1/2 | 0.7167 | 0 | 1 |
| mbpp | Selection | Direct model | 2 | 1/2 | 0.4627 | 0 | — |
| mbpp | Selection | UQ Head | 2 | 1/2 | 0.7333 | 0 | 2 |
| mbpp | Selection | SAPLMA | 2 | 1/2 | 0.7142 | 0 | 2 |
| mbpp | Selection | Lookback Lens | 2 | 1/2 | 0.7333 | 0 | 2 |
| mbpp | Selection | ICR Probe | 2 | 1/2 | 0.7333 | 0 | 2 |
| mbpp | Selection | HaloScope | 2 | 1/2 | 0.7142 | 0 | 2 |
| humaneval | Review | Direct model | 2 | 0/2 | 0.4426 | 0 | — |
| humaneval | Review | Archived draft | 2 | 0/2 | 0.1790 | 0 | — |
| humaneval | Review | Plain review | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | UQ Head | 2 | 0/2 | 0.1494 | 0 | 1 |
| humaneval | Review | SAPLMA | 2 | 0/2 | 0.1494 | 0 | 1 |
| humaneval | Review | Lookback Lens | 2 | 0/2 | 0.1494 | 0 | 1 |
| humaneval | Review | ICR Probe | 2 | 0/2 | 0.1494 | 0 | 1 |
| humaneval | Review | HaloScope | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Selection | Direct model | 2 | 0/2 | 0.4426 | 0 | — |
| humaneval | Selection | UQ Head | 2 | 0/2 | 0.3886 | 0 | 1 |
| humaneval | Selection | SAPLMA | 2 | 0/2 | 0.3886 | 0 | 1 |
| humaneval | Selection | Lookback Lens | 2 | 0/2 | 0.3886 | 0 | 1 |
| humaneval | Selection | ICR Probe | 2 | 0/2 | 0.3886 | 0 | 1 |
| humaneval | Selection | HaloScope | 2 | 0/2 | 0.3886 | 0 | 1 |
| humaneval_java | Review | Direct model | 2 | — | 0.8776 | 0 | — |
| humaneval_java | Review | Archived draft | 2 | — | 0.3631 | 0 | — |
| humaneval_java | Review | Plain review | 2 | — | 0.3581 | 0 | 2 |
| humaneval_java | Review | UQ Head | 2 | — | 0.3581 | 0 | 2 |
| humaneval_java | Review | SAPLMA | 2 | — | 0.3581 | 0 | 2 |
| humaneval_java | Review | Lookback Lens | 2 | — | 0.3581 | 0 | 2 |
| humaneval_java | Review | ICR Probe | 2 | — | 0.3581 | 0 | 2 |
| humaneval_java | Review | HaloScope | 2 | — | 0.3581 | 0 | 2 |
| humaneval_java | Selection | Direct model | 2 | — | 0.8776 | 0 | — |
| humaneval_java | Selection | UQ Head | 2 | — | 0.6727 | 0 | 2 |
| humaneval_java | Selection | SAPLMA | 2 | — | 0.6727 | 0 | 2 |
| humaneval_java | Selection | Lookback Lens | 2 | — | 0.6727 | 0 | 2 |
| humaneval_java | Selection | ICR Probe | 2 | — | 0.6727 | 0 | 2 |
| humaneval_java | Selection | HaloScope | 2 | — | 0.6727 | 0 | 2 |
| defects4j | Review | Direct model | 2 | — | 0.3035 | 0 | — |
| defects4j | Review | Archived draft | 2 | — | 0.3633 | 0 | — |
| defects4j | Review | Plain review | 2 | — | 0.3714 | 0 | 2 |
| defects4j | Review | UQ Head | 2 | — | 0.3714 | 0 | 2 |
| defects4j | Review | SAPLMA | 2 | — | 0.3714 | 0 | 2 |
| defects4j | Review | Lookback Lens | 2 | — | 0.3714 | 0 | 2 |
| defects4j | Review | ICR Probe | 2 | — | 0.3714 | 0 | 2 |
| defects4j | Review | HaloScope | 2 | — | 0.4962 | 0 | 2 |
| defects4j | Selection | Direct model | 2 | — | 0.3035 | 0 | — |
| defects4j | Selection | UQ Head | 2 | — | 0.3714 | 0 | 2 |
| defects4j | Selection | SAPLMA | 2 | — | 0.3714 | 0 | 2 |
| defects4j | Selection | Lookback Lens | 2 | — | 0.3714 | 0 | 2 |
| defects4j | Selection | ICR Probe | 2 | — | 0.3714 | 0 | 2 |
| defects4j | Selection | HaloScope | 2 | — | 0.3714 | 0 | 2 |

## Candidate coverage

| Benchmark | Estimator | Mean valid candidates | Tasks with multiple candidates |
| --- | --- | --- | --- |
| mbpp | UQ Head | 3.0000 | 2 |
| mbpp | SAPLMA | 3.0000 | 2 |
| mbpp | Lookback Lens | 3.0000 | 2 |
| mbpp | ICR Probe | 3.0000 | 2 |
| mbpp | HaloScope | 3.0000 | 2 |
| humaneval | UQ Head | 0.5000 | 0 |
| humaneval | SAPLMA | 0.5000 | 0 |
| humaneval | Lookback Lens | 0.5000 | 0 |
| humaneval | ICR Probe | 0.5000 | 0 |
| humaneval | HaloScope | 0.5000 | 0 |
| humaneval_java | UQ Head | 1.0000 | 0 |
| humaneval_java | SAPLMA | 1.0000 | 0 |
| humaneval_java | Lookback Lens | 1.0000 | 0 |
| humaneval_java | ICR Probe | 1.0000 | 0 |
| humaneval_java | HaloScope | 1.0000 | 0 |
| defects4j | UQ Head | 1.0000 | 0 |
| defects4j | SAPLMA | 1.0000 | 0 |
| defects4j | Lookback Lens | 1.0000 | 0 |
| defects4j | ICR Probe | 1.0000 | 0 |
| defects4j | HaloScope | 1.0000 | 0 |

## Final-epoch probe training

| Benchmark | Workflow | Estimator | Epoch | Training loss | Validation loss | Validation token PR-AUC | Validation token ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | UQ Head | 10 | 0.5797 | 0.4584 | 0.2598 | 0.7151 |
| mbpp | Review | SAPLMA | 3 | 0.1827 | 0.2938 | 0.4994 | 0.9042 |
| mbpp | Review | ICR Probe | 15 | 0.5757 | 0.4835 | 0.1931 | 0.4757 |
| mbpp | Selection | UQ Head | 10 | 0.5797 | 0.4584 | 0.2598 | 0.7151 |
| mbpp | Selection | SAPLMA | 3 | 0.1827 | 0.2938 | 0.4994 | 0.9042 |
| mbpp | Selection | ICR Probe | 15 | 0.5757 | 0.4835 | 0.1931 | 0.4757 |
| humaneval | Review | UQ Head | 10 | 0.3228 | 0.3900 | 0.2796 | 0.7341 |
| humaneval | Review | SAPLMA | 3 | 0.2007 | 0.3004 | 0.3641 | 0.8289 |
| humaneval | Review | ICR Probe | 15 | 0.3204 | 0.3881 | 0.1677 | 0.5639 |
| humaneval | Selection | UQ Head | 10 | 0.3228 | 0.3900 | 0.2796 | 0.7341 |
| humaneval | Selection | SAPLMA | 3 | 0.2007 | 0.3004 | 0.3641 | 0.8289 |
| humaneval | Selection | ICR Probe | 15 | 0.3204 | 0.3881 | 0.1677 | 0.5639 |
| humaneval_java | Review | UQ Head | 10 | 0.3265 | 0.3501 | 0.1620 | 0.6521 |
| humaneval_java | Review | SAPLMA | 3 | 0.2733 | 0.3494 | 0.1316 | 0.6064 |
| humaneval_java | Review | ICR Probe | 15 | 0.3385 | 0.3699 | 0.1067 | 0.4827 |
| humaneval_java | Selection | UQ Head | 10 | 0.3265 | 0.3501 | 0.1620 | 0.6521 |
| humaneval_java | Selection | SAPLMA | 3 | 0.2733 | 0.3494 | 0.1316 | 0.6064 |
| humaneval_java | Selection | ICR Probe | 15 | 0.3385 | 0.3699 | 0.1067 | 0.4827 |
| defects4j | Review | UQ Head | 10 | 0.6596 | 0.6477 | 0.6045 | 0.7497 |
| defects4j | Review | SAPLMA | 3 | 0.2277 | 0.8351 | 0.5642 | 0.7335 |
| defects4j | Review | ICR Probe | 15 | 0.6843 | 0.6735 | 0.5053 | 0.6313 |
| defects4j | Selection | UQ Head | 10 | 0.6596 | 0.6477 | 0.6045 | 0.7497 |
| defects4j | Selection | SAPLMA | 3 | 0.2277 | 0.8351 | 0.5642 | 0.7335 |
| defects4j | Selection | ICR Probe | 15 | 0.6843 | 0.6735 | 0.5053 | 0.6313 |

## Line-level uncertainty

A positive label marks an emitted line that differs from the canonical solution. PR-AUC requires both classes. F1 uses an archived validation threshold. Delta is the mean paired change in maximum code-token uncertainty, guided minus direct. Python passes use archived assertions.

| Benchmark | Workflow | Estimator | Condition | PR-AUC | F1 | Delta | Lines | Positive lines | Paired tasks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | UQ Head | Direct model | 0.9799 | 0.6667 | 0.0000 | 12 | 10 | 2 |
| mbpp | Review | UQ Head | Guided | 1.0000 | 0.5000 | 0.0030 | 5 | 3 | 2 |
| mbpp | Review | SAPLMA | Direct model | 0.9681 | 0.0000 | 0.0000 | 12 | 10 | 2 |
| mbpp | Review | SAPLMA | Guided | 1.0000 | 0.0000 | 0.2310 | 5 | 3 | 2 |
| mbpp | Review | Lookback Lens | Direct model | 0.8905 | 0.1818 | 0.0000 | 12 | 10 | 2 |
| mbpp | Review | Lookback Lens | Guided | 0.7639 | 0.5000 | 0.1668 | 5 | 3 | 2 |
| mbpp | Review | ICR Probe | Direct model | 0.7535 | 0.0000 | 0.0000 | 12 | 10 | 2 |
| mbpp | Review | ICR Probe | Guided | 0.8500 | 0.8000 | 0.0082 | 5 | 3 | 2 |
| mbpp | Review | HaloScope | Direct model | 0.6377 | 0.7368 | 0.0000 | 12 | 10 | 2 |
| mbpp | Review | HaloScope | Guided | 0.4056 | 0.7500 | -0.0000 | 5 | 3 | 2 |
| mbpp | Selection | UQ Head | Direct model | 0.9799 | 0.6667 | 0.0000 | 12 | 10 | 2 |
| mbpp | Selection | UQ Head | Guided | 1.0000 | 0.6667 | 0.0013 | 4 | 2 | 2 |
| mbpp | Selection | SAPLMA | Direct model | 0.9681 | 0.0000 | 0.0000 | 12 | 10 | 2 |
| mbpp | Selection | SAPLMA | Guided | 1.0000 | 0.6667 | 0.5613 | 4 | 2 | 2 |
| mbpp | Selection | Lookback Lens | Direct model | 0.8905 | 0.1818 | 0.0000 | 12 | 10 | 2 |
| mbpp | Selection | Lookback Lens | Guided | 1.0000 | 0.6667 | 0.2574 | 4 | 2 | 2 |
| mbpp | Selection | ICR Probe | Direct model | 0.7535 | 0.0000 | 0.0000 | 12 | 10 | 2 |
| mbpp | Selection | ICR Probe | Guided | 0.7083 | 0.6667 | 0.0026 | 4 | 2 | 2 |
| mbpp | Selection | HaloScope | Direct model | 0.6377 | 0.7368 | 0.0000 | 12 | 10 | 2 |
| mbpp | Selection | HaloScope | Guided | 0.3333 | 0.6667 | 0.0000 | 4 | 2 | 2 |
| humaneval | Review | UQ Head | Direct model | 0.9129 | 0.0000 | 0.0000 | 26 | 21 | 2 |
| humaneval | Review | UQ Head | Guided | 0.8023 | 0.0000 | -0.0056 | 36 | 29 | 2 |
| humaneval | Review | SAPLMA | Direct model | 0.8196 | 0.0909 | 0.0000 | 26 | 21 | 2 |
| humaneval | Review | SAPLMA | Guided | 0.6804 | 0.0000 | -0.1775 | 36 | 29 | 2 |
| humaneval | Review | Lookback Lens | Direct model | 0.8614 | 0.5161 | 0.0000 | 26 | 21 | 2 |
| humaneval | Review | Lookback Lens | Guided | 0.8666 | 0.8214 | -0.1447 | 36 | 29 | 2 |
| humaneval | Review | ICR Probe | Direct model | 0.7521 | 0.2400 | 0.0000 | 26 | 21 | 2 |
| humaneval | Review | ICR Probe | Guided | 0.7424 | 0.5532 | -0.0103 | 36 | 29 | 2 |
| humaneval | Review | HaloScope | Direct model | 0.7878 | 0.8372 | 0.0000 | 26 | 21 | 2 |
| humaneval | Review | HaloScope | Guided | 0.7795 | 0.9091 | -0.3872 | 37 | 30 | 2 |
| humaneval | Selection | UQ Head | Direct model | 0.9129 | 0.0000 | 0.0000 | 26 | 21 | 2 |
| humaneval | Selection | UQ Head | Guided | 0.8307 | 0.0000 | -0.0065 | 53 | 42 | 2 |
| humaneval | Selection | SAPLMA | Direct model | 0.8196 | 0.0909 | 0.0000 | 26 | 21 | 2 |
| humaneval | Selection | SAPLMA | Guided | 0.7584 | 0.0465 | 0.0027 | 53 | 42 | 2 |
| humaneval | Selection | Lookback Lens | Direct model | 0.8614 | 0.5161 | 0.0000 | 26 | 21 | 2 |
| humaneval | Selection | Lookback Lens | Guided | 0.8684 | 0.7297 | 0.2907 | 53 | 42 | 2 |
| humaneval | Selection | ICR Probe | Direct model | 0.7521 | 0.2400 | 0.0000 | 26 | 21 | 2 |
| humaneval | Selection | ICR Probe | Guided | 0.7812 | 0.5000 | -0.0002 | 53 | 42 | 2 |
| humaneval | Selection | HaloScope | Direct model | 0.7878 | 0.8372 | 0.0000 | 26 | 21 | 2 |
| humaneval | Selection | HaloScope | Guided | 0.7799 | 0.8696 | -0.3922 | 53 | 42 | 2 |
| humaneval_java | Review | UQ Head | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 |
| humaneval_java | Review | UQ Head | Guided | — | 0.6667 | -0.0031 | 2 | 2 | 2 |
| humaneval_java | Review | SAPLMA | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 |
| humaneval_java | Review | SAPLMA | Guided | — | 1.0000 | 0.1107 | 2 | 2 | 2 |
| humaneval_java | Review | Lookback Lens | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 |
| humaneval_java | Review | Lookback Lens | Guided | — | 0.6667 | -0.1104 | 2 | 2 | 2 |
| humaneval_java | Review | ICR Probe | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 |
| humaneval_java | Review | ICR Probe | Guided | — | 1.0000 | -0.0010 | 2 | 2 | 2 |
| humaneval_java | Review | HaloScope | Direct model | — | 0.5000 | 0.0000 | 3 | 3 | 2 |
| humaneval_java | Review | HaloScope | Guided | — | 0.6667 | 0.3668 | 2 | 2 | 2 |
| humaneval_java | Selection | UQ Head | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 |
| humaneval_java | Selection | UQ Head | Guided | — | 0.6667 | -0.0004 | 2 | 2 | 2 |
| humaneval_java | Selection | SAPLMA | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 |
| humaneval_java | Selection | SAPLMA | Guided | — | 0.6667 | 0.0159 | 2 | 2 | 2 |
| humaneval_java | Selection | Lookback Lens | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 |
| humaneval_java | Selection | Lookback Lens | Guided | — | 0.0000 | -0.1487 | 2 | 2 | 2 |
| humaneval_java | Selection | ICR Probe | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 |
| humaneval_java | Selection | ICR Probe | Guided | — | 1.0000 | -0.0044 | 2 | 2 | 2 |
| humaneval_java | Selection | HaloScope | Direct model | — | 0.5000 | 0.0000 | 3 | 3 | 2 |
| humaneval_java | Selection | HaloScope | Guided | — | 0.0000 | -0.1297 | 2 | 2 | 2 |
| defects4j | Review | UQ Head | Direct model | 0.8071 | 0.7407 | 0.0000 | 17 | 15 | 2 |
| defects4j | Review | UQ Head | Guided | 0.2500 | 0.0000 | -0.0216 | 3 | 1 | 2 |
| defects4j | Review | SAPLMA | Direct model | 0.8815 | 0.8276 | 0.0000 | 17 | 15 | 2 |
| defects4j | Review | SAPLMA | Guided | 1.0000 | 0.6667 | -0.2504 | 3 | 1 | 2 |
| defects4j | Review | Lookback Lens | Direct model | 0.9124 | 0.7857 | 0.0000 | 17 | 15 | 2 |
| defects4j | Review | Lookback Lens | Guided | 1.0000 | 0.0000 | -0.3907 | 3 | 1 | 2 |
| defects4j | Review | ICR Probe | Direct model | 0.7786 | 0.8276 | 0.0000 | 17 | 15 | 2 |
| defects4j | Review | ICR Probe | Guided | 1.0000 | 1.0000 | -0.0098 | 3 | 1 | 2 |
| defects4j | Review | HaloScope | Direct model | 0.9833 | 0.9375 | 0.0000 | 17 | 15 | 2 |
| defects4j | Review | HaloScope | Guided | 0.5139 | 0.8571 | -0.9916 | 4 | 3 | 2 |
| defects4j | Selection | UQ Head | Direct model | 0.8071 | 0.7407 | 0.0000 | 17 | 15 | 2 |
| defects4j | Selection | UQ Head | Guided | 0.2500 | 0.0000 | -0.0216 | 3 | 1 | 2 |
| defects4j | Selection | SAPLMA | Direct model | 0.8815 | 0.8276 | 0.0000 | 17 | 15 | 2 |
| defects4j | Selection | SAPLMA | Guided | 1.0000 | 0.6667 | -0.2504 | 3 | 1 | 2 |
| defects4j | Selection | Lookback Lens | Direct model | 0.9124 | 0.7857 | 0.0000 | 17 | 15 | 2 |
| defects4j | Selection | Lookback Lens | Guided | 1.0000 | 0.0000 | -0.3907 | 3 | 1 | 2 |
| defects4j | Selection | ICR Probe | Direct model | 0.7786 | 0.8276 | 0.0000 | 17 | 15 | 2 |
| defects4j | Selection | ICR Probe | Guided | 1.0000 | 1.0000 | -0.0098 | 3 | 1 | 2 |
| defects4j | Selection | HaloScope | Direct model | 0.9833 | 0.9375 | 0.0000 | 17 | 15 | 2 |
| defects4j | Selection | HaloScope | Guided | 0.1667 | 0.5000 | -0.5053 | 3 | 1 | 2 |

## Held-out tasks

| Benchmark | Workflow | Task IDs |
| --- | --- | --- |
| mbpp | Review | 569, 391 |
| mbpp | Selection | 569, 391 |
| humaneval | Review | 129, 127 |
| humaneval | Selection | 129, 127 |
| humaneval_java | Review | 114, 36 |
| humaneval_java | Selection | 114, 36 |
| defects4j | Review | Closure_52, Compress_30 |
| defects4j | Selection | Closure_52, Compress_30 |

Per-task results are in `E:\UGAR-models\all-methods-2026-11-29\qwen2.5-coder-1.5b-instruct`.
