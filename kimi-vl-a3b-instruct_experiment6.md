# kimi-vl-a3b-instruct experiment 6

Checkpoint revision `398eede0903cd983a2bfa0cc634e9ac1d843f375`. Inference used Original Kimi text decoder with BF16 computation, NF4 GPU decoder weights, and BF16 experts in system RAM. [Checkpoint](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct)

The run uses MBPP, HumanEval, HumanEval-Java, and Defects4J with 2 held-out tasks, up to 24 training examples, and up to 12 validation examples per benchmark. Direct generation uses a 128-token limit. Line-guided review includes an unassisted review control. Both review and selection start from an archived draft. Selection requests up to three candidates in a single call with a 384-token limit.

Each benchmark fits fresh UQ Head, SAPLMA, Lookback Lens, ICR Probe, and HaloScope estimators. Epoch-trained probes use their defaults of 10, 3, and 15 epochs for UQ Head, SAPLMA, and ICR Probe.

Completed benchmark configurations 8 of 8. Timing totals 1692 seconds of benchmark work.

## Functional results

| Benchmark | Workflow | Condition | Tasks | Python passes | Mean similarity | Exact matches | Accepted replies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | Direct model | 2 | 1/2 | 0.7543 | 0 | — |
| mbpp | Review | Archived draft | 2 | 0/2 | 0.5357 | 0 | — |
| mbpp | Review | Plain review | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Review | UQ Head | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Review | SAPLMA | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Review | Lookback Lens | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Review | ICR Probe | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Review | HaloScope | 2 | 1/2 | 0.7167 | 0 | 1 |
| mbpp | Selection | Direct model | 2 | 1/2 | 0.7543 | 0 | — |
| mbpp | Selection | UQ Head | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Selection | SAPLMA | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Selection | Lookback Lens | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Selection | ICR Probe | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Selection | HaloScope | 2 | 1/2 | 0.7167 | 0 | 2 |
| humaneval | Review | Direct model | 2 | 0/2 | 0.4566 | 0 | — |
| humaneval | Review | Archived draft | 2 | 0/2 | 0.1790 | 0 | — |
| humaneval | Review | Plain review | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | UQ Head | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | SAPLMA | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | Lookback Lens | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | ICR Probe | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | HaloScope | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Selection | Direct model | 2 | 0/2 | 0.4566 | 0 | — |
| humaneval | Selection | UQ Head | 2 | 1/2 | 0.5268 | 0 | 2 |
| humaneval | Selection | SAPLMA | 2 | 1/2 | 0.5268 | 0 | 2 |
| humaneval | Selection | Lookback Lens | 2 | 1/2 | 0.5268 | 0 | 2 |
| humaneval | Selection | ICR Probe | 2 | 1/2 | 0.5268 | 0 | 2 |
| humaneval | Selection | HaloScope | 2 | 1/2 | 0.5268 | 0 | 2 |
| humaneval_java | Review | Direct model | 2 | — | 0.4204 | 0 | — |
| humaneval_java | Review | Archived draft | 2 | — | 0.3631 | 0 | — |
| humaneval_java | Review | Plain review | 2 | — | 0.3631 | 0 | 2 |
| humaneval_java | Review | UQ Head | 2 | — | 0.3631 | 0 | 2 |
| humaneval_java | Review | SAPLMA | 2 | — | 0.3631 | 0 | 2 |
| humaneval_java | Review | Lookback Lens | 2 | — | 0.3631 | 0 | 2 |
| humaneval_java | Review | ICR Probe | 2 | — | 0.3631 | 0 | 2 |
| humaneval_java | Review | HaloScope | 2 | — | 0.3631 | 0 | 2 |
| humaneval_java | Selection | Direct model | 2 | — | 0.4204 | 0 | — |
| humaneval_java | Selection | UQ Head | 2 | — | 0.6374 | 0 | 2 |
| humaneval_java | Selection | SAPLMA | 2 | — | 0.5886 | 0 | 2 |
| humaneval_java | Selection | Lookback Lens | 2 | — | 0.5628 | 0 | 2 |
| humaneval_java | Selection | ICR Probe | 2 | — | 0.5628 | 0 | 2 |
| humaneval_java | Selection | HaloScope | 2 | — | 0.5886 | 0 | 2 |
| defects4j | Review | Direct model | 2 | — | 0.1451 | 0 | — |
| defects4j | Review | Archived draft | 2 | — | 0.3633 | 0 | — |
| defects4j | Review | Plain review | 2 | — | 0.4962 | 0 | 2 |
| defects4j | Review | UQ Head | 2 | — | 0.4962 | 0 | 1 |
| defects4j | Review | SAPLMA | 2 | — | 0.4962 | 0 | 2 |
| defects4j | Review | Lookback Lens | 2 | — | 0.4962 | 0 | 1 |
| defects4j | Review | ICR Probe | 2 | — | 0.4962 | 0 | 1 |
| defects4j | Review | HaloScope | 2 | — | 0.3298 | 0 | 2 |
| defects4j | Selection | Direct model | 2 | — | 0.1451 | 0 | — |
| defects4j | Selection | UQ Head | 2 | — | 0.3633 | 0 | 2 |
| defects4j | Selection | SAPLMA | 2 | — | 0.3633 | 0 | 2 |
| defects4j | Selection | Lookback Lens | 2 | — | 0.4962 | 0 | 2 |
| defects4j | Selection | ICR Probe | 2 | — | 0.4962 | 0 | 2 |
| defects4j | Selection | HaloScope | 2 | — | 0.3633 | 0 | 2 |

## Candidate coverage

| Benchmark | Estimator | Mean valid candidates | Tasks with multiple candidates |
| --- | --- | --- | --- |
| mbpp | UQ Head | 1.0000 | 0 |
| mbpp | SAPLMA | 1.0000 | 0 |
| mbpp | Lookback Lens | 1.0000 | 0 |
| mbpp | ICR Probe | 1.0000 | 0 |
| mbpp | HaloScope | 1.0000 | 0 |
| humaneval | UQ Head | 1.0000 | 0 |
| humaneval | SAPLMA | 1.0000 | 0 |
| humaneval | Lookback Lens | 1.0000 | 0 |
| humaneval | ICR Probe | 1.0000 | 0 |
| humaneval | HaloScope | 1.0000 | 0 |
| humaneval_java | UQ Head | 2.0000 | 1 |
| humaneval_java | SAPLMA | 2.0000 | 1 |
| humaneval_java | Lookback Lens | 2.0000 | 1 |
| humaneval_java | ICR Probe | 2.0000 | 1 |
| humaneval_java | HaloScope | 2.0000 | 1 |
| defects4j | UQ Head | 1.5000 | 1 |
| defects4j | SAPLMA | 1.5000 | 1 |
| defects4j | Lookback Lens | 1.5000 | 1 |
| defects4j | ICR Probe | 1.5000 | 1 |
| defects4j | HaloScope | 1.5000 | 1 |

## Final-epoch probe training

| Benchmark | Workflow | Estimator | Epoch | Training loss | Validation loss | Validation token PR-AUC | Validation token ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | UQ Head | 10 | 0.5878 | 0.4807 | 0.2776 | 0.7391 |
| mbpp | Review | SAPLMA | 3 | 0.3051 | 0.2629 | 0.6198 | 0.9250 |
| mbpp | Review | ICR Probe | 15 | 0.5856 | 0.4903 | 0.1675 | 0.4742 |
| mbpp | Selection | UQ Head | 10 | 0.5878 | 0.4807 | 0.2776 | 0.7391 |
| mbpp | Selection | SAPLMA | 3 | 0.3051 | 0.2629 | 0.6198 | 0.9250 |
| mbpp | Selection | ICR Probe | 15 | 0.5856 | 0.4903 | 0.1675 | 0.4742 |
| humaneval | Review | UQ Head | 10 | 0.3252 | 0.3849 | 0.1253 | 0.5429 |
| humaneval | Review | SAPLMA | 3 | 0.2652 | 0.3097 | 0.5318 | 0.8771 |
| humaneval | Review | ICR Probe | 15 | 0.3250 | 0.3834 | 0.2173 | 0.5935 |
| humaneval | Selection | UQ Head | 10 | 0.3252 | 0.3849 | 0.1253 | 0.5429 |
| humaneval | Selection | SAPLMA | 3 | 0.2652 | 0.3097 | 0.5318 | 0.8771 |
| humaneval | Selection | ICR Probe | 15 | 0.3250 | 0.3834 | 0.2173 | 0.5935 |
| humaneval_java | Review | UQ Head | 10 | 0.3363 | 0.3572 | 0.2983 | 0.7755 |
| humaneval_java | Review | SAPLMA | 3 | 0.3305 | 0.3642 | 0.1332 | 0.5796 |
| humaneval_java | Review | ICR Probe | 15 | 0.3374 | 0.3580 | 0.1424 | 0.5356 |
| humaneval_java | Selection | UQ Head | 10 | 0.3363 | 0.3572 | 0.2983 | 0.7755 |
| humaneval_java | Selection | SAPLMA | 3 | 0.3305 | 0.3642 | 0.1332 | 0.5796 |
| humaneval_java | Selection | ICR Probe | 15 | 0.3374 | 0.3580 | 0.1424 | 0.5356 |
| defects4j | Review | UQ Head | 10 | 0.6684 | 0.6624 | 0.4308 | 0.5918 |
| defects4j | Review | SAPLMA | 3 | 0.2975 | 1.0367 | 0.5783 | 0.7020 |
| defects4j | Review | ICR Probe | 15 | 0.6916 | 0.6856 | 0.4061 | 0.5147 |
| defects4j | Selection | UQ Head | 10 | 0.6684 | 0.6624 | 0.4308 | 0.5918 |
| defects4j | Selection | SAPLMA | 3 | 0.2975 | 1.0367 | 0.5783 | 0.7020 |
| defects4j | Selection | ICR Probe | 15 | 0.6916 | 0.6856 | 0.4061 | 0.5147 |

## Line-level uncertainty

A positive label marks an emitted line that differs from the canonical solution. PR-AUC requires both classes. F1 uses an archived validation threshold. Delta is the mean paired change in maximum code-token uncertainty, guided minus direct. Python passes use archived assertions.

| Benchmark | Workflow | Estimator | Condition | PR-AUC | F1 | Delta | Lines | Positive lines | Paired tasks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | UQ Head | Direct model | 0.9742 | 0.8000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Review | UQ Head | Guided | 1.0000 | 1.0000 | -0.0001 | 4 | 2 | 2 |
| mbpp | Review | SAPLMA | Direct model | 0.8663 | 0.0000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Review | SAPLMA | Guided | 0.7917 | 0.0000 | 0.1059 | 4 | 2 | 2 |
| mbpp | Review | Lookback Lens | Direct model | 0.9742 | 0.0000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Review | Lookback Lens | Guided | 1.0000 | 0.0000 | -0.0057 | 4 | 2 | 2 |
| mbpp | Review | ICR Probe | Direct model | 0.6982 | 0.4444 | 0.0000 | 8 | 6 | 2 |
| mbpp | Review | ICR Probe | Guided | 0.7083 | 0.5000 | 0.0018 | 4 | 2 | 2 |
| mbpp | Review | HaloScope | Direct model | 0.5315 | 0.4000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Review | HaloScope | Guided | 0.2917 | 0.6667 | -0.0001 | 4 | 2 | 2 |
| mbpp | Selection | UQ Head | Direct model | 0.9742 | 0.8000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Selection | UQ Head | Guided | 1.0000 | 1.0000 | -0.0001 | 4 | 2 | 2 |
| mbpp | Selection | SAPLMA | Direct model | 0.8663 | 0.0000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Selection | SAPLMA | Guided | 0.7917 | 0.0000 | 0.1059 | 4 | 2 | 2 |
| mbpp | Selection | Lookback Lens | Direct model | 0.9742 | 0.0000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Selection | Lookback Lens | Guided | 1.0000 | 0.0000 | -0.0057 | 4 | 2 | 2 |
| mbpp | Selection | ICR Probe | Direct model | 0.6982 | 0.4444 | 0.0000 | 8 | 6 | 2 |
| mbpp | Selection | ICR Probe | Guided | 0.7083 | 0.5000 | 0.0018 | 4 | 2 | 2 |
| mbpp | Selection | HaloScope | Direct model | 0.5315 | 0.4000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Selection | HaloScope | Guided | 0.2917 | 0.6667 | 0.0000 | 4 | 2 | 2 |
| humaneval | Review | UQ Head | Direct model | 0.7810 | 0.7317 | 0.0000 | 29 | 20 | 2 |
| humaneval | Review | UQ Head | Guided | 0.8759 | 0.9032 | -0.0017 | 37 | 30 | 2 |
| humaneval | Review | SAPLMA | Direct model | 0.8407 | 0.0000 | 0.0000 | 29 | 20 | 2 |
| humaneval | Review | SAPLMA | Guided | 0.7640 | 0.0000 | 0.0024 | 37 | 30 | 2 |
| humaneval | Review | Lookback Lens | Direct model | 0.7831 | 0.2609 | 0.0000 | 29 | 20 | 2 |
| humaneval | Review | Lookback Lens | Guided | 0.9196 | 0.5366 | -0.1571 | 37 | 30 | 2 |
| humaneval | Review | ICR Probe | Direct model | 0.7148 | 0.3200 | 0.0000 | 29 | 20 | 2 |
| humaneval | Review | ICR Probe | Guided | 0.8172 | 0.8667 | -0.0009 | 37 | 30 | 2 |
| humaneval | Review | HaloScope | Direct model | 0.7073 | 0.5294 | 0.0000 | 29 | 20 | 2 |
| humaneval | Review | HaloScope | Guided | 0.8108 | 0.9000 | -0.2140 | 37 | 30 | 2 |
| humaneval | Selection | UQ Head | Direct model | 0.7810 | 0.7317 | 0.0000 | 29 | 20 | 2 |
| humaneval | Selection | UQ Head | Guided | 0.7109 | 0.7368 | 0.0000 | 52 | 34 | 2 |
| humaneval | Selection | SAPLMA | Direct model | 0.8407 | 0.0000 | 0.0000 | 29 | 20 | 2 |
| humaneval | Selection | SAPLMA | Guided | 0.7971 | 0.0000 | -0.0405 | 52 | 34 | 2 |
| humaneval | Selection | Lookback Lens | Direct model | 0.7831 | 0.2609 | 0.0000 | 29 | 20 | 2 |
| humaneval | Selection | Lookback Lens | Guided | 0.7283 | 0.2564 | -0.0631 | 52 | 34 | 2 |
| humaneval | Selection | ICR Probe | Direct model | 0.7148 | 0.3200 | 0.0000 | 29 | 20 | 2 |
| humaneval | Selection | ICR Probe | Guided | 0.8107 | 0.4000 | 0.0006 | 52 | 34 | 2 |
| humaneval | Selection | HaloScope | Direct model | 0.7073 | 0.5294 | 0.0000 | 29 | 20 | 2 |
| humaneval | Selection | HaloScope | Guided | 0.6065 | 0.6377 | -0.2216 | 52 | 34 | 2 |
| humaneval_java | Review | UQ Head | Direct model | — | 0.5000 | 0.0000 | 18 | 18 | 2 |
| humaneval_java | Review | UQ Head | Guided | — | 0.6667 | -0.0030 | 2 | 2 | 2 |
| humaneval_java | Review | SAPLMA | Direct model | — | 0.8387 | 0.0000 | 18 | 18 | 2 |
| humaneval_java | Review | SAPLMA | Guided | — | 1.0000 | -0.0112 | 2 | 2 | 2 |
| humaneval_java | Review | Lookback Lens | Direct model | — | 0.7143 | 0.0000 | 18 | 18 | 2 |
| humaneval_java | Review | Lookback Lens | Guided | — | 0.6667 | -0.1437 | 2 | 2 | 2 |
| humaneval_java | Review | ICR Probe | Direct model | — | 0.3636 | 0.0000 | 18 | 18 | 2 |
| humaneval_java | Review | ICR Probe | Guided | — | 1.0000 | -0.0001 | 2 | 2 | 2 |
| humaneval_java | Review | HaloScope | Direct model | — | 0.2857 | 0.0000 | 18 | 18 | 2 |
| humaneval_java | Review | HaloScope | Guided | — | 1.0000 | -0.0025 | 2 | 2 | 2 |
| humaneval_java | Selection | UQ Head | Direct model | — | 0.5000 | 0.0000 | 18 | 18 | 2 |
| humaneval_java | Selection | UQ Head | Guided | — | 0.5000 | -0.0029 | 3 | 3 | 2 |
| humaneval_java | Selection | SAPLMA | Direct model | — | 0.8387 | 0.0000 | 18 | 18 | 2 |
| humaneval_java | Selection | SAPLMA | Guided | — | 1.0000 | -0.0100 | 3 | 3 | 2 |
| humaneval_java | Selection | Lookback Lens | Direct model | — | 0.7143 | 0.0000 | 18 | 18 | 2 |
| humaneval_java | Selection | Lookback Lens | Guided | — | 0.5000 | -0.2404 | 3 | 3 | 2 |
| humaneval_java | Selection | ICR Probe | Direct model | — | 0.3636 | 0.0000 | 18 | 18 | 2 |
| humaneval_java | Selection | ICR Probe | Guided | — | 0.5000 | -0.0024 | 3 | 3 | 2 |
| humaneval_java | Selection | HaloScope | Direct model | — | 0.2857 | 0.0000 | 18 | 18 | 2 |
| humaneval_java | Selection | HaloScope | Guided | — | 0.8000 | -0.0054 | 3 | 3 | 2 |
| defects4j | Review | UQ Head | Direct model | 0.8031 | 0.9048 | 0.0000 | 23 | 21 | 2 |
| defects4j | Review | UQ Head | Guided | 0.7639 | 0.0000 | -0.0524 | 4 | 3 | 2 |
| defects4j | Review | SAPLMA | Direct model | 0.9415 | 0.9048 | 0.0000 | 23 | 21 | 2 |
| defects4j | Review | SAPLMA | Guided | 1.0000 | 1.0000 | -0.4623 | 4 | 3 | 2 |
| defects4j | Review | Lookback Lens | Direct model | 0.9199 | 0.8500 | 0.0000 | 23 | 21 | 2 |
| defects4j | Review | Lookback Lens | Guided | 1.0000 | 0.8000 | -0.2423 | 4 | 3 | 2 |
| defects4j | Review | ICR Probe | Direct model | 0.9731 | 0.8718 | 0.0000 | 23 | 21 | 2 |
| defects4j | Review | ICR Probe | Guided | 1.0000 | 0.8000 | -0.0050 | 4 | 3 | 2 |
| defects4j | Review | HaloScope | Direct model | 0.9648 | 0.9048 | 0.0000 | 23 | 21 | 2 |
| defects4j | Review | HaloScope | Guided | 0.7904 | 0.8800 | -0.3364 | 14 | 12 | 2 |
| defects4j | Selection | UQ Head | Direct model | 0.8031 | 0.9048 | 0.0000 | 23 | 21 | 2 |
| defects4j | Selection | UQ Head | Guided | 0.5139 | 0.0000 | -0.0633 | 4 | 3 | 2 |
| defects4j | Selection | SAPLMA | Direct model | 0.9415 | 0.9048 | 0.0000 | 23 | 21 | 2 |
| defects4j | Selection | SAPLMA | Guided | 1.0000 | 1.0000 | -0.5319 | 4 | 3 | 2 |
| defects4j | Selection | Lookback Lens | Direct model | 0.9199 | 0.8500 | 0.0000 | 23 | 21 | 2 |
| defects4j | Selection | Lookback Lens | Guided | 1.0000 | 0.8000 | -0.2480 | 4 | 3 | 2 |
| defects4j | Selection | ICR Probe | Direct model | 0.9731 | 0.8718 | 0.0000 | 23 | 21 | 2 |
| defects4j | Selection | ICR Probe | Guided | 1.0000 | 0.8000 | -0.0050 | 4 | 3 | 2 |
| defects4j | Selection | HaloScope | Direct model | 0.9648 | 0.9048 | 0.0000 | 23 | 21 | 2 |
| defects4j | Selection | HaloScope | Guided | 0.7639 | 0.8571 | -0.7784 | 4 | 3 | 2 |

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

Per-task results are in `E:\UGAR-models\all-methods-2026-11-29\kimi-vl-a3b-instruct`.
