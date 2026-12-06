# llama-3.2-1b-instruct experiment 6

Checkpoint revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`. Inference used float16. [Checkpoint](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct)

The run uses MBPP, HumanEval, HumanEval-Java, and Defects4J with 2 held-out tasks, up to 24 training examples, and up to 12 validation examples per benchmark. Direct generation uses a 128-token limit. Line-guided review includes an unassisted review control. Both review and selection start from an archived draft. Selection requests up to three candidates in a single call with a 384-token limit.

Each benchmark fits fresh UQ Head, SAPLMA, Lookback Lens, ICR Probe, and HaloScope estimators. Epoch-trained probes use their defaults of 10, 3, and 15 epochs for UQ Head, SAPLMA, and ICR Probe.

Completed benchmark configurations 8 of 8. Timing totals 286 seconds of benchmark work.

## Functional results

| Benchmark | Workflow | Condition | Tasks | Python passes | Mean similarity | Exact matches | Accepted replies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | Direct model | 2 | 0/2 | 0.6735 | 0 | — |
| mbpp | Review | Archived draft | 2 | 0/2 | 0.5357 | 0 | — |
| mbpp | Review | Plain review | 2 | 1/2 | 0.6968 | 0 | 1 |
| mbpp | Review | UQ Head | 2 | 0/2 | 0.5551 | 0 | 1 |
| mbpp | Review | SAPLMA | 2 | 0/2 | 0.5551 | 0 | 1 |
| mbpp | Review | Lookback Lens | 2 | 0/2 | 0.5551 | 0 | 1 |
| mbpp | Review | ICR Probe | 2 | 0/2 | 0.5551 | 0 | 1 |
| mbpp | Review | HaloScope | 2 | 1/2 | 0.4914 | 0 | 1 |
| mbpp | Selection | Direct model | 2 | 0/2 | 0.6735 | 0 | — |
| mbpp | Selection | UQ Head | 2 | 0/2 | 0.1934 | 0 | 2 |
| mbpp | Selection | SAPLMA | 2 | 0/2 | 0.1934 | 0 | 2 |
| mbpp | Selection | Lookback Lens | 2 | 0/2 | 0.1934 | 0 | 2 |
| mbpp | Selection | ICR Probe | 2 | 0/2 | 0.1934 | 0 | 2 |
| mbpp | Selection | HaloScope | 2 | 0/2 | 0.1934 | 0 | 2 |
| humaneval | Review | Direct model | 2 | 0/2 | 0.1792 | 0 | — |
| humaneval | Review | Archived draft | 2 | 0/2 | 0.1790 | 0 | — |
| humaneval | Review | Plain review | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | UQ Head | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | SAPLMA | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | Lookback Lens | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | ICR Probe | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | HaloScope | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Selection | Direct model | 2 | 0/2 | 0.1792 | 0 | — |
| humaneval | Selection | UQ Head | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Selection | SAPLMA | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Selection | Lookback Lens | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Selection | ICR Probe | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Selection | HaloScope | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval_java | Review | Direct model | 2 | — | 0.2429 | 0 | — |
| humaneval_java | Review | Archived draft | 2 | — | 0.3631 | 0 | — |
| humaneval_java | Review | Plain review | 2 | — | 0.3631 | 0 | 1 |
| humaneval_java | Review | UQ Head | 2 | — | 0.4385 | 0 | 2 |
| humaneval_java | Review | SAPLMA | 2 | — | 0.4385 | 0 | 2 |
| humaneval_java | Review | Lookback Lens | 2 | — | 0.4385 | 0 | 2 |
| humaneval_java | Review | ICR Probe | 2 | — | 0.4385 | 0 | 2 |
| humaneval_java | Review | HaloScope | 2 | — | 0.4385 | 0 | 2 |
| humaneval_java | Selection | Direct model | 2 | — | 0.2429 | 0 | — |
| humaneval_java | Selection | UQ Head | 2 | — | 0.2009 | 0 | 2 |
| humaneval_java | Selection | SAPLMA | 2 | — | 0.2009 | 0 | 2 |
| humaneval_java | Selection | Lookback Lens | 2 | — | 0.2009 | 0 | 2 |
| humaneval_java | Selection | ICR Probe | 2 | — | 0.2009 | 0 | 2 |
| humaneval_java | Selection | HaloScope | 2 | — | 0.2009 | 0 | 2 |
| defects4j | Review | Direct model | 2 | — | 0.1372 | 0 | — |
| defects4j | Review | Archived draft | 2 | — | 0.3633 | 0 | — |
| defects4j | Review | Plain review | 2 | — | 0.3652 | 0 | 1 |
| defects4j | Review | UQ Head | 2 | — | 0.3652 | 0 | 1 |
| defects4j | Review | SAPLMA | 2 | — | 0.3571 | 0 | 2 |
| defects4j | Review | Lookback Lens | 2 | — | 0.3652 | 0 | 1 |
| defects4j | Review | ICR Probe | 2 | — | 0.3652 | 0 | 1 |
| defects4j | Review | HaloScope | 2 | — | 0.3652 | 0 | 1 |
| defects4j | Selection | Direct model | 2 | — | 0.1372 | 0 | — |
| defects4j | Selection | UQ Head | 2 | — | 0.1011 | 0 | 2 |
| defects4j | Selection | SAPLMA | 2 | — | 0.1011 | 0 | 2 |
| defects4j | Selection | Lookback Lens | 2 | — | 0.1011 | 0 | 2 |
| defects4j | Selection | ICR Probe | 2 | — | 0.1011 | 0 | 2 |
| defects4j | Selection | HaloScope | 2 | — | 0.1011 | 0 | 2 |

## Candidate coverage

| Benchmark | Estimator | Mean valid candidates | Tasks with multiple candidates |
| --- | --- | --- | --- |
| mbpp | UQ Head | 1.0000 | 0 |
| mbpp | SAPLMA | 1.0000 | 0 |
| mbpp | Lookback Lens | 1.0000 | 0 |
| mbpp | ICR Probe | 1.0000 | 0 |
| mbpp | HaloScope | 1.0000 | 0 |
| humaneval | UQ Head | 0.0000 | 0 |
| humaneval | SAPLMA | 0.0000 | 0 |
| humaneval | Lookback Lens | 0.0000 | 0 |
| humaneval | ICR Probe | 0.0000 | 0 |
| humaneval | HaloScope | 0.0000 | 0 |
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
| mbpp | Review | UQ Head | 10 | 0.5948 | 0.4536 | 0.2836 | 0.7244 |
| mbpp | Review | SAPLMA | 3 | 0.4550 | 0.3913 | 0.3683 | 0.7937 |
| mbpp | Review | ICR Probe | 15 | 0.5783 | 0.4784 | 0.1737 | 0.4547 |
| mbpp | Selection | UQ Head | 10 | 0.5948 | 0.4536 | 0.2836 | 0.7244 |
| mbpp | Selection | SAPLMA | 3 | 0.4550 | 0.3913 | 0.3683 | 0.7937 |
| mbpp | Selection | ICR Probe | 15 | 0.5783 | 0.4784 | 0.1737 | 0.4547 |
| humaneval | Review | UQ Head | 10 | 0.3181 | 0.3910 | 0.1093 | 0.4747 |
| humaneval | Review | SAPLMA | 3 | 0.3355 | 0.4032 | 0.2345 | 0.7255 |
| humaneval | Review | ICR Probe | 15 | 0.3211 | 0.3853 | 0.1354 | 0.4468 |
| humaneval | Selection | UQ Head | 10 | 0.3181 | 0.3910 | 0.1093 | 0.4747 |
| humaneval | Selection | SAPLMA | 3 | 0.3355 | 0.4032 | 0.2345 | 0.7255 |
| humaneval | Selection | ICR Probe | 15 | 0.3211 | 0.3853 | 0.1354 | 0.4468 |
| humaneval_java | Review | UQ Head | 10 | 0.3281 | 0.3532 | 0.1814 | 0.7194 |
| humaneval_java | Review | SAPLMA | 3 | 0.3474 | 0.3990 | 0.1050 | 0.5051 |
| humaneval_java | Review | ICR Probe | 15 | 0.3305 | 0.3536 | 0.1403 | 0.6289 |
| humaneval_java | Selection | UQ Head | 10 | 0.3281 | 0.3532 | 0.1814 | 0.7194 |
| humaneval_java | Selection | SAPLMA | 3 | 0.3474 | 0.3990 | 0.1050 | 0.5051 |
| humaneval_java | Selection | ICR Probe | 15 | 0.3305 | 0.3536 | 0.1403 | 0.6289 |
| defects4j | Review | UQ Head | 10 | 0.5704 | 0.6462 | 0.5052 | 0.6625 |
| defects4j | Review | SAPLMA | 3 | 0.5133 | 0.5831 | 0.5591 | 0.7236 |
| defects4j | Review | ICR Probe | 15 | 0.6913 | 0.6793 | 0.3978 | 0.5812 |
| defects4j | Selection | UQ Head | 10 | 0.5704 | 0.6462 | 0.5052 | 0.6625 |
| defects4j | Selection | SAPLMA | 3 | 0.5133 | 0.5831 | 0.5591 | 0.7236 |
| defects4j | Selection | ICR Probe | 15 | 0.6913 | 0.6793 | 0.3978 | 0.5812 |

## Line-level uncertainty

A positive label marks an emitted line that differs from the canonical solution. PR-AUC requires both classes. F1 uses an archived validation threshold. Delta is the mean paired change in maximum code-token uncertainty, guided minus direct. Python passes use archived assertions.

| Benchmark | Workflow | Estimator | Condition | PR-AUC | F1 | Delta | Lines | Positive lines | Paired tasks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | UQ Head | Direct model | 0.9437 | 0.6667 | 0.0000 | 6 | 4 | 2 |
| mbpp | Review | UQ Head | Guided | 1.0000 | 1.0000 | 0.0022 | 4 | 2 | 2 |
| mbpp | Review | SAPLMA | Direct model | 0.9437 | 0.0000 | 0.0000 | 6 | 4 | 2 |
| mbpp | Review | SAPLMA | Guided | 1.0000 | 0.6667 | 0.0101 | 4 | 2 | 2 |
| mbpp | Review | Lookback Lens | Direct model | 1.0000 | 0.4000 | 0.0000 | 6 | 4 | 2 |
| mbpp | Review | Lookback Lens | Guided | 1.0000 | 0.6667 | 0.1143 | 4 | 2 | 2 |
| mbpp | Review | ICR Probe | Direct model | 0.7667 | 0.8889 | 0.0000 | 6 | 4 | 2 |
| mbpp | Review | ICR Probe | Guided | 0.7917 | 0.8000 | -0.0007 | 4 | 2 | 2 |
| mbpp | Review | HaloScope | Direct model | 0.4417 | 0.6667 | 0.0000 | 6 | 4 | 2 |
| mbpp | Review | HaloScope | Guided | 0.6869 | 0.9286 | 0.0002 | 15 | 13 | 2 |
| mbpp | Selection | UQ Head | Direct model | 0.9437 | 0.6667 | 0.0000 | 6 | 4 | 2 |
| mbpp | Selection | UQ Head | Guided | 1.0000 | 0.7500 | 0.0024 | 22 | 20 | 2 |
| mbpp | Selection | SAPLMA | Direct model | 0.9437 | 0.0000 | 0.0000 | 6 | 4 | 2 |
| mbpp | Selection | SAPLMA | Guided | 1.0000 | 0.4000 | 0.1342 | 22 | 20 | 2 |
| mbpp | Selection | Lookback Lens | Direct model | 1.0000 | 0.4000 | 0.0000 | 6 | 4 | 2 |
| mbpp | Selection | Lookback Lens | Guided | 1.0000 | 0.6667 | 0.2422 | 22 | 20 | 2 |
| mbpp | Selection | ICR Probe | Direct model | 0.7667 | 0.8889 | 0.0000 | 6 | 4 | 2 |
| mbpp | Selection | ICR Probe | Guided | 0.9675 | 0.9231 | 0.0033 | 22 | 20 | 2 |
| mbpp | Selection | HaloScope | Direct model | 0.4417 | 0.6667 | 0.0000 | 6 | 4 | 2 |
| mbpp | Selection | HaloScope | Guided | 0.7582 | 0.9268 | -0.0000 | 22 | 20 | 2 |
| humaneval | Review | UQ Head | Direct model | 0.6631 | 0.8000 | 0.0000 | 26 | 19 | 2 |
| humaneval | Review | UQ Head | Guided | 0.9918 | 0.9231 | -0.0043 | 37 | 30 | 2 |
| humaneval | Review | SAPLMA | Direct model | 0.8534 | 0.0000 | 0.0000 | 26 | 19 | 2 |
| humaneval | Review | SAPLMA | Guided | 0.8065 | 0.0000 | -0.0301 | 37 | 30 | 2 |
| humaneval | Review | Lookback Lens | Direct model | 0.7717 | 0.2609 | 0.0000 | 26 | 19 | 2 |
| humaneval | Review | Lookback Lens | Guided | 0.8856 | 0.8214 | -0.1530 | 37 | 30 | 2 |
| humaneval | Review | ICR Probe | Direct model | 0.8612 | 0.4800 | 0.0000 | 26 | 19 | 2 |
| humaneval | Review | ICR Probe | Guided | 0.9414 | 0.6364 | -0.0008 | 37 | 30 | 2 |
| humaneval | Review | HaloScope | Direct model | 0.7178 | 0.8444 | 0.0000 | 26 | 19 | 2 |
| humaneval | Review | HaloScope | Guided | 0.8294 | 0.8955 | -0.1722 | 37 | 30 | 2 |
| humaneval | Selection | UQ Head | Direct model | 0.6631 | 0.8000 | 0.0000 | 26 | 19 | 2 |
| humaneval | Selection | UQ Head | Guided | 0.9918 | 0.9231 | -0.0043 | 37 | 30 | 2 |
| humaneval | Selection | SAPLMA | Direct model | 0.8534 | 0.0000 | 0.0000 | 26 | 19 | 2 |
| humaneval | Selection | SAPLMA | Guided | 0.8065 | 0.0000 | -0.0301 | 37 | 30 | 2 |
| humaneval | Selection | Lookback Lens | Direct model | 0.7717 | 0.2609 | 0.0000 | 26 | 19 | 2 |
| humaneval | Selection | Lookback Lens | Guided | 0.8856 | 0.8214 | -0.1530 | 37 | 30 | 2 |
| humaneval | Selection | ICR Probe | Direct model | 0.8612 | 0.4800 | 0.0000 | 26 | 19 | 2 |
| humaneval | Selection | ICR Probe | Guided | 0.9414 | 0.6364 | -0.0008 | 37 | 30 | 2 |
| humaneval | Selection | HaloScope | Direct model | 0.7178 | 0.8444 | 0.0000 | 26 | 19 | 2 |
| humaneval | Selection | HaloScope | Guided | 0.8294 | 0.8955 | -0.1722 | 37 | 30 | 2 |
| humaneval_java | Review | UQ Head | Direct model | — | 0.5854 | 0.0000 | 29 | 29 | 2 |
| humaneval_java | Review | UQ Head | Guided | — | 0.5000 | -0.0058 | 12 | 12 | 2 |
| humaneval_java | Review | SAPLMA | Direct model | — | 0.4324 | 0.0000 | 29 | 29 | 2 |
| humaneval_java | Review | SAPLMA | Guided | — | 0.1538 | -0.0892 | 12 | 12 | 2 |
| humaneval_java | Review | Lookback Lens | Direct model | — | 0.4737 | 0.0000 | 29 | 29 | 2 |
| humaneval_java | Review | Lookback Lens | Guided | — | 0.2857 | -0.2162 | 12 | 12 | 2 |
| humaneval_java | Review | ICR Probe | Direct model | — | 0.2424 | 0.0000 | 29 | 29 | 2 |
| humaneval_java | Review | ICR Probe | Guided | — | 0.8000 | 0.0055 | 12 | 12 | 2 |
| humaneval_java | Review | HaloScope | Direct model | — | 0.5128 | 0.0000 | 29 | 29 | 2 |
| humaneval_java | Review | HaloScope | Guided | — | 0.6667 | -0.3291 | 12 | 12 | 2 |
| humaneval_java | Selection | UQ Head | Direct model | — | 0.5854 | 0.0000 | 29 | 29 | 2 |
| humaneval_java | Selection | UQ Head | Guided | — | 0.5769 | 0.0006 | 37 | 37 | 2 |
| humaneval_java | Selection | SAPLMA | Direct model | — | 0.4324 | 0.0000 | 29 | 29 | 2 |
| humaneval_java | Selection | SAPLMA | Guided | — | 0.5200 | -0.0027 | 37 | 37 | 2 |
| humaneval_java | Selection | Lookback Lens | Direct model | — | 0.4737 | 0.0000 | 29 | 29 | 2 |
| humaneval_java | Selection | Lookback Lens | Guided | — | 0.3556 | -0.0071 | 37 | 37 | 2 |
| humaneval_java | Selection | ICR Probe | Direct model | — | 0.2424 | 0.0000 | 29 | 29 | 2 |
| humaneval_java | Selection | ICR Probe | Guided | — | 0.3182 | 0.0008 | 37 | 37 | 2 |
| humaneval_java | Selection | HaloScope | Direct model | — | 0.5128 | 0.0000 | 29 | 29 | 2 |
| humaneval_java | Selection | HaloScope | Guided | — | 0.5490 | -0.0153 | 37 | 37 | 2 |
| defects4j | Review | UQ Head | Direct model | 0.9606 | 0.9130 | 0.0000 | 25 | 23 | 2 |
| defects4j | Review | UQ Head | Guided | 0.9881 | 0.9167 | -0.1457 | 14 | 13 | 2 |
| defects4j | Review | SAPLMA | Direct model | 0.9523 | 0.8372 | 0.0000 | 25 | 23 | 2 |
| defects4j | Review | SAPLMA | Guided | 0.9832 | 0.8696 | -0.0660 | 15 | 13 | 2 |
| defects4j | Review | Lookback Lens | Direct model | 0.9630 | 0.8889 | 0.0000 | 25 | 23 | 2 |
| defects4j | Review | Lookback Lens | Guided | 1.0000 | 0.8182 | -0.2576 | 14 | 13 | 2 |
| defects4j | Review | ICR Probe | Direct model | 0.9386 | 0.6667 | 0.0000 | 25 | 23 | 2 |
| defects4j | Review | ICR Probe | Guided | 0.7911 | 0.4444 | 0.0004 | 14 | 13 | 2 |
| defects4j | Review | HaloScope | Direct model | 0.9848 | 0.8837 | 0.0000 | 25 | 23 | 2 |
| defects4j | Review | HaloScope | Guided | 0.9741 | 0.7826 | -0.0884 | 14 | 13 | 2 |
| defects4j | Selection | UQ Head | Direct model | 0.9606 | 0.9130 | 0.0000 | 25 | 23 | 2 |
| defects4j | Selection | UQ Head | Guided | 0.9745 | 0.9725 | 0.0120 | 56 | 54 | 2 |
| defects4j | Selection | SAPLMA | Direct model | 0.9523 | 0.8372 | 0.0000 | 25 | 23 | 2 |
| defects4j | Selection | SAPLMA | Guided | 0.9829 | 0.9126 | 0.0011 | 56 | 54 | 2 |
| defects4j | Selection | Lookback Lens | Direct model | 0.9630 | 0.8889 | 0.0000 | 25 | 23 | 2 |
| defects4j | Selection | Lookback Lens | Guided | 0.9796 | 0.9020 | -0.0000 | 56 | 54 | 2 |
| defects4j | Selection | ICR Probe | Direct model | 0.9386 | 0.6667 | 0.0000 | 25 | 23 | 2 |
| defects4j | Selection | ICR Probe | Guided | 0.9792 | 0.8172 | 0.0002 | 56 | 54 | 2 |
| defects4j | Selection | HaloScope | Direct model | 0.9848 | 0.8837 | 0.0000 | 25 | 23 | 2 |
| defects4j | Selection | HaloScope | Guided | 0.9965 | 0.9524 | -0.3290 | 56 | 54 | 2 |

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

Per-task results are in `E:\UGAR-models\all-methods-2026-11-29\llama-3.2-1b-instruct`.
