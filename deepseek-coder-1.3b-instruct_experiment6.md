# deepseek-coder-1.3b-instruct experiment 6

Checkpoint revision `e063262dac8366fc1f28a4da0ff3c50ea66259ca`. Inference used float16. [Checkpoint](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct)

The run uses MBPP, HumanEval, HumanEval-Java, and Defects4J with 2 held-out tasks, up to 24 training examples, and up to 12 validation examples per benchmark. Direct generation uses a 128-token limit. Line-guided review includes an unassisted review control. Both review and selection start from an archived draft. Selection requests up to three candidates in a single call with a 384-token limit.

Each benchmark fits fresh UQ Head, SAPLMA, Lookback Lens, ICR Probe, and HaloScope estimators. Epoch-trained probes use their defaults of 10, 3, and 15 epochs for UQ Head, SAPLMA, and ICR Probe.

Completed benchmark configurations 8 of 8. Timing totals 341 seconds of benchmark work.

## Functional results

| Benchmark | Workflow | Condition | Tasks | Python passes | Mean similarity | Exact matches | Accepted replies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | Direct model | 2 | 1/2 | 0.7543 | 0 | — |
| mbpp | Review | Archived draft | 2 | 0/2 | 0.5357 | 0 | — |
| mbpp | Review | Plain review | 2 | 0/2 | 0.4190 | 0 | 2 |
| mbpp | Review | UQ Head | 2 | 0/2 | 0.4000 | 0 | 2 |
| mbpp | Review | SAPLMA | 2 | 0/2 | 0.4000 | 0 | 2 |
| mbpp | Review | Lookback Lens | 2 | 0/2 | 0.4000 | 0 | 2 |
| mbpp | Review | ICR Probe | 2 | 0/2 | 0.3524 | 0 | 1 |
| mbpp | Review | HaloScope | 2 | 0/2 | 0.3524 | 0 | 1 |
| mbpp | Selection | Direct model | 2 | 1/2 | 0.7543 | 0 | — |
| mbpp | Selection | UQ Head | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Selection | SAPLMA | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Selection | Lookback Lens | 2 | 0/2 | 0.5955 | 0 | 2 |
| mbpp | Selection | ICR Probe | 2 | 1/2 | 0.7167 | 0 | 2 |
| mbpp | Selection | HaloScope | 2 | 1/2 | 0.7167 | 0 | 2 |
| humaneval | Review | Direct model | 2 | 0/2 | 0.1380 | 0 | — |
| humaneval | Review | Archived draft | 2 | 0/2 | 0.1790 | 0 | — |
| humaneval | Review | Plain review | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | UQ Head | 2 | 0/2 | 0.1494 | 0 | 1 |
| humaneval | Review | SAPLMA | 2 | 0/2 | 0.1494 | 0 | 1 |
| humaneval | Review | Lookback Lens | 2 | 0/2 | 0.1494 | 0 | 1 |
| humaneval | Review | ICR Probe | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Review | HaloScope | 2 | 0/2 | 0.1790 | 0 | 0 |
| humaneval | Selection | Direct model | 2 | 0/2 | 0.1380 | 0 | — |
| humaneval | Selection | UQ Head | 2 | 0/2 | 0.2086 | 0 | 1 |
| humaneval | Selection | SAPLMA | 2 | 0/2 | 0.2086 | 0 | 1 |
| humaneval | Selection | Lookback Lens | 2 | 0/2 | 0.2086 | 0 | 1 |
| humaneval | Selection | ICR Probe | 2 | 0/2 | 0.2342 | 0 | 1 |
| humaneval | Selection | HaloScope | 2 | 0/2 | 0.2086 | 0 | 1 |
| humaneval_java | Review | Direct model | 2 | — | 0.6038 | 0 | — |
| humaneval_java | Review | Archived draft | 2 | — | 0.3631 | 0 | — |
| humaneval_java | Review | Plain review | 2 | — | 0.3718 | 0 | 2 |
| humaneval_java | Review | UQ Head | 2 | — | 0.4105 | 0 | 2 |
| humaneval_java | Review | SAPLMA | 2 | — | 0.4105 | 0 | 2 |
| humaneval_java | Review | Lookback Lens | 2 | — | 0.4105 | 0 | 2 |
| humaneval_java | Review | ICR Probe | 2 | — | 0.4105 | 0 | 2 |
| humaneval_java | Review | HaloScope | 2 | — | 0.4105 | 0 | 2 |
| humaneval_java | Selection | Direct model | 2 | — | 0.6038 | 0 | — |
| humaneval_java | Selection | UQ Head | 2 | — | 0.4946 | 0 | 2 |
| humaneval_java | Selection | SAPLMA | 2 | — | 0.4848 | 0 | 2 |
| humaneval_java | Selection | Lookback Lens | 2 | — | 0.3352 | 0 | 2 |
| humaneval_java | Selection | ICR Probe | 2 | — | 0.4946 | 0 | 2 |
| humaneval_java | Selection | HaloScope | 2 | — | 0.4946 | 0 | 2 |
| defects4j | Review | Direct model | 2 | — | 0.3290 | 0 | — |
| defects4j | Review | Archived draft | 2 | — | 0.3633 | 0 | — |
| defects4j | Review | Plain review | 2 | — | 0.4962 | 0 | 2 |
| defects4j | Review | UQ Head | 2 | — | 0.4399 | 0 | 2 |
| defects4j | Review | SAPLMA | 2 | — | 0.4399 | 0 | 2 |
| defects4j | Review | Lookback Lens | 2 | — | 0.4399 | 0 | 2 |
| defects4j | Review | ICR Probe | 2 | — | 0.4399 | 0 | 2 |
| defects4j | Review | HaloScope | 2 | — | 0.4399 | 0 | 2 |
| defects4j | Selection | Direct model | 2 | — | 0.3290 | 0 | — |
| defects4j | Selection | UQ Head | 2 | — | 0.4464 | 0 | 2 |
| defects4j | Selection | SAPLMA | 2 | — | 0.3886 | 0 | 2 |
| defects4j | Selection | Lookback Lens | 2 | — | 0.4464 | 0 | 2 |
| defects4j | Selection | ICR Probe | 2 | — | 0.4356 | 0 | 2 |
| defects4j | Selection | HaloScope | 2 | — | 0.4853 | 0 | 2 |

## Candidate coverage

| Benchmark | Estimator | Mean valid candidates | Tasks with multiple candidates |
| --- | --- | --- | --- |
| mbpp | UQ Head | 1.5000 | 1 |
| mbpp | SAPLMA | 1.5000 | 1 |
| mbpp | Lookback Lens | 1.5000 | 1 |
| mbpp | ICR Probe | 1.5000 | 1 |
| mbpp | HaloScope | 1.5000 | 1 |
| humaneval | UQ Head | 1.0000 | 1 |
| humaneval | SAPLMA | 1.0000 | 1 |
| humaneval | Lookback Lens | 1.0000 | 1 |
| humaneval | ICR Probe | 1.0000 | 1 |
| humaneval | HaloScope | 1.0000 | 1 |
| humaneval_java | UQ Head | 3.0000 | 2 |
| humaneval_java | SAPLMA | 3.0000 | 2 |
| humaneval_java | Lookback Lens | 3.0000 | 2 |
| humaneval_java | ICR Probe | 3.0000 | 2 |
| humaneval_java | HaloScope | 3.0000 | 2 |
| defects4j | UQ Head | 3.0000 | 2 |
| defects4j | SAPLMA | 3.0000 | 2 |
| defects4j | Lookback Lens | 3.0000 | 2 |
| defects4j | ICR Probe | 3.0000 | 2 |
| defects4j | HaloScope | 3.0000 | 2 |

## Final-epoch probe training

| Benchmark | Workflow | Estimator | Epoch | Training loss | Validation loss | Validation token PR-AUC | Validation token ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | UQ Head | 10 | 0.5536 | 0.4369 | 0.3387 | 0.7629 |
| mbpp | Review | SAPLMA | 3 | 0.2041 | 0.2952 | 0.6576 | 0.9138 |
| mbpp | Review | ICR Probe | 15 | 0.5736 | 0.4901 | 0.1525 | 0.4328 |
| mbpp | Selection | UQ Head | 10 | 0.5536 | 0.4369 | 0.3387 | 0.7629 |
| mbpp | Selection | SAPLMA | 3 | 0.2041 | 0.2952 | 0.6576 | 0.9138 |
| mbpp | Selection | ICR Probe | 15 | 0.5736 | 0.4901 | 0.1525 | 0.4328 |
| humaneval | Review | UQ Head | 10 | 0.3043 | 0.3613 | 0.1385 | 0.6158 |
| humaneval | Review | SAPLMA | 3 | 0.1972 | 0.2999 | 0.3277 | 0.8083 |
| humaneval | Review | ICR Probe | 15 | 0.3134 | 0.3720 | 0.0922 | 0.3755 |
| humaneval | Selection | UQ Head | 10 | 0.3043 | 0.3613 | 0.1385 | 0.6158 |
| humaneval | Selection | SAPLMA | 3 | 0.1972 | 0.2999 | 0.3277 | 0.8083 |
| humaneval | Selection | ICR Probe | 15 | 0.3134 | 0.3720 | 0.0922 | 0.3755 |
| humaneval_java | Review | UQ Head | 10 | 0.3606 | 0.3818 | 0.1929 | 0.6868 |
| humaneval_java | Review | SAPLMA | 3 | 0.2871 | 0.3617 | 0.2207 | 0.6440 |
| humaneval_java | Review | ICR Probe | 15 | 0.3611 | 0.3793 | 0.1610 | 0.5947 |
| humaneval_java | Selection | UQ Head | 10 | 0.3606 | 0.3818 | 0.1929 | 0.6868 |
| humaneval_java | Selection | SAPLMA | 3 | 0.2871 | 0.3617 | 0.2207 | 0.6440 |
| humaneval_java | Selection | ICR Probe | 15 | 0.3611 | 0.3793 | 0.1610 | 0.5947 |
| defects4j | Review | UQ Head | 10 | 0.7130 | 0.6640 | 0.4095 | 0.6083 |
| defects4j | Review | SAPLMA | 3 | 0.1668 | 1.0231 | 0.5240 | 0.6580 |
| defects4j | Review | ICR Probe | 15 | 0.6916 | 0.6873 | 0.4676 | 0.6315 |
| defects4j | Selection | UQ Head | 10 | 0.7130 | 0.6640 | 0.4095 | 0.6083 |
| defects4j | Selection | SAPLMA | 3 | 0.1668 | 1.0231 | 0.5240 | 0.6580 |
| defects4j | Selection | ICR Probe | 15 | 0.6916 | 0.6873 | 0.4676 | 0.6315 |

## Line-level uncertainty

A positive label marks an emitted line that differs from the canonical solution. PR-AUC requires both classes. F1 uses an archived validation threshold. Delta is the mean paired change in maximum code-token uncertainty, guided minus direct. Python passes use archived assertions.

| Benchmark | Workflow | Estimator | Condition | PR-AUC | F1 | Delta | Lines | Positive lines | Paired tasks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Review | UQ Head | Direct model | 0.9437 | 0.0000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Review | UQ Head | Guided | — | 0.6667 | -0.0037 | 2 | 2 | 2 |
| mbpp | Review | SAPLMA | Direct model | 1.0000 | 0.0000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Review | SAPLMA | Guided | — | 0.6667 | 0.1440 | 2 | 2 | 2 |
| mbpp | Review | Lookback Lens | Direct model | 0.8873 | 0.2857 | 0.0000 | 8 | 6 | 2 |
| mbpp | Review | Lookback Lens | Guided | — | 0.0000 | -0.0842 | 2 | 2 | 2 |
| mbpp | Review | ICR Probe | Direct model | 0.5454 | 0.2500 | 0.0000 | 8 | 6 | 2 |
| mbpp | Review | ICR Probe | Guided | 0.7917 | 0.6667 | 0.0012 | 3 | 2 | 2 |
| mbpp | Review | HaloScope | Direct model | 0.5315 | 0.5455 | 0.0000 | 8 | 6 | 2 |
| mbpp | Review | HaloScope | Guided | 0.4167 | 0.0000 | -0.4971 | 3 | 2 | 2 |
| mbpp | Selection | UQ Head | Direct model | 0.9437 | 0.0000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Selection | UQ Head | Guided | 1.0000 | 0.6667 | 0.0175 | 4 | 2 | 2 |
| mbpp | Selection | SAPLMA | Direct model | 1.0000 | 0.0000 | 0.0000 | 8 | 6 | 2 |
| mbpp | Selection | SAPLMA | Guided | 1.0000 | 0.6667 | 0.0311 | 4 | 2 | 2 |
| mbpp | Selection | Lookback Lens | Direct model | 0.8873 | 0.2857 | 0.0000 | 8 | 6 | 2 |
| mbpp | Selection | Lookback Lens | Guided | 1.0000 | 0.0000 | -0.1656 | 4 | 2 | 2 |
| mbpp | Selection | ICR Probe | Direct model | 0.5454 | 0.2500 | 0.0000 | 8 | 6 | 2 |
| mbpp | Selection | ICR Probe | Guided | 0.7083 | 0.5000 | 0.0017 | 4 | 2 | 2 |
| mbpp | Selection | HaloScope | Direct model | 0.5315 | 0.5455 | 0.0000 | 8 | 6 | 2 |
| mbpp | Selection | HaloScope | Guided | 0.2917 | 0.4000 | 0.0000 | 4 | 2 | 2 |
| humaneval | Review | UQ Head | Direct model | 0.9721 | 0.8125 | 0.0000 | 21 | 18 | 2 |
| humaneval | Review | UQ Head | Guided | 0.9629 | 0.0645 | -0.0085 | 37 | 30 | 2 |
| humaneval | Review | SAPLMA | Direct model | 0.9535 | 0.1053 | 0.0000 | 21 | 18 | 2 |
| humaneval | Review | SAPLMA | Guided | 0.7043 | 0.0000 | -0.1228 | 37 | 30 | 2 |
| humaneval | Review | Lookback Lens | Direct model | 0.8663 | 0.1053 | 0.0000 | 21 | 18 | 2 |
| humaneval | Review | Lookback Lens | Guided | 0.8883 | 0.0000 | -0.2831 | 37 | 30 | 2 |
| humaneval | Review | ICR Probe | Direct model | 0.8352 | 0.3636 | 0.0000 | 21 | 18 | 2 |
| humaneval | Review | ICR Probe | Guided | 0.9447 | 0.5366 | -0.0010 | 37 | 30 | 2 |
| humaneval | Review | HaloScope | Direct model | 0.7931 | 0.3846 | 0.0000 | 21 | 18 | 2 |
| humaneval | Review | HaloScope | Guided | 0.7848 | 0.8136 | -0.0078 | 37 | 30 | 2 |
| humaneval | Selection | UQ Head | Direct model | 0.9721 | 0.8125 | 0.0000 | 21 | 18 | 2 |
| humaneval | Selection | UQ Head | Guided | 0.9633 | 0.7500 | -0.0053 | 9 | 5 | 2 |
| humaneval | Selection | SAPLMA | Direct model | 0.9535 | 0.1053 | 0.0000 | 21 | 18 | 2 |
| humaneval | Selection | SAPLMA | Guided | 0.8348 | 0.3333 | 0.0068 | 9 | 5 | 2 |
| humaneval | Selection | Lookback Lens | Direct model | 0.8663 | 0.1053 | 0.0000 | 21 | 18 | 2 |
| humaneval | Selection | Lookback Lens | Guided | 0.8931 | 0.3333 | -0.0292 | 9 | 5 | 2 |
| humaneval | Selection | ICR Probe | Direct model | 0.8352 | 0.3636 | 0.0000 | 21 | 18 | 2 |
| humaneval | Selection | ICR Probe | Guided | 0.7797 | 0.5000 | -0.0009 | 11 | 6 | 2 |
| humaneval | Selection | HaloScope | Direct model | 0.7931 | 0.3846 | 0.0000 | 21 | 18 | 2 |
| humaneval | Selection | HaloScope | Guided | 0.3529 | 0.2000 | -0.0079 | 9 | 5 | 2 |
| humaneval_java | Review | UQ Head | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 |
| humaneval_java | Review | UQ Head | Guided | — | 0.0000 | -0.0009 | 2 | 2 | 2 |
| humaneval_java | Review | SAPLMA | Direct model | — | 0.2222 | 0.0000 | 8 | 8 | 2 |
| humaneval_java | Review | SAPLMA | Guided | — | 1.0000 | 0.0983 | 2 | 2 | 2 |
| humaneval_java | Review | Lookback Lens | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 |
| humaneval_java | Review | Lookback Lens | Guided | — | 0.6667 | 0.2231 | 2 | 2 | 2 |
| humaneval_java | Review | ICR Probe | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 |
| humaneval_java | Review | ICR Probe | Guided | — | 0.0000 | 0.0012 | 2 | 2 | 2 |
| humaneval_java | Review | HaloScope | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 |
| humaneval_java | Review | HaloScope | Guided | — | 0.0000 | -0.0045 | 2 | 2 | 2 |
| humaneval_java | Selection | UQ Head | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 |
| humaneval_java | Selection | UQ Head | Guided | — | 0.0000 | -0.0011 | 6 | 6 | 2 |
| humaneval_java | Selection | SAPLMA | Direct model | — | 0.2222 | 0.0000 | 8 | 8 | 2 |
| humaneval_java | Selection | SAPLMA | Guided | — | 0.2857 | -0.0012 | 6 | 6 | 2 |
| humaneval_java | Selection | Lookback Lens | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 |
| humaneval_java | Selection | Lookback Lens | Guided | — | 0.0000 | 0.1000 | 6 | 6 | 2 |
| humaneval_java | Selection | ICR Probe | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 |
| humaneval_java | Selection | ICR Probe | Guided | — | 0.0000 | 0.0008 | 6 | 6 | 2 |
| humaneval_java | Selection | HaloScope | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 |
| humaneval_java | Selection | HaloScope | Guided | — | 0.0000 | 0.3071 | 6 | 6 | 2 |
| defects4j | Review | UQ Head | Direct model | 0.9743 | 0.8571 | 0.0000 | 14 | 12 | 2 |
| defects4j | Review | UQ Head | Guided | 1.0000 | 1.0000 | -0.0013 | 4 | 3 | 2 |
| defects4j | Review | SAPLMA | Direct model | 0.9411 | 0.7826 | 0.0000 | 14 | 12 | 2 |
| defects4j | Review | SAPLMA | Guided | 1.0000 | 0.5000 | -0.2033 | 4 | 3 | 2 |
| defects4j | Review | Lookback Lens | Direct model | 0.9663 | 0.8571 | 0.0000 | 14 | 12 | 2 |
| defects4j | Review | Lookback Lens | Guided | 0.9028 | 0.6667 | -0.0513 | 4 | 3 | 2 |
| defects4j | Review | ICR Probe | Direct model | 0.9439 | 0.7826 | 0.0000 | 14 | 12 | 2 |
| defects4j | Review | ICR Probe | Guided | 1.0000 | 1.0000 | -0.0022 | 4 | 3 | 2 |
| defects4j | Review | HaloScope | Direct model | 0.9477 | 0.8800 | 0.0000 | 14 | 12 | 2 |
| defects4j | Review | HaloScope | Guided | 0.9028 | 0.5000 | -0.4683 | 4 | 3 | 2 |
| defects4j | Selection | UQ Head | Direct model | 0.9743 | 0.8571 | 0.0000 | 14 | 12 | 2 |
| defects4j | Selection | UQ Head | Guided | 1.0000 | 0.8000 | -0.0027 | 4 | 3 | 2 |
| defects4j | Selection | SAPLMA | Direct model | 0.9411 | 0.7826 | 0.0000 | 14 | 12 | 2 |
| defects4j | Selection | SAPLMA | Guided | 0.9183 | 0.0000 | -0.4708 | 6 | 5 | 2 |
| defects4j | Selection | Lookback Lens | Direct model | 0.9663 | 0.8571 | 0.0000 | 14 | 12 | 2 |
| defects4j | Selection | Lookback Lens | Guided | 0.9028 | 0.5000 | -0.3255 | 4 | 3 | 2 |
| defects4j | Selection | ICR Probe | Direct model | 0.9439 | 0.7826 | 0.0000 | 14 | 12 | 2 |
| defects4j | Selection | ICR Probe | Guided | 1.0000 | 1.0000 | -0.0026 | 4 | 3 | 2 |
| defects4j | Selection | HaloScope | Direct model | 0.9477 | 0.8800 | 0.0000 | 14 | 12 | 2 |
| defects4j | Selection | HaloScope | Guided | 0.9028 | 0.5000 | -0.4683 | 4 | 3 | 2 |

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

Per-task results are in `E:\UGAR-models\all-methods-2026-11-29\deepseek-coder-1.3b-instruct`.
