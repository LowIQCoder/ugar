# deepseek-coder-1.3b-instruct experiment 7

Checkpoint revision `e063262dac8366fc1f28a4da0ff3c50ea66259ca`. Inference used float16. [Checkpoint](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct)

The run uses MBPP, HumanEval, HumanEval-Java, and Defects4J with 2 held-out tasks, up to 24 training examples, and up to 12 validation examples per benchmark. Direct generation uses a 128-token limit. Threshold regeneration tests the mean, sum, and maximum token score. Each condition starts from the same direct answer and allows up to three attempts. Gates use the 75th percentile on canonical validation answers.

Each benchmark fits fresh UQ Head, SAPLMA, Lookback Lens, ICR Probe, and HaloScope estimators. Epoch-trained probes use their defaults of 10, 3, and 15 epochs for UQ Head, SAPLMA, and ICR Probe.

Completed benchmark configurations 4 of 4. Timing totals 79 seconds of benchmark work.

## Functional results

| Benchmark | Condition | Gate | Tasks | Python passes | Mean attempts | Threshold hits | Cutoff | Mean initial gate | Mean final gate | Mean gate delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Direct model | Direct | 2 | 1/2 | 1.0000 | — | — | — | — | — |
| mbpp | UQ Head | Mean | 2 | 1/2 | 2.0000 | 1 | 0.2227 | 0.2132 | 0.2132 | 0.0000 |
| mbpp | UQ Head | Sum | 2 | 1/2 | 1.0000 | 2 | 10.1931 | 6.9165 | 6.9165 | 0.0000 |
| mbpp | UQ Head | Max | 2 | 1/2 | 1.0000 | 2 | 0.3184 | 0.2857 | 0.2857 | 0.0000 |
| mbpp | SAPLMA | Mean | 2 | 1/2 | 2.0000 | 1 | 0.0547 | 0.1243 | 0.1225 | -0.0017 |
| mbpp | SAPLMA | Sum | 2 | 1/2 | 2.0000 | 1 | 1.9678 | 4.7818 | 4.7124 | -0.0695 |
| mbpp | SAPLMA | Max | 2 | 1/2 | 2.0000 | 1 | 0.4331 | 0.4966 | 0.4966 | 0.0000 |
| mbpp | Lookback Lens | Mean | 2 | 1/2 | 2.0000 | 1 | 0.1680 | 0.2225 | 0.2218 | -0.0007 |
| mbpp | Lookback Lens | Sum | 2 | 1/2 | 2.0000 | 1 | 7.4703 | 8.0952 | 8.0686 | -0.0265 |
| mbpp | Lookback Lens | Max | 2 | 1/2 | 2.0000 | 1 | 0.9254 | 0.8011 | 0.8011 | 0.0000 |
| mbpp | ICR Probe | Mean | 2 | 1/2 | 2.0000 | 1 | 0.2662 | 0.2669 | 0.2669 | -0.0000 |
| mbpp | ICR Probe | Sum | 2 | 1/2 | 1.0000 | 2 | 12.1460 | 8.5512 | 8.5512 | 0.0000 |
| mbpp | ICR Probe | Max | 2 | 1/2 | 2.0000 | 1 | 0.2762 | 0.2756 | 0.2756 | -0.0001 |
| mbpp | HaloScope | Mean | 2 | 1/2 | 3.0000 | 0 | 0.0958 | 0.1434 | 0.1418 | -0.0016 |
| mbpp | HaloScope | Sum | 2 | 1/2 | 2.0000 | 1 | 3.9658 | 4.6555 | 4.5911 | -0.0644 |
| mbpp | HaloScope | Max | 2 | 1/2 | 2.0000 | 1 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| humaneval | Direct model | Direct | 2 | 0/2 | 1.0000 | — | — | — | — | — |
| humaneval | UQ Head | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1131 | 0.1124 | 0.1124 | 0.0000 |
| humaneval | UQ Head | Sum | 2 | 0/2 | 3.0000 | 0 | 9.2204 | 12.0273 | 11.5501 | -0.4772 |
| humaneval | UQ Head | Max | 2 | 0/2 | 2.5000 | 1 | 0.1276 | 0.1283 | 0.1262 | -0.0021 |
| humaneval | SAPLMA | Mean | 2 | 0/2 | 2.0000 | 1 | 0.1470 | 0.1367 | 0.1311 | -0.0056 |
| humaneval | SAPLMA | Sum | 2 | 0/2 | 3.0000 | 0 | 10.0616 | 14.6606 | 13.4918 | -1.1687 |
| humaneval | SAPLMA | Max | 2 | 0/2 | 2.0000 | 1 | 0.4077 | 0.3750 | 0.3750 | 0.0000 |
| humaneval | Lookback Lens | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1025 | 0.0294 | 0.0294 | 0.0000 |
| humaneval | Lookback Lens | Sum | 2 | 0/2 | 1.0000 | 2 | 8.2052 | 3.1209 | 3.1209 | 0.0000 |
| humaneval | Lookback Lens | Max | 2 | 0/2 | 2.0000 | 1 | 0.6358 | 0.4907 | 0.4907 | 0.0000 |
| humaneval | ICR Probe | Mean | 2 | 0/2 | 1.0000 | 2 | 0.0928 | 0.0914 | 0.0914 | 0.0000 |
| humaneval | ICR Probe | Sum | 2 | 0/2 | 3.0000 | 0 | 7.4995 | 9.7826 | 9.4822 | -0.3005 |
| humaneval | ICR Probe | Max | 2 | 0/2 | 3.0000 | 0 | 0.1033 | 0.1042 | 0.1042 | 0.0000 |
| humaneval | HaloScope | Mean | 2 | 0/2 | 1.0000 | 2 | 0.0553 | 0.0340 | 0.0340 | 0.0000 |
| humaneval | HaloScope | Sum | 2 | 0/2 | 3.0000 | 0 | 1.0980 | 3.6355 | 3.3119 | -0.3236 |
| humaneval | HaloScope | Max | 2 | 0/2 | 3.0000 | 0 | 0.9960 | 0.9989 | 0.9989 | 0.0000 |
| humaneval_java | Direct model | Direct | 2 | — | 1.0000 | — | — | — | — | — |
| humaneval_java | UQ Head | Mean | 2 | — | 2.5000 | 1 | 0.1004 | 0.1023 | 0.1020 | -0.0003 |
| humaneval_java | UQ Head | Sum | 2 | — | 1.0000 | 2 | 3.7564 | 1.3685 | 1.3685 | 0.0000 |
| humaneval_java | UQ Head | Max | 2 | — | 1.0000 | 2 | 0.1097 | 0.1055 | 0.1055 | 0.0000 |
| humaneval_java | SAPLMA | Mean | 2 | — | 1.0000 | 2 | 0.1799 | 0.1500 | 0.1500 | 0.0000 |
| humaneval_java | SAPLMA | Sum | 2 | — | 1.0000 | 2 | 6.6738 | 2.2192 | 2.2192 | 0.0000 |
| humaneval_java | SAPLMA | Max | 2 | — | 2.0000 | 1 | 0.3180 | 0.2705 | 0.2705 | 0.0000 |
| humaneval_java | Lookback Lens | Mean | 2 | — | 2.0000 | 1 | 0.0745 | 0.0775 | 0.0775 | 0.0000 |
| humaneval_java | Lookback Lens | Sum | 2 | — | 1.0000 | 2 | 2.7455 | 0.7263 | 0.7263 | 0.0000 |
| humaneval_java | Lookback Lens | Max | 2 | — | 1.0000 | 2 | 0.3911 | 0.2559 | 0.2559 | 0.0000 |
| humaneval_java | ICR Probe | Mean | 2 | — | 2.0000 | 1 | 0.1294 | 0.1292 | 0.1292 | 0.0000 |
| humaneval_java | ICR Probe | Sum | 2 | — | 1.0000 | 2 | 4.9803 | 1.7060 | 1.7060 | 0.0000 |
| humaneval_java | ICR Probe | Max | 2 | — | 1.0000 | 2 | 0.1382 | 0.1366 | 0.1366 | 0.0000 |
| humaneval_java | HaloScope | Mean | 2 | — | 1.0000 | 2 | 0.0818 | 0.0022 | 0.0022 | 0.0000 |
| humaneval_java | HaloScope | Sum | 2 | — | 1.0000 | 2 | 2.5960 | 0.0176 | 0.0176 | 0.0000 |
| humaneval_java | HaloScope | Max | 2 | — | 1.0000 | 2 | 0.7904 | 0.0162 | 0.0162 | 0.0000 |
| defects4j | Direct model | Direct | 2 | — | 1.0000 | — | — | — | — | — |
| defects4j | UQ Head | Mean | 2 | — | 2.0000 | 1 | 0.4423 | 0.4424 | 0.4424 | 0.0000 |
| defects4j | UQ Head | Sum | 2 | — | 2.0000 | 1 | 13.9313 | 24.5667 | 24.5667 | 0.0000 |
| defects4j | UQ Head | Max | 2 | — | 2.0000 | 1 | 0.4485 | 0.4476 | 0.4476 | 0.0000 |
| defects4j | SAPLMA | Mean | 2 | — | 3.0000 | 0 | 0.2426 | 0.5537 | 0.5537 | 0.0000 |
| defects4j | SAPLMA | Sum | 2 | — | 2.0000 | 1 | 8.8044 | 43.4601 | 43.4601 | 0.0000 |
| defects4j | SAPLMA | Max | 2 | — | 2.0000 | 1 | 0.9176 | 0.8356 | 0.8356 | 0.0000 |
| defects4j | Lookback Lens | Mean | 2 | — | 3.0000 | 0 | 0.1727 | 0.7312 | 0.7312 | 0.0000 |
| defects4j | Lookback Lens | Sum | 2 | — | 2.0000 | 1 | 8.2467 | 44.9933 | 44.9933 | 0.0000 |
| defects4j | Lookback Lens | Max | 2 | — | 3.0000 | 0 | 0.7266 | 0.9132 | 0.9132 | 0.0000 |
| defects4j | ICR Probe | Mean | 2 | — | 3.0000 | 0 | 0.4905 | 0.4917 | 0.4917 | 0.0000 |
| defects4j | ICR Probe | Sum | 2 | — | 2.0000 | 1 | 15.4358 | 27.3025 | 27.3025 | 0.0000 |
| defects4j | ICR Probe | Max | 2 | — | 2.0000 | 1 | 0.4935 | 0.4946 | 0.4946 | 0.0000 |
| defects4j | HaloScope | Mean | 2 | — | 2.0000 | 1 | 0.0640 | 0.1572 | 0.1572 | 0.0000 |
| defects4j | HaloScope | Sum | 2 | — | 2.0000 | 1 | 2.8674 | 16.6661 | 16.6661 | 0.0000 |
| defects4j | HaloScope | Max | 2 | — | 2.0000 | 1 | 0.9361 | 0.4996 | 0.4996 | 0.0000 |

## Line-level uncertainty

A positive label marks an emitted line that differs from the canonical solution. PR-AUC requires both classes. F1 uses an archived validation threshold. Delta is the mean paired change in maximum code-token uncertainty, guided minus direct. Python passes use archived assertions.

| Benchmark | Workflow | Estimator | Condition | PR-AUC | F1 | Delta | Lines | Positive lines | Paired tasks | Mean token uncertainty |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Threshold | UQ Head | Direct model | 0.9437 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.2132 |
| mbpp | Threshold | UQ Head | Mean | 0.9437 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.2132 |
| mbpp | Threshold | UQ Head | Sum | 0.9437 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.2132 |
| mbpp | Threshold | UQ Head | Max | 0.9437 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.2132 |
| mbpp | Threshold | SAPLMA | Direct model | 1.0000 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.1243 |
| mbpp | Threshold | SAPLMA | Mean | 1.0000 | 0.0000 | 0.0003 | 8 | 6 | 2 | 0.1225 |
| mbpp | Threshold | SAPLMA | Sum | 1.0000 | 0.0000 | 0.0003 | 8 | 6 | 2 | 0.1225 |
| mbpp | Threshold | SAPLMA | Max | 1.0000 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.1243 |
| mbpp | Threshold | Lookback Lens | Direct model | 0.8873 | 0.2857 | 0.0000 | 8 | 6 | 2 | 0.2225 |
| mbpp | Threshold | Lookback Lens | Mean | 0.9248 | 0.2857 | 0.0000 | 8 | 6 | 2 | 0.2218 |
| mbpp | Threshold | Lookback Lens | Sum | 0.9248 | 0.2857 | 0.0000 | 8 | 6 | 2 | 0.2218 |
| mbpp | Threshold | Lookback Lens | Max | 0.8873 | 0.2857 | 0.0000 | 8 | 6 | 2 | 0.2225 |
| mbpp | Threshold | ICR Probe | Direct model | 0.5454 | 0.2500 | 0.0000 | 8 | 6 | 2 | 0.2669 |
| mbpp | Threshold | ICR Probe | Mean | 0.5454 | 0.2500 | -0.0001 | 8 | 6 | 2 | 0.2669 |
| mbpp | Threshold | ICR Probe | Sum | 0.5454 | 0.2500 | 0.0000 | 8 | 6 | 2 | 0.2669 |
| mbpp | Threshold | ICR Probe | Max | 0.5454 | 0.2500 | -0.0001 | 8 | 6 | 2 | 0.2669 |
| mbpp | Threshold | HaloScope | Direct model | 0.5315 | 0.5455 | 0.0000 | 8 | 6 | 2 | 0.1434 |
| mbpp | Threshold | HaloScope | Mean | 0.5315 | 0.5455 | -0.0000 | 8 | 6 | 2 | 0.1418 |
| mbpp | Threshold | HaloScope | Sum | 0.5315 | 0.5455 | -0.0000 | 8 | 6 | 2 | 0.1418 |
| mbpp | Threshold | HaloScope | Max | 0.5315 | 0.5455 | 0.0000 | 8 | 6 | 2 | 0.1434 |
| humaneval | Threshold | UQ Head | Direct model | 0.9721 | 0.8125 | 0.0000 | 21 | 18 | 2 | 0.1124 |
| humaneval | Threshold | UQ Head | Mean | 0.9721 | 0.8125 | 0.0000 | 21 | 18 | 2 | 0.1124 |
| humaneval | Threshold | UQ Head | Sum | 0.9674 | 0.7273 | -0.0021 | 23 | 20 | 2 | 0.1116 |
| humaneval | Threshold | UQ Head | Max | 0.9674 | 0.7273 | -0.0021 | 23 | 20 | 2 | 0.1116 |
| humaneval | Threshold | SAPLMA | Direct model | 0.9535 | 0.1053 | 0.0000 | 21 | 18 | 2 | 0.1367 |
| humaneval | Threshold | SAPLMA | Mean | 0.9674 | 0.0952 | -0.0012 | 23 | 20 | 2 | 0.1311 |
| humaneval | Threshold | SAPLMA | Sum | 0.9674 | 0.0952 | -0.0012 | 23 | 20 | 2 | 0.1311 |
| humaneval | Threshold | SAPLMA | Max | 0.9535 | 0.1053 | 0.0000 | 21 | 18 | 2 | 0.1367 |
| humaneval | Threshold | Lookback Lens | Direct model | 0.8663 | 0.1053 | 0.0000 | 21 | 18 | 2 | 0.0294 |
| humaneval | Threshold | Lookback Lens | Mean | 0.8663 | 0.1053 | 0.0000 | 21 | 18 | 2 | 0.0294 |
| humaneval | Threshold | Lookback Lens | Sum | 0.8663 | 0.1053 | 0.0000 | 21 | 18 | 2 | 0.0294 |
| humaneval | Threshold | Lookback Lens | Max | 0.8663 | 0.1053 | 0.0000 | 21 | 18 | 2 | 0.0294 |
| humaneval | Threshold | ICR Probe | Direct model | 0.8352 | 0.3636 | 0.0000 | 21 | 18 | 2 | 0.0914 |
| humaneval | Threshold | ICR Probe | Mean | 0.8352 | 0.3636 | 0.0000 | 21 | 18 | 2 | 0.0914 |
| humaneval | Threshold | ICR Probe | Sum | 0.8742 | 0.4000 | 0.0079 | 23 | 20 | 2 | 0.0916 |
| humaneval | Threshold | ICR Probe | Max | 0.8352 | 0.3636 | 0.0000 | 21 | 18 | 2 | 0.0914 |
| humaneval | Threshold | HaloScope | Direct model | 0.7931 | 0.3846 | 0.0000 | 21 | 18 | 2 | 0.0340 |
| humaneval | Threshold | HaloScope | Mean | 0.7931 | 0.3846 | 0.0000 | 21 | 18 | 2 | 0.0340 |
| humaneval | Threshold | HaloScope | Sum | 0.7930 | 0.3571 | 0.0008 | 23 | 20 | 2 | 0.0318 |
| humaneval | Threshold | HaloScope | Max | 0.7931 | 0.3846 | 0.0000 | 21 | 18 | 2 | 0.0340 |
| humaneval_java | Threshold | UQ Head | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.1023 |
| humaneval_java | Threshold | UQ Head | Mean | — | 0.0000 | 0.0003 | 11 | 11 | 2 | 0.1020 |
| humaneval_java | Threshold | UQ Head | Sum | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.1023 |
| humaneval_java | Threshold | UQ Head | Max | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.1023 |
| humaneval_java | Threshold | SAPLMA | Direct model | — | 0.2222 | 0.0000 | 8 | 8 | 2 | 0.1500 |
| humaneval_java | Threshold | SAPLMA | Mean | — | 0.2222 | 0.0000 | 8 | 8 | 2 | 0.1500 |
| humaneval_java | Threshold | SAPLMA | Sum | — | 0.2222 | 0.0000 | 8 | 8 | 2 | 0.1500 |
| humaneval_java | Threshold | SAPLMA | Max | — | 0.2222 | 0.0000 | 8 | 8 | 2 | 0.1500 |
| humaneval_java | Threshold | Lookback Lens | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.0775 |
| humaneval_java | Threshold | Lookback Lens | Mean | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.0775 |
| humaneval_java | Threshold | Lookback Lens | Sum | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.0775 |
| humaneval_java | Threshold | Lookback Lens | Max | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.0775 |
| humaneval_java | Threshold | ICR Probe | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.1292 |
| humaneval_java | Threshold | ICR Probe | Mean | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.1292 |
| humaneval_java | Threshold | ICR Probe | Sum | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.1292 |
| humaneval_java | Threshold | ICR Probe | Max | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.1292 |
| humaneval_java | Threshold | HaloScope | Direct model | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.0022 |
| humaneval_java | Threshold | HaloScope | Mean | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.0022 |
| humaneval_java | Threshold | HaloScope | Sum | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.0022 |
| humaneval_java | Threshold | HaloScope | Max | — | 0.0000 | 0.0000 | 8 | 8 | 2 | 0.0022 |
| defects4j | Threshold | UQ Head | Direct model | 0.9743 | 0.8571 | 0.0000 | 14 | 12 | 2 | 0.4424 |
| defects4j | Threshold | UQ Head | Mean | 0.9743 | 0.8571 | 0.0000 | 14 | 12 | 2 | 0.4424 |
| defects4j | Threshold | UQ Head | Sum | 0.9743 | 0.8571 | 0.0000 | 14 | 12 | 2 | 0.4424 |
| defects4j | Threshold | UQ Head | Max | 0.9743 | 0.8571 | 0.0000 | 14 | 12 | 2 | 0.4424 |
| defects4j | Threshold | SAPLMA | Direct model | 0.9411 | 0.7826 | 0.0000 | 14 | 12 | 2 | 0.5537 |
| defects4j | Threshold | SAPLMA | Mean | 0.9411 | 0.7826 | 0.0000 | 14 | 12 | 2 | 0.5537 |
| defects4j | Threshold | SAPLMA | Sum | 0.9411 | 0.7826 | 0.0000 | 14 | 12 | 2 | 0.5537 |
| defects4j | Threshold | SAPLMA | Max | 0.9411 | 0.7826 | 0.0000 | 14 | 12 | 2 | 0.5537 |
| defects4j | Threshold | Lookback Lens | Direct model | 0.9663 | 0.8571 | 0.0000 | 14 | 12 | 2 | 0.7312 |
| defects4j | Threshold | Lookback Lens | Mean | 0.9663 | 0.8571 | 0.0000 | 14 | 12 | 2 | 0.7312 |
| defects4j | Threshold | Lookback Lens | Sum | 0.9663 | 0.8571 | 0.0000 | 14 | 12 | 2 | 0.7312 |
| defects4j | Threshold | Lookback Lens | Max | 0.9663 | 0.8571 | 0.0000 | 14 | 12 | 2 | 0.7312 |
| defects4j | Threshold | ICR Probe | Direct model | 0.9439 | 0.7826 | 0.0000 | 14 | 12 | 2 | 0.4917 |
| defects4j | Threshold | ICR Probe | Mean | 0.9439 | 0.7826 | 0.0000 | 14 | 12 | 2 | 0.4917 |
| defects4j | Threshold | ICR Probe | Sum | 0.9439 | 0.7826 | 0.0000 | 14 | 12 | 2 | 0.4917 |
| defects4j | Threshold | ICR Probe | Max | 0.9439 | 0.7826 | 0.0000 | 14 | 12 | 2 | 0.4917 |
| defects4j | Threshold | HaloScope | Direct model | 0.9477 | 0.8800 | 0.0000 | 14 | 12 | 2 | 0.1572 |
| defects4j | Threshold | HaloScope | Mean | 0.9477 | 0.8800 | 0.0000 | 14 | 12 | 2 | 0.1572 |
| defects4j | Threshold | HaloScope | Sum | 0.9477 | 0.8800 | 0.0000 | 14 | 12 | 2 | 0.1572 |
| defects4j | Threshold | HaloScope | Max | 0.9477 | 0.8800 | 0.0000 | 14 | 12 | 2 | 0.1572 |

## Held-out tasks

| Benchmark | Workflow | Task IDs |
| --- | --- | --- |
| mbpp | Threshold | 569, 391 |
| humaneval | Threshold | 129, 127 |
| humaneval_java | Threshold | 114, 36 |
| defects4j | Threshold | Closure_52, Compress_30 |

Per-task results are in `E:\UGAR-models\all-methods-2026-11-29\deepseek-coder-1.3b-instruct`.
