# llama-3.2-1b-instruct experiment 7

Checkpoint revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`. Inference used float16. [Checkpoint](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct)

The run uses MBPP, HumanEval, HumanEval-Java, and Defects4J with 2 held-out tasks, up to 24 training examples, and up to 12 validation examples per benchmark. Direct generation uses a 128-token limit. Threshold regeneration tests the mean, sum, and maximum token score. Each condition starts from the same direct answer and allows up to three attempts. Gates use the 75th percentile on canonical validation answers.

Each benchmark fits fresh UQ Head, SAPLMA, Lookback Lens, ICR Probe, and HaloScope estimators. Epoch-trained probes use their defaults of 10, 3, and 15 epochs for UQ Head, SAPLMA, and ICR Probe.

Completed benchmark configurations 4 of 4. Timing totals 91 seconds of benchmark work.

## Functional results

| Benchmark | Condition | Gate | Tasks | Python passes | Mean attempts | Threshold hits | Cutoff | Mean initial gate | Mean final gate | Mean gate delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Direct model | Direct | 2 | 0/2 | 1.0000 | — | — | — | — | — |
| mbpp | UQ Head | Mean | 2 | 0/2 | 2.0000 | 1 | 0.1885 | 0.1874 | 0.1874 | 0.0000 |
| mbpp | UQ Head | Sum | 2 | 0/2 | 2.0000 | 1 | 6.6385 | 7.2332 | 7.2332 | 0.0000 |
| mbpp | UQ Head | Max | 2 | 0/2 | 1.0000 | 2 | 0.2025 | 0.1982 | 0.1982 | 0.0000 |
| mbpp | SAPLMA | Mean | 2 | 0/2 | 1.0000 | 2 | 0.2536 | 0.2029 | 0.2029 | 0.0000 |
| mbpp | SAPLMA | Sum | 2 | 0/2 | 2.0000 | 1 | 7.3784 | 8.1137 | 8.1137 | 0.0000 |
| mbpp | SAPLMA | Max | 2 | 0/2 | 1.0000 | 2 | 0.4185 | 0.3443 | 0.3443 | 0.0000 |
| mbpp | Lookback Lens | Mean | 2 | 0/2 | 2.0000 | 1 | 0.1671 | 0.1794 | 0.1794 | 0.0000 |
| mbpp | Lookback Lens | Sum | 2 | 0/2 | 2.0000 | 1 | 5.1758 | 7.3573 | 7.3573 | 0.0000 |
| mbpp | Lookback Lens | Max | 2 | 0/2 | 2.0000 | 1 | 0.7460 | 0.7513 | 0.7513 | 0.0000 |
| mbpp | ICR Probe | Mean | 2 | 0/2 | 3.0000 | 0 | 0.2543 | 0.2557 | 0.2551 | -0.0005 |
| mbpp | ICR Probe | Sum | 2 | 0/2 | 2.0000 | 1 | 8.9796 | 9.8553 | 9.8553 | 0.0000 |
| mbpp | ICR Probe | Max | 2 | 0/2 | 2.0000 | 1 | 0.2624 | 0.2629 | 0.2629 | 0.0000 |
| mbpp | HaloScope | Mean | 2 | 0/2 | 1.5000 | 2 | 0.1354 | 0.1290 | 0.0959 | -0.0331 |
| mbpp | HaloScope | Sum | 2 | 0/2 | 2.0000 | 1 | 4.3790 | 4.3536 | 4.3536 | 0.0000 |
| mbpp | HaloScope | Max | 2 | 0/2 | 1.0000 | 2 | 0.9876 | 0.9499 | 0.9499 | 0.0000 |
| humaneval | Direct model | Direct | 2 | 0/2 | 1.0000 | — | — | — | — | — |
| humaneval | UQ Head | Mean | 2 | 0/2 | 1.0000 | 2 | 0.0882 | 0.0861 | 0.0861 | 0.0000 |
| humaneval | UQ Head | Sum | 2 | 0/2 | 3.0000 | 0 | 6.2078 | 9.4198 | 9.4198 | 0.0000 |
| humaneval | UQ Head | Max | 2 | 0/2 | 1.0000 | 2 | 0.0961 | 0.0956 | 0.0956 | 0.0000 |
| humaneval | SAPLMA | Mean | 2 | 0/2 | 3.0000 | 0 | 0.0425 | 0.0522 | 0.0522 | 0.0000 |
| humaneval | SAPLMA | Sum | 2 | 0/2 | 3.0000 | 0 | 2.9888 | 5.7282 | 5.7282 | 0.0000 |
| humaneval | SAPLMA | Max | 2 | 0/2 | 3.0000 | 0 | 0.0929 | 0.1273 | 0.1273 | 0.0000 |
| humaneval | Lookback Lens | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1593 | 0.0528 | 0.0528 | 0.0000 |
| humaneval | Lookback Lens | Sum | 2 | 0/2 | 1.0000 | 2 | 10.0861 | 5.6931 | 5.6931 | 0.0000 |
| humaneval | Lookback Lens | Max | 2 | 0/2 | 1.0000 | 2 | 0.8497 | 0.5059 | 0.5059 | 0.0000 |
| humaneval | ICR Probe | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1093 | 0.1084 | 0.1084 | 0.0000 |
| humaneval | ICR Probe | Sum | 2 | 0/2 | 3.0000 | 0 | 7.6042 | 11.8725 | 11.8671 | -0.0054 |
| humaneval | ICR Probe | Max | 2 | 0/2 | 3.0000 | 0 | 0.1150 | 0.1165 | 0.1165 | 0.0000 |
| humaneval | HaloScope | Mean | 2 | 0/2 | 2.0000 | 1 | 0.0489 | 0.0472 | 0.0472 | 0.0000 |
| humaneval | HaloScope | Sum | 2 | 0/2 | 3.0000 | 0 | 1.7718 | 5.1701 | 5.1701 | 0.0000 |
| humaneval | HaloScope | Max | 2 | 0/2 | 3.0000 | 0 | 0.9438 | 0.9848 | 0.9848 | 0.0000 |
| humaneval_java | Direct model | Direct | 2 | — | 1.0000 | — | — | — | — | — |
| humaneval_java | UQ Head | Mean | 2 | — | 3.0000 | 0 | 0.0876 | 0.0890 | 0.0890 | 0.0000 |
| humaneval_java | UQ Head | Sum | 2 | — | 3.0000 | 0 | 2.7882 | 9.4328 | 9.0465 | -0.3863 |
| humaneval_java | UQ Head | Max | 2 | — | 3.0000 | 0 | 0.0944 | 0.0974 | 0.0974 | 0.0000 |
| humaneval_java | SAPLMA | Mean | 2 | — | 1.0000 | 2 | 0.0562 | 0.0443 | 0.0443 | 0.0000 |
| humaneval_java | SAPLMA | Sum | 2 | — | 3.0000 | 0 | 1.9589 | 4.6950 | 4.5171 | -0.1779 |
| humaneval_java | SAPLMA | Max | 2 | — | 3.0000 | 0 | 0.0989 | 0.1616 | 0.1615 | -0.0001 |
| humaneval_java | Lookback Lens | Mean | 2 | — | 3.0000 | 0 | 0.0901 | 0.1610 | 0.1381 | -0.0229 |
| humaneval_java | Lookback Lens | Sum | 2 | — | 3.0000 | 0 | 2.5271 | 17.0681 | 14.1388 | -2.9293 |
| humaneval_java | Lookback Lens | Max | 2 | — | 3.0000 | 0 | 0.5007 | 0.7095 | 0.6728 | -0.0367 |
| humaneval_java | ICR Probe | Mean | 2 | — | 1.0000 | 2 | 0.0936 | 0.0922 | 0.0922 | 0.0000 |
| humaneval_java | ICR Probe | Sum | 2 | — | 3.0000 | 0 | 3.0623 | 9.7736 | 9.3658 | -0.4078 |
| humaneval_java | ICR Probe | Max | 2 | — | 1.0000 | 2 | 0.1000 | 0.0980 | 0.0980 | 0.0000 |
| humaneval_java | HaloScope | Mean | 2 | — | 1.0000 | 2 | 0.0740 | 0.0641 | 0.0641 | 0.0000 |
| humaneval_java | HaloScope | Sum | 2 | — | 3.0000 | 0 | 2.0780 | 6.7889 | 5.0698 | -1.7191 |
| humaneval_java | HaloScope | Max | 2 | — | 3.0000 | 0 | 0.7082 | 0.9924 | 0.8578 | -0.1347 |
| defects4j | Direct model | Direct | 2 | — | 1.0000 | — | — | — | — | — |
| defects4j | UQ Head | Mean | 2 | — | 3.0000 | 0 | 0.4062 | 0.7269 | 0.7144 | -0.0124 |
| defects4j | UQ Head | Sum | 2 | — | 3.0000 | 0 | 11.1897 | 62.1499 | 62.1499 | 0.0000 |
| defects4j | UQ Head | Max | 2 | — | 3.0000 | 0 | 0.7803 | 0.8808 | 0.8804 | -0.0003 |
| defects4j | SAPLMA | Mean | 2 | — | 3.0000 | 0 | 0.3740 | 0.5954 | 0.5756 | -0.0198 |
| defects4j | SAPLMA | Sum | 2 | — | 3.0000 | 0 | 8.9448 | 50.6132 | 50.4007 | -0.2125 |
| defects4j | SAPLMA | Max | 2 | — | 3.0000 | 0 | 0.5765 | 0.7588 | 0.7584 | -0.0004 |
| defects4j | Lookback Lens | Mean | 2 | — | 3.0000 | 0 | 0.3172 | 0.8952 | 0.8708 | -0.0244 |
| defects4j | Lookback Lens | Sum | 2 | — | 3.0000 | 0 | 9.7987 | 76.8025 | 76.8025 | 0.0000 |
| defects4j | Lookback Lens | Max | 2 | — | 3.0000 | 0 | 0.8296 | 0.9992 | 0.9992 | 0.0000 |
| defects4j | ICR Probe | Mean | 2 | — | 1.0000 | 2 | 0.4724 | 0.4721 | 0.4721 | 0.0000 |
| defects4j | ICR Probe | Sum | 2 | — | 3.0000 | 0 | 11.3391 | 40.3710 | 40.3710 | 0.0000 |
| defects4j | ICR Probe | Max | 2 | — | 1.0000 | 2 | 0.4734 | 0.4733 | 0.4733 | 0.0000 |
| defects4j | HaloScope | Mean | 2 | — | 3.0000 | 0 | 0.0065 | 0.0157 | 0.0155 | -0.0002 |
| defects4j | HaloScope | Sum | 2 | — | 3.0000 | 0 | 0.1146 | 1.5463 | 1.5463 | 0.0000 |
| defects4j | HaloScope | Max | 2 | — | 3.0000 | 0 | 0.0515 | 0.5573 | 0.5573 | 0.0000 |

## Line-level uncertainty

A positive label marks an emitted line that differs from the canonical solution. PR-AUC requires both classes. F1 uses an archived validation threshold. Delta is the mean paired change in maximum code-token uncertainty, guided minus direct. Python passes use archived assertions.

| Benchmark | Workflow | Estimator | Condition | PR-AUC | F1 | Delta | Lines | Positive lines | Paired tasks | Mean token uncertainty |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Threshold | UQ Head | Direct model | 0.9437 | 0.6667 | 0.0000 | 6 | 4 | 2 | 0.1874 |
| mbpp | Threshold | UQ Head | Mean | 0.9437 | 0.6667 | 0.0000 | 6 | 4 | 2 | 0.1874 |
| mbpp | Threshold | UQ Head | Sum | 0.9437 | 0.6667 | 0.0000 | 6 | 4 | 2 | 0.1874 |
| mbpp | Threshold | UQ Head | Max | 0.9437 | 0.6667 | 0.0000 | 6 | 4 | 2 | 0.1874 |
| mbpp | Threshold | SAPLMA | Direct model | 0.9437 | 0.0000 | 0.0000 | 6 | 4 | 2 | 0.2029 |
| mbpp | Threshold | SAPLMA | Mean | 0.9437 | 0.0000 | 0.0000 | 6 | 4 | 2 | 0.2029 |
| mbpp | Threshold | SAPLMA | Sum | 0.9437 | 0.0000 | 0.0000 | 6 | 4 | 2 | 0.2029 |
| mbpp | Threshold | SAPLMA | Max | 0.9437 | 0.0000 | 0.0000 | 6 | 4 | 2 | 0.2029 |
| mbpp | Threshold | Lookback Lens | Direct model | 1.0000 | 0.4000 | 0.0000 | 6 | 4 | 2 | 0.1794 |
| mbpp | Threshold | Lookback Lens | Mean | 1.0000 | 0.4000 | 0.0000 | 6 | 4 | 2 | 0.1794 |
| mbpp | Threshold | Lookback Lens | Sum | 1.0000 | 0.4000 | 0.0000 | 6 | 4 | 2 | 0.1794 |
| mbpp | Threshold | Lookback Lens | Max | 1.0000 | 0.4000 | 0.0000 | 6 | 4 | 2 | 0.1794 |
| mbpp | Threshold | ICR Probe | Direct model | 0.7667 | 0.8889 | 0.0000 | 6 | 4 | 2 | 0.2557 |
| mbpp | Threshold | ICR Probe | Mean | 0.7612 | 0.5714 | 0.0003 | 11 | 9 | 2 | 0.2551 |
| mbpp | Threshold | ICR Probe | Sum | 0.7667 | 0.8889 | 0.0000 | 6 | 4 | 2 | 0.2557 |
| mbpp | Threshold | ICR Probe | Max | 0.7667 | 0.8889 | 0.0000 | 6 | 4 | 2 | 0.2557 |
| mbpp | Threshold | HaloScope | Direct model | 0.4417 | 0.6667 | 0.0000 | 6 | 4 | 2 | 0.1290 |
| mbpp | Threshold | HaloScope | Mean | 0.6869 | 0.8889 | -0.0000 | 15 | 13 | 2 | 0.0959 |
| mbpp | Threshold | HaloScope | Sum | 0.4417 | 0.6667 | 0.0000 | 6 | 4 | 2 | 0.1290 |
| mbpp | Threshold | HaloScope | Max | 0.4417 | 0.6667 | 0.0000 | 6 | 4 | 2 | 0.1290 |
| humaneval | Threshold | UQ Head | Direct model | 0.6631 | 0.8000 | 0.0000 | 26 | 19 | 2 | 0.0861 |
| humaneval | Threshold | UQ Head | Mean | 0.6631 | 0.8000 | 0.0000 | 26 | 19 | 2 | 0.0861 |
| humaneval | Threshold | UQ Head | Sum | 0.6631 | 0.8000 | 0.0000 | 26 | 19 | 2 | 0.0861 |
| humaneval | Threshold | UQ Head | Max | 0.6631 | 0.8000 | 0.0000 | 26 | 19 | 2 | 0.0861 |
| humaneval | Threshold | SAPLMA | Direct model | 0.8534 | 0.0000 | 0.0000 | 26 | 19 | 2 | 0.0522 |
| humaneval | Threshold | SAPLMA | Mean | 0.8534 | 0.0000 | 0.0000 | 26 | 19 | 2 | 0.0522 |
| humaneval | Threshold | SAPLMA | Sum | 0.8534 | 0.0000 | 0.0000 | 26 | 19 | 2 | 0.0522 |
| humaneval | Threshold | SAPLMA | Max | 0.8534 | 0.0000 | 0.0000 | 26 | 19 | 2 | 0.0522 |
| humaneval | Threshold | Lookback Lens | Direct model | 0.7717 | 0.2609 | 0.0000 | 26 | 19 | 2 | 0.0528 |
| humaneval | Threshold | Lookback Lens | Mean | 0.7717 | 0.2609 | 0.0000 | 26 | 19 | 2 | 0.0528 |
| humaneval | Threshold | Lookback Lens | Sum | 0.7717 | 0.2609 | 0.0000 | 26 | 19 | 2 | 0.0528 |
| humaneval | Threshold | Lookback Lens | Max | 0.7717 | 0.2609 | 0.0000 | 26 | 19 | 2 | 0.0528 |
| humaneval | Threshold | ICR Probe | Direct model | 0.8612 | 0.4800 | 0.0000 | 26 | 19 | 2 | 0.1084 |
| humaneval | Threshold | ICR Probe | Mean | 0.8612 | 0.4800 | 0.0000 | 26 | 19 | 2 | 0.1084 |
| humaneval | Threshold | ICR Probe | Sum | 0.8612 | 0.4800 | 0.0000 | 26 | 19 | 2 | 0.1084 |
| humaneval | Threshold | ICR Probe | Max | 0.8612 | 0.4800 | 0.0000 | 26 | 19 | 2 | 0.1084 |
| humaneval | Threshold | HaloScope | Direct model | 0.7178 | 0.8444 | 0.0000 | 26 | 19 | 2 | 0.0472 |
| humaneval | Threshold | HaloScope | Mean | 0.7178 | 0.8444 | 0.0000 | 26 | 19 | 2 | 0.0472 |
| humaneval | Threshold | HaloScope | Sum | 0.7178 | 0.8444 | 0.0000 | 26 | 19 | 2 | 0.0472 |
| humaneval | Threshold | HaloScope | Max | 0.7178 | 0.8444 | 0.0000 | 26 | 19 | 2 | 0.0472 |
| humaneval_java | Threshold | UQ Head | Direct model | — | 0.5854 | 0.0000 | 29 | 29 | 2 | 0.0890 |
| humaneval_java | Threshold | UQ Head | Mean | — | 0.5854 | 0.0000 | 29 | 29 | 2 | 0.0890 |
| humaneval_java | Threshold | UQ Head | Sum | — | 0.5854 | 0.0002 | 29 | 29 | 2 | 0.0891 |
| humaneval_java | Threshold | UQ Head | Max | — | 0.5854 | 0.0000 | 29 | 29 | 2 | 0.0890 |
| humaneval_java | Threshold | SAPLMA | Direct model | — | 0.4324 | 0.0000 | 29 | 29 | 2 | 0.0443 |
| humaneval_java | Threshold | SAPLMA | Mean | — | 0.4324 | 0.0000 | 29 | 29 | 2 | 0.0443 |
| humaneval_java | Threshold | SAPLMA | Sum | — | 0.4324 | -0.0001 | 29 | 29 | 2 | 0.0444 |
| humaneval_java | Threshold | SAPLMA | Max | — | 0.4324 | -0.0001 | 29 | 29 | 2 | 0.0444 |
| humaneval_java | Threshold | Lookback Lens | Direct model | — | 0.4737 | 0.0000 | 29 | 29 | 2 | 0.1610 |
| humaneval_java | Threshold | Lookback Lens | Mean | — | 0.4324 | -0.0367 | 29 | 29 | 2 | 0.1381 |
| humaneval_java | Threshold | Lookback Lens | Sum | — | 0.4324 | -0.0367 | 29 | 29 | 2 | 0.1381 |
| humaneval_java | Threshold | Lookback Lens | Max | — | 0.4324 | -0.0367 | 29 | 29 | 2 | 0.1381 |
| humaneval_java | Threshold | ICR Probe | Direct model | — | 0.2424 | 0.0000 | 29 | 29 | 2 | 0.0922 |
| humaneval_java | Threshold | ICR Probe | Mean | — | 0.2424 | 0.0000 | 29 | 29 | 2 | 0.0922 |
| humaneval_java | Threshold | ICR Probe | Sum | — | 0.2353 | -0.0001 | 30 | 30 | 2 | 0.0923 |
| humaneval_java | Threshold | ICR Probe | Max | — | 0.2424 | 0.0000 | 29 | 29 | 2 | 0.0922 |
| humaneval_java | Threshold | HaloScope | Direct model | — | 0.5128 | 0.0000 | 29 | 29 | 2 | 0.0641 |
| humaneval_java | Threshold | HaloScope | Mean | — | 0.5128 | 0.0000 | 29 | 29 | 2 | 0.0641 |
| humaneval_java | Threshold | HaloScope | Sum | — | 0.4211 | -0.1347 | 30 | 30 | 2 | 0.0497 |
| humaneval_java | Threshold | HaloScope | Max | — | 0.4737 | -0.1347 | 29 | 29 | 2 | 0.0518 |
| defects4j | Threshold | UQ Head | Direct model | 0.9606 | 0.9130 | 0.0000 | 25 | 23 | 2 | 0.7269 |
| defects4j | Threshold | UQ Head | Mean | 0.9536 | 0.8936 | 0.0004 | 26 | 24 | 2 | 0.7144 |
| defects4j | Threshold | UQ Head | Sum | 0.9606 | 0.9130 | 0.0000 | 25 | 23 | 2 | 0.7269 |
| defects4j | Threshold | UQ Head | Max | 0.9586 | 0.9048 | -0.0003 | 23 | 21 | 2 | 0.7259 |
| defects4j | Threshold | SAPLMA | Direct model | 0.9523 | 0.8372 | 0.0000 | 25 | 23 | 2 | 0.5954 |
| defects4j | Threshold | SAPLMA | Mean | 0.9414 | 0.8444 | -0.0004 | 26 | 24 | 2 | 0.5756 |
| defects4j | Threshold | SAPLMA | Sum | 0.9447 | 0.8500 | -0.0004 | 23 | 21 | 2 | 0.5883 |
| defects4j | Threshold | SAPLMA | Max | 0.9414 | 0.8444 | -0.0004 | 26 | 24 | 2 | 0.5756 |
| defects4j | Threshold | Lookback Lens | Direct model | 0.9630 | 0.8889 | 0.0000 | 25 | 23 | 2 | 0.8952 |
| defects4j | Threshold | Lookback Lens | Mean | 0.9590 | 0.8444 | 0.0000 | 26 | 24 | 2 | 0.8708 |
| defects4j | Threshold | Lookback Lens | Sum | 0.9630 | 0.8889 | 0.0000 | 25 | 23 | 2 | 0.8952 |
| defects4j | Threshold | Lookback Lens | Max | 0.9630 | 0.8889 | 0.0000 | 25 | 23 | 2 | 0.8952 |
| defects4j | Threshold | ICR Probe | Direct model | 0.9386 | 0.6667 | 0.0000 | 25 | 23 | 2 | 0.4721 |
| defects4j | Threshold | ICR Probe | Mean | 0.9386 | 0.6667 | 0.0000 | 25 | 23 | 2 | 0.4721 |
| defects4j | Threshold | ICR Probe | Sum | 0.9386 | 0.6667 | 0.0000 | 25 | 23 | 2 | 0.4721 |
| defects4j | Threshold | ICR Probe | Max | 0.9386 | 0.6667 | 0.0000 | 25 | 23 | 2 | 0.4721 |
| defects4j | Threshold | HaloScope | Direct model | 0.9848 | 0.8837 | 0.0000 | 25 | 23 | 2 | 0.0157 |
| defects4j | Threshold | HaloScope | Mean | 0.9818 | 0.8718 | 0.0000 | 23 | 21 | 2 | 0.0155 |
| defects4j | Threshold | HaloScope | Sum | 0.9848 | 0.8837 | 0.0000 | 25 | 23 | 2 | 0.0157 |
| defects4j | Threshold | HaloScope | Max | 0.9848 | 0.8837 | 0.0000 | 25 | 23 | 2 | 0.0157 |

## Held-out tasks

| Benchmark | Workflow | Task IDs |
| --- | --- | --- |
| mbpp | Threshold | 569, 391 |
| humaneval | Threshold | 129, 127 |
| humaneval_java | Threshold | 114, 36 |
| defects4j | Threshold | Closure_52, Compress_30 |

Per-task results are in `E:\UGAR-models\all-methods-2026-11-29\llama-3.2-1b-instruct`.
