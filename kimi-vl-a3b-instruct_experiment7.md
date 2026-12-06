# kimi-vl-a3b-instruct experiment 7

Checkpoint revision `398eede0903cd983a2bfa0cc634e9ac1d843f375`. Inference used Original Kimi text decoder with BF16 computation, NF4 GPU decoder weights, and BF16 experts in system RAM. [Checkpoint](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct)

The run uses MBPP, HumanEval, HumanEval-Java, and Defects4J with 2 held-out tasks, up to 24 training examples, and up to 12 validation examples per benchmark. Direct generation uses a 128-token limit. Threshold regeneration tests the mean, sum, and maximum token score. Each condition starts from the same direct answer and allows up to three attempts. Gates use the 75th percentile on canonical validation answers.

Each benchmark fits fresh UQ Head, SAPLMA, Lookback Lens, ICR Probe, and HaloScope estimators. Epoch-trained probes use their defaults of 10, 3, and 15 epochs for UQ Head, SAPLMA, and ICR Probe.

Completed benchmark configurations 4 of 4. Timing totals 615 seconds of benchmark work.

## Functional results

| Benchmark | Condition | Gate | Tasks | Python passes | Mean attempts | Threshold hits | Cutoff | Mean initial gate | Mean final gate | Mean gate delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Direct model | Direct | 2 | 1/2 | 1.0000 | — | — | — | — | — |
| mbpp | UQ Head | Mean | 2 | 1/2 | 1.0000 | 2 | 0.2456 | 0.2448 | 0.2448 | 0.0000 |
| mbpp | UQ Head | Sum | 2 | 1/2 | 2.0000 | 1 | 8.7013 | 6.9804 | 6.9804 | 0.0000 |
| mbpp | UQ Head | Max | 2 | 1/2 | 1.0000 | 2 | 0.2500 | 0.2491 | 0.2491 | 0.0000 |
| mbpp | SAPLMA | Mean | 2 | 1/2 | 1.0000 | 2 | 0.0755 | 0.0369 | 0.0369 | 0.0000 |
| mbpp | SAPLMA | Sum | 2 | 1/2 | 1.0000 | 2 | 2.5659 | 1.2071 | 1.2071 | 0.0000 |
| mbpp | SAPLMA | Max | 2 | 1/2 | 1.0000 | 2 | 0.2659 | 0.1455 | 0.1455 | 0.0000 |
| mbpp | Lookback Lens | Mean | 2 | 1/2 | 2.0000 | 1 | 0.1352 | 0.0980 | 0.0980 | 0.0000 |
| mbpp | Lookback Lens | Sum | 2 | 1/2 | 1.0000 | 2 | 5.1428 | 3.1215 | 3.1215 | 0.0000 |
| mbpp | Lookback Lens | Max | 2 | 1/2 | 1.0000 | 2 | 0.7826 | 0.3582 | 0.3582 | 0.0000 |
| mbpp | ICR Probe | Mean | 2 | 1/2 | 2.0000 | 1 | 0.2642 | 0.2645 | 0.2645 | 0.0000 |
| mbpp | ICR Probe | Sum | 2 | 1/2 | 2.0000 | 1 | 9.3589 | 7.5465 | 7.5465 | 0.0000 |
| mbpp | ICR Probe | Max | 2 | 1/2 | 1.0000 | 2 | 0.2693 | 0.2683 | 0.2683 | 0.0000 |
| mbpp | HaloScope | Mean | 2 | 1/2 | 2.0000 | 1 | 0.1717 | 0.2209 | 0.2209 | 0.0000 |
| mbpp | HaloScope | Sum | 2 | 1/2 | 3.0000 | 0 | 5.0049 | 5.8397 | 5.8397 | 0.0000 |
| mbpp | HaloScope | Max | 2 | 1/2 | 1.0000 | 2 | 0.9992 | 0.9991 | 0.9991 | 0.0000 |
| humaneval | Direct model | Direct | 2 | 0/2 | 1.0000 | — | — | — | — | — |
| humaneval | UQ Head | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1025 | 0.1013 | 0.1013 | 0.0000 |
| humaneval | UQ Head | Sum | 2 | 0/2 | 3.0000 | 0 | 7.3633 | 10.7942 | 10.0993 | -0.6949 |
| humaneval | UQ Head | Max | 2 | 0/2 | 1.5000 | 2 | 0.1047 | 0.1044 | 0.1037 | -0.0007 |
| humaneval | SAPLMA | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1626 | 0.1311 | 0.1311 | 0.0000 |
| humaneval | SAPLMA | Sum | 2 | 0/2 | 3.0000 | 0 | 9.0602 | 13.9500 | 12.1313 | -1.8187 |
| humaneval | SAPLMA | Max | 2 | 0/2 | 1.0000 | 2 | 0.3289 | 0.3059 | 0.3059 | 0.0000 |
| humaneval | Lookback Lens | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1290 | 0.0345 | 0.0345 | 0.0000 |
| humaneval | Lookback Lens | Sum | 2 | 0/2 | 1.0000 | 2 | 10.2605 | 3.6943 | 3.6943 | 0.0000 |
| humaneval | Lookback Lens | Max | 2 | 0/2 | 1.0000 | 2 | 0.6752 | 0.3735 | 0.3735 | 0.0000 |
| humaneval | ICR Probe | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1053 | 0.1039 | 0.1039 | 0.0000 |
| humaneval | ICR Probe | Sum | 2 | 0/2 | 3.0000 | 0 | 7.5684 | 11.0672 | 10.3579 | -0.7093 |
| humaneval | ICR Probe | Max | 2 | 0/2 | 2.5000 | 1 | 0.1138 | 0.1142 | 0.1139 | -0.0004 |
| humaneval | HaloScope | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1175 | 0.0417 | 0.0417 | 0.0000 |
| humaneval | HaloScope | Sum | 2 | 0/2 | 3.0000 | 0 | 2.4771 | 4.4575 | 3.7321 | -0.7254 |
| humaneval | HaloScope | Max | 2 | 0/2 | 3.0000 | 0 | 0.9820 | 0.9952 | 0.9952 | -0.0000 |
| humaneval_java | Direct model | Direct | 2 | — | 1.0000 | — | — | — | — | — |
| humaneval_java | UQ Head | Mean | 2 | — | 2.5000 | 1 | 0.0952 | 0.0969 | 0.0953 | -0.0015 |
| humaneval_java | UQ Head | Sum | 2 | — | 3.0000 | 0 | 3.0476 | 6.8511 | 6.7974 | -0.0536 |
| humaneval_java | UQ Head | Max | 2 | — | 2.5000 | 1 | 0.0988 | 0.1002 | 0.0985 | -0.0017 |
| humaneval_java | SAPLMA | Mean | 2 | — | 1.0000 | 2 | 0.1776 | 0.1642 | 0.1642 | 0.0000 |
| humaneval_java | SAPLMA | Sum | 2 | — | 2.0000 | 1 | 5.6135 | 12.1329 | 12.1329 | 0.0000 |
| humaneval_java | SAPLMA | Max | 2 | — | 2.0000 | 1 | 0.2662 | 0.2574 | 0.2574 | 0.0000 |
| humaneval_java | Lookback Lens | Mean | 2 | — | 2.5000 | 1 | 0.0984 | 0.1422 | 0.1191 | -0.0231 |
| humaneval_java | Lookback Lens | Sum | 2 | — | 3.0000 | 0 | 3.1648 | 10.0866 | 9.2787 | -0.8079 |
| humaneval_java | Lookback Lens | Max | 2 | — | 3.0000 | 0 | 0.3537 | 0.4912 | 0.4304 | -0.0608 |
| humaneval_java | ICR Probe | Mean | 2 | — | 1.0000 | 2 | 0.1099 | 0.1091 | 0.1091 | 0.0000 |
| humaneval_java | ICR Probe | Sum | 2 | — | 3.0000 | 0 | 3.6234 | 7.7299 | 7.7285 | -0.0015 |
| humaneval_java | ICR Probe | Max | 2 | — | 2.0000 | 1 | 0.1172 | 0.1172 | 0.1172 | 0.0000 |
| humaneval_java | HaloScope | Mean | 2 | — | 1.0000 | 2 | 0.1332 | 0.0576 | 0.0576 | 0.0000 |
| humaneval_java | HaloScope | Sum | 2 | — | 2.0000 | 1 | 3.3196 | 4.4054 | 4.4054 | 0.0000 |
| humaneval_java | HaloScope | Max | 2 | — | 2.5000 | 1 | 0.9910 | 0.9954 | 0.9155 | -0.0799 |
| defects4j | Direct model | Direct | 2 | — | 1.0000 | — | — | — | — | — |
| defects4j | UQ Head | Mean | 2 | — | 3.0000 | 0 | 0.4394 | 0.4809 | 0.4809 | 0.0000 |
| defects4j | UQ Head | Sum | 2 | — | 3.0000 | 0 | 11.1080 | 41.6238 | 41.6238 | 0.0000 |
| defects4j | UQ Head | Max | 2 | — | 3.0000 | 0 | 0.4666 | 0.5060 | 0.5060 | 0.0000 |
| defects4j | SAPLMA | Mean | 2 | — | 3.0000 | 0 | 0.0856 | 0.7002 | 0.7002 | 0.0000 |
| defects4j | SAPLMA | Sum | 2 | — | 3.0000 | 0 | 2.0104 | 61.6995 | 61.6995 | 0.0000 |
| defects4j | SAPLMA | Max | 2 | — | 3.0000 | 0 | 0.4498 | 0.9856 | 0.9856 | 0.0000 |
| defects4j | Lookback Lens | Mean | 2 | — | 3.0000 | 0 | 0.3439 | 0.8462 | 0.8462 | 0.0000 |
| defects4j | Lookback Lens | Sum | 2 | — | 3.0000 | 0 | 9.7288 | 72.7505 | 72.7505 | 0.0000 |
| defects4j | Lookback Lens | Max | 2 | — | 3.0000 | 0 | 0.7130 | 0.9996 | 0.9996 | 0.0000 |
| defects4j | ICR Probe | Mean | 2 | — | 3.0000 | 0 | 0.4841 | 0.4855 | 0.4855 | 0.0000 |
| defects4j | ICR Probe | Sum | 2 | — | 3.0000 | 0 | 12.0975 | 41.9901 | 41.9901 | 0.0000 |
| defects4j | ICR Probe | Max | 2 | — | 3.0000 | 0 | 0.4902 | 0.4933 | 0.4933 | 0.0000 |
| defects4j | HaloScope | Mean | 2 | — | 2.0000 | 1 | 0.0302 | 0.0293 | 0.0293 | 0.0000 |
| defects4j | HaloScope | Sum | 2 | — | 3.0000 | 0 | 0.5419 | 2.6712 | 2.6712 | 0.0000 |
| defects4j | HaloScope | Max | 2 | — | 3.0000 | 0 | 0.5313 | 0.9459 | 0.9459 | 0.0000 |

## Line-level uncertainty

A positive label marks an emitted line that differs from the canonical solution. PR-AUC requires both classes. F1 uses an archived validation threshold. Delta is the mean paired change in maximum code-token uncertainty, guided minus direct. Python passes use archived assertions.

| Benchmark | Workflow | Estimator | Condition | PR-AUC | F1 | Delta | Lines | Positive lines | Paired tasks | Mean token uncertainty |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Threshold | UQ Head | Direct model | 0.9742 | 0.8000 | 0.0000 | 8 | 6 | 2 | 0.2448 |
| mbpp | Threshold | UQ Head | Mean | 0.9742 | 0.8000 | 0.0000 | 8 | 6 | 2 | 0.2448 |
| mbpp | Threshold | UQ Head | Sum | 0.9742 | 0.8000 | 0.0000 | 8 | 6 | 2 | 0.2448 |
| mbpp | Threshold | UQ Head | Max | 0.9742 | 0.8000 | 0.0000 | 8 | 6 | 2 | 0.2448 |
| mbpp | Threshold | SAPLMA | Direct model | 0.8663 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.0369 |
| mbpp | Threshold | SAPLMA | Mean | 0.8663 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.0369 |
| mbpp | Threshold | SAPLMA | Sum | 0.8663 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.0369 |
| mbpp | Threshold | SAPLMA | Max | 0.8663 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.0369 |
| mbpp | Threshold | Lookback Lens | Direct model | 0.9742 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.0980 |
| mbpp | Threshold | Lookback Lens | Mean | 0.9742 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.0980 |
| mbpp | Threshold | Lookback Lens | Sum | 0.9742 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.0980 |
| mbpp | Threshold | Lookback Lens | Max | 0.9742 | 0.0000 | 0.0000 | 8 | 6 | 2 | 0.0980 |
| mbpp | Threshold | ICR Probe | Direct model | 0.6982 | 0.4444 | 0.0000 | 8 | 6 | 2 | 0.2645 |
| mbpp | Threshold | ICR Probe | Mean | 0.6982 | 0.4444 | 0.0000 | 8 | 6 | 2 | 0.2645 |
| mbpp | Threshold | ICR Probe | Sum | 0.6982 | 0.4444 | 0.0000 | 8 | 6 | 2 | 0.2645 |
| mbpp | Threshold | ICR Probe | Max | 0.6982 | 0.4444 | 0.0000 | 8 | 6 | 2 | 0.2645 |
| mbpp | Threshold | HaloScope | Direct model | 0.5315 | 0.4000 | 0.0000 | 8 | 6 | 2 | 0.2209 |
| mbpp | Threshold | HaloScope | Mean | 0.5315 | 0.4000 | 0.0000 | 8 | 6 | 2 | 0.2209 |
| mbpp | Threshold | HaloScope | Sum | 0.5315 | 0.4000 | 0.0000 | 8 | 6 | 2 | 0.2209 |
| mbpp | Threshold | HaloScope | Max | 0.5315 | 0.4000 | 0.0000 | 8 | 6 | 2 | 0.2209 |
| humaneval | Threshold | UQ Head | Direct model | 0.7810 | 0.7317 | 0.0000 | 29 | 20 | 2 | 0.1013 |
| humaneval | Threshold | UQ Head | Mean | 0.7810 | 0.7317 | 0.0000 | 29 | 20 | 2 | 0.1013 |
| humaneval | Threshold | UQ Head | Sum | 0.8997 | 0.6667 | -0.0007 | 31 | 26 | 2 | 0.1010 |
| humaneval | Threshold | UQ Head | Max | 0.8997 | 0.6667 | -0.0007 | 31 | 26 | 2 | 0.1010 |
| humaneval | Threshold | SAPLMA | Direct model | 0.8407 | 0.0000 | 0.0000 | 29 | 20 | 2 | 0.1311 |
| humaneval | Threshold | SAPLMA | Mean | 0.8407 | 0.0000 | 0.0000 | 29 | 20 | 2 | 0.1311 |
| humaneval | Threshold | SAPLMA | Sum | 0.8594 | 0.0000 | -0.0272 | 31 | 26 | 2 | 0.1204 |
| humaneval | Threshold | SAPLMA | Max | 0.8407 | 0.0000 | 0.0000 | 29 | 20 | 2 | 0.1311 |
| humaneval | Threshold | Lookback Lens | Direct model | 0.7831 | 0.2609 | 0.0000 | 29 | 20 | 2 | 0.0345 |
| humaneval | Threshold | Lookback Lens | Mean | 0.7831 | 0.2609 | 0.0000 | 29 | 20 | 2 | 0.0345 |
| humaneval | Threshold | Lookback Lens | Sum | 0.7831 | 0.2609 | 0.0000 | 29 | 20 | 2 | 0.0345 |
| humaneval | Threshold | Lookback Lens | Max | 0.7831 | 0.2609 | 0.0000 | 29 | 20 | 2 | 0.0345 |
| humaneval | Threshold | ICR Probe | Direct model | 0.7148 | 0.3200 | 0.0000 | 29 | 20 | 2 | 0.1039 |
| humaneval | Threshold | ICR Probe | Mean | 0.7148 | 0.3200 | 0.0000 | 29 | 20 | 2 | 0.1039 |
| humaneval | Threshold | ICR Probe | Sum | 0.8130 | 0.2000 | -0.0004 | 31 | 26 | 2 | 0.1036 |
| humaneval | Threshold | ICR Probe | Max | 0.8130 | 0.2000 | -0.0004 | 31 | 26 | 2 | 0.1036 |
| humaneval | Threshold | HaloScope | Direct model | 0.7073 | 0.5294 | 0.0000 | 29 | 20 | 2 | 0.0417 |
| humaneval | Threshold | HaloScope | Mean | 0.7073 | 0.5294 | 0.0000 | 29 | 20 | 2 | 0.0417 |
| humaneval | Threshold | HaloScope | Sum | 0.7829 | 0.7234 | -0.0000 | 31 | 26 | 2 | 0.0375 |
| humaneval | Threshold | HaloScope | Max | 0.7829 | 0.7234 | -0.0000 | 31 | 26 | 2 | 0.0375 |
| humaneval_java | Threshold | UQ Head | Direct model | — | 0.5000 | 0.0000 | 18 | 18 | 2 | 0.0969 |
| humaneval_java | Threshold | UQ Head | Mean | — | 0.3636 | -0.0017 | 18 | 18 | 2 | 0.0953 |
| humaneval_java | Threshold | UQ Head | Sum | — | 0.3636 | -0.0017 | 18 | 18 | 2 | 0.0953 |
| humaneval_java | Threshold | UQ Head | Max | — | 0.3636 | -0.0017 | 18 | 18 | 2 | 0.0953 |
| humaneval_java | Threshold | SAPLMA | Direct model | — | 0.8387 | 0.0000 | 18 | 18 | 2 | 0.1642 |
| humaneval_java | Threshold | SAPLMA | Mean | — | 0.8387 | 0.0000 | 18 | 18 | 2 | 0.1642 |
| humaneval_java | Threshold | SAPLMA | Sum | — | 0.8387 | 0.0000 | 18 | 18 | 2 | 0.1642 |
| humaneval_java | Threshold | SAPLMA | Max | — | 0.8387 | 0.0000 | 18 | 18 | 2 | 0.1642 |
| humaneval_java | Threshold | Lookback Lens | Direct model | — | 0.7143 | 0.0000 | 18 | 18 | 2 | 0.1422 |
| humaneval_java | Threshold | Lookback Lens | Mean | — | 0.7143 | -0.0608 | 18 | 18 | 2 | 0.1191 |
| humaneval_java | Threshold | Lookback Lens | Sum | — | 0.7143 | -0.0608 | 18 | 18 | 2 | 0.1191 |
| humaneval_java | Threshold | Lookback Lens | Max | — | 0.7143 | -0.0608 | 18 | 18 | 2 | 0.1191 |
| humaneval_java | Threshold | ICR Probe | Direct model | — | 0.3636 | 0.0000 | 18 | 18 | 2 | 0.1091 |
| humaneval_java | Threshold | ICR Probe | Mean | — | 0.3636 | 0.0000 | 18 | 18 | 2 | 0.1091 |
| humaneval_java | Threshold | ICR Probe | Sum | — | 0.4348 | 0.0002 | 18 | 18 | 2 | 0.1091 |
| humaneval_java | Threshold | ICR Probe | Max | — | 0.3636 | 0.0000 | 18 | 18 | 2 | 0.1091 |
| humaneval_java | Threshold | HaloScope | Direct model | — | 0.2857 | 0.0000 | 18 | 18 | 2 | 0.0576 |
| humaneval_java | Threshold | HaloScope | Mean | — | 0.2857 | 0.0000 | 18 | 18 | 2 | 0.0576 |
| humaneval_java | Threshold | HaloScope | Sum | — | 0.2857 | 0.0000 | 18 | 18 | 2 | 0.0576 |
| humaneval_java | Threshold | HaloScope | Max | — | 0.2000 | -0.0799 | 18 | 18 | 2 | 0.0535 |
| defects4j | Threshold | UQ Head | Direct model | 0.8031 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.4809 |
| defects4j | Threshold | UQ Head | Mean | 0.8031 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.4809 |
| defects4j | Threshold | UQ Head | Sum | 0.8031 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.4809 |
| defects4j | Threshold | UQ Head | Max | 0.8031 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.4809 |
| defects4j | Threshold | SAPLMA | Direct model | 0.9415 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.7002 |
| defects4j | Threshold | SAPLMA | Mean | 0.9415 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.7002 |
| defects4j | Threshold | SAPLMA | Sum | 0.9415 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.7002 |
| defects4j | Threshold | SAPLMA | Max | 0.9415 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.7002 |
| defects4j | Threshold | Lookback Lens | Direct model | 0.9199 | 0.8500 | 0.0000 | 23 | 21 | 2 | 0.8462 |
| defects4j | Threshold | Lookback Lens | Mean | 0.9199 | 0.8500 | 0.0000 | 23 | 21 | 2 | 0.8462 |
| defects4j | Threshold | Lookback Lens | Sum | 0.9199 | 0.8500 | 0.0000 | 23 | 21 | 2 | 0.8462 |
| defects4j | Threshold | Lookback Lens | Max | 0.9199 | 0.8500 | 0.0000 | 23 | 21 | 2 | 0.8462 |
| defects4j | Threshold | ICR Probe | Direct model | 0.9731 | 0.8718 | 0.0000 | 23 | 21 | 2 | 0.4855 |
| defects4j | Threshold | ICR Probe | Mean | 0.9731 | 0.8718 | 0.0000 | 23 | 21 | 2 | 0.4855 |
| defects4j | Threshold | ICR Probe | Sum | 0.9731 | 0.8718 | 0.0000 | 23 | 21 | 2 | 0.4855 |
| defects4j | Threshold | ICR Probe | Max | 0.9731 | 0.8718 | 0.0000 | 23 | 21 | 2 | 0.4855 |
| defects4j | Threshold | HaloScope | Direct model | 0.9648 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.0293 |
| defects4j | Threshold | HaloScope | Mean | 0.9648 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.0293 |
| defects4j | Threshold | HaloScope | Sum | 0.9648 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.0293 |
| defects4j | Threshold | HaloScope | Max | 0.9648 | 0.9048 | 0.0000 | 23 | 21 | 2 | 0.0293 |

## Held-out tasks

| Benchmark | Workflow | Task IDs |
| --- | --- | --- |
| mbpp | Threshold | 569, 391 |
| humaneval | Threshold | 129, 127 |
| humaneval_java | Threshold | 114, 36 |
| defects4j | Threshold | Closure_52, Compress_30 |

Per-task results are in `E:\UGAR-models\all-methods-2026-11-29\kimi-vl-a3b-instruct`.
