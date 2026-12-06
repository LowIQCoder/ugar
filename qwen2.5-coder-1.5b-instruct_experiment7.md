# qwen2.5-coder-1.5b-instruct experiment 7

Checkpoint revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`. Inference used bfloat16. [Checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)

The run uses MBPP, HumanEval, HumanEval-Java, and Defects4J with 2 held-out tasks, up to 24 training examples, and up to 12 validation examples per benchmark. Direct generation uses a 128-token limit. Threshold regeneration tests the mean, sum, and maximum token score. Each condition starts from the same direct answer and allows up to three attempts. Gates use the 75th percentile on canonical validation answers.

Each benchmark fits fresh UQ Head, SAPLMA, Lookback Lens, ICR Probe, and HaloScope estimators. Epoch-trained probes use their defaults of 10, 3, and 15 epochs for UQ Head, SAPLMA, and ICR Probe.

Completed benchmark configurations 4 of 4. Timing totals 109 seconds of benchmark work.

## Functional results

| Benchmark | Condition | Gate | Tasks | Python passes | Mean attempts | Threshold hits | Cutoff | Mean initial gate | Mean final gate | Mean gate delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Direct model | Direct | 2 | 1/2 | 1.0000 | — | — | — | — | — |
| mbpp | UQ Head | Mean | 2 | 1/2 | 1.0000 | 2 | 0.2230 | 0.2194 | 0.2194 | 0.0000 |
| mbpp | UQ Head | Sum | 2 | 1/2 | 2.0000 | 1 | 7.8015 | 7.6208 | 7.6208 | 0.0000 |
| mbpp | UQ Head | Max | 2 | 1/2 | 1.0000 | 2 | 0.2495 | 0.2400 | 0.2400 | 0.0000 |
| mbpp | SAPLMA | Mean | 2 | 1/2 | 1.0000 | 2 | 0.0417 | 0.0139 | 0.0139 | 0.0000 |
| mbpp | SAPLMA | Sum | 2 | 1/2 | 1.0000 | 2 | 1.3853 | 0.6459 | 0.6459 | 0.0000 |
| mbpp | SAPLMA | Max | 2 | 1/2 | 1.0000 | 2 | 0.2632 | 0.1357 | 0.1357 | 0.0000 |
| mbpp | Lookback Lens | Mean | 2 | 1/2 | 2.0000 | 1 | 0.1183 | 0.0858 | 0.0858 | 0.0000 |
| mbpp | Lookback Lens | Sum | 2 | 1/2 | 2.0000 | 1 | 3.8068 | 3.8781 | 3.8781 | 0.0000 |
| mbpp | Lookback Lens | Max | 2 | 1/2 | 2.0000 | 1 | 0.6360 | 0.4611 | 0.4611 | 0.0000 |
| mbpp | ICR Probe | Mean | 2 | 1/2 | 1.0000 | 2 | 0.2646 | 0.2631 | 0.2631 | 0.0000 |
| mbpp | ICR Probe | Sum | 2 | 1/2 | 2.0000 | 1 | 9.3274 | 9.0803 | 9.0803 | 0.0000 |
| mbpp | ICR Probe | Max | 2 | 1/2 | 1.0000 | 2 | 0.2850 | 0.2753 | 0.2753 | 0.0000 |
| mbpp | HaloScope | Mean | 2 | 0/2 | 2.0000 | 1 | 0.1506 | 0.1269 | 0.1184 | -0.0085 |
| mbpp | HaloScope | Sum | 2 | 1/2 | 1.0000 | 2 | 4.6479 | 3.7061 | 3.7061 | 0.0000 |
| mbpp | HaloScope | Max | 2 | 1/2 | 2.0000 | 1 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| humaneval | Direct model | Direct | 2 | 0/2 | 1.0000 | — | — | — | — | — |
| humaneval | UQ Head | Mean | 2 | 0/2 | 1.0000 | 2 | 0.0905 | 0.0831 | 0.0831 | 0.0000 |
| humaneval | UQ Head | Sum | 2 | 0/2 | 3.0000 | 0 | 6.3862 | 8.6850 | 8.6850 | 0.0000 |
| humaneval | UQ Head | Max | 2 | 0/2 | 1.0000 | 2 | 0.0995 | 0.0936 | 0.0936 | 0.0000 |
| humaneval | SAPLMA | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1257 | 0.0989 | 0.0989 | 0.0000 |
| humaneval | SAPLMA | Sum | 2 | 0/2 | 3.0000 | 0 | 8.2890 | 10.3698 | 10.3698 | 0.0000 |
| humaneval | SAPLMA | Max | 2 | 0/2 | 1.0000 | 2 | 0.4097 | 0.3293 | 0.3293 | 0.0000 |
| humaneval | Lookback Lens | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1718 | 0.0819 | 0.0819 | 0.0000 |
| humaneval | Lookback Lens | Sum | 2 | 0/2 | 1.0000 | 2 | 12.6823 | 8.4676 | 8.4676 | 0.0000 |
| humaneval | Lookback Lens | Max | 2 | 0/2 | 1.0000 | 2 | 0.7644 | 0.5421 | 0.5421 | 0.0000 |
| humaneval | ICR Probe | Mean | 2 | 0/2 | 1.0000 | 2 | 0.1072 | 0.1053 | 0.1053 | 0.0000 |
| humaneval | ICR Probe | Sum | 2 | 0/2 | 3.0000 | 0 | 7.6856 | 11.0097 | 11.0097 | 0.0000 |
| humaneval | ICR Probe | Max | 2 | 0/2 | 1.5000 | 2 | 0.1304 | 0.1310 | 0.1262 | -0.0048 |
| humaneval | HaloScope | Mean | 2 | 0/2 | 1.0000 | 2 | 0.0476 | 0.0185 | 0.0185 | 0.0000 |
| humaneval | HaloScope | Sum | 2 | 0/2 | 3.0000 | 0 | 1.1654 | 1.9347 | 1.9347 | 0.0000 |
| humaneval | HaloScope | Max | 2 | 0/2 | 3.0000 | 0 | 0.7617 | 0.9578 | 0.9578 | 0.0000 |
| humaneval_java | Direct model | Direct | 2 | — | 1.0000 | — | — | — | — | — |
| humaneval_java | UQ Head | Mean | 2 | — | 2.5000 | 1 | 0.0932 | 0.0946 | 0.0912 | -0.0034 |
| humaneval_java | UQ Head | Sum | 2 | — | 2.0000 | 1 | 2.7881 | 1.6662 | 1.6654 | -0.0007 |
| humaneval_java | UQ Head | Max | 2 | — | 2.0000 | 1 | 0.1021 | 0.1016 | 0.1015 | -0.0001 |
| humaneval_java | SAPLMA | Mean | 2 | — | 1.0000 | 2 | 0.2153 | 0.1416 | 0.1416 | 0.0000 |
| humaneval_java | SAPLMA | Sum | 2 | — | 1.0000 | 2 | 6.1844 | 2.4464 | 2.4464 | 0.0000 |
| humaneval_java | SAPLMA | Max | 2 | — | 1.0000 | 2 | 0.3931 | 0.2152 | 0.2152 | 0.0000 |
| humaneval_java | Lookback Lens | Mean | 2 | — | 2.0000 | 1 | 0.0781 | 0.1043 | 0.1041 | -0.0002 |
| humaneval_java | Lookback Lens | Sum | 2 | — | 2.0000 | 1 | 1.9191 | 2.6642 | 2.6591 | -0.0051 |
| humaneval_java | Lookback Lens | Max | 2 | — | 2.0000 | 1 | 0.2975 | 0.3219 | 0.3219 | 0.0000 |
| humaneval_java | ICR Probe | Mean | 2 | — | 2.0000 | 1 | 0.0650 | 0.0660 | 0.0645 | -0.0014 |
| humaneval_java | ICR Probe | Sum | 2 | — | 1.0000 | 2 | 2.0902 | 1.1282 | 1.1282 | 0.0000 |
| humaneval_java | ICR Probe | Max | 2 | — | 1.5000 | 2 | 0.0806 | 0.0769 | 0.0726 | -0.0043 |
| humaneval_java | HaloScope | Mean | 2 | — | 1.0000 | 2 | 0.1402 | 0.0053 | 0.0053 | 0.0000 |
| humaneval_java | HaloScope | Sum | 2 | — | 1.0000 | 2 | 3.7275 | 0.1402 | 0.1402 | 0.0000 |
| humaneval_java | HaloScope | Max | 2 | — | 1.0000 | 2 | 0.9994 | 0.1334 | 0.1334 | 0.0000 |
| defects4j | Direct model | Direct | 2 | — | 1.0000 | — | — | — | — | — |
| defects4j | UQ Head | Mean | 2 | — | 2.0000 | 1 | 0.4680 | 0.4802 | 0.4802 | 0.0000 |
| defects4j | UQ Head | Sum | 2 | — | 2.0000 | 1 | 11.4058 | 28.4856 | 28.4856 | 0.0000 |
| defects4j | UQ Head | Max | 2 | — | 2.0000 | 1 | 0.4926 | 0.5017 | 0.5017 | 0.0000 |
| defects4j | SAPLMA | Mean | 2 | — | 3.0000 | 0 | 0.2340 | 0.5666 | 0.5666 | 0.0000 |
| defects4j | SAPLMA | Sum | 2 | — | 2.0000 | 1 | 4.9454 | 45.7897 | 45.7897 | 0.0000 |
| defects4j | SAPLMA | Max | 2 | — | 2.0000 | 1 | 0.8953 | 0.8232 | 0.8232 | 0.0000 |
| defects4j | Lookback Lens | Mean | 2 | — | 2.0000 | 1 | 0.3449 | 0.6094 | 0.6094 | 0.0000 |
| defects4j | Lookback Lens | Sum | 2 | — | 2.0000 | 1 | 7.1975 | 51.0060 | 51.0060 | 0.0000 |
| defects4j | Lookback Lens | Max | 2 | — | 2.0000 | 1 | 0.8068 | 0.8083 | 0.8083 | 0.0000 |
| defects4j | ICR Probe | Mean | 2 | — | 3.0000 | 0 | 0.4693 | 0.4745 | 0.4744 | -0.0001 |
| defects4j | ICR Probe | Sum | 2 | — | 2.0000 | 1 | 11.2044 | 27.6761 | 27.6761 | 0.0000 |
| defects4j | ICR Probe | Max | 2 | — | 2.0000 | 1 | 0.4838 | 0.4867 | 0.4867 | 0.0000 |
| defects4j | HaloScope | Mean | 2 | — | 3.0000 | 0 | 0.0001 | 0.0953 | 0.0189 | -0.0764 |
| defects4j | HaloScope | Sum | 2 | — | 3.0000 | 0 | 0.0017 | 1.8511 | 1.8511 | 0.0000 |
| defects4j | HaloScope | Max | 2 | — | 3.0000 | 0 | 0.0013 | 0.9967 | 0.9860 | -0.0107 |

## Line-level uncertainty

A positive label marks an emitted line that differs from the canonical solution. PR-AUC requires both classes. F1 uses an archived validation threshold. Delta is the mean paired change in maximum code-token uncertainty, guided minus direct. Python passes use archived assertions.

| Benchmark | Workflow | Estimator | Condition | PR-AUC | F1 | Delta | Lines | Positive lines | Paired tasks | Mean token uncertainty |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mbpp | Threshold | UQ Head | Direct model | 0.9799 | 0.6667 | 0.0000 | 12 | 10 | 2 | 0.2194 |
| mbpp | Threshold | UQ Head | Mean | 0.9799 | 0.6667 | 0.0000 | 12 | 10 | 2 | 0.2194 |
| mbpp | Threshold | UQ Head | Sum | 0.9799 | 0.6667 | 0.0000 | 12 | 10 | 2 | 0.2194 |
| mbpp | Threshold | UQ Head | Max | 0.9799 | 0.6667 | 0.0000 | 12 | 10 | 2 | 0.2194 |
| mbpp | Threshold | SAPLMA | Direct model | 0.9681 | 0.0000 | 0.0000 | 12 | 10 | 2 | 0.0139 |
| mbpp | Threshold | SAPLMA | Mean | 0.9681 | 0.0000 | 0.0000 | 12 | 10 | 2 | 0.0139 |
| mbpp | Threshold | SAPLMA | Sum | 0.9681 | 0.0000 | 0.0000 | 12 | 10 | 2 | 0.0139 |
| mbpp | Threshold | SAPLMA | Max | 0.9681 | 0.0000 | 0.0000 | 12 | 10 | 2 | 0.0139 |
| mbpp | Threshold | Lookback Lens | Direct model | 0.8905 | 0.1818 | 0.0000 | 12 | 10 | 2 | 0.0858 |
| mbpp | Threshold | Lookback Lens | Mean | 0.8905 | 0.1818 | 0.0000 | 12 | 10 | 2 | 0.0858 |
| mbpp | Threshold | Lookback Lens | Sum | 0.8905 | 0.1818 | 0.0000 | 12 | 10 | 2 | 0.0858 |
| mbpp | Threshold | Lookback Lens | Max | 0.8905 | 0.1818 | 0.0000 | 12 | 10 | 2 | 0.0858 |
| mbpp | Threshold | ICR Probe | Direct model | 0.7535 | 0.0000 | 0.0000 | 12 | 10 | 2 | 0.2631 |
| mbpp | Threshold | ICR Probe | Mean | 0.7535 | 0.0000 | 0.0000 | 12 | 10 | 2 | 0.2631 |
| mbpp | Threshold | ICR Probe | Sum | 0.7535 | 0.0000 | 0.0000 | 12 | 10 | 2 | 0.2631 |
| mbpp | Threshold | ICR Probe | Max | 0.7535 | 0.0000 | 0.0000 | 12 | 10 | 2 | 0.2631 |
| mbpp | Threshold | HaloScope | Direct model | 0.6377 | 0.7368 | 0.0000 | 12 | 10 | 2 | 0.1269 |
| mbpp | Threshold | HaloScope | Mean | 0.7999 | 0.8421 | 0.0000 | 22 | 20 | 2 | 0.1184 |
| mbpp | Threshold | HaloScope | Sum | 0.6377 | 0.7368 | 0.0000 | 12 | 10 | 2 | 0.1269 |
| mbpp | Threshold | HaloScope | Max | 0.6377 | 0.7368 | 0.0000 | 12 | 10 | 2 | 0.1269 |
| humaneval | Threshold | UQ Head | Direct model | 0.9129 | 0.0000 | 0.0000 | 26 | 21 | 2 | 0.0831 |
| humaneval | Threshold | UQ Head | Mean | 0.9129 | 0.0000 | 0.0000 | 26 | 21 | 2 | 0.0831 |
| humaneval | Threshold | UQ Head | Sum | 0.9129 | 0.0000 | 0.0000 | 26 | 21 | 2 | 0.0831 |
| humaneval | Threshold | UQ Head | Max | 0.9129 | 0.0000 | 0.0000 | 26 | 21 | 2 | 0.0831 |
| humaneval | Threshold | SAPLMA | Direct model | 0.8196 | 0.0909 | 0.0000 | 26 | 21 | 2 | 0.0989 |
| humaneval | Threshold | SAPLMA | Mean | 0.8196 | 0.0909 | 0.0000 | 26 | 21 | 2 | 0.0989 |
| humaneval | Threshold | SAPLMA | Sum | 0.8196 | 0.0909 | 0.0000 | 26 | 21 | 2 | 0.0989 |
| humaneval | Threshold | SAPLMA | Max | 0.8196 | 0.0909 | 0.0000 | 26 | 21 | 2 | 0.0989 |
| humaneval | Threshold | Lookback Lens | Direct model | 0.8614 | 0.5161 | 0.0000 | 26 | 21 | 2 | 0.0819 |
| humaneval | Threshold | Lookback Lens | Mean | 0.8614 | 0.5161 | 0.0000 | 26 | 21 | 2 | 0.0819 |
| humaneval | Threshold | Lookback Lens | Sum | 0.8614 | 0.5161 | 0.0000 | 26 | 21 | 2 | 0.0819 |
| humaneval | Threshold | Lookback Lens | Max | 0.8614 | 0.5161 | 0.0000 | 26 | 21 | 2 | 0.0819 |
| humaneval | Threshold | ICR Probe | Direct model | 0.7521 | 0.2400 | 0.0000 | 26 | 21 | 2 | 0.1053 |
| humaneval | Threshold | ICR Probe | Mean | 0.7521 | 0.2400 | 0.0000 | 26 | 21 | 2 | 0.1053 |
| humaneval | Threshold | ICR Probe | Sum | 0.7521 | 0.2400 | 0.0000 | 26 | 21 | 2 | 0.1053 |
| humaneval | Threshold | ICR Probe | Max | 0.8582 | 0.2400 | -0.0048 | 27 | 22 | 2 | 0.1050 |
| humaneval | Threshold | HaloScope | Direct model | 0.7878 | 0.8372 | 0.0000 | 26 | 21 | 2 | 0.0185 |
| humaneval | Threshold | HaloScope | Mean | 0.7878 | 0.8372 | 0.0000 | 26 | 21 | 2 | 0.0185 |
| humaneval | Threshold | HaloScope | Sum | 0.7878 | 0.8372 | 0.0000 | 26 | 21 | 2 | 0.0185 |
| humaneval | Threshold | HaloScope | Max | 0.7878 | 0.8372 | 0.0000 | 26 | 21 | 2 | 0.0185 |
| humaneval_java | Threshold | UQ Head | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 | 0.0946 |
| humaneval_java | Threshold | UQ Head | Mean | — | 0.8000 | -0.0042 | 3 | 3 | 2 | 0.0912 |
| humaneval_java | Threshold | UQ Head | Sum | — | 0.8000 | -0.0001 | 3 | 3 | 2 | 0.0946 |
| humaneval_java | Threshold | UQ Head | Max | — | 0.8000 | -0.0001 | 3 | 3 | 2 | 0.0946 |
| humaneval_java | Threshold | SAPLMA | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 | 0.1416 |
| humaneval_java | Threshold | SAPLMA | Mean | — | 0.8000 | 0.0000 | 3 | 3 | 2 | 0.1416 |
| humaneval_java | Threshold | SAPLMA | Sum | — | 0.8000 | 0.0000 | 3 | 3 | 2 | 0.1416 |
| humaneval_java | Threshold | SAPLMA | Max | — | 0.8000 | 0.0000 | 3 | 3 | 2 | 0.1416 |
| humaneval_java | Threshold | Lookback Lens | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 | 0.1043 |
| humaneval_java | Threshold | Lookback Lens | Mean | — | 0.8000 | 0.0034 | 3 | 3 | 2 | 0.1041 |
| humaneval_java | Threshold | Lookback Lens | Sum | — | 0.8000 | 0.0034 | 3 | 3 | 2 | 0.1041 |
| humaneval_java | Threshold | Lookback Lens | Max | — | 0.8000 | 0.0000 | 3 | 3 | 2 | 0.1043 |
| humaneval_java | Threshold | ICR Probe | Direct model | — | 0.8000 | 0.0000 | 3 | 3 | 2 | 0.0660 |
| humaneval_java | Threshold | ICR Probe | Mean | — | 0.8000 | 0.0020 | 3 | 3 | 2 | 0.0645 |
| humaneval_java | Threshold | ICR Probe | Sum | — | 0.8000 | 0.0000 | 3 | 3 | 2 | 0.0660 |
| humaneval_java | Threshold | ICR Probe | Max | — | 0.8000 | -0.0043 | 3 | 3 | 2 | 0.0658 |
| humaneval_java | Threshold | HaloScope | Direct model | — | 0.5000 | 0.0000 | 3 | 3 | 2 | 0.0053 |
| humaneval_java | Threshold | HaloScope | Mean | — | 0.5000 | 0.0000 | 3 | 3 | 2 | 0.0053 |
| humaneval_java | Threshold | HaloScope | Sum | — | 0.5000 | 0.0000 | 3 | 3 | 2 | 0.0053 |
| humaneval_java | Threshold | HaloScope | Max | — | 0.5000 | 0.0000 | 3 | 3 | 2 | 0.0053 |
| defects4j | Threshold | UQ Head | Direct model | 0.8071 | 0.7407 | 0.0000 | 17 | 15 | 2 | 0.4802 |
| defects4j | Threshold | UQ Head | Mean | 0.8071 | 0.7407 | 0.0000 | 17 | 15 | 2 | 0.4802 |
| defects4j | Threshold | UQ Head | Sum | 0.8071 | 0.7407 | 0.0000 | 17 | 15 | 2 | 0.4802 |
| defects4j | Threshold | UQ Head | Max | 0.8071 | 0.7407 | 0.0000 | 17 | 15 | 2 | 0.4802 |
| defects4j | Threshold | SAPLMA | Direct model | 0.8815 | 0.8276 | 0.0000 | 17 | 15 | 2 | 0.5666 |
| defects4j | Threshold | SAPLMA | Mean | 0.8815 | 0.8276 | 0.0000 | 17 | 15 | 2 | 0.5666 |
| defects4j | Threshold | SAPLMA | Sum | 0.8815 | 0.8276 | 0.0000 | 17 | 15 | 2 | 0.5666 |
| defects4j | Threshold | SAPLMA | Max | 0.8815 | 0.8276 | 0.0000 | 17 | 15 | 2 | 0.5666 |
| defects4j | Threshold | Lookback Lens | Direct model | 0.9124 | 0.7857 | 0.0000 | 17 | 15 | 2 | 0.6094 |
| defects4j | Threshold | Lookback Lens | Mean | 0.9124 | 0.7857 | 0.0000 | 17 | 15 | 2 | 0.6094 |
| defects4j | Threshold | Lookback Lens | Sum | 0.9124 | 0.7857 | 0.0000 | 17 | 15 | 2 | 0.6094 |
| defects4j | Threshold | Lookback Lens | Max | 0.9124 | 0.7857 | 0.0000 | 17 | 15 | 2 | 0.6094 |
| defects4j | Threshold | ICR Probe | Direct model | 0.7786 | 0.8276 | 0.0000 | 17 | 15 | 2 | 0.4745 |
| defects4j | Threshold | ICR Probe | Mean | 0.8262 | 0.7619 | 0.0042 | 26 | 24 | 2 | 0.4744 |
| defects4j | Threshold | ICR Probe | Sum | 0.7786 | 0.8276 | 0.0000 | 17 | 15 | 2 | 0.4745 |
| defects4j | Threshold | ICR Probe | Max | 0.7786 | 0.8276 | 0.0000 | 17 | 15 | 2 | 0.4745 |
| defects4j | Threshold | HaloScope | Direct model | 0.9833 | 0.9375 | 0.0000 | 17 | 15 | 2 | 0.0953 |
| defects4j | Threshold | HaloScope | Mean | 0.9759 | 0.9167 | -0.0107 | 26 | 24 | 2 | 0.0189 |
| defects4j | Threshold | HaloScope | Sum | 0.9833 | 0.9375 | 0.0000 | 17 | 15 | 2 | 0.0953 |
| defects4j | Threshold | HaloScope | Max | 0.9759 | 0.9167 | -0.0107 | 26 | 24 | 2 | 0.0189 |

## Held-out tasks

| Benchmark | Workflow | Task IDs |
| --- | --- | --- |
| mbpp | Threshold | 569, 391 |
| humaneval | Threshold | 129, 127 |
| humaneval_java | Threshold | 114, 36 |
| defects4j | Threshold | Closure_52, Compress_30 |

Per-task results are in `E:\UGAR-models\all-methods-2026-11-29\qwen2.5-coder-1.5b-instruct`.
