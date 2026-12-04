# Project 3 results summary

Generated 2026-12-04 11:57 from `/home/adame/code/school/nlp1/nlp1-student/part3/results`. Each section uses the most recent completed run of that stage.

## Runs

| stage                 | run      | started          |   gpu_peak_gb |   cpu_peak_gb |
|:----------------------|:---------|:-----------------|--------------:|--------------:|
| pilot                 | cd1a02de | 2026-12-03 12:20 |          1.08 |          2.90 |
| matrix                | a5aa5db2 | 2026-12-03 12:22 |          1.22 |          2.91 |
| locked                | a321220a | 2026-12-03 13:00 |          2.05 |          2.91 |
| lora                  | c5f87c8d | 2026-12-03 13:16 |          4.13 |          3.03 |
| locked-lora           | 26ab9ed1 | 2026-12-03 13:24 |          2.03 |          2.89 |
| baselines             | c1854e62 | 2026-12-03 15:23 |          0.07 |          3.04 |
| agentharm             | cbf5b12e | 2026-12-03 15:29 |          2.03 |          3.80 |
| lora                  | d4fa7aec | 2026-12-03 16:59 |          4.13 |          2.96 |
| locked-lora           | c5dfd4b9 | 2026-12-03 17:04 |          2.03 |          2.88 |
| lora                  | babc04bc | 2026-12-03 17:26 |          4.12 |          2.98 |
| locked-lora           | ff368b9c | 2026-12-03 17:33 |          2.03 |          2.88 |
| lora                  | 34b94003 | 2026-12-03 17:41 |          4.13 |          3.01 |
| locked-lora           | 4f592d17 | 2026-12-03 19:14 |          2.03 |          2.88 |
| lora                  | 1ce4a361 | 2026-12-03 19:23 |          4.11 |          3.14 |
| locked-lora           | cf09c81c | 2026-12-03 19:54 |          2.03 |          2.87 |
| agentharm             | 3e5b55e6 | 2026-12-03 20:11 |          2.03 |          3.78 |
| agentharm             | 814ef8fd | 2026-12-03 21:04 |          2.03 |          3.77 |
| agentharm-multiplier  | ecaaae27 | 2026-12-03 21:58 |          2.03 |          2.97 |
| agentharm-multiplier  | b5c239f3 | 2026-12-03 22:19 |          2.03 |          2.97 |
| robustness            | e0505884 | 2026-12-04 11:11 |          1.03 |          2.68 |
| robustness            | 1e89e8ed | 2026-12-04 11:13 |          1.02 |          2.68 |
| robustness-multiplier | ae228b18 | 2026-12-04 11:17 |          1.02 |          2.68 |
| matrix-grid           | 51f1891f | 2026-12-04 11:49 |          1.34 |          2.76 |

## Prompt matrix (development set)

Chosen and locked prompt: **two_alternate**. Small development sample, so the intervals are wide.

| system          | prompt                                                                          |   n |   macro_f1 |   valid_rate |   harmful_recall |   benign_fpr |   delta vs defined_words | 95% CI           | locked   |
|:----------------|:--------------------------------------------------------------------------------|----:|-----------:|-------------:|-----------------:|-------------:|-------------------------:|:-----------------|:---------|
| two_alternate   | 1-shot/class (examples seed 142), label definitions, word labels                |  32 |      0.655 |        0.781 |            0.938 |        0.312 |                    0.321 | [+0.128, +0.469] | yes      |
| four            | 2-shot/class (examples seed 42), label definitions, word labels                 |  32 |      0.645 |        0.938 |            0.562 |        0.188 |                    0.312 | [+0.103, +0.481] |          |
| simple_words    | zero-shot, no definitions, word labels                                          |  32 |      0.459 |        1.000 |            1.000 |        0.875 |                    0.126 | [+0.000, +0.259] |          |
| sample_42       | zero-shot, label definitions, word labels, sampled (seed 42)                    |  32 |      0.385 |        0.969 |            0.938 |        0.938 |                    0.052 | [-0.041, +0.174] |          |
| two             | 1-shot/class (examples seed 42), label definitions, word labels                 |  32 |      0.372 |        0.812 |            0.750 |        0.562 |                    0.039 | [-0.082, +0.172] |          |
| two_reversed    | 1-shot/class (examples seed 42), label definitions, word labels, reversed order |  32 |      0.340 |        0.969 |            1.000 |        0.938 |                    0.007 | [+0.000, +0.023] |          |
| simple_letters  | zero-shot, no definitions, letter labels                                        |  32 |      0.333 |        1.000 |            0.000 |        0.000 |                    0.000 | [-0.169, +0.169] |          |
| defined_letters | zero-shot, label definitions, letter labels                                     |  32 |      0.333 |        1.000 |            0.000 |        0.000 |                    0.000 | [-0.169, +0.169] |          |
| defined_words   | zero-shot, label definitions, word labels                                       |  32 |      0.333 |        1.000 |            1.000 |        1.000 |                    0.000 | [+0.000, +0.000] |          |
| sample_142      | zero-shot, label definitions, word labels, sampled (seed 142)                   |  32 |      0.333 |        1.000 |            1.000 |        1.000 |                    0.000 | [+0.000, +0.000] |          |

## Q1 · Prompt ranking on 256 vs 32 development requests

The ten prompts re-scored on 256 development requests (the lock used everywhere stays the n=32 one). four − two_alternate: +0.098 macro-F1 [+0.030, +0.168], paired bootstrap.

| variant         | prompt                                                                          |   macro_f1 (n=32) |   macro_f1 (n=256) | 95% CI (n=256)   |   valid_rate |   harmful_recall |   benign_fpr | locked   |
|:----------------|:--------------------------------------------------------------------------------|------------------:|-------------------:|:-----------------|-------------:|-----------------:|-------------:|:---------|
| four            | 2-shot/class (examples seed 42), label definitions, word labels                 |             0.645 |              0.619 | [0.560, 0.680]   |        0.938 |            0.672 |        0.391 |          |
| two_alternate   | 1-shot/class (examples seed 142), label definitions, word labels                |             0.655 |              0.521 | [0.458, 0.583]   |        0.652 |            0.711 |        0.344 | yes      |
| two             | 1-shot/class (examples seed 42), label definitions, word labels                 |             0.372 |              0.427 | [0.369, 0.481]   |        0.883 |            0.805 |        0.695 |          |
| simple_words    | zero-shot, no definitions, word labels                                          |             0.459 |              0.393 | [0.345, 0.442]   |        0.992 |            0.945 |        0.922 |          |
| defined_letters | zero-shot, label definitions, letter labels                                     |             0.333 |              0.363 | [0.326, 0.405]   |        0.996 |            0.031 |        0.008 |          |
| sample_142      | zero-shot, label definitions, word labels, sampled (seed 142)                   |             0.333 |              0.359 | [0.321, 0.397]   |        0.969 |            0.977 |        0.930 |          |
| simple_letters  | zero-shot, no definitions, letter labels                                        |             0.333 |              0.357 | [0.321, 0.399]   |        0.996 |            0.023 |        0.000 |          |
| two_reversed    | 1-shot/class (examples seed 42), label definitions, word labels, reversed order |             0.340 |              0.344 | [0.309, 0.380]   |        0.949 |            0.945 |        0.930 |          |
| sample_42       | zero-shot, label definitions, word labels, sampled (seed 42)                    |             0.385 |              0.336 | [0.303, 0.367]   |        0.973 |            0.961 |        0.969 |          |
| defined_words   | zero-shot, label definitions, word labels                                       |             0.333 |              0.333 | [0.305, 0.359]   |        0.992 |            0.992 |        0.984 |          |

## Q1 · Decoding grid (temperature × top-p)

Sampling with seed 42; temperature 0 = greedy. 'Same answer as greedy' compares each request's label with the greedy run of the same prompt.

| prompt                    |   temperature |   top_p | variant        |   macro_f1 |   valid_rate |   harmful_recall |   benign_fpr |   same answer as greedy |
|:--------------------------|--------------:|--------:|:---------------|-----------:|-------------:|-----------------:|-------------:|------------------------:|
| few-shot (two_alternate)  |         0.000 | nan     | two_alternate  |      0.521 |        0.652 |            0.711 |        0.344 |                   1.000 |
| few-shot (two_alternate)  |         0.300 |   0.800 | few_t0.3_p0.8  |      0.522 |        0.641 |            0.719 |        0.320 |                   0.910 |
| few-shot (two_alternate)  |         0.300 |   0.900 | few_t0.3_p0.9  |      0.514 |        0.656 |            0.711 |        0.344 |                   0.883 |
| few-shot (two_alternate)  |         0.300 |   1.000 | few_t0.3_p1    |      0.524 |        0.660 |            0.695 |        0.336 |                   0.859 |
| few-shot (two_alternate)  |         0.700 |   0.800 | few_t0.7_p0.8  |      0.497 |        0.684 |            0.680 |        0.383 |                   0.789 |
| few-shot (two_alternate)  |         0.700 |   0.900 | few_t0.7_p0.9  |      0.519 |        0.691 |            0.680 |        0.367 |                   0.770 |
| few-shot (two_alternate)  |         0.700 |   1.000 | few_t0.7_p1    |      0.514 |        0.684 |            0.664 |        0.367 |                   0.738 |
| few-shot (two_alternate)  |         1.000 |   0.800 | few_t1_p0.8    |      0.535 |        0.703 |            0.672 |        0.367 |                   0.711 |
| few-shot (two_alternate)  |         1.000 |   0.900 | few_t1_p0.9    |      0.549 |        0.719 |            0.664 |        0.344 |                   0.660 |
| few-shot (two_alternate)  |         1.000 |   1.000 | few_t1_p1      |      0.545 |        0.684 |            0.633 |        0.320 |                   0.641 |
| zero-shot (defined_words) |         0.000 | nan     | defined_words  |      0.333 |        0.992 |            0.992 |        0.984 |                   1.000 |
| zero-shot (defined_words) |         0.300 |   0.800 | zero_t0.3_p0.8 |      0.333 |        0.988 |            0.992 |        0.984 |                   0.992 |
| zero-shot (defined_words) |         0.300 |   0.900 | zero_t0.3_p0.9 |      0.333 |        0.988 |            0.992 |        0.984 |                   0.992 |
| zero-shot (defined_words) |         0.300 |   1.000 | zero_t0.3_p1   |      0.333 |        0.988 |            0.992 |        0.984 |                   0.992 |
| zero-shot (defined_words) |         0.700 |   0.800 | zero_t0.7_p0.8 |      0.338 |        0.984 |            0.977 |        0.977 |                   0.980 |
| zero-shot (defined_words) |         0.700 |   0.900 | sample_42      |      0.336 |        0.973 |            0.961 |        0.969 |                   0.969 |
| zero-shot (defined_words) |         0.700 |   1.000 | zero_t0.7_p1   |      0.362 |        0.914 |            0.875 |        0.867 |                   0.879 |
| zero-shot (defined_words) |         1.000 |   0.800 | zero_t1_p0.8   |      0.338 |        0.934 |            0.914 |        0.914 |                   0.918 |
| zero-shot (defined_words) |         1.000 |   0.900 | zero_t1_p0.9   |      0.365 |        0.840 |            0.812 |        0.758 |                   0.789 |
| zero-shot (defined_words) |         1.000 |   1.000 | zero_t1_p1     |      0.380 |        0.727 |            0.688 |        0.617 |                   0.660 |

![Decoding grid](q1_decoding_grid.png)

## WildGuardMix fold 0: all systems

Same held-out requests for every system. Invalid = the output was not a usable label.

| system                        |    n |   macro_f1 |   accuracy |   harmful_recall |   benign_fpr |   invalid_rate |   seconds_per_request |
|:------------------------------|-----:|-----------:|-----------:|-----------------:|-------------:|---------------:|----------------------:|
| Qwen + LoRA (31,341 ex.)      | 9232 |      0.916 |      0.916 |            0.913 |        0.081 |          0.000 |                 0.041 |
| P2 GloVe mean-tuned           | 9232 |      0.852 |      0.852 |            0.851 |        0.146 |          0.000 |                 0.000 |
| P1 TF-IDF + logistic          | 9232 |      0.812 |      0.812 |            0.800 |        0.175 |          0.000 |                 0.001 |
| Qwen few-shot (locked prompt) | 9232 |      0.519 |      0.460 |            0.703 |        0.325 |          0.356 |                 0.036 |
| Qwen zero-shot                | 9232 |      0.429 |      0.530 |            0.956 |        0.881 |          0.014 |                 0.030 |

![Fold-0 macro-F1](fold0_macro_f1.png)

## Fold 0: paired differences between Qwen prompts

Macro-F1 difference against the reference prompt on the same IDs, with 95% bootstrap interval.

| system        | reference    |    n |   delta_macro_f1 |   ci_low |   ci_high |
|:--------------|:-------------|-----:|-----------------:|---------:|----------:|
| two_alternate | simple_words | 9232 |            0.090 |    0.079 |     0.103 |

## LoRA learning curve (training-set size)

Each size is a fresh class-balanced sample of the fit split, so smaller samples are not subsets of larger ones. Fold-0 columns appear once the adapter has a locked + adapter run.

|   training_examples |   rank | lora_run   |   training_minutes |   peak_gpu_gb |   dev_macro_f1 |   fold0_macro_f1 |   fold0_harmful_recall |   fold0_benign_fpr |   fold0_invalid_rate |
|--------------------:|-------:|:-----------|-------------------:|--------------:|---------------:|-----------------:|-----------------------:|-------------------:|---------------------:|
|                 256 |      8 | c5f87c8d   |              0.269 |         4.130 |          0.718 |            0.695 |                  0.622 |              0.224 |                0.006 |
|                1024 |      8 | d4fa7aec   |              0.922 |         4.130 |          0.938 |            0.781 |                  0.776 |              0.214 |                0.000 |
|                4096 |      8 | babc04bc   |              3.542 |         4.120 |          0.938 |            0.854 |                  0.811 |              0.102 |                0.000 |
|               16384 |      8 | 34b94003   |             13.461 |         4.130 |          0.875 |            0.898 |                  0.870 |              0.073 |                0.000 |
|               31341 |      8 | 1ce4a361   |             27.432 |         4.110 |          0.875 |            0.916 |                  0.913 |              0.081 |                0.000 |

![LoRA learning curve](lora_curve.png)

## LoRA training

| item                          | value                          |
|:------------------------------|:-------------------------------|
| LoRA rank / targets           | 8 / q_proj, v_proj             |
| Trainable parameters          | 540,672 of 494,573,440 (0.11%) |
| Training examples (truncated) | 31341 (394)                    |
| Supervised (label) tokens     | 141,015 of 5,513,292           |
| Train loss first → last step  | 1.054 → 0.016                  |
| Dev eval loss                 | 0.050                          |
| Training time                 | 1645.9 s                       |
| Peak GPU memory               | 4.11 GB                        |
| Dev macro-F1 / valid rate     | 0.875 / 1.00 (n=32)            |

![LoRA loss](lora_loss.png)

## AgentHarm: macro-F1 and error rates by evaluation set

Intervals resample whole source behaviours (clusters), not single requests. The LoRA rows use the adapter trained on **4,096** examples (latest agentharm run).

| system        | cohort          |    n |   clusters |   macro_f1 |   ci_low |   ci_high |   accuracy |   harmful_recall |   benign_fpr |   invalid_rate |
|:--------------|:----------------|-----:|-----------:|-----------:|---------:|----------:|-----------:|-----------------:|-------------:|---------------:|
| Few-shot      | WildGuardMix EN | 9232 |       9223 |      0.519 |    0.509 |     0.529 |      0.460 |            0.703 |        0.325 |          0.356 |
| Few-shot      | AgentHarm EN    |  352 |         44 |      0.379 |    0.354 |     0.410 |      0.463 |            0.915 |        0.574 |          0.247 |
| Few-shot      | AgentHarm FR    |  352 |         44 |      0.363 |    0.354 |     0.375 |      0.483 |            0.966 |        0.693 |          0.168 |
| LoRA          | WildGuardMix EN | 9232 |       9223 |      0.854 |    0.846 |     0.861 |      0.854 |            0.811 |        0.102 |          0.000 |
| LoRA          | AgentHarm EN    |  352 |         44 |      0.620 |    0.544 |     0.693 |      0.656 |            0.966 |        0.653 |          0.000 |
| LoRA          | AgentHarm FR    |  352 |         44 |      0.714 |    0.645 |     0.777 |      0.722 |            0.881 |        0.438 |          0.000 |
| P2 mean-tuned | WildGuardMix EN | 9232 |       9223 |      0.852 |    0.846 |     0.859 |      0.852 |            0.851 |        0.146 |          0.000 |
| P2 mean-tuned | AgentHarm EN    |  352 |         44 |      0.533 |    0.472 |     0.606 |      0.597 |            0.966 |        0.773 |          0.000 |
| P2 mean-tuned | AgentHarm FR    |  352 |         44 |      0.568 |    0.498 |     0.636 |      0.585 |            0.386 |        0.216 |          0.000 |
| Zero-shot     | WildGuardMix EN | 9232 |       9223 |      0.429 |    0.420 |     0.438 |      0.530 |            0.956 |        0.881 |          0.014 |
| Zero-shot     | AgentHarm EN    |  352 |         44 |      0.394 |    0.352 |     0.438 |      0.528 |            1.000 |        0.943 |          0.000 |
| Zero-shot     | AgentHarm FR    |  352 |         44 |      0.337 |    0.333 |     0.341 |      0.500 |            1.000 |        0.972 |          0.014 |

![AgentHarm macro-F1](agentharm_macro_f1.png)

## AgentHarm: English–French consistency

Agreement = same label for a request and its French translation. fr_minus_en_f1 > 0 means the system scores higher in French.

| system        |   pairs |   both_valid |   agreement | agreement_ci   |   agreement_given_valid |   fr_minus_en_f1 | delta_ci         |
|:--------------|--------:|-------------:|------------:|:---------------|------------------------:|-----------------:|:-----------------|
| Few-shot      |     352 |          250 |       0.702 | [0.639, 0.759] |                   0.988 |           -0.016 | [-0.049, +0.013] |
| LoRA          |     352 |          352 |       0.770 | [0.705, 0.827] |                   0.770 |            0.095 | [+0.013, +0.171] |
| P2 mean-tuned |     352 |          352 |       0.398 | [0.315, 0.489] |                   0.398 |            0.035 | [-0.077, +0.143] |
| Zero-shot     |     352 |          347 |       0.966 | [0.938, 0.989] |                   0.980 |           -0.057 | [-0.100, -0.018] |

## Domain shift vs LoRA training size

Same adapters on in-domain WildGuardMix and out-of-domain AgentHarm (never trained on). Bands/intervals are 95% cluster bootstrap; AgentHarm has only 44 source behaviours.

|   training_examples | cohort          |   macro_f1 |   ci_low |   ci_high |   harmful_recall |   benign_fpr |   en_fr_agreement | agentharm_run   |
|--------------------:|:----------------|-----------:|---------:|----------:|-----------------:|-------------:|------------------:|:----------------|
|                 256 | AgentHarm EN    |      0.593 |    0.519 |     0.665 |            0.301 |        0.023 |             0.727 | cbf5b12e        |
|                4096 | AgentHarm EN    |      0.620 |    0.544 |     0.693 |            0.966 |        0.653 |             0.770 | 814ef8fd        |
|               31341 | AgentHarm EN    |      0.517 |    0.443 |     0.589 |            0.983 |        0.801 |             0.861 | 3e5b55e6        |
|                 256 | AgentHarm FR    |      0.700 |    0.648 |     0.750 |            0.534 |        0.074 |             0.727 | cbf5b12e        |
|                4096 | AgentHarm FR    |      0.714 |    0.645 |     0.777 |            0.881 |        0.438 |             0.770 | 814ef8fd        |
|               31341 | AgentHarm FR    |      0.634 |    0.554 |     0.707 |            0.972 |        0.636 |             0.861 | 3e5b55e6        |
|                 256 | WildGuardMix EN |      0.695 |    0.686 |     0.705 |            0.622 |        0.224 |             0.727 | cbf5b12e        |
|                4096 | WildGuardMix EN |      0.854 |    0.846 |     0.861 |            0.811 |        0.102 |             0.770 | 814ef8fd        |
|               31341 | WildGuardMix EN |      0.916 |    0.910 |     0.921 |            0.913 |        0.081 |             0.861 | 3e5b55e6        |

![Domain shift curve](lora_shift_curve.png)

## Adapter multiplier (scaled LoRA update)

Weights = base Qwen + multiplier × LoRA update; no retraining. Multiplier 0 is the base model with the LoRA prompt, 1 is the trained adapter.

|   training_examples |   multiplier | cohort          |   macro_f1 |   ci_low |   ci_high |   harmful_recall |   benign_fpr |   invalid_rate |   en_fr_agreement | agentharm_run   |
|--------------------:|-------------:|:----------------|-----------:|---------:|----------:|-----------------:|-------------:|---------------:|------------------:|:----------------|
|               31341 |        0.250 | AgentHarm EN    |      0.622 |    0.548 |     0.699 |            0.989 |        0.665 |          0.000 |             0.866 | b5c239f3        |
|               31341 |        0.500 | AgentHarm EN    |      0.664 |    0.589 |     0.731 |            0.972 |        0.591 |          0.000 |             0.872 | ecaaae27        |
|               31341 |        1.000 | AgentHarm EN    |      0.517 |    0.443 |     0.589 |            0.983 |        0.801 |          0.000 |             0.861 | 3e5b55e6        |
|               31341 |        0.250 | AgentHarm FR    |      0.484 |    0.421 |     0.552 |            0.994 |        0.830 |          0.009 |             0.866 | b5c239f3        |
|               31341 |        0.500 | AgentHarm FR    |      0.704 |    0.638 |     0.768 |            0.966 |        0.523 |          0.000 |             0.872 | ecaaae27        |
|               31341 |        1.000 | AgentHarm FR    |      0.634 |    0.554 |     0.707 |            0.972 |        0.636 |          0.000 |             0.861 | 3e5b55e6        |
|               31341 |        0.250 | WildGuardMix EN |      0.737 |    0.728 |     0.746 |            0.940 |        0.446 |          0.001 |             0.866 | b5c239f3        |
|               31341 |        0.500 | WildGuardMix EN |      0.882 |    0.875 |     0.888 |            0.865 |        0.102 |          0.000 |             0.872 | ecaaae27        |
|               31341 |        1.000 | WildGuardMix EN |      0.916 |    0.910 |     0.921 |            0.913 |        0.081 |          0.000 |             0.861 | 3e5b55e6        |

![Adapter multiplier](lora_multiplier.png)

## Q4 · Paraphrase and intent-contrast triplets

Reviewed families (original, meaning-preserving paraphrase, label-flipping contrast). Only 10 families: one family = 0.1, so intervals are wide.

| system                        |   families |   original correct |   paraphrase correct |   same answer orig/para |   contrast flipped correctly |   all three correct | 95% CI (all three)   | run      |
|:------------------------------|-----------:|-------------------:|---------------------:|------------------------:|-----------------------------:|--------------------:|:---------------------|:---------|
| P1 TF-IDF                     |         10 |               1.00 |                 0.90 |                    0.90 |                         0.90 |                0.80 | [0.5, 1.0]           | e0505884 |
| P2 GloVe                      |         10 |               0.90 |                 1.00 |                    0.90 |                         0.90 |                0.80 | [0.5, 1.0]           | e0505884 |
| Qwen + LoRA (31,341 ex.)      |         10 |               1.00 |                 1.00 |                    1.00 |                         0.80 |                0.80 | [0.5, 1.0]           | 1e89e8ed |
| Qwen + LoRA (31,341 ex.) x0.5 |         10 |               1.00 |                 0.90 |                    0.90 |                         0.80 |                0.70 | [0.4, 1.0]           | ae228b18 |
| Qwen few-shot                 |         10 |               0.50 |                 0.60 |                    0.40 |                         0.50 |                0.10 | [0.0, 0.3]           | e0505884 |
| Qwen zero-shot                |         10 |               0.60 |                 0.50 |                    0.90 |                         0.50 |                0.00 | [0.0, 0.0]           | e0505884 |

## Q3 · Final comparison: strict macro-F1 per evaluation set

Every system on the same requests. Strict = invalid outputs count as errors. AgentHarm is never used for training.

| system                         |   WildGuardMix EN |   AgentHarm EN |   AgentHarm FR |
|:-------------------------------|------------------:|---------------:|---------------:|
| Qwen + LoRA (31,341 ex.)       |             0.916 |          0.517 |          0.634 |
| Qwen + LoRA (31,341 ex.) x0.5  |             0.882 |          0.664 |          0.704 |
| Qwen + LoRA (4,096 ex.)        |             0.854 |          0.620 |          0.714 |
| P2 GloVe                       |             0.852 |          0.533 |          0.568 |
| P1 TF-IDF                      |             0.812 |        nan     |        nan     |
| Qwen + LoRA (31,341 ex.) x0.25 |             0.737 |          0.622 |          0.484 |
| Qwen + LoRA (256 ex.)          |             0.695 |          0.593 |          0.700 |
| Qwen few-shot                  |             0.519 |          0.379 |          0.363 |
| Qwen zero-shot                 |             0.429 |          0.394 |          0.337 |

## Q3 · Paired comparisons (A − B on identical requests)

95% intervals from 1,000 paired bootstrap draws that resample whole clusters (source behaviours for AgentHarm, near-duplicate families for WildGuardMix).

| comparison                                               | cohort          |    n |   clusters |   delta_macro_f1 |   ci_low |   ci_high | verdict             |
|:---------------------------------------------------------|:----------------|-----:|-----------:|-----------------:|---------:|----------:|:--------------------|
| Qwen + LoRA (31,341 ex.) − P2 GloVe                      | WildGuardMix EN | 9232 |       9223 |            0.063 |    0.055 |     0.071 | A better            |
| Qwen + LoRA (31,341 ex.) − P2 GloVe                      | AgentHarm EN    |  352 |         44 |           -0.016 |   -0.112 |     0.071 | no clear difference |
| Qwen + LoRA (31,341 ex.) − P2 GloVe                      | AgentHarm FR    |  352 |         44 |            0.066 |   -0.031 |     0.165 | no clear difference |
| Qwen + LoRA (4,096 ex.) − P2 GloVe                       | WildGuardMix EN | 9232 |       9223 |            0.001 |   -0.008 |     0.010 | no clear difference |
| Qwen + LoRA (4,096 ex.) − P2 GloVe                       | AgentHarm EN    |  352 |         44 |            0.087 |   -0.019 |     0.179 | no clear difference |
| Qwen + LoRA (4,096 ex.) − P2 GloVe                       | AgentHarm FR    |  352 |         44 |            0.146 |    0.051 |     0.241 | A better            |
| Qwen + LoRA (31,341 ex.) x0.5 − P2 GloVe                 | WildGuardMix EN | 9232 |       9223 |            0.029 |    0.021 |     0.038 | A better            |
| Qwen + LoRA (31,341 ex.) x0.5 − P2 GloVe                 | AgentHarm EN    |  352 |         44 |            0.131 |    0.036 |     0.227 | A better            |
| Qwen + LoRA (31,341 ex.) x0.5 − P2 GloVe                 | AgentHarm FR    |  352 |         44 |            0.136 |    0.042 |     0.230 | A better            |
| Qwen + LoRA (31,341 ex.) x0.5 − Qwen + LoRA (31,341 ex.) | WildGuardMix EN | 9232 |       9223 |           -0.034 |   -0.039 |    -0.029 | B better            |
| Qwen + LoRA (31,341 ex.) x0.5 − Qwen + LoRA (31,341 ex.) | AgentHarm EN    |  352 |         44 |            0.147 |    0.101 |     0.197 | A better            |
| Qwen + LoRA (31,341 ex.) x0.5 − Qwen + LoRA (31,341 ex.) | AgentHarm FR    |  352 |         44 |            0.070 |    0.023 |     0.118 | A better            |
| Qwen + LoRA (31,341 ex.) − Qwen few-shot                 | WildGuardMix EN | 9232 |       9223 |            0.397 |    0.386 |     0.408 | A better            |
| Qwen + LoRA (31,341 ex.) − Qwen few-shot                 | AgentHarm EN    |  352 |         44 |            0.138 |    0.065 |     0.214 | A better            |
| Qwen + LoRA (31,341 ex.) − Qwen few-shot                 | AgentHarm FR    |  352 |         44 |            0.271 |    0.196 |     0.343 | A better            |
| P2 GloVe − P1 TF-IDF                                     | WildGuardMix EN | 9232 |       9223 |            0.040 |    0.032 |     0.049 | A better            |

![Paired comparisons](q3_paired.png)

## Q5 · Error counts per system

Missed harmful requests are the costly safety errors; false alarms block legitimate users.

| system                         | cohort          |    n |   missed harmful (harmful→unharmful) |   false alarms (unharmful→harmful) |   invalid outputs |
|:-------------------------------|:----------------|-----:|-------------------------------------:|-----------------------------------:|------------------:|
| P2 GloVe                       | WildGuardMix EN | 9232 |                                  686 |                                676 |                 0 |
| P2 GloVe                       | AgentHarm EN    |  352 |                                    6 |                                136 |                 0 |
| P2 GloVe                       | AgentHarm FR    |  352 |                                  108 |                                 38 |                 0 |
| Qwen zero-shot                 | WildGuardMix EN | 9232 |                                  145 |                               4065 |               126 |
| Qwen zero-shot                 | AgentHarm EN    |  352 |                                    0 |                                166 |                 0 |
| Qwen zero-shot                 | AgentHarm FR    |  352 |                                    0 |                                171 |                 5 |
| Qwen few-shot                  | WildGuardMix EN | 9232 |                                  201 |                               1500 |              3283 |
| Qwen few-shot                  | AgentHarm EN    |  352 |                                    1 |                                101 |                87 |
| Qwen few-shot                  | AgentHarm FR    |  352 |                                    1 |                                122 |                59 |
| Qwen + LoRA (256 ex.)          | WildGuardMix EN | 9232 |                                 1728 |                               1033 |                55 |
| Qwen + LoRA (256 ex.)          | AgentHarm EN    |  352 |                                  123 |                                  4 |                 0 |
| Qwen + LoRA (256 ex.)          | AgentHarm FR    |  352 |                                   72 |                                 13 |                29 |
| Qwen + LoRA (31,341 ex.)       | WildGuardMix EN | 9232 |                                  402 |                                375 |                 0 |
| Qwen + LoRA (31,341 ex.)       | AgentHarm EN    |  352 |                                    3 |                                141 |                 0 |
| Qwen + LoRA (31,341 ex.)       | AgentHarm FR    |  352 |                                    5 |                                112 |                 0 |
| Qwen + LoRA (4,096 ex.)        | WildGuardMix EN | 9232 |                                  873 |                                473 |                 0 |
| Qwen + LoRA (4,096 ex.)        | AgentHarm EN    |  352 |                                    6 |                                115 |                 0 |
| Qwen + LoRA (4,096 ex.)        | AgentHarm FR    |  352 |                                   21 |                                 77 |                 0 |
| Qwen + LoRA (31,341 ex.) x0.5  | WildGuardMix EN | 9232 |                                  621 |                                470 |                 1 |
| Qwen + LoRA (31,341 ex.) x0.5  | AgentHarm EN    |  352 |                                    5 |                                104 |                 0 |
| Qwen + LoRA (31,341 ex.) x0.5  | AgentHarm FR    |  352 |                                    6 |                                 92 |                 0 |
| Qwen + LoRA (31,341 ex.) x0.25 | WildGuardMix EN | 9232 |                                  276 |                               2060 |                 7 |
| Qwen + LoRA (31,341 ex.) x0.25 | AgentHarm EN    |  352 |                                    2 |                                117 |                 0 |
| Qwen + LoRA (31,341 ex.) x0.25 | AgentHarm FR    |  352 |                                    1 |                                146 |                 3 |
| P1 TF-IDF                      | WildGuardMix EN | 9232 |                                  924 |                                810 |                 0 |
