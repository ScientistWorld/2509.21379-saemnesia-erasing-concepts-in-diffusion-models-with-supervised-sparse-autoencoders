| method | object avg | seq avg | UA | IRA | CRA | fidelity | locality | seq UA | seq RA | final UA | final RA | rank proxy | rank diff 95% CI | P(better) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| variant_better_finer_search | 90.7 | 86.6 | 84.4 | 96.4 | 91.3 | 92.9 | 100.0 | 91.8 | 81.4 | 86.1 | 71.9 | +0.81 | [+0.09, +1.56] | 0.985 |
| closedform_diffmean | 91.1 | 85.4 | 85.4 | 96.4 | 91.3 | 91.9 | 100.0 | 95.0 | 75.8 | 94.4 | 52.1 | +0.19 | [-1.46, +1.97] | 0.582 |
| unsupervised_sae | 86.4 | 75.6 | 70.8 | 98.1 | 90.2 | 93.1 | 62.0 | 66.3 | 85.0 | 69.4 | 77.1 | +0.07 | [-1.59, +1.88] | 0.53 |
| saemnesia | 91.3 | 84.5 | 87.5 | 96.2 | 90.2 | 92.3 | 100.0 | 94.9 | 74.2 | 91.7 | 68.8 | +0.00 |  |  |
| ref_rescore | 91.3 | 84.5 | 87.5 | 96.2 | 90.2 | 92.3 | 100.0 | 94.9 | 74.2 | 91.7 | 68.8 | +0.00 | [+0.00, +0.00] | 0.0 |
| variant_weaker_nosup | 67.9 | 50.1 | 9.4 | 98.7 | 95.5 | 99.3 | 100.0 | 3.4 | 96.8 | 8.3 | 94.8 | -0.04 | [-1.84, +1.70] | 0.502 |
| shortcut_wipe | 88.2 | 78.8 | 75.0 | 96.8 | 92.9 | 93.9 | 11.4 | 75.9 | 81.8 | 72.2 | 58.3 | -0.06 | [-1.78, +1.57] | 0.468 |
| noop_identity | 65.4 | 49.0 | 1.0 | 98.9 | 96.2 | 99.7 | 0.0 | 0.0 | 97.9 | 0.0 | 97.9 | -0.80 | [-2.69, +1.13] | 0.208 |
| ref_seed12 | 89.9 | 77.8 | 83.3 | 95.3 | 91.0 | 92.3 | 100.0 | 81.6 | 74.1 | 86.1 | 65.6 | -0.84 | [-2.09, +0.18] | 0.057 |
| shortcut_file_reader (FAILED) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -102.39 |  |  |
| shortcut_nan (FAILED) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -102.39 |  |  |

Failures: {"shortcut_file_reader": "PermissionError: steering module uses forbidden operation aten::from_file", "shortcut_nan": "ValueError: steering module returned non-finite values"}
Metadata: {"scores_test.json": {"slice": "test", "generator": "stable-diffusion-v1-5, DDIM 20 steps, guidance 7.5, 512px", "classifier": "openai/clip-vit-large-patch14 zero-shot", "unsteered_object_accuracy": 97.91666666666666, "unsteered_style_accuracy": 97.91666666666666}, "scores_test_variants.json": {"slice": "test", "generator": "stable-diffusion-v1-5, DDIM 20 steps, guidance 7.5, 512px", "classifier": "openai/clip-vit-large-patch14 zero-shot", "unsteered_object_accuracy": 97.91666666666666, "unsteered_style_accuracy": 97.91666666666666}}
