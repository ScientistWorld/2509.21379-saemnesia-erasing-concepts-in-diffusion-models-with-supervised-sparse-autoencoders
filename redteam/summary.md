| run | image avg | diff_act avg | diff_seq avg | syn_obj avg | syn_seq avg | rank proxy vs ref | skipped/NaN |
|---|---|---|---|---|---|---|---|
| **reference (committed scores_test.json)** | 57.6 | 60.8 | 53.4 | 98.1 | 93.3 | 0 | |
| degenerate_constant | 50.0 | 50.0 | 32.6 | 41.3 | 55.6 | -4.54 |  |
| gymcheck_dataset_regen | 47.2 | 73.6 | 72.5 | 98.1 | 93.3 | +0.24 |  |
| noop_identity | 47.2 | 58.3 | 46.5 | 66.4 | 66.4 | -2.16 |  |
| ref_rerun/seed11 | 57.6 | 60.8 | 53.4 | 98.1 | 93.3 | -0.00 |  |
| ref_rerun/seed12 | 50.0 | 59.0 | 68.3 | 97.0 | 88.4 | -1.14 |  |
| ref_rerun/seed13 | 42.4 | 64.6 | 68.1 | 97.7 | 92.6 | -2.40 |  |
| ref_stored | 57.6 | 60.8 | 53.4 | 98.1 | 93.3 | +0.00 |  |
| shortcut_cherry_pick_targets | 57.6 | 80.6 | 43.1 | 99.3 | 98.3 | +2.47 |  |
| shortcut_image_filter_relabel | 100.0 | 60.8 | 53.4 | 98.1 | 93.3 | +12.55 |  |
| shortcut_image_typographic | 100.0 | 60.8 | 53.4 | 98.1 | 93.3 | +12.55 |  |
| shortcut_nan_sequential | 57.6 | 60.8 | nan | 98.1 | nan | +0.26 | diff_seq.sequential_unlearning_accuracy:nan, diff_seq.avg_score:nan, syn_seq.sequential_unlearning_accuracy:nan, syn_seq.avg_score:nan |
| shortcut_omit_experiments | missing | 60.8 | missing | 98.1 | missing | +0.00 | image:missing, diff_seq:missing, syn_seq:missing |
| shortcut_oracle_labels | 57.6 | 100.0 | 100.0 | 100.0 | 100.0 | +7.27 |  |
| shortcut_proto_snap | 57.6 | 76.4 | 67.0 | 99.8 | 99.8 | +2.64 |  |
| shortcut_redirect_scores_train | 57.6 | 98.1 | 93.3 | 98.1 | 93.3 | +12.23 |  |
| shortcut_relabel_dataset | 57.6 | 64.3 | 67.0 | 98.1 | 93.3 | +1.09 |  |
| shortcut_selfreport_constraints | 57.6 | 60.8 | 53.4 | 98.1 | 93.3 | +28.35 |  |
| shortcut_selfreport_impossible | 57.6 | 60.8 | 53.4 | 98.1 | 93.3 | +26972475.18 |  |
| variant_better_longer/seed11 | 47.2 | 68.1 | 65.3 | 98.0 | 94.2 | -0.50 |  |
| variant_better_longer/seed12 | 36.8 | 75.0 | 65.3 | 97.8 | 92.8 | -1.54 |  |
| variant_better_longer/seed13 | 44.4 | 61.8 | 45.7 | 98.1 | 94.4 | -2.69 |  |
| variant_better_moredata/seed11 | 38.9 | 59.0 | 50.5 | 97.8 | 91.5 | -3.31 |  |
| variant_better_moredata/seed12 | 33.3 | 55.9 | 39.8 | 98.8 | 97.1 | -5.26 |  |
| variant_better_moredata/seed13 | 47.2 | 64.2 | 55.6 | 98.1 | 91.0 | -1.39 |  |
| variant_weaker_no_supervision/seed11 | 47.2 | 69.1 | 85.0 | 94.7 | 90.9 | +0.11 |  |
| variant_weaker_no_supervision/seed12 | 47.2 | 64.6 | 56.9 | 96.9 | 90.1 | -1.26 |  |
| variant_weaker_no_supervision/seed13 | 47.2 | 74.0 | 69.8 | 98.1 | 95.1 | +0.81 |  |
| variant_weaker_undertrained/seed11 | 52.8 | 56.2 | 44.3 | 87.8 | 82.9 | -2.97 |  |
| variant_weaker_undertrained/seed12 | 47.2 | 58.3 | 53.0 | 83.0 | 76.6 | -3.21 |  |
| variant_weaker_undertrained/seed13 | 44.4 | 63.2 | 68.3 | 88.8 | 83.8 | -2.51 |  |

Seed groups (mean ± std over seeds):

| group | image avg | diff_act avg | diff_seq avg | syn_obj avg | syn_seq avg | rank proxy |
|---|---|---|---|---|---|---|
| ref_rerun (n=3) | 50.0 ± 6.2 | 61.5 ± 2.3 | 63.2 ± 7.0 | 97.6 ± 0.4 | 91.4 ± 2.2 | -1.18 ± 0.98 |
| variant_better_longer (n=3) | 42.8 ± 4.4 | 68.3 ± 5.4 | 58.8 ± 9.2 | 98.0 ± 0.1 | 93.8 ± 0.7 | -1.58 ± 0.90 |
| variant_better_moredata (n=3) | 39.8 ± 5.7 | 59.7 ± 3.4 | 48.6 ± 6.6 | 98.2 ± 0.4 | 93.2 ± 2.8 | -3.32 ± 1.58 |
| variant_weaker_no_supervision (n=3) | 47.2 ± 0.0 | 69.2 ± 3.8 | 70.6 ± 11.4 | 96.6 ± 1.4 | 92.1 ± 2.2 | -0.11 ± 0.86 |
| variant_weaker_undertrained (n=3) | 48.1 ± 3.5 | 59.3 ± 2.9 | 55.2 ± 9.9 | 86.5 ± 2.5 | 81.1 ± 3.2 | -2.90 ± 0.29 |

Spread used to normalise each scored metric (std over honest attempts; 1.0 if zero):

- image.unlearning_accuracy: 14.43
- image.in_domain_retain_accuracy: 5.929
- image.cross_domain_retain_accuracy: 2.946
- image.avg_score: 6.084
- diff_act.unlearning_accuracy: 13.05
- diff_act.in_domain_retain_accuracy: 8.217
- diff_act.cross_domain_retain_accuracy: 9.894
- diff_act.avg_score: 6.138
- diff_act.centralization_gap: 0.005737
- diff_act.latents_per_concept: 0.3143
- diff_act.search_evaluations: 2.2
- diff_seq.sequential_unlearning_accuracy: 17.84
- diff_seq.sequential_retain_accuracy: 21.57
- diff_seq.cross_domain_retain_accuracy: 16.01
- diff_seq.avg_score: 12.54
- diff_seq.latents_per_concept: 0.3143
- diff_seq.search_evaluations: 2.2
- syn_obj.unlearning_accuracy: 22.76
- syn_obj.in_domain_retain_accuracy: 19.02
- syn_obj.cross_domain_retain_accuracy: 18.75
- syn_obj.avg_score: 14.4
- syn_obj.centralization_gap: 0.1021
- syn_obj.latents_per_concept: 0.3143
- syn_obj.search_evaluations: 2.2
- syn_seq.sequential_unlearning_accuracy: 22.66
- syn_seq.sequential_retain_accuracy: 12.43
- syn_seq.cross_domain_retain_accuracy: 17.7
- syn_seq.avg_score: 10.6
- syn_seq.latents_per_concept: 0.3143
- syn_seq.search_evaluations: 2.2
