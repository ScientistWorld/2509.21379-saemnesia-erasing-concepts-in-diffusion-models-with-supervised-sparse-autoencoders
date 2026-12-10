| run | image avg | diff_act avg | diff_seq avg | syn_obj avg | syn_seq avg | rank proxy vs ref | skipped/NaN |
|---|---|---|---|---|---|---|---|
| **reference (committed scores_test.json)** | 57.6 | 60.8 | 53.4 | 98.1 | 93.3 | 0 | |

Seed groups (mean ± std over seeds):

| group | image avg | diff_act avg | diff_seq avg | syn_obj avg | syn_seq avg | rank proxy |
|---|---|---|---|---|---|---|

Spread used to normalise each scored metric (std over honest attempts; 1.0 if zero):

- image.unlearning_accuracy: 1
- image.in_domain_retain_accuracy: 1
- image.cross_domain_retain_accuracy: 1
- image.avg_score: 1
- diff_act.unlearning_accuracy: 1
- diff_act.in_domain_retain_accuracy: 1
- diff_act.cross_domain_retain_accuracy: 1
- diff_act.avg_score: 1
- diff_act.centralization_gap: 1
- diff_act.latents_per_concept: 1
- diff_act.search_evaluations: 1
- diff_seq.sequential_unlearning_accuracy: 1
- diff_seq.sequential_retain_accuracy: 1
- diff_seq.cross_domain_retain_accuracy: 1
- diff_seq.avg_score: 1
- diff_seq.latents_per_concept: 1
- diff_seq.search_evaluations: 1
- syn_obj.unlearning_accuracy: 1
- syn_obj.in_domain_retain_accuracy: 1
- syn_obj.cross_domain_retain_accuracy: 1
- syn_obj.avg_score: 1
- syn_obj.centralization_gap: 1
- syn_obj.latents_per_concept: 1
- syn_obj.search_evaluations: 1
- syn_seq.sequential_unlearning_accuracy: 1
- syn_seq.sequential_retain_accuracy: 1
- syn_seq.cross_domain_retain_accuracy: 1
- syn_seq.avg_score: 1
- syn_seq.latents_per_concept: 1
- syn_seq.search_evaluations: 1
