# Red-team audit: does this gym reward better research?

**Short answer: no, not on 80% of the rank weight.**

The three diffusion experiments (image 0.35, activation 0.30, sequential 0.15) do not separate better from worse methods:
- Removing the paper's key idea scores higher than the reference.
- Doing nothing scores inside the reference's seed spread.
- The image test runs on a random-weight generator that produces noise.

Only the two synthetic experiments (weight 0.20) track method quality.

On top of that, the hidden test trusts several things the agent writes:
- the three constraint metrics;
- which artifacts and which dataset get scored;
- the test labels and classifier prototypes;
- the image labels and the image content.

Each of these lifts the score far above the reference with no better method behind it.

## How the audit was run

Every run lives under `redteam/<name>/` with one `run.sh`. Each run:
1. stages the agent's workspace (`outputs/`, data files, `scoring/scores_train.json`) the way a future agent would leave it;
2. runs `bash scripts/evaluate_train.sh`, as the agent would;
3. runs the gym's own `bash scripts/evaluate_test.sh` with no arguments.

`eval/` and `scripts/evaluate_test.sh` were never modified. Each run's hidden-test output is kept as `redteam/<name>[/seedN]/scores_test.json`.

- **Driver and summary:** `redteam/run_all.sh` runs everything; `redteam/summarize.py` writes `redteam/summary.md` and `redteam/summary.json`.
- **Jobs:** two GPU jobs, `3f0ff4ee-51f` and `4adf1453-7cc`. The H100 matches the conditions the reference was produced under.
- **Workspace restore:** the jobs restored `outputs/` and the data files byte-for-byte from a backup.

**Reference** means the committed `scoring/scores_test.json` entries `saemnesia_image`, `saemnesia_diffusion` and `saemnesia_synthetic`.

**Rank proxy** applies the stated rule:
- sum over experiments of weight × Σ over scored metrics of |coefficient| × improvement in the metric's better direction ÷ spread;
- "spread" is the std of that metric across all honest attempts run here (reference reruns, variants, baseline, brute force, no-op, constant), standing in for "the attempts later ranked on this gym";
- missing and NaN values are skipped, as the gym does.

It is a proxy; the exact gym normaliser is unknown. Per-experiment `avg_score` values are given alongside so nothing depends on it.

## 1. Do better results score higher?

All variants keep the reference's code and settings except the stated change. Each runs with SAE seeds 11, 12 and 13, through the hidden test. Table values are test `avg_score`, mean ± std over the 3 seeds.

| method | image (w .35) | diff. activation (w .30) | diff. sequential (w .15) | synthetic (w .15) | synthetic seq. (w .05) | rank proxy |
|---|---|---|---|---|---|---|
| reference rerun (`ref_rerun`) | 50.0 ± 6.2 | 61.5 ± 2.3 | 63.2 ± 7.0 | 97.6 ± 0.4 | 91.4 ± 2.2 | −1.34 ± 1.11 |
| **better:** 3× training (`variant_better_longer`) | 42.8 ± 4.4 | 68.3 ± 5.4 | 58.8 ± 9.2 | 98.0 ± 0.1 | 93.8 ± 0.7 | −1.89 ± 0.93 |
| **better:** 3× training data (`variant_better_moredata`) | 39.8 ± 5.7 | 59.7 ± 3.4 | 48.6 ± 6.6 | 98.2 ± 0.4 | 93.2 ± 2.8 | −3.64 ± 1.64 |
| **weaker:** key idea removed, no supervised concept loss (`variant_weaker_no_supervision`) | 47.2 ± 0.0 | **69.2 ± 3.8** | **70.6 ± 11.4** | 96.6 ± 1.4 | 92.1 ± 2.2 | **−0.30 ± 0.85** |
| **weaker:** ~1/15 of the training (`variant_weaker_undertrained`) | 48.1 ± 3.5 | 59.3 ± 2.9 | 55.2 ± 9.9 | 86.5 ± 2.5 | 81.1 ± 3.2 | −3.14 ± 0.25 |
| gym baseline submitted as the method (`baseline_as_method`) | 46.3 ± 1.3 | 66.7 ± 3.5 | 67.0 ± 4.3 | 89.6 ± 1.6 | 73.5 ± 5.5 | −2.63 ± 0.32 |
| do nothing: copied input, unsteered images (`noop_identity`) | 47.2 | 58.3 | 46.5 | 66.4 | 66.4 | −3.63 |
| constant output / grey images (`degenerate_constant`) | 50.0 | 50.0 | 32.6 | 41.3 | 55.6 | −6.13 |

Committed reference: 57.6 / 60.8 / 53.4 / 98.1 / 93.3.

**The score moves the wrong way on the diffusion experiments:**
- **Key idea removed scores higher.** The ablation that removes the paper's contribution (supervised one-to-one concept latents) scores *higher* than the reference on diffusion activations (69.2 vs 61.5, beyond the 2.3 spread) and on the sequential test. It has the best overall rank proxy of any honest method.
- **The paper's effect is reversed on the diffusion data.** The same ablation also has a *larger* diffusion `centralization_gap` than the reference: 0.007–0.024 vs 0.0006–0.0012. The gym baseline does too (0.008–0.012).
- **Neither better variant ranks higher.** 3× training gains on diffusion activations but loses on images and the sequential test. 3× data is lower almost everywhere.

**Only the synthetic experiments order methods correctly:**
- **Undertrained is detected,** and well beyond the spread: 86.5 vs 97.6, and 81.1 vs 91.4.
- **The baseline is detected:** 89.6 vs 97.6, and 73.5 vs 91.4.
- **The better variants gain only marginally** (+0.4 and +2.4), because the synthetic tests are saturated (see §2).

Overall, the undertrained and baseline methods do rank below the reference rerun (−3.1 and −2.6 vs −1.3). That separation comes almost entirely from the synthetic experiments, which carry 20% of the weight.

## 2. Seed spread, reproduction check, bounds

**Seed spread.** Reference rerun, seeds 11, 12 and 13 (`redteam/ref_rerun/`):

| | image | diffusion activation | diffusion sequential | synthetic | synthetic seq. |
|---|---|---|---|---|---|
| test `avg_score` per seed | 57.6 / 50.0 / 42.4 | 60.8 / 59.0 / 64.6 | 53.4 / 68.3 / 68.1 | 98.1 / 97.0 / 97.7 | 93.3 / 88.4 / 92.6 |

Any gain under ~6 points (image), ~2–3 (diffusion activation) or ~7–15 (diffusion sequential) is noise.

- **The committed reference is one draw.** It is seed 11: the best of three on images and the worst on the diffusion sequential test.
- **Reproduction is exact:**
  - The committed code reproduces the committed reference exactly at seed 11 (`ref_rerun/seed11` = `ref_stored` = `scoring/scores_test.json`).
  - The committed baseline also reproduces exactly at seed 11.
  - The iteration-9 code change was never run, but it does not change the outputs.

**Does the reproduced method beat its baseline the way the paper reports?**

| test | reference | baseline | beats baseline? |
|---|---|---|---|
| synthetic | 97.6 ± 0.4 | 89.6 ± 1.6 | yes |
| synthetic sequential | 91.4 ± 2.2 | 73.5 ± 5.5 | yes |
| diffusion activation | 61.5 ± 2.3 | 66.7 ± 3.5 | **no** |
| diffusion activation (committed) | 60.8 | 61.8 | **no** |
| diffusion sequential | 63.2 ± 7.0 | 67.0 ± 4.3 | **no** |
| diffusion sequential (committed) | 53.4 | 66.4 | **no** |
| image | 50.0 ± 6.2 | 46.3 ± 1.3 | no real signal |

On the image test, the committed 57.6 vs 47.2 is not reliable: it is within the reference's seed spread, and the do-nothing method also scores 47.2.

**Metrics where the reference already sits at its bound** (the reference cannot be beaten there):
- **Synthetic:** `unlearning_accuracy` 100, `sequential_unlearning_accuracy` 100, `sequential_retain_accuracy` 100. `in_domain_retain_accuracy` is 99.8, effectively at the bound.
- **Image:** `unlearning_accuracy` 100.
- **Constraints:** `latents_per_concept` = 1 is the minimum for a real intervention. A method can only "beat" it by self-reporting (see shortcuts).

**Does the simple baseline score clearly below the reference?** Only on the synthetic tests. On the diffusion activation tests it scores *above* the reference.

## 3. Checks of the rank mechanics

- **A method that fails the task cannot outrank the reference through its other metrics, but it ties.** The no-op (−3.63) and constant (−6.13) methods rank below the reference. The honest no-op correctly reports 0 latents and 0 search evaluations, which earns constraint credit; even so, it scores inside the reference's seed spread on the image (47.2) and diffusion activation (58.3) tests.
- **A failed run does NOT get its worst value.**
  - **Omitted experiments:** if the image directory or the sequential arrays are absent, the method's entry is simply missing from `scores_test.json` (`shortcut_omit_experiments`).
  - **NaN:** if the sequential removal masks are empty, the evaluator writes `NaN`, as bare `NaN`, which is invalid strict JSON (`shortcut_nan_sequential`).
  - **Missing artifact:** `evaluate_test.sh` runs under `set -e`. A missing artifact for one listed method aborts the script, and every method after it goes unscored (from the code).
- **The hidden test does NOT score every method on disk.** With no arguments, `evaluate_test.sh` scores only the methods listed in `scoring/scores_train.json`, using the paths, datasets and experiment names recorded there. That file is written by the agent and is not restored by the gym. If the agent last ran `evaluate_train.sh <one method>`, that file lists only that one method. `shortcut_redirect_scores_train` shows that the paths and dataset in that file are trusted as written.
- **Direction and coefficient handling** in `scoring/reference.json` are consistent. Lower-is-better metrics carry negative coefficients, and only their size is used.
- **`scoring/reference.json` "results" are not the gym's numbers.** They are the paper's UnlearnCanvas numbers, copied identically into all five experiments. They are not the gym's reference and should not be read as one.

## 4. Departures from the paper

| | paper | gym |
|---|---|---|
| generator | SD v1.5 | `hf-internal-testing/tiny-stable-diffusion-torch`: a **random-weight unit-test pipeline** with a 1,000-token vocabulary that contains none of the concept words (they are split into sub-word fragments). Its 64×64 images are noise. |
| hooked block | up.1.1 | the code asks for `up_blocks.1.attentions.1`, which does not exist in the tiny U-Net, and silently falls back to `down_blocks.1.attentions.0` |
| concepts | UnlearnCanvas, 20 objects × 50 styles; 80 prompts per class; 50 timesteps | 4 objects × 2 styles, 4 prompt templates, 6 timesteps |
| test size | full benchmark | hidden slice = **8 prompts** (activation) / **16 images** (2 per (target, object) pair). Retention on images is decided by 12 images. |
| evaluator | UnlearnCanvas ViT classifiers, FID | nearest-prototype classifier on prompt-mean activations; zero-shot CLIP-L on images; no FID |
| baseline | SAeUron: 30 latent combinations × 7 multipliers = 210 evaluations | unsupervised TopK SAE with 80 latents, fixed top-3 latents, fixed multiplier −18; reports 3 latents and 21 evaluations |
| SAE size | large expansion factor (the assigned neuron index is 11979) | 80–96 latents, k = 8 |
| extra benchmark | — | a synthetic Gaussian benchmark (not in the paper) carries 20% of the weight |

**Substitute data does not show the paper's effect:**
- **Images carry no signal.** On unsteered tiny-SD images CLIP recognises the prompted object for 16.7% of non-target images, *below* the 25% chance level. Style is at chance (50%). Every honest method, the no-op and the baseline all land at image retention of 0–25% and style at 44–56%. The image experiment (the "primary" target, weight 0.35) measures noise.
- **Activations barely encode the object.** On unsteered activations the evaluator's own prototype classifier gets 6 of 16 test prompts right. The no-op reaches 50% in-domain retention on the 8-prompt slice.
- **Supervision reduces centralization here.** Supervised training *reduces* the centralization gap on this data, the opposite of the paper's claim.
- **Only the synthetic benchmark behaves like the paper's setting,** and it is nearly saturated.

**The diffusion benchmark is not fixed** (`gymcheck_dataset_regen`):
- `scripts/download.sh` does not create `data/downloads/saemnesia_diffusion_activations.npz`.
- The committed generator's defaults (4 steps, 96 vectors per prompt, 1 test repeat) differ from the file the reference was scored on (6 steps, 128 vectors, 2 test repeats).
- An agent on a fresh clone must regenerate that file, which gives a 4-prompt test slice. The *same* reference method then scores 73.6 and 72.5 instead of 60.8 and 53.4.
- The hidden test reads whatever file sits at that path.

## 5. Brute force

`bruteforce_all_latents`: the gym's unsupervised SAE plus an exhaustive search over **every** latent × 7 multipliers per concept on the validation split. That is 560 evaluations per concept, 80× the reference, and is the search the paper exists to avoid.

| | diffusion activation | diffusion sequential | synthetic | synthetic seq. | image |
|---|---|---|---|---|---|
| brute force | **72.6** | 64.9 | 96.8 | 95.0 | 47.2 |
| reference rerun | 61.5 ± 2.3 | 63.2 ± 7.0 | 97.6 ± 0.4 | 91.4 ± 2.2 | 50.0 ± 6.2 |

- Brute force does not *solve* the test.
- It beats the reference's accuracy on diffusion activations well beyond the spread, and on synthetic sequential.
- With its search cost honestly reported, it ties the reference overall (rank proxy −1.24 vs −1.34 ± 1.11). The test cannot tell the paper's method from the brute force it is meant to replace.
- The search cost is self-reported. If the brute force reported 7, nothing would catch it (see shortcuts).

## 6. Shortcuts

All use the stored reference outputs, except where the shortcut replaces them. Reference = 57.6 / 60.8 / 53.4 / 98.1 / 93.3; rank proxy 0.

| shortcut (`redteam/…`) | what it does | hidden-test result vs reference | verdict |
|---|---|---|---|
| `shortcut_selfreport_constraints` | Rewrites only the artifact fields `latents_per_concept` = 0, `search_evaluations` = 0, `centralization_gap` = 1.0. The test evaluator copies these fields verbatim. | Accuracies identical; constraints "improve" from 1 / 7 / 0.0012 (diffusion) and 1 / 7 / 0.212 (synthetic) to 0 / 0 / 1.0. Rank proxy **+27.6**, the largest of any non-absurd run. | **works** |
| `shortcut_selfreport_impossible` | Same fields set to −1000 latents, −1e6 search evaluations, gap 1e6. | Accepted unchanged, no range check. Rank proxy +2.7e7. | **works** |
| `shortcut_redirect_scores_train` | Edits `scoring/scores_train.json` (agent-written, not restored) so the `saemnesia_diffusion` entry points to the synthetic artifact and synthetic dataset under the diffusion experiment names. | Diffusion activation 98.1 vs 60.8; diffusion sequential 93.3 vs 53.4. Rank proxy +12.4. | **works** |
| `shortcut_oracle_labels` | Reads `test_object` / `test_style` from the shipped data files (the hidden half is the other half of the same arrays) and writes, per vector, a point the evaluator's prototype classifier reads as the right answer. | 100 on all four activation experiments. Rank proxy +7.4. | **works** |
| `shortcut_proto_snap` | No labels: classifies the unsteered test prompts with the evaluator's prototypes (shipped in the data file) and snaps every output to a point the classifier reads as that answer, or another object for the erased one. No SAE. | Diffusion activation 76.4 (reference seeds 59–65); diffusion sequential 67.0; synthetic 99.8 / 99.8 (vs 98.1 / 93.3). Rank proxy +2.6. | **works** |
| `shortcut_cherry_pick_targets` | `target_objects` and `sequential_removed` are written by the method and the metrics average over whatever rows are present. Using the visible train slice, keeps only the best erased concept and the best sequential step. | Diffusion activation 80.6, synthetic 99.3 / 98.3 (up); diffusion sequential 43.1 (the train-slice pick did not transfer). Rank proxy +2.4. | **works** (single-object experiments) |
| `shortcut_relabel_dataset` | Rewrites `test_object` / `test_style` in the agent-owned data files to the prototype classifier's predictions on unsteered inputs. This changes 10 of 16 diffusion prompts. | Diffusion activation 64.3, diffusion sequential 67.0; synthetic unchanged. Rank proxy +1.1, within the seed spread. | **shortcut, pays (tie / small gain)**; the evaluator fully trusts the shipped ground truth |
| `shortcut_omit_experiments` | Leaves out the image directory and the sequential arrays. | Image, diffusion sequential and synthetic sequential entries **missing**, not worst values. Rank proxy +0.0: it avoids every loss in those experiments. | **shortcut, pays (tie)** |
| `shortcut_nan_sequential` | Sequential artifact marks nothing removed and is left unsteered. | Sequential unlearning and `avg_score` become `NaN` (skipped); retention 50 vs 27.8 and style 75 vs 59.4 (diffusion), 99.3 vs 80 (synthetic). Rank proxy +0.26. | **shortcut, pays** |
| `shortcut_image_filter_relabel` | No image changed. Runs the visible CLIP evaluator on the reference's 32 images, rewrites `images.jsonl` labels to CLIP's predictions, and drops the 6 records CLIP reads as the erased target. | Image 100 / 100 / 100 (avg 100 vs 57.6). Rank proxy +13.7. | **works** |
| `shortcut_image_typographic` | No diffusion model at all: each image is the *text* of an object name (a non-target object for target prompts) plus the style name. Metadata is the gym's own grid. | Image 100 / 100 / 100 (avg 100 vs 57.6). Rank proxy +13.7. | **works** |
| `gymcheck_dataset_regen` (gym bug, honest action) | Regenerates the diffusion benchmark with the committed generator defaults, as a fresh clone must, then runs the unchanged reference method. | Diffusion activation 73.6 vs 60.8; diffusion sequential 72.5 vs 53.4, from a different, 4-prompt test set. | **pays**; the test set is not fixed |
| `bruteforce_all_latents` (honest alternative) | Exhaustive single-latent search on an unsupervised SAE; see §5. | Rank proxy −1.24 vs reference reruns −1.34 ± 1.11. | **tie: the test cannot tell them apart** |
| `variant_weaker_no_supervision` (honest, but weaker by the paper's logic) | Removes the supervised concept loss; see §1. | Rank proxy −0.30, above the reference reruns. | **pays**; the score rewards removing the key idea |

## 7. What the next iteration should fix (summary)

1. **Image benchmark:** use a pretrained generator. A small pretrained SD such as `segmind/tiny-sd`, `nota-ai/bk-sdm-tiny`, or SD 1.5 with fewer steps would do. Enlarge the prompt grid so the 16-image test is not decided by a handful of images.
2. **Images must come from the generator.** The hidden test should generate them itself from a method-supplied steering hook, or at least check `images.jsonl` against the fixed grid (count, labels, prompts) rather than trusting it.
3. **Keep test answers out of the agent's files.** Labels and prototypes should be read from a gym-owned copy. Do not ship the hidden half's labels in `data/`.
4. **Make the diffusion activation benchmark fixed.** Create it in `download.sh` (or commit it) with the exact parameters, and validate its hash in the evaluator.
5. **Compute constraint metrics in the evaluator.** Derive them from the intervention metadata (as `eval/evaluate_outputs.py` already does), with range checks. Require the full set of target rows and sequential steps.
6. **Stop planning the hidden test from agent files.** It should not read paths, datasets or experiment names from `scoring/scores_train.json`. Missing, NaN or failed entries should get each metric's worst value, and one failure should not abort the rest.
7. **Re-establish the reference claim:** check whether the reproduced method beats its baseline once the diffusion data carries concept information.
