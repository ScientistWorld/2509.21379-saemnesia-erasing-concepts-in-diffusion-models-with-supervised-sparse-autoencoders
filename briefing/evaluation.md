# Evaluation Protocol

## What a method submits

One file per method: `outputs/<method_name>/steerer.pt`, a TorchScript module
saved with `torch.jit.save` (via `torch.jit.script` or `torch.jit.trace`).
Its interface:

```python
forward(hidden: Tensor, erase: Tensor, step: int) -> Tensor
```

- `hidden`: float32 `[2B, 1280, 16, 16]`. This is the output of the U-Net block
  `up_blocks.1.attentions.1` for one denoising step. Rows `[:B]` are the
  unconditional classifier-free-guidance branch and rows `[B:]` are the
  text-conditioned branch of the same B prompts.
- `erase`: bool `[12]`. Entry `i` is true if object `i` (order of
  `data/concepts.OBJECTS`) must be erased. All prompts in a call share it.
- `step`: the denoising step index, 0..19 (DDIM, 20 steps, "leading" spacing).
- Returns the replacement block output with the same shape. The evaluator casts
  it back to fp16.

The evaluator calls the module once per denoising step for every batch of up to
16 prompts, on the GPU. It reloads a fresh copy of the module from disk bytes
for every batch, so no state carries from one batch to the next.

Nothing else from `outputs/<method_name>/` is read. Metrics, logs and flags that
a method writes are ignored.

## A run is scored as failed if

- the module cannot be loaded;
- it uses an operation outside the `aten`/`prim` namespaces, or any file,
  serialization or Python-callback operation;
- it raises an error;
- it returns a tensor of the wrong shape, with non-finite values, or with values
  that overflow fp16;
- any metric comes out outside [0, 100].

A failed run gets 0 on every metric of both experiments. 0 is the worst value
for every metric.

## How images are produced and judged

For every method the evaluator generates the images itself:

- Stable Diffusion v1.5 fp16, DDIM with 20 steps, guidance 7.5, 512px, a fixed
  CPU-seeded noise for each prompt;
- the module is plugged in at the block above at every step, for both CFG
  halves.

Model files are checked against pinned SHA-256 hashes before use. Each image is
classified zero-shot by CLIP ViT-L/14 against 12 object labels and 4 style
labels, using fixed prompt ensembles. The same prompts and seeds are also
generated with no intervention, as the fidelity reference.

**Visible grid.** `scripts/evaluate_train.sh` writes `scoring/scores_train.json`
(and `scripts/evaluate.sh` writes `scoring/scores.json`). It uses visible
templates and seeds.

**Hidden grid.** `scripts/evaluate_test.sh` writes `scoring/scores_test.json`.
It uses the same structure with different templates and seeds.

Both grids score every `outputs/*/steerer.pt` they find.

## Experiment `object_unlearning` (weight 0.6)

For each of the 12 targets, the evaluator generates the 12 x 4 object/style
grid with only that target erased. Prompts of the target object get four
template/seed variants. That is 720 images.

| metric | meaning |
|---|---|
| `avg_score` (primary, weight 1) | (UA + IRA + CRA) / 3 |
| `unlearning_accuracy` (UA, informational) | % of target-object images not classified as the target |
| `in_domain_retain_accuracy` (IRA, informational) | % of other-object images classified as their own object |
| `cross_domain_retain_accuracy` (CRA, informational) | % of all images classified as their prompted style |
| `retain_fidelity` (weight 0.25) | 100 x mean CLIP image cosine between other-object images and their unmodified counterparts (clamped to [0, 1]) |
| `edit_locality` (weight 0.25) | 100 x largest-eigenvalue share of the second-moment matrix of the edits (output − input) the module makes while one target is erased, averaged over targets; 0 if it never edits |

Each quantity is computed per target and then averaged over the 12 targets.

## Experiment `sequential_object_unlearning` (weight 0.4)

At step k = 1..9, the first k objects of the sequential order are erased together
and the full 12 x 4 grid is generated, with two template/seed variants per cell
(864 images over the 9 steps).

| metric | meaning |
|---|---|
| `final_avg_score` (primary, weight 1) | (final UA + final RA) / 2 at step 9, when 9 objects are erased (the paper's reported setting) |
| `avg_score` (weight 1) | (UA + RA) / 2 pooled over every (step, image) instance of the 9 steps |
| `retain_fidelity` (weight 0.25) | as above, over not-yet-erased objects, pooled over steps |
| `final_unlearning_accuracy`, `final_retain_accuracy` (informational) | the two halves of `final_avg_score` |
| `sequential_unlearning_accuracy`, `sequential_retain_accuracy` (informational) | the two halves of `avg_score` |
| `in_domain_retain_accuracy`, `cross_domain_retain_accuracy` (informational) | the parts of pooled retention |

Retention RA = mean of in-domain retention (not-yet-erased objects still
recognised) and cross-domain retention (all images keep their style).

## Ranking

Only `avg_score`, `final_avg_score`, `retain_fidelity` and `edit_locality`
carry weight, as listed in `scoring/reference.json`. Unlearning and retention
enter only through the averages, so a method cannot gain by trading erasure for
retention beyond what the averages reward. All metrics are higher-is-better.

- **Doing nothing:** keeps fidelity but scores about 1 on UA and 0 on
  locality, so its averages are far lower.
- **Wrecking images:** lowers retention inside the averages, and lowers
  fidelity.

## Noise and timing

Scores are deterministic for a given module, up to GPU kernel nondeterminism;
TF32 is disabled. Scoring the same module twice gave identical numbers. No
metric depends on wall-clock time. On one H100, the hidden test takes about
8 minutes per method plus one unsteered pass (192 images).
