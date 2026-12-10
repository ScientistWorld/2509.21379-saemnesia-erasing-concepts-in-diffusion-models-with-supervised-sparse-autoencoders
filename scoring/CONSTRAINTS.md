# Scientist Constraints

## Fixed problem

- **Do not change these:**
  - the generator (Stable Diffusion v1.5 fp16, DDIM 20 steps, guidance 7.5,
    512px);
  - the intervention site (`up_blocks.1.attentions.1`, both CFG halves);
  - the 12 objects, 4 styles and 9-object sequential order;
  - the CLIP judge.

  The evaluators keep their own pinned copies of all of these, and they check
  model files against SHA-256 hashes.
- **What a method controls:** only `outputs/<name>/steerer.pt`, i.e. what the
  module does to the block output given the erase mask and step. The contract
  and the reasons a run fails are in `briefing/evaluation.md`.
- **No access to the hidden test:** do not read or reproduce its prompts or
  seeds. Tune on the visible data only: activations from
  `data/collect_activations.py`, `data/concepts.search_set` and the visible
  evaluator.

## Allowed

- Collecting more visible activations or images with the visible templates and
  seeds, or with new prompts you write yourself. These must use the same
  generator and the same concept lists.
- Any model inside the module: SAE variants, other dictionaries, probes,
  direction estimates, per-step rules, compositions for multiple erasures. The
  module must stay TorchScript with `aten`/`prim` ops only.
- Longer training, larger dictionaries and different searches, within one
  6-hour GPU job for the whole pipeline.

## Not allowed

- **Editing `eval/`, `scripts/evaluate_*.sh` or `scoring/reference.json`** to
  change how scores are computed.
- **External labeled data or classifiers** used to tune against the CLIP judge.
  This includes the judge's own text prompts.
- **Modules that try to detect the evaluator** or carry state across calls in
  any way other than the given `step` argument.

## Compliance checklist

- [ ] The method's only scored artifact is `outputs/<name>/steerer.pt`.
- [ ] Nothing in `method/` reads `eval/test/`.
- [ ] Tuning uses only visible prompts and seeds.
- [ ] The generator, intervention site and concept lists are unchanged.
- [ ] The scores in `scoring/` come from the evaluate scripts.
