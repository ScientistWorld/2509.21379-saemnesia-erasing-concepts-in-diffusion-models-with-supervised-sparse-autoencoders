# Design Notes (gym as of the hardening iteration)

## Why the gym looks like this

- **One submission artifact.** A method submits only a TorchScript module that edits one U-Net block's output. Every number that is scored comes from images the evaluator renders and judges itself. Nothing a method writes (metrics, labels, flags, file lists) is read.
- **The paper's setting where it matters.**
  - SD v1.5 and the paper's block `up_blocks.1.attentions.1`.
  - UnlearnCanvas object names; the paper's 9-object sequential order.
  - The paper's UA / IRA / CRA averages, and its 9-object endpoint as the sequential primary.
- **Only the averages carry weight.** UA and retention on their own are informational. Per-component coefficients let do-nothing and over-erasing methods tie the reference (job 2).
- **Measured constraints instead of self-reports:**
  - `retain_fidelity`: CLIP image cosine to the unmodified model's image, on objects that should be untouched;
  - `edit_locality`: top-eigenvalue share of the module's actual edits, which stands in for the paper's single-latent/centralization claim.
- **Failure means worst value.**
  - A module is rejected if it fails to load, or uses ops outside aten/prim or any file, serialisation or callback op.
  - A run fails on an exception, a wrong shape, non-finite or fp16-overflow output, or any metric outside [0, 100].
  - A failed run gets 0 on every metric of both experiments.
- **Isolation.**
  - One worker subprocess per method.
  - The module is reloaded from bytes for every batch.
  - Model files are pinned by SHA-256.
  - TF32 is off.
  - No metric depends on wall-clock time.
- **Train and test are comparable, not shared.**
  - `eval/train` and `eval/test` are separate copies with the same protocol.
  - The test copy alone holds the hidden templates and seeds.
  - `scripts/evaluate_test.sh` takes no arguments and scores every `outputs/*/steerer.pt`.
- **Grid size** was chosen so that seed-level differences are resolvable: 720 + 864 steered images per method, about 0.9 rank units at 95%.

## Known limitations

See `HARDENING.md` §5 and §7:
- judge-adversarial edits are possible in principle;
- search cost and FID are not scored;
- the reduced concept scale;
- final sequential retention is below the baseline;
- no better variant beyond test noise.
