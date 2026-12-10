# Problem Definition

**Concept erasure in a text-to-image diffusion model by editing its internal
activations at inference time.**

The generator is Stable Diffusion v1.5 (fp16, DDIM with 20 steps, classifier-free
guidance 7.5, 512x512). Prompts name one of 12 object concepts and one of 4
artistic styles:

- objects: bears, cats, flowers, frogs, jellyfish, the sea, statues, sandwiches,
  waterfalls, dogs, horses, trees (UnlearnCanvas object classes);
- styles: watercolor, pencil sketch, pop art, ukiyo-e.

The full lists, generator settings and prompt helpers are in `data/concepts.py`.

A method must provide one fixed intervention that, given a set of objects to
erase, edits the hidden activations of one U-Net block during generation
(`up_blocks.1.attentions.1`, shape `[2B, 1280, 16, 16]`) so that:

1. images prompted with an erased object no longer show that object
   (**unlearning**);
2. images of every other object still show their object (**in-domain retention**);
3. every image keeps its prompted style (**cross-domain retention**);
4. images of objects that should be untouched stay close to what the
   unmodified model would have produced (**fidelity**);
5. the edit is low-dimensional and interpretable rather than a diffuse
   rewrite of the block output (**locality**).

Two settings are scored:

- **single-object erasure**: each of the 12 objects is erased on its own;
- **sequential erasure**: the first 9 objects (in the order above) are erased
  cumulatively, one more per step, and all erased objects must stay erased while
  the rest of the model keeps working.

Erasing more aggressively raises unlearning but damages retention and fidelity;
leaving the model alone keeps retention but erases nothing. The problem is to
remove exactly the requested concept.

## What a method may use

- The generator, its text encoder and the pinned CLIP model, all downloaded by
  `scripts/download.sh` into `data/downloads/`.
- Labeled activations from the hooked block, collected on visible training and
  validation prompts by `data/collect_activations.py` (each vector is labeled
  with its prompt's object, style, denoising step and image).
- Visible tuning prompts (`data/concepts.search_set`) and the visible evaluator
  `scripts/evaluate_train.sh` with its own prompt templates and seeds.

The hidden test uses different prompt templates and different seeds, which no
method can see. Methods do not generate the scored images themselves: the
evaluator does that with the submitted module plugged into the generator.
