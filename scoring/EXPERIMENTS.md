# Experiment Overview

## tiny_diffusion_image_unlearning

Tests the concept-erasure task on generated images from a local tiny diffusion
model. The experiment asks whether target-object prompts stop being recognized
as the target object while unrelated object prompts and style/domain labels
remain recognizable.

## diffusion_activation_unlearning

Tests the central concept-erasure task on cross-attention activations extracted
from a local diffusion model. The experiment asks whether a system can remove a
specified object concept while preserving unrelated objects and the style signal.
It also records whether the intervention is localized and whether the search
effort remains small.

## diffusion_activation_sequential_unlearning

Tests cumulative concept erasure on real diffusion activations. After each
step, one more object is considered removed. The experiment measures whether the
removed set stays erased while the remaining object identities and style signal
are still preserved.

## synthetic_object_unlearning

Tests the central concept-erasure task on a compact activation benchmark with
object and style labels. The experiment asks whether a system can remove a
specified object concept while retaining unrelated objects and the cross-domain
style signal. It also records whether the intervention is localized and whether
the search effort remains small.

## synthetic_sequential_unlearning

Tests cumulative concept erasure on the same compact activation benchmark.
After each step, one more object is considered removed. The experiment measures
whether the removed set stays erased while the remaining object identities and
style signal are still preserved. It also keeps the same locality and search
effort constraints as the single-object target.
