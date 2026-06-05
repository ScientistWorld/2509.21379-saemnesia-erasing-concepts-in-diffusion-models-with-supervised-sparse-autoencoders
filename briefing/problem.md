# Problem Definition

The task is concept unlearning for text-to-image diffusion representations. A
system receives activation vectors produced while generating images from prompts
that contain known object and style concepts. For a requested target object, it
must suppress evidence of that object while preserving non-target objects and
the style/domain information.

The reusable benchmark in this workspace uses a scaled real-diffusion
activation dataset rather than full Stable Diffusion images. Activations are
extracted from a local tiny Stable Diffusion U-Net cross-attention block while
generating structured object/style prompts. Each vector is labeled with one
object and one style, and evaluation aggregates vectors back to prompt-level
representations. The problem remains the same: remove a requested object concept
from the representation without collapsing unrelated object or style
information.

The method under test must write steered activation artifacts for each target
object. Evaluation code then scores those artifacts without depending on the
method implementation.
