# Method

SAEMNESIA trains a supervised TopK sparse autoencoder over diffusion
cross-attention activations. The reproduced method keeps the paper's computation
but scales the activation source to a public tiny Stable Diffusion pipeline. A
synthetic activation generator remains available as a lightweight regression
test, while the scored target uses real U-Net cross-attention activations.

The implementation has two training phases. First, a TopK sparse autoencoder is
trained with reconstruction loss and an auxiliary dead-latent loss. Second, the
model is fine-tuned with the SAEMNESIA objective: the unsupervised SAE loss plus
supervised concept-assignment loss, object/style decorrelation, and L1 sparsity.

Concept-latent assignments are computed with the paper's score function: average
latent activation on samples containing a concept, normalized across latents,
minus the corresponding normalized average on samples not containing that
concept. Each object and style is assigned a distinct high-scoring latent.

At inference, the method erases an object by steering only that object's assigned
post-TopK latent. If the latent activation is above its validation-set global
mean, it is multiplied by a negative concept multiplier scaled by the target
concept mean, then decoded back to the activation space.

The baseline is an unsupervised TopK SAE that selects multiple top-scoring
latents per concept post hoc, matching the paper's contrast with SAeUron-style
distributed concept representations.
