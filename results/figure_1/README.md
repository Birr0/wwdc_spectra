# Figure 1 — t-SNE Embedding Visualization

t-SNE visualization of the three embedding types to qualitatively assess the redshift structure of the learned representations.

## Files

| File | Description |
|---|---|
| `tsne_embed.ipynb` | Computes t-SNE projections and produces the figure |

## What it shows

A 2D t-SNE projection of `orig`, `cond`, and `uncond` embeddings colored by galaxy properties (e.g. redshift, stellar mass). The figure illustrates how conditional flow matching reshapes the latent space relative to the original Spender embedding.

## Reproducing the figure

Run the notebook from `results/figure_1/` with `DATA_ROOT` configured. It selects
Spender I run `7655991_0` and Spender II run `7655992_0`, removes fully masked
test spectra, computes t-SNE before applying the display cut `z <= 0.3`, and
caches coordinates under `tsne_embeddings/`. It uses random state 42,
perplexity 30 and PCA initialisation. The plotting style requires LaTeX.

The two plotting cells save the four manuscript panels automatically to
`figures/` at 300 dpi, before displaying them:

- `tsne_orig.png` and `tsne_wwdc.png` for Spender I.
- `spender_II_tsne.png` and `wwdc_spender_II_tsne.png` for Spender II.

These exports leave the submitted manuscript files unchanged. The existing
t-SNE calculations, cache handling, labels and plotting settings are retained;
the saved files use a tight bounding box. Cache identity provenance remains
a separate reproduction task.
