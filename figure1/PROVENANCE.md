# Figure 1 provenance

Files in this folder (except this note) are stored byte-for-byte as delivered in `Figure1_verified.zip`
(GPT, run on the experiment server, 2026-12-14; `.gitattributes`: `figure1/** -text`, so bytes, line endings and
hashes stay intact). Rendered outputs (`Figure1.pdf|png`, `individual/`, `alignment.csv`, `alignment_P.npz`) are kept
with the results in `$PROJ/reports/analysis/figures/fig1/`, not in the repository.

* `export_cloud.py`: read-only forward pass on the server (commit 53df1b7; B0/B1/B2 seed 916 `best_trainable.pt`,
  T0 corpus, frozen `reports/vis_list.json`); writes the 54 P matrices and checks them against `preds_closed.npz`.
  Run from `$PROJ/code` with `PROJ` set and video frames present.
* `render.py`: redraws Figure 1 from `cloud_alignment.json` (NumPy + Matplotlib only); outputs next to itself.

Independent check by Claude (2026-12-14, local copy of the pulled results):

* all 28 entries of `SHA256SUMS.txt` match; `cloud_alignment.json` matches `alignment_sha256`; `alignment_P.npz`
  equals the JSON matrices;
* the 13 server input hashes in `export_cloud.py` match the local copies (checkpoints, predictions, manifest,
  annotation, CLIP weights, vis list);
* the 18 items equal the frozen vis list, the test manifest (query video and class) and the class names;
* every P is 7 x 3, non-negative, sums to 1; its largest column mass equals `col_mass_max` of `preds_closed.npz`
  (max abs difference 3.4e-8); all 18 B0 matrices equal `tapp.scoring.windows.fixed_P(7, 3)` exactly;
  no entry exceeds 1/3, so the colour scale (0 to 1/3) clips nothing;
* `render.py` re-run locally reproduces `alignment.csv` byte for byte and `Figure1.png` up to font rasterisation
  (mean absolute pixel difference 0.12 of 255).
