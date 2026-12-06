# E8a single-view ablation

The companion notebook is `E8a_single_view_ablation.ipynb` (available as a session artifact). It is intentionally guarded: it requires C3's exact split manifest, augmentation configuration, loss configuration, and experiment configuration before training. The current public `main` branch contains the model/training infrastructure but not these C3 run artifacts. Do not regenerate the split or infer these values from library defaults.

Expected data partitions: 1,712 train / 489 validation / 244 test animals (2,445 total). The notebook validates exact manifest IDs and split counts, then runs C3-L and C3-P in separate output directories, using validation MAE for checkpoint selection and only evaluating test after training.
