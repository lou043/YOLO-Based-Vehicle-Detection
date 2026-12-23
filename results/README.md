# Curated experiment results

These are lightweight artifacts from the final experiments. The repository intentionally excludes the dataset, model weights, and the full `runs/` directory.

- `metrics/`: final clean validation metrics and the corrected AdamW comparison table.
- `robustness/`: clean, Gaussian-noise, fog, and brightness-reduction metrics.
- `plots/`: final baseline PR, F1, precision, recall, and confusion-matrix plots.
- `robustness_plots/`: confusion matrices for each robustness condition.

The final baseline checkpoint was YOLOv8n with AdamW, 10 epochs, 320-pixel images, batch size 4, and Apple MPS acceleration.
