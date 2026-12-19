# DL-05 — Experiment results

**Dataset:** the supplied NEU Surface Defect Database archive. Exact grayscale pixel duplicates were removed before a seeded 70/15/15 class-stratified split.

**Architecture:** SurfaceCNN, four trainable convolutional blocks with batch normalization, ReLU, dense hidden layer, dropout, and six-class softmax output. 133,974 trainable parameters.

- Training images: 1259
- Validation images: 270
- Held-out test images: 270
- Epochs completed: 20
- Selected checkpoint: epoch 17, best validation accuracy 95.56%
- Test accuracy: 96.67% (261/270)
- Macro precision: 96.73%
- Macro recall: 96.67%
- Macro F1: 96.67%
- Test cross-entropy: 0.1089

## Error analysis

Most frequent confusion: Inclusion → Pitted surface (2 images).
Lowest class recall: Pitted surface (93.33%). Inspect the confusion matrix and sample predictions to understand visually similar textures.

## Evidence

- [Split distribution](dataset_split.png)
- [Learning curves](learning_curves.png)
- [Confusion matrix](confusion_matrix.png)
- [Sample predictions](sample_predictions.png)
- [Per-class metrics](classification_report.csv)
- [All test predictions](test_predictions.csv)
- [Machine-readable results](test_metrics.json)

## Limitations

This is a closed-set six-class image classifier trained on an academic benchmark. No defect-free class, localization, calibrated uncertainty, or factory-domain external validation is provided. Exact duplicate removal does not rule out near-duplicates or common acquisition batches. Results describe this split, not production reliability.
