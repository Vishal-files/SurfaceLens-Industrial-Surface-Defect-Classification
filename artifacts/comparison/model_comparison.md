# Model comparison — same fixed manifest

| Model | Pretrained | Input | Validation accuracy | Test accuracy | Macro F1 | Training time |
|---|---|---:|---:|---:|---:|---:|
| SurfaceCNN (NumPy) | No | 64 | 95.56% | 96.67% | 96.67% | 110.2 s |
| PyTorch CNN | No | 64 | 94.81% | 94.44% | 94.50% | 66.07 s |
| ResNet50 | ImageNet | 96 | 99.26% | 98.89% | 98.89% | 94.61 s |
| EfficientNetB0 | ImageNet | 96 | 99.63% | 98.52% | 98.52% | 32.19 s |

The original NumPy model and new PyTorch models use the same split; different architectures, image sizes, training budgets and optimizers mean this is an exploratory comparison, not a controlled ablation. The transfer models were initialized with ImageNet weights. Select configurations by validation metrics, not the held-out score. The test set is a reused benchmark and no longer a fresh prospective test for subsequent decisions.
