# SurfaceLens — Industrial Surface Defect Classification

**DL-05 | Deep Learning Internship Project | Manufacturing / Computer Vision**

**Vishal Bagdi** · B.Tech Computer Science & Engineering · NIT Hamirpur

SurfaceLens classifies grayscale hot-rolled steel images into six known surface defect categories. It compares four trained convolutional neural networks, provides evaluation evidence on a fixed held-out test split, and exposes single-image and batch inference through a local web dashboard.

[Project report (PDF)](docs/SurfaceLens_Project_Report.pdf) · [GitHub upload guide](docs/GITHUB_UPLOAD_GUIDE.md) · [Model card](docs/MODEL_CARD.md)

## Features

- Exact image deduplication and a reproducible class-stratified train/validation/test split.
- NumPy CNN from scratch, PyTorch CNN, ResNet50 and EfficientNetB0 transfer learning.
- Validation-based checkpoint selection and hyperparameter tuning; learning curves, test metrics, confusion matrices and sample predictions.
- Multi-model dashboard with uploaded images or held-out samples, class scores, a low-confidence review warning and optional Grad-CAM.
- Batch inspection (up to 10 images), CSV export and local SQLite prediction history.
- REST API, tests, MLflow experiment tracking and optional Docker/Render configuration.

## Dataset and preprocessing

[NEU Surface Defect Database on Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)

The original archive contains 1,800 images across Crazing, Inclusion, Patches, Pitted surface, Rolled-in scale and Scratches. One exact decoded-image duplicate was removed before splitting (seed 42).

| Split | Images | Approx. share |
|---|---:|---:|
| Training | 1,259 | 70% |
| Validation | 270 | 15% |
| Held-out test | 270 | 15% |
| **Total unique** | **1,799** | **100%** |

Each validation and test class contains 45 images; the training classes contain 210 each except Patches (209). The fixed [split manifest](data/splits/manifest.csv) and [audit summary](data/splits/split_summary.json) document the split and pixel hashes.

The original CNN uses 64×64 grayscale inputs normalized to [-1, 1]. Transfer models use 96×96 three-channel grayscale images with ImageNet normalization. Training-only augmentation includes spatial transforms and brightness/contrast changes. Validation, test and inference are deterministic.

## Architecture and training

| Model | Training approach | Input | Epochs |
|---|---|---:|---:|
| SurfaceCNN (NumPy) | Four conv–batch norm–ReLU blocks, flatten, dense 96, dropout 0.20, six logits | 64×64 | 20 |
| PyTorch CNN | Custom convolutional classifier trained from scratch | 64×64 | 15 |
| ResNet50 | Frozen ImageNet feature extractor + trained classification head | 96×96 | 15 |
| EfficientNetB0 | Frozen ImageNet feature extractor + trained classification head | 96×96 | 15 |

SurfaceCNN has 133,974 trainable parameters. Its recorded training run used mini-batch Adam, initial learning rate 0.001, batch size 32 and cross-entropy. Checkpoints were selected by validation accuracy (validation loss breaks ties); the baseline selected epoch 17 out of 20. The validation-only short NumPy sweep found LR 0.003 best (88.15% validation accuracy, batch 32, five epochs); LR 0.001 gave 85.19% and LR 0.0005 gave 84.07%. These are separate short trials, not the final training configuration. Optional fine-tuning is implemented, but was not used in the reported transfer runs.

## Benchmark results

The following measured scores come from the project's saved artifacts and dashboard screenshots, all on the same fixed 270-image test set.

| Model | ImageNet | Validation accuracy | Test accuracy | Macro F1 | Training time |
|---|---|---:|---:|---:|---:|
| SurfaceCNN (NumPy) | No | 95.56% | 96.67% | 96.67% | 110.2 s |
| PyTorch CNN | No | 94.81% | 94.44% | 94.50% | 66.1 s |
| ResNet50 | Yes | 99.26% | **98.89%** | **98.89%** | 94.6 s |
| EfficientNetB0 | Yes | **99.63%** | 98.52% | 98.52% | **32.2 s** |

ResNet50 achieved the highest observed test accuracy (267/270); EfficientNetB0 achieved the highest validation accuracy and shortest recorded training time. The dashboard screenshots select the NumPy baseline, which correctly predicted 261/270 images (nine errors). Its test macro precision is 96.73%, macro recall 96.67% and macro F1 96.67%. Crazing and Rolled-in scale had 45/45 correct predictions each; Pitted surface and Scratches had 42/45 each. One Patches image was wrongly predicted as Crazing.

This is an exploratory comparison, not a controlled architecture ablation: pretraining, inputs, optimizers and training budgets differ. Times reflect recorded CPU runs, not deployment performance guarantees.

[Full comparison CSV](artifacts/comparison/model_comparison.csv) · [Baseline metrics JSON](artifacts/test_metrics.json) · [Baseline classification report](artifacts/classification_report.csv)

## Working evidence — 17 December 2026

The following six screenshots were captured by the project owner from the running local dashboard. They document the displayed experimental results and inference workflows.

### Model comparison and tuning

![Measured model comparison and validation-only tuning](docs/screenshots/05-model-comparison.webp)

### Learning curves, error analysis and dataset distribution

![SurfaceCNN learning curves, confusion matrix, sample test predictions and class-stratified split](docs/screenshots/06-model-evidence.webp)

### Single-image inference

![Held-out sample classification with a review warning](docs/screenshots/01-single-prediction.webp)

Sample 6 is a Patches image, but SurfaceCNN predicted Crazing (49.28% confidence; Patches 31.15%). The dashboard correctly flagged the low-confidence prediction for review. The recorded request took 3.3 ms including explanation. This screenshot deliberately documents a real error rather than hiding it.

### Explainable AI (Grad-CAM)

![Grad-CAM overlay for the selected prediction](docs/screenshots/02-grad-cam.webp)

Warm regions indicate positive class evidence from the final convolutional feature map. This is not segmentation, defect localization ground truth, or a causal explanation.

### Batch inspection

![Five completed batch predictions](docs/screenshots/03-batch-inspection.webp)

All five submitted files were classified as Rolled-in scale, with confidence between 82.50% and 99.08% and recorded per-image inference times of 1.0–2.0 ms. Completion is not an independent measure of accuracy.

### Inspection history

![Local inspection history with 15 records and two review warnings](docs/screenshots/04-inspection-history.webp)

The captured history shows 15 predictions and two review recommendations. Predicted categories were Rolled-in scale (10), Crazing (3) and Pitted surface (2). History contains prediction metadata, not stored input images.

## Run locally (macOS / VS Code)

Python 3.11 or 3.12 recommended. Open the project root in VS Code. If the repository was cloned with Git LFS checkpoints, fetch them first:

```bash
git lfs install
git lfs pull
```

Create a virtual environment and start the server:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-torch.txt
python -m src.server
```

Open http://127.0.0.1:8000 (API docs: http://127.0.0.1:8000/docs). The four saved checkpoints and demo samples allow inference without retraining or downloading the complete raw dataset. If only NumPy inference is required, use `requirements.txt` instead (PyTorch models will be unavailable).

## Reproduce experiments

Download the original dataset from Kaggle and extract it to `data/raw/NEU-DET/`, keeping the original directory layout. The provided manifest is fixed and already describes the split; if re-creating it, use a separate output directory and check its hash against the supplied summary:

```bash
python -m src.prepare --data-root data/raw --splits data/reproduced_splits
python -m src.torch_experiment --model all --epochs 15 --size 96 --batch-size 32 --output artifacts/reproduced
python -m src.tune_numpy --epochs 5 --output artifacts/new_numpy_tuning
python -m src.tune_torch --epochs 3 --output artifacts/new_torch_tuning
```

The PyTorch command uses the original fixed manifest; ImageNet training weights download when needed. On Apple Silicon, auto device selection can use MPS; use `--device cpu` if needed. Reproduce in new directories to keep published evidence/checkpoints unchanged. The NumPy training pipeline, evaluation, and preparation scripts are in `src/`; see their `--help` options. To reproduce the exact measured runs, consult model metadata, not just generic defaults.

Regenerate original comparison/Grad-CAM evidence if required:

```bash
python -m src.compare
python -m src.generate_explanations
```

Tests (the saved development test log reports 12 passing tests; this is not a fresh CI run):

```bash
python -m pip install -r requirements-dev.txt
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

Optional MLflow tracking (four evaluated models + six validation-only trials):

```bash
python -m pip install -r requirements-mlflow.txt
python -m src.track_experiments
mlflow ui --backend-store-uri artifacts/mlruns
```

## Repository layout

```text
industrial_surface_defect/
├── README.md
├── .gitignore
├── .gitattributes
├── requirements.txt
├── requirements-torch.txt
├── requirements-dev.txt
├── requirements-mlflow.txt
├── src/                         # Preparation, models, training, evaluation, API
├── web/                         # Dashboard HTML, CSS and JavaScript
├── data/splits/                 # Manifest and split summary (no raw dataset)
├── artifacts/                   # Trained checkpoints and real experiment evidence
│   ├── best_model.npz
│   ├── demo_samples/            # Required demo images
│   ├── torch/                   # Three trained models and their evidence
│   ├── comparison/
│   ├── tuning_numpy/
│   └── tuning_torch/
├── tests/
├── docs/
│   ├── MODEL_CARD.md
│   ├── SurfaceLens_Project_Report.pdf
│   ├── GITHUB_UPLOAD_GUIDE.md
│   └── screenshots/
├── .github/workflows/ci.yml       # Optional CI automation
├── Dockerfile / .dockerignore    # Optional Docker deployment
└── render.yaml                  # Optional deployment blueprint
```

The `artifacts/` root also holds metadata, metric JSON, training history CSV, demo index, plots and test evidence; retain these. Git LFS handles PyTorch `.pt` checkpoints. Do not commit the raw dataset, virtual environments, local inspection database or generated MLflow store. See the [cleanup guide](docs/GITHUB_UPLOAD_GUIDE.md) for the exact rules.

## Limitations and future work

Only six known defect classes are modeled: there is no healthy/normal class, unknown-defect rejection, bounding-box detection or calibrated confidence. The 65% review threshold is a heuristic. Exact duplicate filtering does not guarantee separation of visually similar or same-production-batch images. Independent factory data, batch-grouped splitting, calibrated uncertainty and normal/unknown classes are needed before production deployment. Grad-CAM is supporting visual evidence, not a verified defect mask. This is an educational benchmark and not a validated industrial safety system.

## Attribution

- Dataset: [NEU Surface Defect Database (Kaggle)](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database).
- Original NEU dataset: [Northeastern University](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm); Song & Yan (2013), [DOI: 10.1016/j.apsusc.2013.05.009](https://doi.org/10.1016/j.apsusc.2013.05.009).
- Transfer backbones: torchvision ImageNet pretrained models.

Check dataset rights before public redistribution, including sample images and screenshots containing them. Keep a private repository or distribute the data separately if permission is uncertain. No software license is asserted here; add a license only if you choose the reuse terms and have the rights to do so.
