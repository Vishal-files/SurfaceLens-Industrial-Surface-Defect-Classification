from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
ARTIFACTS = ROOT / "artifacts"
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
DISPLAY = ["Crazing", "Inclusion", "Patches", "Pitted surface", "Rolled-in scale", "Scratches"]
DESCRIPTIONS = [
    "A network of fine cracks on the material surface.",
    "Foreign particles or irregular material embedded in the surface.",
    "Irregular areas with visibly different surface appearance.",
    "Small depressions or pits in the metal.",
    "Oxide scale pressed into the steel during rolling.",
    "Long, narrow marks caused by abrasion or contact.",
]
IMAGE_SIZE = 64
SEED = 42
DATASET_URL = "https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database"
