"""Manifest-backed Torch datasets. Same split, no test access at training."""
from PIL import Image,ImageOps
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
from .dataset import load_manifest
from .config import DATA,SPLITS

def transform_for(architecture,size,training=False):
    custom=architecture=="torch_cnn"
    if custom and size!=64:raise ValueError("PyTorch CNN expects 64×64 inputs")
    ops=[transforms.Grayscale(num_output_channels=1 if custom else 3),
         transforms.Resize((size,size),interpolation=transforms.InterpolationMode.BILINEAR,antialias=True)]
    if training:
        ops += [transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),
                transforms.RandomRotation(12),transforms.ColorJitter(brightness=.12,contrast=.12)]
    ops += [transforms.ToTensor(),transforms.Normalize([.5],[.5]) if custom else
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
    return transforms.Compose(ops)

class ManifestDataset(Dataset):
    def __init__(self,split,architecture,size=128,training=False,root=DATA,manifest=SPLITS/"manifest.csv"):
        if training and split!="train":raise ValueError("Augmentation is restricted to train")
        self.rows=[r for r in load_manifest(manifest) if r["split"]==split]
        if not self.rows:raise ValueError("Empty split")
        self.root=Path(root);self.transform=transform_for(architecture,size,training)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        with Image.open(self.root/row["path"]) as im:
            x=self.transform(ImageOps.exif_transpose(im).convert("L"))
        return x,row["class_id"]
