"""PyTorch model definitions, transfer learning, safe checkpoint loading."""
from pathlib import Path
import torch
from torch import nn
from torchvision import models
from .config import CLASSES

TORCH_MODELS=("torch_cnn","resnet50","efficientnet_b0")
NAMES={"torch_cnn":"PyTorch CNN","resnet50":"ResNet50","efficientnet_b0":"EfficientNetB0"}

class TorchCNN(nn.Module):
    def __init__(self, dropout=.2):
        super().__init__()
        channel=[1,12,24,40,64]
        self.blocks=nn.ModuleList([
            nn.Sequential(nn.Conv2d(channel[i],channel[i+1],5 if i==0 else 3,
                                    stride=2,padding=2 if i==0 else 1),
                          nn.BatchNorm2d(channel[i+1]),nn.ReLU())
            for i in range(4)])
        self.head=nn.Sequential(nn.Linear(64*4*4,96),nn.ReLU(),nn.Dropout(dropout),nn.Linear(96,len(CLASSES)))
    @property
    def target_layer(self):
        return self.blocks[-1][-1]
    def forward(self,x):
        for layer in self.blocks:x=layer(x)
        # Match the original NumPy channels-last flatten ordering.
        return self.head(x.permute(0,2,3,1).reshape(x.shape[0],-1))

class TransferNet(nn.Module):
    def __init__(self,name,pretrained,dropout=.2):
        super().__init__()
        if name=="resnet50":
            self.encoder=models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            n=self.encoder.fc.in_features
            self.encoder.fc=nn.Identity()
        elif name=="efficientnet_b0":
            self.encoder=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            n=self.encoder.classifier[-1].in_features
            self.encoder.classifier=nn.Identity()
        else:raise ValueError("Unsupported architecture")
        self.name=name
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(n,len(CLASSES)))
    @property
    def target_layer(self):
        return self.encoder.layer4[-1] if self.name=="resnet50" else self.encoder.features[-1]
    def forward(self,x):
        return self.head(self.encoder(x))
    def freeze_encoder(self):
        self.encoder.requires_grad_(False)
        self.encoder.eval()
    def unfreeze_last_block(self):
        self.target_layer.requires_grad_(True)

def build_model(name,pretrained=True,dropout=.2):
    if name=="torch_cnn":return TorchCNN(dropout)
    if name not in TORCH_MODELS:raise ValueError("Unknown model")
    return TransferNet(name,pretrained,dropout)

def resolve_device(device="auto"):
    if device=="auto":
        return torch.device("cuda" if torch.cuda.is_available() else
                            "mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(device)

def load_checkpoint(path,device="cpu"):
    # Only state tensors and primitive metadata are accepted.
    data=torch.load(Path(path),map_location="cpu",weights_only=True)
    if data["classes"]!=CLASSES:
        raise ValueError("Checkpoint class order differs from the dataset")
    model=build_model(data["architecture"],pretrained=False,dropout=data["dropout"])
    model.load_state_dict(data["state_dict"],strict=True)
    model.to(device).eval()
    return model,data
