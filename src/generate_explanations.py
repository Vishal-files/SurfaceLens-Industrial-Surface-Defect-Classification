"""Generate actual Grad-CAM evidence for several held-out examples and saved models."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from .config import ARTIFACTS,DISPLAY
from .compare import MODELS
from .model import SurfaceCNN
from .explain import numpy_gradcam,torch_gradcam,overlay

def main():
    import torch
    from .torch_models import load_checkpoint
    torch.set_num_threads(2)
    models=[]
    for key,(label,path) in MODELS.items():
        checkpoint=path/("best_model.npz" if key=="numpy_cnn" else "checkpoint.pt")
        if not checkpoint.exists():continue
        models.append((key,label,SurfaceCNN.load(checkpoint),None) if key=="numpy_cnn" else (key,label,*load_checkpoint(checkpoint)))
    demos=json.loads((ARTIFACTS/"demo_samples.json").read_text())
    selected=[]
    for sample in demos:
        if sample["true_label"] not in {s["true_label"] for s in selected}:selected.append(sample)
        if len(selected)==3:break
    fig,ax=plt.subplots(len(selected),len(models)+1,figsize=(3*(len(models)+1),3.25*len(selected)),layout="constrained",squeeze=False)
    evidence=[]
    for i,sample in enumerate(selected):
        with Image.open(ARTIFACTS/"demo_samples"/sample["file"]) as im:
            ax[i,0].imshow(im.convert("L"),cmap="gray");ax[i,0].set_title("True: "+sample["true_label"],fontsize=10);ax[i,0].axis("off")
            for j,(key,label,model,meta) in enumerate(models,1):
                probs,idx,cam,active=(numpy_gradcam(model,im) if key=="numpy_cnn" else torch_gradcam(model,im,meta))
                ax[i,j].imshow(overlay(im,cam));ax[i,j].set_title(f"{label}\n{DISPLAY[idx]} • {probs[idx]:.1%}",fontsize=9);ax[i,j].axis("off")
                evidence.append({"file":sample["file"],"true_label":sample["true_label"],"model":label,
                                 "predicted_class":DISPLAY[idx],"confidence":float(probs[idx]),
                                 "positive_activation":active,"heatmap_resolution":list(cam.shape)})
    fig.suptitle("Grad-CAM: positive class evidence on actual held-out images",fontsize=15,fontweight="bold")
    fig.savefig(ARTIFACTS/"gradcam_comparison.png",dpi=150);plt.close(fig)
    (ARTIFACTS/"gradcam_evidence.json").write_text(json.dumps(evidence,indent=2))
    print(f"Generated {len(evidence)} actual Grad-CAM explanations.")
if __name__=="__main__":main()
