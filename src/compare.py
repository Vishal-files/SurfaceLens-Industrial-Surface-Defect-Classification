"""Compare only completed evaluations from the same manifest; generate model evidence."""
import csv,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .config import ARTIFACTS,SPLITS

MODELS={"numpy_cnn":("SurfaceCNN (NumPy)",ARTIFACTS),"torch_cnn":("PyTorch CNN",ARTIFACTS/"torch"/"torch_cnn"),"resnet50":("ResNet50",ARTIFACTS/"torch"/"resnet50"),"efficientnet_b0":("EfficientNetB0",ARTIFACTS/"torch"/"efficientnet_b0")}

def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}

def gather():
    manifest=hashlib.sha256((SPLITS/"manifest.csv").read_bytes()).hexdigest()
    rows=[]
    for key,(label,path) in MODELS.items():
        meta=read_json(path/"model_metadata.json")
        metrics=read_json(path/"test_metrics.json")
        checkpoint=path/("best_model.npz" if key=="numpy_cnn" else "checkpoint.pt")
        ready=checkpoint.is_file() and meta.get("manifest_sha256")==manifest
        completed=ready and metrics.get("manifest_sha256")==manifest and metrics.get("test_images")==270
        rows.append({"id":key,"model":label,"status":"evaluated" if completed else "trained" if ready else "not_trained",
                     "pretrained":meta.get("pretrained",False),"validation_accuracy":meta.get("best_validation_accuracy") if ready else None,
                     "accuracy":metrics.get("accuracy") if completed else None,"macro_f1":metrics.get("macro_f1") if completed else None,
                     "macro_precision":metrics.get("macro_precision") if completed else None,"macro_recall":metrics.get("macro_recall") if completed else None,
                     "test_images":metrics.get("test_images") if completed else None,"training_seconds":meta.get("elapsed_seconds") if ready else None,
                     "parameters":meta.get("parameters") if ready else None,"image_size":meta.get("image_size") if ready else None,
                     "epochs":meta.get("epochs_completed") if ready else None,
                     "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest() if ready else None,
                     "manifest_sha256":manifest})
    return rows

def main():
    rows=gather();out=ARTIFACTS/"comparison";out.mkdir(exist_ok=True)
    (out/"model_comparison.json").write_text(json.dumps(rows,indent=2))
    with (out/"model_comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    actual=[r for r in rows if r["status"]=="evaluated"]
    if actual:
        x=np.arange(len(actual))
        fig,ax=plt.subplots(figsize=(9,4.7),layout="constrained")
        for i,(key,label,color) in enumerate([("accuracy","Test accuracy","#16758a"),("macro_f1","Macro F1","#e49c45")]):
            bars=ax.bar(x+(i-.5)*.35,[r[key]*100 for r in actual],.35,label=label,color=color)
            ax.bar_label(bars,fmt="%.1f%%",padding=3)
        ax.set_xticks(x,[r["model"] for r in actual],rotation=12)
        ax.set_ylim(0,108);ax.set_ylabel("Held-out test score (%)");ax.set_title("Same 270-image test split • measured results")
        ax.legend(loc="lower right");ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.15)
        fig.savefig(out/"model_comparison.png",dpi=160);plt.close(fig)
    lines=["# Model comparison — same fixed manifest","",
           "| Model | Pretrained | Input | Validation accuracy | Test accuracy | Macro F1 | Training time |","|---|---|---:|---:|---:|---:|---:|"]
    pct=lambda n:f"{n:.2%}" if n is not None else "Not measured"
    for r in rows:lines.append(f"| {r['model']} | {'ImageNet' if r['pretrained'] else 'No'} | {r['image_size'] or '—'} | {pct(r['validation_accuracy'])} | {pct(r['accuracy'])} | {pct(r['macro_f1'])} | {str(r['training_seconds'])+' s' if r['training_seconds'] is not None else '—'} |")
    lines+=["","The original NumPy model and new PyTorch models use the same split; different architectures, image sizes, training budgets and optimizers mean this is an exploratory comparison, not a controlled ablation. The transfer models were initialized with ImageNet weights. Select configurations by validation metrics, not the held-out score. The test set is a reused benchmark and no longer a fresh prospective test for subsequent decisions."]
    (out/"model_comparison.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":main()
