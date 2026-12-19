"""Evaluate the selected model once on the untouched test set; write evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score, log_loss)
from .config import DATA,SPLITS,ARTIFACTS,CLASSES,DISPLAY
from .dataset import load_split
from .model import SurfaceCNN

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.facecolor":"white"})
BLUE="#176D92"
ORANGE="#D97706"


def learning_curves(output,best_epoch):
    with (output/"history.csv").open() as f:
        rows=list(csv.DictReader(f))
    epoch=[int(r["epoch"]) for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    for a, metric, title,ylabel in [(ax[0],"loss","Cross-entropy loss","Loss"),(ax[1],"accuracy","Classification accuracy","Accuracy")]:
        for k,label,color in [("train","Training",BLUE),("val","Validation",ORANGE)]:
            a.plot(epoch,[float(r[f"{k}_{metric}"]) for r in rows],marker="o",ms=3,label=label,color=color)
        a.axvline(best_epoch,ls="--",lw=1,color="#64748b",label="Selected checkpoint")
        a.set(xlabel="Epoch",ylabel=ylabel,title=title)
        a.grid(alpha=.2)
        a.legend(fontsize=8)
        if metric=="accuracy":
            a.set_ylim(0,1.03)
    fig.suptitle("SurfaceCNN — training & validation learning curves",fontsize=15,fontweight="bold")
    fig.savefig(output/"learning_curves.png",dpi=160)
    plt.close(fig)


def split_plot(splits,output):
    report=json.loads((splits/"split_summary.json").read_text())
    counts=report["class_counts"]
    fig,a=plt.subplots(figsize=(9,4.5),layout="constrained")
    x=np.arange(len(CLASSES))
    for i,(s,color) in enumerate(zip(("train","validation","test"),(BLUE,"#68A9B5",ORANGE))):
        values=[counts[s].get(c,0) for c in CLASSES]
        bars=a.bar(x+(i-1)*.25,values,width=.24,label=s.title(),color=color)
        a.bar_label(bars,fontsize=8,padding=2)
    a.set_xticks(x,DISPLAY,rotation=20,ha="right")
    a.set(ylabel="Image count",title="Class-stratified dataset split")
    a.set_ylim(0,245)
    a.legend(ncol=3)
    fig.savefig(output/"dataset_split.png",dpi=150)
    plt.close(fig)


def confusion_plot(cm,output):
    fig,a=plt.subplots(figsize=(8,6.3),layout="constrained")
    im=a.imshow(cm,cmap="Blues")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            a.text(j,i,str(cm[i,j]),ha="center",va="center",
                   color="white" if cm[i,j]>cm.max()*.55 else "#172c40",fontsize=12)
    a.set_xticks(range(6),DISPLAY,rotation=30,ha="right")
    a.set_yticks(range(6),DISPLAY)
    a.set(xlabel="Predicted class",ylabel="True class",title="Held-out test set — confusion matrix")
    fig.colorbar(im,ax=a,label="Image count")
    fig.savefig(output/"confusion_matrix.png",dpi=170)
    plt.close(fig)


def examples_plot(root,rows,y,probs,output):
    predicted=probs.argmax(1)
    rng=np.random.default_rng(42)
    chosen=[]
    for k in range(len(CLASSES)):
        pool=np.flatnonzero(y==k)
        correct=pool[predicted[pool]==k]
        wrong=pool[predicted[pool]!=k]
        # One ordinary sample and one error where available (intentional, not random accuracy estimate).
        first=int(rng.choice(correct if len(correct) else pool))
        chosen.append(first)
        other=wrong[wrong!=first] if len(wrong[wrong!=first]) else pool[pool!=first]
        if len(other):
            chosen.append(int(rng.choice(other)))
    fig,axes=plt.subplots(3,4,figsize=(12,9),layout="constrained")
    for a in axes.flat:
        a.axis("off")
    for a,i in zip(axes.flat,chosen):
        with Image.open(Path(root)/rows[i]["path"]) as image:
            a.imshow(image.convert("L"),cmap="gray",vmin=0,vmax=255)
        a.set_title(f"True: {DISPLAY[y[i]]}\nPred: {DISPLAY[predicted[i]]} ({probs[i,predicted[i]]:.0%})",
                    fontsize=9,color="#16704a" if predicted[i]==y[i] else "#b91c1c")
    fig.suptitle("Real test predictions • error examples included when available",fontsize=15,fontweight="bold")
    fig.savefig(output/"sample_predictions.png",dpi=150)
    plt.close(fig)
    # Serve a small set of actual held-out examples in the browser.
    sample_dir=output/"demo_samples"
    sample_dir.mkdir(exist_ok=True)
    demos=[]
    for k,i in enumerate(chosen):
        dest=sample_dir/f"sample_{k+1:02d}.png"
        with Image.open(Path(root)/rows[i]["path"]) as image:
            image.convert("L").save(dest)
        demos.append({"file":dest.name,"true_label":DISPLAY[y[i]],"source":rows[i]["path"]})
    (output/"demo_samples.json").write_text(json.dumps(demos,indent=2))


def evaluate(data_root=DATA,manifest=SPLITS/"manifest.csv",output=ARTIFACTS):
    output=Path(output)
    meta=json.loads((output/"model_metadata.json").read_text())
    if hashlib.sha256(Path(manifest).read_bytes()).hexdigest()!=meta["manifest_sha256"]:
        raise ValueError("Manifest differs from the manifest used to train this checkpoint.")
    model=SurfaceCNN.load(output/"best_model.npz")
    x,y,rows=load_split(data_root,manifest,"test")
    probs=model.predict(x)
    pred=probs.argmax(1)
    cm=confusion_matrix(y,pred,labels=list(range(6)))
    report=classification_report(y,pred,labels=list(range(6)),target_names=DISPLAY,output_dict=True,zero_division=0)
    result={
      "model":meta["model"],"checkpoint_epoch":meta["best_epoch"],"test_images":len(y),
      "accuracy":float(accuracy_score(y,pred)),
      "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
      "macro_precision":float(precision_score(y,pred,average="macro",zero_division=0)),
      "macro_recall":float(recall_score(y,pred,average="macro",zero_division=0)),
      "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
      "weighted_f1":float(f1_score(y,pred,average="weighted",zero_division=0)),
      "cross_entropy":float(log_loss(y,probs,labels=list(range(6)))),
      "correct":int((pred==y).sum()),"incorrect":int((pred!=y).sum()),
      "classification_report":report,"confusion_matrix":cm.tolist(),
      "class_names":DISPLAY,"manifest_sha256":meta["manifest_sha256"]}
    (output/"test_metrics.json").write_text(json.dumps(result,indent=2))
    with (output/"classification_report.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["class","precision","recall","f1-score","support"])
        for key in DISPLAY+["macro avg","weighted avg"]:
            w.writerow([key]+[report[key][col] for col in ["precision","recall","f1-score","support"]])
    with (output/"test_predictions.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["image","true_class","predicted_class","confidence","correct"]+CLASSES)
        for i,r in enumerate(rows):
            w.writerow([r["path"],DISPLAY[y[i]],DISPLAY[pred[i]],float(probs[i,pred[i]]),bool(pred[i]==y[i])]+[float(p) for p in probs[i]])
    with (output/"confusion_matrix.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["Actual / Predicted"]+DISPLAY);w.writerows([[DISPLAY[i]]+list(cm[i]) for i in range(6)])
    learning_curves(output,meta["best_epoch"])
    split_plot(Path(manifest).parent,output)
    confusion_plot(cm,output)
    examples_plot(data_root,rows,y,probs,output)
    worst=min(DISPLAY,key=lambda c:report[c]["recall"])
    errors=cm.copy()
    np.fill_diagonal(errors,0)
    a,b=np.unravel_index(errors.argmax(),errors.shape)
    error_text=f"Most frequent confusion: {DISPLAY[a]} → {DISPLAY[b]} ({errors[a,b]} images)." if errors.max() else "No misclassifications on this test set."
    summary=f"""# DL-05 — Experiment results

**Dataset:** the supplied NEU Surface Defect Database archive. Exact grayscale pixel duplicates were removed before a seeded 70/15/15 class-stratified split.

**Architecture:** SurfaceCNN, four trainable convolutional blocks with batch normalization, ReLU, dense hidden layer, dropout, and six-class softmax output. {meta['parameters']:,} trainable parameters.

- Training images: {meta['training_images']}
- Validation images: {meta['validation_images']}
- Held-out test images: {len(y)}
- Epochs completed: {meta['epochs_completed']}
- Selected checkpoint: epoch {meta['best_epoch']}, best validation accuracy {meta['best_validation_accuracy']:.2%}
- Test accuracy: {result['accuracy']:.2%} ({result['correct']}/{len(y)})
- Macro precision: {result['macro_precision']:.2%}
- Macro recall: {result['macro_recall']:.2%}
- Macro F1: {result['macro_f1']:.2%}
- Test cross-entropy: {result['cross_entropy']:.4f}

## Error analysis

{error_text}
Lowest class recall: {worst} ({report[worst]['recall']:.2%}). Inspect the confusion matrix and sample predictions to understand visually similar textures.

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
"""
    (output/"experiment_report.md").write_text(summary)
    print(summary,flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,default=DATA)
    p.add_argument("--manifest",type=Path,default=SPLITS/"manifest.csv")
    p.add_argument("--output",type=Path,default=ARTIFACTS)
    a=p.parse_args()
    evaluate(a.data_root,a.manifest,a.output)
if __name__=="__main__":
    main()
