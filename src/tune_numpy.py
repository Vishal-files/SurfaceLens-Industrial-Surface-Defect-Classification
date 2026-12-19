"""Reproducible validation-only hyperparameter sweep for the original CNN."""
import argparse,csv,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import DATA,SPLITS,ARTIFACTS
from .train import train

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--learning-rates",type=float,nargs="+",default=[.0005,.001,.003])
    p.add_argument("--batch-sizes",type=int,nargs="+",default=[32])
    p.add_argument("--output",type=Path,default=ARTIFACTS/"tuning_numpy")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    trials=[]
    for lr in a.learning_rates:
        for batch in a.batch_sizes:
            name=f"lr_{lr:g}_batch_{batch}"
            print("Validation-only trial:",name,flush=True)
            meta=train(DATA,SPLITS/"manifest.csv",a.output/name,epochs=a.epochs,batch_size=batch,lr=lr)
            trials.append({"trial":name,"learning_rate":lr,"batch_size":batch,
                           "epochs":meta["epochs_completed"],"best_epoch":meta["best_epoch"],
                           "validation_accuracy":meta["best_validation_accuracy"],
                           "elapsed_seconds":meta["elapsed_seconds"]})
            trials.sort(key=lambda r:r["validation_accuracy"],reverse=True)
            result={"selection_metric":"validation_accuracy","test_set_used":False,
                    "manifest_sha256":hashlib.sha256((SPLITS/"manifest.csv").read_bytes()).hexdigest(),
                    "trials":trials,"best_trial":trials[0]}
            (a.output/"results.json").write_text(json.dumps(result,indent=2))
            with (a.output/"results.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(trials[0]));w.writeheader();w.writerows(trials)
    fig,ax=plt.subplots(figsize=(8,3.8),layout="constrained")
    bars=ax.barh([f"LR {t['learning_rate']:g} · batch {t['batch_size']}" for t in trials],
                [t["validation_accuracy"]*100 for t in trials],color="#168498")
    ax.bar_label(bars,fmt="%.1f%%",padding=3)
    ax.set(xlim=(0,105),xlabel="Best validation accuracy (%)",title="SurfaceCNN — validation-only hyperparameter sweep")
    ax.invert_yaxis();ax.spines[["top","right"]].set_visible(False);ax.grid(axis="x",alpha=.15)
    fig.savefig(a.output/"validation_comparison.png",dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
