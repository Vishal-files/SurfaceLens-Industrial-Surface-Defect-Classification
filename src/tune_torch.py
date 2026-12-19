"""Validation-only PyTorch tuning. Experiments never evaluate test images."""
import argparse,csv,json
from pathlib import Path
import torch
from .config import ARTIFACTS
from .torch_experiment import train_arch
from .torch_models import TORCH_MODELS

DEFAULT_CONFIGS=[
    {"lr":.001,"batch_size":32,"dropout":.2,"opt_name":"adamw"},
    {"lr":.001,"batch_size":32,"dropout":.2,"opt_name":"adam"},
    {"lr":.01,"batch_size":64,"dropout":.3,"opt_name":"sgd"},
]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=TORCH_MODELS,default="torch_cnn")
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--configs",type=Path,help="JSON list of train_arch kwargs: lr, batch_size, dropout, opt_name, size")
    p.add_argument("--device",default="auto")
    p.add_argument("--output",type=Path,default=ARTIFACTS/"tuning_torch")
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args();torch.set_num_threads(a.threads)
    a.output.mkdir(parents=True,exist_ok=True)
    configs=json.loads(a.configs.read_text()) if a.configs else DEFAULT_CONFIGS
    rows=[]
    for i,c in enumerate(configs,1):
        if not set(c)<={"lr","batch_size","dropout","opt_name","size"}:raise ValueError("Unsupported configuration key")
        trial=a.output/f"trial_{i:02d}"
        m=train_arch(a.model,trial,epochs=a.epochs,device=a.device,**c)
        rows.append({"trial":trial.name,"model":m["model"],"lr":m["initial_learning_rate"],"batch_size":m["batch_size"],
                     "dropout":m["dropout"],"optimizer":m["optimizer"],"image_size":m["image_size"],
                     "epochs":m["epochs_completed"],"best_validation_accuracy":m["best_validation_accuracy"]})
        rows.sort(key=lambda r:r["best_validation_accuracy"],reverse=True)
        (a.output/"results.json").write_text(json.dumps({"selection_metric":"validation_accuracy","test_set_used":False,"trials":rows,"best_trial":rows[0]},indent=2))
        with (a.output/"results.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(rows,indent=2))
if __name__=="__main__":main()
