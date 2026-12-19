"""Train CNN using training images only and checkpoint by validation accuracy."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from .config import DATA, SPLITS, ARTIFACTS, SEED, CLASSES, IMAGE_SIZE
from .dataset import load_split, augment
from .model import SurfaceCNN, Adam, cross_entropy

def metrics(probs, labels):
    return float(-np.log(np.maximum(probs[np.arange(len(labels)),labels],1e-12)).mean()), float((probs.argmax(1)==labels).mean())

def train(data_root=DATA, manifest=SPLITS/"manifest.csv", output=ARTIFACTS,
          epochs=20, batch_size=32, lr=.001, seed=SEED, patience=7):
    if epochs < 1 or batch_size < 2 or lr <= 0 or patience < 1:
        raise ValueError("Invalid training hyperparameters")
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    x,y,_ = load_split(data_root,manifest,"train")
    vx,vy,_ = load_split(data_root,manifest,"validation")
    rng = np.random.default_rng(seed)
    model = SurfaceCNN(seed)
    opt = Adam(lr)
    best, best_loss, best_epoch, stale = -1, float("inf"),0,0
    history = []
    started = time.time()
    for epoch in range(1,epochs+1):
        indices = rng.permutation(len(y))
        opt.lr = lr*(.5**(stale//3))
        for start in range(0,len(y),batch_size):
            ix = indices[start:start+batch_size]
            logits = model.forward(augment(x[ix],rng),training=True)
            loss, grad = cross_entropy(logits,y[ix])
            if not np.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            model.backward(grad)
            opt.step(model)
        train_loss, train_acc = metrics(model.predict(x),y)
        val_loss,val_acc = metrics(model.predict(vx),vy)
        row = dict(epoch=epoch,train_loss=train_loss,train_accuracy=train_acc,
                   val_loss=val_loss,val_accuracy=val_acc,learning_rate=opt.lr)
        history.append(row)
        with (output/"history.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if val_acc>best or (val_acc==best and val_loss<best_loss):
            best,best_loss,best_epoch,stale=val_acc,val_loss,epoch,0
            model.save(output/"best_model.npz")
        else:
            stale += 1
        meta = dict(model="SurfaceCNN",classes=CLASSES,image_size=IMAGE_SIZE,
                    framework="NumPy (from scratch)", seed=seed,
                    parameters=model.parameter_count(), training_images=len(y),
                    validation_images=len(vy),best_epoch=best_epoch,best_validation_accuracy=best,
                    epochs_requested=epochs,epochs_completed=epoch,batch_size=batch_size,
                    initial_learning_rate=lr,patience=patience,
                    manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
                    elapsed_seconds=round(time.time()-started,1))
        (output/"model_metadata.json").write_text(json.dumps(meta,indent=2))
        print(f"Epoch {epoch:02d}/{epochs}: train loss {train_loss:.4f}, acc {train_acc:.1%} | val loss {val_loss:.4f}, acc {val_acc:.1%} | best epoch {best_epoch} | {meta['elapsed_seconds']}s",flush=True)
        if stale>=patience:
            print("Early stopping: validation accuracy did not improve.")
            break
    return meta

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,default=DATA)
    p.add_argument("--manifest",type=Path,default=SPLITS/"manifest.csv")
    p.add_argument("--output",type=Path,default=ARTIFACTS)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--patience",type=int,default=7)
    a=p.parse_args()
    train(a.data_root,a.manifest,a.output,a.epochs,a.batch_size,a.lr,a.seed,a.patience)

if __name__=="__main__":
    main()
