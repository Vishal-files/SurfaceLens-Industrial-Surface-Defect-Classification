"""Train and evaluate PyTorch architectures on NEU, retaining validation-selected checkpoint.
Frozen transfer-learning experiments use cached feature vectors for CPU-friendly training.
"""
import argparse,csv,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from .config import DATA,SPLITS,ARTIFACTS,CLASSES,DISPLAY,SEED
from .torch_models import TORCH_MODELS,NAMES,build_model,resolve_device,load_checkpoint
from .torch_data import ManifestDataset

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def manifest_hash():return hashlib.sha256((SPLITS/"manifest.csv").read_bytes()).hexdigest()

def loader(split,architecture,size,batch_size,augment=False,shuffle=False):
    return DataLoader(ManifestDataset(split,architecture,size,augment),batch_size=batch_size,
                      shuffle=shuffle,num_workers=0)

def features(model,dl,device):
    model.encoder.eval()
    xs,ys=[],[]
    with torch.no_grad():
        for i,(x,y) in enumerate(dl):
            xs.append(model.encoder(x.to(device)).cpu());ys.append(y)
            if i%20==0:print(f"Embedding batch {i+1}/{len(dl)}",flush=True)
    return torch.cat(xs),torch.cat(ys)

def optimizer_for(params,name,lr):
    if name=="sgd":return torch.optim.SGD(params,lr=lr,momentum=.9,weight_decay=1e-4)
    if name=="adam":return torch.optim.Adam(params,lr=lr,weight_decay=1e-4)
    return torch.optim.AdamW(params,lr=lr,weight_decay=1e-4)

def epoch_step(module,dl,device,opt=None):
    module.train(opt is not None)
    total_loss=correct=count=0
    criterion=nn.CrossEntropyLoss()
    with torch.set_grad_enabled(opt is not None):
        for x,y in dl:
            x,y=x.to(device),y.to(device)
            if opt:opt.zero_grad(set_to_none=True)
            logits=module(x);loss=criterion(logits,y)
            if opt:loss.backward();opt.step()
            total_loss+=float(loss.detach().cpu())*len(y)
            correct+=int((logits.argmax(1)==y).sum().cpu());count+=len(y)
    return total_loss/count,correct/count

def train_arch(architecture,output,epochs=20,batch_size=32,lr=.001,size=128,dropout=.2,
               opt_name="adamw",device="auto",pretrained=True,seed=SEED,
               augmentation_passes=1,patience=7,finetune_epochs=0,mlflow=False):
    if epochs<1 or batch_size<2 or lr<=0 or size<64 or not 0<=dropout<1 or patience<1 or augmentation_passes<0 or finetune_epochs<0:raise ValueError("Invalid training options")
    if architecture=="torch_cnn":size=64
    seed_all(seed)
    device=resolve_device(device);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/"checkpoint.pt").exists():raise FileExistsError(f"Run already exists: {output}. Choose another --output.")
    start=time.perf_counter()
    model=build_model(architecture,pretrained,dropout).to(device)
    transfer=architecture!="torch_cnn"
    frozen=transfer and pretrained
    if frozen:
        model.freeze_encoder()
        print("Caching frozen features: train original and training-only augmented passes",flush=True)
        tx,ty=features(model,loader("train",architecture,size,batch_size),device)
        for _ in range(augmentation_passes):
            ax,ay=features(model,loader("train",architecture,size,batch_size,True),device)
            tx,ty=torch.cat((tx,ax)),torch.cat((ty,ay))
        vx,vy=features(model,loader("validation",architecture,size,batch_size),device)
        train_dl=DataLoader(TensorDataset(tx,ty),batch_size=batch_size,shuffle=True)
        val_dl=DataLoader(TensorDataset(vx,vy),batch_size=batch_size)
        module=model.head
    else:
        module=model
        train_dl=loader("train",architecture,size,batch_size,True,True)
        val_dl=loader("validation",architecture,size,batch_size)
    opt=optimizer_for(module.parameters(),opt_name,lr)
    best_acc=-1.;best_loss=float("inf");best_epoch=0;stale=0;history=[]
    best_state=None
    def log_epoch(epoch,stage,module,training,validation,optimizer):
        nonlocal best_acc,best_loss,best_epoch,stale,best_state,history
        tl,ta=epoch_step(module,training,device,optimizer)
        vl,va=epoch_step(module,validation,device)
        row={"epoch":epoch,"stage":stage,"train_loss":tl,"train_accuracy":ta,
             "val_loss":vl,"val_accuracy":va,"learning_rate":optimizer.param_groups[0]["lr"]}
        history.append(row)
        with (output/"history.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerows(history)
        if va>best_acc or (va==best_acc and vl<best_loss):
            best_acc,best_loss,best_epoch,stale=va,vl,epoch,0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print("Selected new validation checkpoint",flush=True)
        else:stale+=1
        print(f"{architecture} {stage} epoch {epoch}: train {ta:.2%} val {va:.2%}, loss {vl:.4f}",flush=True)
    for epoch in range(1,epochs+1):
        log_epoch(epoch,"frozen_head" if frozen else "full_network",module,train_dl,val_dl,opt)
        if stale>=patience:break
    if frozen and finetune_epochs:
        model.load_state_dict(best_state)
        model.unfreeze_last_block()
        # Keep the encoder in eval mode during fine-tuning to preserve running BN
        # statistics; gradient computation remains enabled for the unfrozen block.
        class FineTune(nn.Module):
            def __init__(self,base):super().__init__();self.base=base
            def forward(self,x):
                self.base.encoder.eval()
                return self.base(x)
        ft=FineTune(model)
        opt=optimizer_for((p for p in model.parameters() if p.requires_grad),opt_name,lr*.1)
        train_dl=loader("train",architecture,size,batch_size,True,True)
        val_dl=loader("validation",architecture,size,batch_size)
        stale=0;offset=len(history)
        for epoch in range(offset+1,offset+finetune_epochs+1):
            log_epoch(epoch,"fine_tune_last_block",ft,train_dl,val_dl,opt)
            if stale>=patience:break
    meta={"architecture":architecture,"model":NAMES[architecture],"framework":"PyTorch",
          "pretrained":bool(transfer and pretrained),"classes":CLASSES,"image_size":size,
          "dropout":dropout,"optimizer":opt_name,"initial_learning_rate":lr,"batch_size":batch_size,
          "seed":seed,"parameters":sum(p.numel() for p in model.parameters()),
          "trainable_parameters_at_end":sum(p.numel() for p in model.parameters() if p.requires_grad),
          "training_images":1259,"validation_images":270,"augmentation_passes":augmentation_passes if frozen else None,
          "best_epoch":best_epoch,"best_validation_accuracy":best_acc,
          "epochs_completed":len(history),"fine_tune_epochs_requested":finetune_epochs,
          "manifest_sha256":manifest_hash(),"elapsed_seconds":round(time.perf_counter()-start,2),
          "device":str(device),"torch_version":str(torch.__version__)}
    torch.save({**meta,"state_dict":best_state},output/"checkpoint.pt")
    (output/"model_metadata.json").write_text(json.dumps(meta,indent=2))
    if mlflow:
        import mlflow as mf
        mf.set_tracking_uri((ARTIFACTS/"mlruns").resolve().as_uri())
        mf.set_experiment("SurfaceLens")
        with mf.start_run(run_name=output.name):
            mf.log_params({k:v for k,v in meta.items() if isinstance(v,(int,float,str,bool))})
            for row in history:
                mf.log_metrics({k:v for k,v in row.items() if k not in ("epoch","stage")},step=row["epoch"])
            mf.log_artifacts(str(output))
    return meta

def evaluate_arch(output,device="auto"):
    from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score,log_loss,precision_score,recall_score
    from .evaluate import learning_curves,confusion_plot,examples_plot
    import matplotlib.pyplot as plt
    output=Path(output);device=resolve_device(device)
    model,meta=load_checkpoint(output/"checkpoint.pt",device)
    if meta["manifest_sha256"]!=manifest_hash():raise ValueError("Manifest changed since training")
    ds=ManifestDataset("test",meta["architecture"],meta["image_size"]);dl=DataLoader(ds,batch_size=32)
    probs=[];ys=[];start=time.perf_counter()
    with torch.no_grad():
        for x,y in dl:
            probs.append(model(x.to(device)).softmax(1).cpu().numpy());ys.append(y.numpy())
    probs=np.concatenate(probs);y=np.concatenate(ys);pred=probs.argmax(1)
    cm=confusion_matrix(y,pred,labels=range(6))
    result={"model":meta["model"],"architecture":meta["architecture"],"pretrained":meta["pretrained"],
            "checkpoint_epoch":meta["best_epoch"],"test_images":len(y),"accuracy":float(accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
            "macro_precision":float(precision_score(y,pred,average="macro",zero_division=0)),
            "macro_recall":float(recall_score(y,pred,average="macro",zero_division=0)),
            "cross_entropy":float(log_loss(y,probs,labels=range(6))),"correct":int((pred==y).sum()),
            "incorrect":int((pred!=y).sum()),"test_inference_seconds":round(time.perf_counter()-start,3),
            "classification_report":classification_report(y,pred,labels=range(6),target_names=DISPLAY,output_dict=True,zero_division=0),
            "confusion_matrix":cm.tolist(),"class_names":DISPLAY,"manifest_sha256":manifest_hash()}
    (output/"test_metrics.json").write_text(json.dumps(result,indent=2))
    with (output/"test_predictions.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["image","true","predicted","confidence","correct"]+CLASSES)
        for r,t,p,pr in zip(ds.rows,y,pred,probs):w.writerow([r["path"],DISPLAY[t],DISPLAY[p],float(pr[p]),bool(t==p)]+pr.tolist())
    with (output/"classification_report.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["class","precision","recall","f1","support"])
        for k in DISPLAY+["macro avg","weighted avg"]:
            r=result["classification_report"][k];w.writerow([k,r["precision"],r["recall"],r["f1-score"],r["support"]])
    # Draw the architecture-specific history rather than mislabeling it as SurfaceCNN.
    with (output/"history.csv").open() as f:rows=list(csv.DictReader(f))
    ep=[int(r["epoch"]) for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,metric in zip(axes,("loss","accuracy")):
        for k in ("train","val"):ax.plot(ep,[float(r[k+"_"+metric]) for r in rows],label=k.title(),marker="o",ms=3)
        ax.axvline(meta["best_epoch"],ls="--",c="#64748b");ax.set(xlabel="Epoch",title=metric.title());ax.legend();ax.grid(alpha=.15)
    fig.suptitle(meta["model"]+" — learning curves");fig.savefig(output/"learning_curves.png",dpi=150);plt.close(fig)
    confusion_plot(cm,output);examples_plot(DATA,ds.rows,y,probs,output)
    print(f"{meta['model']}: {result['accuracy']:.2%} test accuracy, {result['macro_f1']:.2%} macro F1",flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=TORCH_MODELS+("all",),default="all")
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--size",type=int,default=128)
    p.add_argument("--dropout",type=float,default=.2)
    p.add_argument("--optimizer",choices=["adamw","adam","sgd"],default="adamw")
    p.add_argument("--device",default="auto")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--augmentation-passes",type=int,default=1)
    p.add_argument("--patience",type=int,default=7)
    p.add_argument("--finetune-epochs",type=int,default=0)
    p.add_argument("--scratch",action="store_true")
    p.add_argument("--mlflow",action="store_true")
    p.add_argument("--output",type=Path,default=ARTIFACTS/"torch")
    p.add_argument("--train-only",action="store_true")
    p.add_argument("--evaluate-only",action="store_true")
    a=p.parse_args()
    if a.train_only and a.evaluate_only:p.error("Choose either --train-only or --evaluate-only")
    torch.set_num_threads(a.threads)
    if a.mlflow and not a.evaluate_only:
        import mlflow
    for arch in (TORCH_MODELS if a.model=="all" else (a.model,)):
        out=a.output/arch
        if not a.evaluate_only:
            train_arch(arch,out,a.epochs,a.batch_size,a.lr,a.size,a.dropout,a.optimizer,a.device,not a.scratch,
                       augmentation_passes=a.augmentation_passes,patience=a.patience,finetune_epochs=a.finetune_epochs,mlflow=a.mlflow)
        if not a.train_only:evaluate_arch(out,a.device)
if __name__=="__main__":main()
