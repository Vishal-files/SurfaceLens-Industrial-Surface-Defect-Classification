"""Import finished, versioned experiments into MLflow without duplicating large checkpoints."""
import csv,hashlib,json
from pathlib import Path
from .config import ARTIFACTS
from .compare import MODELS,read_json

def main():
    import mlflow
    uri=(ARTIFACTS/"mlruns").resolve().as_uri()
    mlflow.set_tracking_uri(uri);experiment=mlflow.set_experiment("SurfaceLens")
    sources=list(MODELS.values())
    for folder in ("tuning_numpy","tuning_torch"):
        base=ARTIFACTS/folder
        if base.is_dir():
            sources.extend(((folder+"/"+p.name,p) for p in sorted(base.iterdir()) if p.is_dir()))
    summary=[]
    for label,path in sources:
        meta=read_json(path/"model_metadata.json")
        if not meta:continue
        checkpoint=path/"checkpoint.pt"
        if not checkpoint.is_file():checkpoint=path/"best_model.npz"
        if not checkpoint.is_file():continue
        version=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        # Idempotent import for a checkpoint/version in this tracking store.
        existing=mlflow.search_runs([experiment.experiment_id],filter_string=f"tags.checkpoint_sha256 = '{version}'")
        if len(existing):
            run_id=existing.iloc[0]["run_id"]
        else:
            with mlflow.start_run(run_name=label) as run:
                run_id=run.info.run_id
                mlflow.set_tag("checkpoint_sha256",version);mlflow.set_tag("source",str(path.relative_to(ARTIFACTS)))
                mlflow.log_params({k:v for k,v in meta.items() if isinstance(v,(str,int,float,bool))})
                h=path/"history.csv"
                if h.is_file():
                    with h.open() as f:
                        for row in csv.DictReader(f):
                            mlflow.log_metrics({k:float(v) for k,v in row.items() if k not in ("epoch","stage")},step=int(row["epoch"]))
                metrics=read_json(path/"test_metrics.json")
                mlflow.log_metrics({"test_"+k:float(v) for k,v in metrics.items() if isinstance(v,(int,float))})
                for name in ("history.csv","model_metadata.json","test_metrics.json","classification_report.csv","learning_curves.png","confusion_matrix.png"):
                    if (path/name).is_file():mlflow.log_artifact(str(path/name))
        summary.append({"label":label,"mlflow_run_id":run_id,"checkpoint_sha256":version,"evaluated":(path/"test_metrics.json").is_file()})
    (ARTIFACTS/"tracking_summary.json").write_text(json.dumps({"experiment":"SurfaceLens","runs":summary},indent=2))
    print(f"Imported {len(summary)} versioned experiments. Run: mlflow ui --backend-store-uri artifacts/mlruns")
if __name__=="__main__":main()
