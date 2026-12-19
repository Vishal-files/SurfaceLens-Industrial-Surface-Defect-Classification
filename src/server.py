"""Local multi-model inspection dashboard. Run: python -m src.server."""
import io,json,os,time,threading,hashlib,importlib.util
from functools import lru_cache
from fastapi import FastAPI,HTTPException,Request,UploadFile,File,Query
from fastapi.responses import FileResponse,Response
from starlette.concurrency import run_in_threadpool
from PIL import Image,ImageOps,UnidentifiedImageError
import numpy as np
from .config import ROOT,ARTIFACTS,DISPLAY,CLASSES,DESCRIPTIONS
from .model import SurfaceCNN
from .dataset import preprocess
from .explain import numpy_gradcam,torch_gradcam,encoded_overlay
from .compare import MODELS,gather,read_json
from . import history

app=FastAPI(title="SurfaceLens — Industrial Defect Classification",version="2.0")
WEB=ROOT/"web"
MAX_UPLOAD=10*1024*1024
MAX_BATCH_TOTAL=50*1024*1024
Image.MAX_IMAGE_PIXELS=20_000_000
LOCK=threading.RLock()

def get_json(name,default=None):
    p=ARTIFACTS/name
    return json.loads(p.read_text()) if p.is_file() else default

def model_path(model_id):
    if model_id not in MODELS:raise HTTPException(404,"Unknown model")
    folder=MODELS[model_id][1]
    return folder/("best_model.npz" if model_id=="numpy_cnn" else "checkpoint.pt")

@lru_cache(maxsize=4)
def load_model(model_id,version):
    path=model_path(model_id)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    if model_id=="numpy_cnn":return SurfaceCNN.load(path),{},digest
    try:
        import torch
        from .torch_models import load_checkpoint
        torch.set_num_threads(int(os.getenv("TORCH_THREADS","2")))
    except ImportError:raise HTTPException(503,"Install requirements-torch.txt to use PyTorch models.")
    model,meta=load_checkpoint(path,"cpu")
    return model,meta,digest

def inspect(payload,model_id,explain,filename):
    if len(payload)>MAX_UPLOAD:raise HTTPException(413,"Each image must be 10 MB or smaller.")
    path=model_path(model_id)
    if not path.is_file():raise HTTPException(503,"Train this model before using it.")
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.width*image.height>20_000_000:raise HTTPException(413,"Image resolution is too large.")
            if image.format not in {"JPEG","PNG","BMP","WEBP","TIFF","GIF"}:raise HTTPException(400,"Unsupported image format.")
            image.load()
            # Serialize forward hooks and model-state access across incoming requests.
            with LOCK:
                model,meta,version=load_model(model_id,(path.stat().st_mtime_ns,path.stat().st_size))
                start=time.perf_counter()
                if model_id=="numpy_cnn":
                    if explain:probs,idx,cam,active=numpy_gradcam(model,image)
                    else:probs=model.predict(preprocess(image)[None])[0];idx=int(probs.argmax())
                else:
                    if explain:probs,idx,cam,active=torch_gradcam(model,image,meta)
                    else:
                        import torch
                        from .torch_data import transform_for
                        x=transform_for(meta["architecture"],meta["image_size"])(ImageOps.exif_transpose(image).convert("L")).unsqueeze(0)
                        with torch.no_grad():probs=model(x).softmax(1).numpy()[0]
                        idx=int(probs.argmax())
                elapsed=round((time.perf_counter()-start)*1000,2)
                order=np.argsort(probs)[::-1]
                r={"predicted_class":DISPLAY[idx],"class_id":CLASSES[idx],"description":DESCRIPTIONS[idx],
                   "confidence":float(probs[idx]),"low_confidence":bool(probs[idx]<.65),
                   "probabilities":[{"class":DISPLAY[k],"probability":float(probs[k])} for k in order],
                   "model":MODELS[model_id][0],"model_id":model_id,"model_version":version,
                   "inference_ms":elapsed,"filename":filename,
                   "notice":"Closed-set model; confidence is uncalibrated. Not validated for production decisions."}
                if explain:r.update({"gradcam":encoded_overlay(image,cam),"gradcam_positive":active,
                                     "gradcam_notice":"Positive class evidence at the final feature map; not a defect segmentation or causal explanation."})
            history.record(filename,r)
            return r
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError,ValueError):
        raise HTTPException(400,"Upload a valid supported image.")

@app.get("/",include_in_schema=False)
def index():return FileResponse(WEB/"index.html")

@app.get("/styles.css",include_in_schema=False)
def css():return FileResponse(WEB/"styles.css",media_type="text/css")

@app.get("/app.js",include_in_schema=False)
def js():return FileResponse(WEB/"app.js",media_type="text/javascript")

@app.get("/api/info")
def info():
    metrics=get_json("test_metrics.json",{})
    return {"ready":(ARTIFACTS/"best_model.npz").is_file(),"metrics":{k:metrics.get(k) for k in ("accuracy","macro_f1","test_images")},
            "model":get_json("model_metadata.json",{}),"classes":DISPLAY,"samples":get_json("demo_samples.json",[]),
            "history_enabled":history.enabled()}

@app.get("/api/models")
def models():
    torch_available=importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
    rows=gather()
    for row in rows:row["available"]=row["status"]!="not_trained" and (row["id"]=="numpy_cnn" or torch_available)
    return rows

@app.post("/api/predict")
async def predict(request:Request,model:str="numpy_cnn",explain:bool=False,filename:str="image"):
    if request.headers.get("content-length","").isdigit() and int(request.headers["content-length"])>MAX_UPLOAD:
        raise HTTPException(413,"Image must be 10 MB or smaller.")
    payload=bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload)>MAX_UPLOAD:raise HTTPException(413,"Image must be 10 MB or smaller.")
    return await run_in_threadpool(inspect,bytes(payload),model,explain,filename[:160])

@app.post("/api/batch")
async def batch(files:list[UploadFile]=File(...),model:str="numpy_cnn"):
    if not 1<=len(files)<=10:raise HTTPException(400,"Choose 1–10 images per batch.")
    try:
        payloads=[];total=0
        for f in files:
            p=await f.read(MAX_UPLOAD+1);total+=len(p)
            if total>MAX_BATCH_TOTAL:raise HTTPException(413,"Batch must be 50 MB or smaller.")
            payloads.append((f.filename or "image",p))
        results=[]
        for filename,payload in payloads:
            try:results.append(await run_in_threadpool(inspect,payload,model,False,filename[:160]))
            except HTTPException as e:results.append({"filename":filename[:160],"error":e.detail})
        return {"results":results,"success":sum("error" not in r for r in results),"total":len(results)}
    finally:
        for f in files:await f.close()

@app.get("/api/history")
def get_history(limit:int=Query(100,ge=1,le=500)):
    return {"records":history.inspections(limit),"stats":history.stats()}

@app.get("/api/history.csv")
def download_history():
    return Response(history.csv_report(),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=surfacelens_inspections.csv"})

@app.delete("/api/history")
def delete_history():
    if not history.enabled():raise HTTPException(403,"History is disabled.")
    history.clear();return {"cleared":True}

@app.get("/api/sample/{filename}")
def sample(filename:str):
    allowed={s["file"] for s in get_json("demo_samples.json",[])}
    path=ARTIFACTS/"demo_samples"/filename
    if filename not in allowed or not path.is_file():raise HTTPException(404,"Sample not found")
    return FileResponse(path)

@app.get("/api/evidence/{filename}")
def evidence(filename:str):
    allowed={"learning_curves.png","confusion_matrix.png","sample_predictions.png","dataset_split.png",
             "test_metrics.json","experiment_report.md","gradcam_numpy.png","gradcam_comparison.png"}
    if filename not in allowed or not (ARTIFACTS/filename).is_file():raise HTTPException(404,"Evidence not generated.")
    return FileResponse(ARTIFACTS/filename)

@app.get("/api/model-evidence/{model_id}/{filename}")
def model_evidence(model_id:str,filename:str):
    if model_id not in MODELS:raise HTTPException(404,"Unknown model")
    path=MODELS[model_id][1]/filename
    if filename not in {"learning_curves.png","confusion_matrix.png","sample_predictions.png","test_metrics.json","model_metadata.json","classification_report.csv","test_predictions.csv","history.csv"} or not path.is_file():
        raise HTTPException(404,"Evidence not generated.")
    return FileResponse(path)

@app.get("/api/comparison/{filename}")
def comparison(filename:str):
    path=ARTIFACTS/"comparison"/filename
    if filename not in {"model_comparison.csv","model_comparison.json","model_comparison.png","model_comparison.md"} or not path.is_file():raise HTTPException(404,"Comparison not generated.")
    return FileResponse(path)

@app.get("/api/tuning/{filename}")
def tuning(filename:str):
    path=ARTIFACTS/"tuning_numpy"/filename
    if filename not in {"results.json","results.csv","validation_comparison.png"} or not path.is_file():raise HTTPException(404,"Tuning evidence not generated.")
    return FileResponse(path)

def main():
    import uvicorn
    uvicorn.run("src.server:app",host=os.getenv("HOST","127.0.0.1"),port=int(os.getenv("PORT","8000")))
if __name__=="__main__":main()
