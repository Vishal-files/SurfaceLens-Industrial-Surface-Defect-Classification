"""Grad-CAM explanations, for the trained NumPy CNN and the PyTorch models."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from .dataset import preprocess
from .model import SurfaceCNN,softmax
from .config import ARTIFACTS,DISPLAY

def normalize_cam(features,gradients):
    """Feature and gradient arrays are H×W×C; positive class evidence only."""
    weights=gradients.mean(axis=(0,1))
    heat=np.maximum((features*weights[None,None,:]).sum(axis=-1),0)
    peak=float(heat.max())
    if peak<=1e-12:return np.zeros_like(heat),False
    return heat/peak,True

def numpy_gradcam(model,image,class_idx=None):
    x=preprocess(image)[None]
    for conv,bn in zip(model.convs,model.norms):
        x=np.maximum(bn.forward(conv.forward(x,False),False),0)
    h=model.hidden.forward(x.reshape(1,-1),False)
    logits=model.output.forward(np.maximum(h,0),False)
    chosen=int(logits.argmax(1)[0]) if class_idx is None else int(class_idx)
    if not 0<=chosen<len(DISPLAY):raise ValueError("Invalid target class")
    dh=model.output.W[:,chosen]*(h[0]>0)
    grad=(dh@model.hidden.W.T).reshape(x.shape[1:])
    cam,active=normalize_cam(x[0],grad)
    return softmax(logits)[0],chosen,cam,active

def torch_gradcam(model,image,meta,class_idx=None):
    import torch
    from .torch_data import transform_for
    features=[]
    def capture(_module,_input,output):features.append(output)
    handle=model.target_layer.register_forward_hook(capture)
    try:
        device=next(model.parameters()).device
        x=transform_for(meta["architecture"],meta["image_size"])(ImageOps.exif_transpose(image).convert("L")).unsqueeze(0).to(device)
        model.eval()
        with torch.enable_grad():
            x.requires_grad_(True)
            logits=model(x)
            chosen=int(logits.argmax(1).item()) if class_idx is None else int(class_idx)
            if not 0<=chosen<len(DISPLAY):raise ValueError("Invalid target class")
            gradient=torch.autograd.grad(logits[0,chosen],features[-1])[0]
            feat=features[-1][0].detach().cpu().permute(1,2,0).numpy()
            grad=gradient[0].detach().cpu().permute(1,2,0).numpy()
            cam,active=normalize_cam(feat,grad)
            return logits.detach().softmax(1).cpu().numpy()[0],chosen,cam,active
    finally:
        handle.remove()

def overlay(image,cam,size=256):
    original=ImageOps.exif_transpose(image).convert("RGB").resize((size,size),Image.Resampling.BILINEAR)
    heat=np.asarray(Image.fromarray(np.uint8(np.clip(cam,0,1)*255)).resize((size,size),Image.Resampling.BILINEAR),dtype=np.float32)/255
    # Dark blue isn't used as evidence: opacity rises only with positive Grad-CAM intensity.
    rgb=np.stack([np.ones_like(heat),np.clip(heat*1.45,0,1),np.zeros_like(heat)],axis=-1)*255
    alpha=(heat*.68)[...,None]
    combined=np.asarray(original,dtype=np.float32)*(1-alpha)+rgb*alpha
    return Image.fromarray(np.uint8(np.clip(combined,0,255)))

def encoded_overlay(image,cam):
    f=io.BytesIO();overlay(image,cam).save(f,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(f.getvalue()).decode()

def main():
    from .config import DISPLAY
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("--model",choices=["numpy_cnn","torch_cnn","resnet50","efficientnet_b0"],default="numpy_cnn")
    p.add_argument("--output",type=Path,default=ARTIFACTS/"gradcam.png")
    p.add_argument("--target-class",type=int)
    a=p.parse_args()
    with Image.open(a.image) as im:
        if a.model=="numpy_cnn":probs,idx,cam,active=numpy_gradcam(SurfaceCNN.load(ARTIFACTS/"best_model.npz"),im,a.target_class)
        else:
            from .torch_models import load_checkpoint
            model,meta=load_checkpoint(ARTIFACTS/"torch"/a.model/"checkpoint.pt")
            probs,idx,cam,active=torch_gradcam(model,im,meta,a.target_class)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        overlay(im,cam).save(a.output)
    print(json.dumps({"model":a.model,"target":DISPLAY[idx],"score":float(probs[idx]),"positive_activation":active,"output":str(a.output)},indent=2))
if __name__=="__main__":main()
