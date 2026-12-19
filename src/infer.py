"""Predict an arbitrary image with the exact saved checkpoint and preprocessing."""
import argparse
import json
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import numpy as np
from .config import ARTIFACTS,DISPLAY,CLASSES,DESCRIPTIONS
from .dataset import preprocess
from .model import SurfaceCNN

def predict_image(model,image):
    probs=model.predict(preprocess(image)[None,...])[0]
    order=np.argsort(probs)[::-1]
    best=int(order[0])
    return {"predicted_class":DISPLAY[best],"class_id":CLASSES[best],
            "description":DESCRIPTIONS[best],"confidence":float(probs[best]),
            "low_confidence":bool(probs[best]<.65),
            "probabilities":[{"class":DISPLAY[i],"probability":float(probs[i])} for i in order],
            "notice":"Closed-set benchmark prediction; confidence is not calibrated probability of correctness."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("--model",type=Path,default=ARTIFACTS/"best_model.npz")
    a=p.parse_args()
    model=SurfaceCNN.load(a.model)
    with Image.open(a.image) as image:
        print(json.dumps(predict_image(model,image),indent=2))

if __name__=="__main__":
    main()
