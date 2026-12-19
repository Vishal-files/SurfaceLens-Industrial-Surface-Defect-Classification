"""Unit tests for numerical gradients, data integrity, checkpoint and real API inference."""
import hashlib
import os
from unittest.mock import patch
import json
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from src.config import ARTIFACTS,DATA,SPLITS,CLASSES
from src.model import Conv, SurfaceCNN, cross_entropy
from src.dataset import preprocess,load_manifest
from src.infer import predict_image

class ProjectTests(unittest.TestCase):
    def test_split_integrity(self):
        rows=load_manifest(SPLITS/"manifest.csv")
        counts={s:sum(r["split"]==s for r in rows) for s in ["train","validation","test"]}
        self.assertEqual(counts,{"train":1259,"validation":270,"test":270})
        self.assertEqual(len({r["sha256"] for r in rows}),1799)
        for label in CLASSES:
            self.assertEqual(sum(r["label"]==label and r["split"]=="test" for r in rows),45)
        if DATA.exists():
            self.assertTrue(all((DATA/r["path"]).is_file() for r in rows))
    def test_preprocessing(self):
        x=preprocess(Image.new("RGB",(200,200),(255,255,255)))
        self.assertEqual(x.shape,(64,64,1))
        self.assertEqual(x.dtype,np.float32)
        self.assertTrue(np.all(x==1))
    def test_conv_numerical_gradient(self):
        rng=np.random.default_rng(9)
        layer=Conv(1,2,3,2,rng)
        x=rng.normal(size=(2,7,7,1)).astype(np.float32)
        y=layer.forward(x,True)
        dy=rng.normal(size=y.shape).astype(np.float32)
        dx=layer.backward(dy)
        eps=.001
        for idx in [(0,0,0,0),(1,4,4,0),(0,6,1,0)]:
            x1=x.copy();x2=x.copy()
            x1[idx]+=eps;x2[idx]-=eps
            diff=((layer.forward(x1,False)-layer.forward(x2,False))*dy).sum()/(2*eps)
            self.assertAlmostEqual(float(dx[idx]),float(diff),delta=.004)
        idx=(1,1,0,0)
        before=layer.W[idx]
        layer.W[idx]=before+eps; y1=layer.forward(x,False)
        layer.W[idx]=before-eps; y2=layer.forward(x,False)
        layer.W[idx]=before
        diff=((y1-y2)*dy).sum()/(2*eps)
        self.assertAlmostEqual(float(layer.dW[idx]),float(diff),delta=.004)
    def test_checkpoint_and_prediction(self):
        model=SurfaceCNN.load(ARTIFACTS/"best_model.npz")
        sample=ARTIFACTS/"demo_samples/sample_01.png"
        with Image.open(sample) as image:
            r=predict_image(model,image)
        self.assertIn(r["class_id"],CLASSES)
        self.assertAlmostEqual(sum(p["probability"] for p in r["probabilities"]),1,places=5)
        self.assertEqual(len(r["probabilities"]),6)
        meta=json.loads((ARTIFACTS/"model_metadata.json").read_text())
        self.assertEqual(meta["parameters"],model.parameter_count())
        self.assertEqual(meta["manifest_sha256"],hashlib.sha256((SPLITS/"manifest.csv").read_bytes()).hexdigest())
    def test_api(self):
        from fastapi.testclient import TestClient
        from src.server import app
        with patch.dict(os.environ,{"SURFACELENS_HISTORY":"0"}), TestClient(app) as client:
            self.assertEqual(client.get("/").status_code,200)
            info=client.get("/api/info").json()
            self.assertTrue(info["ready"])
            self.assertEqual(info["metrics"]["test_images"],270)
            res=client.get("/api/sample/sample_01.png")
            self.assertEqual(res.status_code,200)
            response=client.post("/api/predict",content=res.content,headers={"Content-Type":"image/png"})
            self.assertEqual(response.status_code,200)
            self.assertEqual(len(response.json()["probabilities"]),6)
            self.assertEqual(client.post("/api/predict",content=b"not an image").status_code,400)
            self.assertEqual(client.get("/api/evidence/learning_curves.png").status_code,200)
            self.assertEqual(client.get("/api/evidence/unknown.png").status_code,404)
    def test_metrics_consistency(self):
        metrics=json.loads((ARTIFACTS/"test_metrics.json").read_text())
        matrix=np.array(metrics["confusion_matrix"])
        self.assertEqual(matrix.sum(),metrics["test_images"])
        self.assertEqual(matrix.trace(),metrics["correct"])
        self.assertAlmostEqual(matrix.trace()/matrix.sum(),metrics["accuracy"])

if __name__=="__main__":
    unittest.main()
