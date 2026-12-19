"""Verify actual checkpoints, model comparison, Grad-CAM and dashboard APIs."""
import importlib.util,json,os,tempfile,unittest,hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from src.config import ARTIFACTS,SPLITS,CLASSES
from src.model import SurfaceCNN
from src.dataset import preprocess
from src.explain import numpy_gradcam,overlay
from src.compare import gather

HAS_TORCH=importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
SAMPLE=ARTIFACTS/"demo_samples/sample_01.png"

class AdvancedTests(unittest.TestCase):
    def test_numpy_gradcam_matches_inference(self):
        model=SurfaceCNN.load(ARTIFACTS/"best_model.npz")
        with Image.open(SAMPLE) as im:
            probs,idx,cam,active=numpy_gradcam(model,im)
            np.testing.assert_allclose(probs,model.predict(preprocess(im)[None])[0],rtol=1e-6)
            self.assertEqual(idx,int(probs.argmax()))
            self.assertEqual(cam.shape,(4,4))
            self.assertTrue(np.isfinite(cam).all())
            self.assertTrue((cam>=0).all() and (cam<=1).all())
            self.assertEqual(overlay(im,cam).size,(256,256))

    def test_versioned_comparison(self):
        rows=gather();self.assertEqual(len(rows),4)
        expected=hashlib.sha256((SPLITS/"manifest.csv").read_bytes()).hexdigest()
        for row in rows:
            self.assertEqual(row["manifest_sha256"],expected)
            self.assertEqual(row["status"],"evaluated")
            self.assertEqual(row["test_images"],270)
            self.assertEqual(len(row["checkpoint_sha256"]),64)
            self.assertTrue(0<=row["accuracy"]<=1)
        self.assertTrue((ARTIFACTS/"comparison/model_comparison.csv").exists())

    def test_validation_only_tuning(self):
        for key in ("tuning_numpy","tuning_torch"):
            r=json.loads((ARTIFACTS/key/"results.json").read_text())
            self.assertFalse(r["test_set_used"])
            self.assertGreaterEqual(len(r["trials"]),3)
            self.assertFalse(any(p.name=="test_metrics.json" for p in (ARTIFACTS/key).rglob("test_metrics.json")))

    def test_batch_history_and_exports(self):
        from fastapi.testclient import TestClient
        from src.server import app
        payload=SAMPLE.read_bytes()
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{"SURFACELENS_HISTORY":"1","SURFACELENS_HISTORY_DB":str(Path(d)/"test.sqlite3")}):
            with TestClient(app) as c:
                result=c.post("/api/predict?explain=true&filename=sample.png",content=payload)
                self.assertEqual(result.status_code,200,result.text[:300])
                self.assertTrue(result.json()["gradcam"].startswith("data:image/png;base64,"))
                self.assertGreaterEqual(result.json()["inference_ms"],0)
                batch=c.post("/api/batch",files=[("files",("real.png",payload,"image/png")),("files",("bad.png",b"bad","image/png"))])
                self.assertEqual(batch.status_code,200,batch.text[:300])
                self.assertEqual(batch.json()["success"],1)
                h=c.get("/api/history").json()
                self.assertEqual(h["stats"]["total"],2)
                self.assertEqual(sum(h["stats"]["distribution"].values()),2)
                self.assertIn("sample.png",c.get("/api/history.csv").text)
                self.assertTrue(c.delete("/api/history").json()["cleared"])
                self.assertEqual(c.get("/api/history").json()["stats"]["total"],0)
                self.assertEqual(c.get("/api/comparison/model_comparison.csv").status_code,200)

    @unittest.skipUnless(HAS_TORCH,"PyTorch is an optional dependency")
    def test_torch_checkpoints_gradcam_and_api(self):
        import torch
        from src.torch_models import load_checkpoint
        from src.torch_data import transform_for
        from src.explain import torch_gradcam
        from fastapi.testclient import TestClient
        from src.server import app
        torch.set_num_threads(2)
        with Image.open(SAMPLE) as im,patch.dict(os.environ,{"SURFACELENS_HISTORY":"0"}),TestClient(app) as c:
            for name in ("torch_cnn","resnet50","efficientnet_b0"):
                model,meta=load_checkpoint(ARTIFACTS/"torch"/name/"checkpoint.pt")
                x=transform_for(name,meta["image_size"])(im.convert("L")).unsqueeze(0)
                with torch.no_grad():p=model(x).softmax(1).numpy()[0]
                probs,idx,cam,active=torch_gradcam(model,im,meta)
                np.testing.assert_allclose(p,probs,rtol=1e-5,atol=1e-6)
                self.assertEqual(idx,int(p.argmax()));self.assertTrue(np.isfinite(cam).all())
                response=c.post("/api/predict?explain=true&model="+name,content=SAMPLE.read_bytes())
                self.assertEqual(response.status_code,200,response.text[:250])
                self.assertEqual(response.json()["class_id"],CLASSES[idx])
                self.assertTrue(response.json()["gradcam"].startswith("data:image/png;base64,"))
                del model

    @unittest.skipUnless(HAS_TORCH,"PyTorch is an optional dependency")
    def test_torch_trainable_model(self):
        import torch
        from src.torch_models import build_model
        torch.set_num_threads(2)
        model=build_model("torch_cnn",False)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        loss=torch.nn.functional.cross_entropy(model(torch.randn(2,1,64,64)),torch.tensor([0,1]))
        before=model.blocks[0][0].weight.detach().clone()
        loss.backward();optimizer.step()
        self.assertFalse(torch.equal(before,model.blocks[0][0].weight))

if __name__=="__main__":unittest.main()
