"""Benchmark real CPU inference and optionally compare it with the original pipeline."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument("--reference-repo", type=Path)
    args = parser.parse_args()

    import app as web
    import cv2
    import numpy as np
    import psutil
    from fastapi.testclient import TestClient

    manifest = json.loads((ROOT / "models/manifest.json").read_text())
    for name, metadata in manifest.items():
        assert hashlib.sha256((ROOT / "models" / name).read_bytes()).hexdigest() == metadata["sha256"], name

    client = TestClient(web.app)
    timings = []
    for index, image_path in enumerate(args.image):
        started = perf_counter()
        response = client.post("/api/analyze", content=image_path.read_bytes(),
                               headers={"content-type": "application/octet-stream"})
        wall_seconds = perf_counter() - started
        assert response.status_code == 200, response.text
        data = response.json()
        assert len(response.content) < 4_500_000
        assert data["images"]["original"].startswith("data:image/jpeg;base64,")
        assert (data["images"]["heatmap"] is not None) == data["cam_available"]
        row = {"sample": image_path.name, "first_request": index == 0,
               "wall_seconds": round(wall_seconds, 3),
               "inference_seconds": data["elapsed_seconds"], "label": data["label"],
               "confidence": data["confidence"], "detections": len(data["detections"]),
               "cam_available": data["cam_available"], "response_bytes": len(response.content)}
        timings.append(row)
        print(json.dumps(row), flush=True)

    # A blank image must stay unclassified and must not acquire a substitute heatmap.
    ok, black = cv2.imencode(".png", np.zeros((512, 512), dtype=np.uint8))
    assert ok
    blank = client.post("/api/analyze", content=black.tobytes(),
                        headers={"content-type": "image/png"})
    assert blank.status_code == 200, blank.text
    blank = blank.json()
    assert blank["label"] == "No Detection" and blank["confidence"] is None
    assert blank["images"]["heatmap"] is None

    memory = psutil.Process().memory_info()
    report = {
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "device": "cpu", "torch_threads": 1,
                        "packages": {p: importlib.metadata.version(p) for p in
                                     ["torch", "torchvision", "ultralytics-opencv-headless",
                                      "segmentation-models-pytorch", "opencv-python-headless"]}},
        "strict_checkpoint_load": True, "weight_checksums_match": True,
        "temperature": float(web.get_pipeline()._classifier.temperature.detach().item()),
        "rss_mib": round(memory.rss / 1024**2, 1),
        "peak_rss_mib": round(getattr(memory, "peak_wset", memory.rss) / 1024**2, 1),
        "samples": timings, "blank_image_policy": "pass",
        "scope": "Local functional and parity checks on these samples, not a clinical accuracy evaluation.",
    }
    if args.reference_repo:
        import types
        import torch
        from torch import nn
        sys.path.insert(0, str(args.reference_repo))
        from src.model import Run85UNetPlusPlus

        class ModelWithTemperature(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
                self.temperature = nn.Parameter(torch.ones(1) * 1.5)

            def forward(self, x):
                seg, cls = self.model(x)
                temperature = self.temperature.unsqueeze(1).expand(cls.size(0), cls.size(1))
                return seg, cls / temperature

        # Only the desktop temperature-wrapper import is substituted; the original
        # detector, preprocessing, crop, segmentation, classifier and CAM code run unchanged.
        shim = types.ModuleType("src.inference")
        shim.ModelWithTemperature = ModelWithTemperature
        sys.modules["src.inference"] = shim
        from src.run831_pipeline import Run831Pipeline
        reference = Run831Pipeline(
            args.reference_repo / "models/detector_yolov8s.pt",
            args.reference_repo / "models/segmenter_bias_fixed_2cls.pth",
            torch.device("cpu"),
        )
        reference.load()
        parity = []
        for path in args.image:
            candidate = web.get_pipeline().predict(cv2.imread(str(path), cv2.IMREAD_UNCHANGED))
            baseline = reference.predict(str(path))
            np.testing.assert_array_equal(candidate["rgb"], baseline["rgb"])
            np.testing.assert_allclose(candidate["mask"], baseline["mask"], atol=1e-6)
            assert len(candidate["dets"]) == len(baseline["dets"])
            for left, right in zip(candidate["dets"], baseline["dets"]):
                assert left["box"] == right["box"]
                assert abs(left["p_malig"] - right["p_malig"]) < 1e-6
            if candidate["cam_available"]:
                np.testing.assert_allclose(candidate["cam"], baseline["cam"], atol=1e-6)
            parity.append({"sample": path.name, "preprocessing_mask_probabilities_and_available_cam": "match"})
        report["reference_parity"] = parity

    output = ROOT / "verification/cpu.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("environment", "samples", "reference_parity")}, indent=2))
    print("Verification report:", output)


if __name__ == "__main__":
    main()
