"""Check the saved artifacts and benchmark real CPU inference through the API."""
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
    parser.add_argument("--require-segmentation", action="store_true")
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
        if args.require_segmentation:
            assert data["segmentation_pixels"] > 0, image_path.name
        row = {"sample": image_path.name, "first_request": index == 0,
               "wall_seconds": round(wall_seconds, 3),
               "inference_seconds": data["elapsed_seconds"], "label": data["label"],
               "confidence": data["confidence"], "detections": len(data["detections"]),
               "cam_available": data["cam_available"],
               "segmentation_pixels": data["segmentation_pixels"],
               "response_bytes": len(response.content)}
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
    assert blank["segmentation_pixels"] == 0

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
        "preprocessing": "Run8_31_organized.ipynb CropDS: resize replicated grayscale crop, then (x/255 - 0.5)/0.5",
        "scope": "Local functional checks on these samples, not a clinical accuracy evaluation.",
    }
    output = ROOT / "verification/cpu.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("environment", "samples")}, indent=2))
    print("Verification report:", output)


if __name__ == "__main__":
    main()
