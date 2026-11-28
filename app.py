"""Stateless, CPU-only web adapter for the graduation project's saved models."""
from __future__ import annotations

import base64
from functools import lru_cache
from io import BytesIO
import logging
import os
from pathlib import Path
import tempfile
from threading import Lock
from time import perf_counter
import warnings

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "tumour-yolo"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tumour-matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from typing import Literal
from pydantic import AwareDatetime, BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 4_000_000
MAX_PIXELS = 4_000_000
MODEL_NAMES = ("detector_yolov8s.pt", "segmenter_bias_fixed_2cls.pth")
INFERENCE_LOCK = Lock()
logger = logging.getLogger(__name__)
app = FastAPI(title="Breast Tumour Analysis Workstation", docs_url=None, redoc_url=None)


@app.middleware("http")
async def privacy_headers(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; "
        "script-src 'self'; connect-src 'self'; object-src 'none'; "
        "base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
    )
    return response


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/api/health")
def health():
    present = all((ROOT / "models" / name).is_file() for name in MODEL_NAMES)
    return JSONResponse(
        {"status": "ready" if present else "models_missing", "device": "cpu",
         "models_loaded": get_pipeline.cache_info().currsize > 0},
        status_code=200 if present else 503,
    )


@lru_cache(maxsize=1)
def get_pipeline():
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import torch
    from inference.pipeline import Run831Pipeline

    torch.set_num_threads(1)
    pipeline = Run831Pipeline(
        ROOT / "models" / MODEL_NAMES[0],
        ROOT / "models" / MODEL_NAMES[1],
        torch.device("cpu"),
    )
    pipeline.load()
    return pipeline


def validate_dimensions(width, height):
    if width * height > MAX_PIXELS:
        raise HTTPException(413, "The image exceeds 4 million pixels. Resize it before uploading.")
    if min(width, height) < 64:
        raise HTTPException(400, "Use an image at least 64 pixels wide and high.")


def decode_dicom(payload):
    import numpy as np
    import pydicom

    try:
        dataset = pydicom.dcmread(BytesIO(payload))
        validate_dimensions(int(dataset.Columns), int(dataset.Rows))
        if int(dataset.get("NumberOfFrames", 1)) != 1 or int(dataset.get("SamplesPerPixel", 1)) != 1:
            raise HTTPException(415, "Use a single-frame grayscale DICOM image.")
        if dataset.file_meta.TransferSyntaxUID.is_compressed:
            raise HTTPException(415, "This DICOM is compressed. Export it as PNG or TIFF before uploading.")
        image = dataset.pixel_array
        if dataset.get("PhotometricInterpretation") == "MONOCHROME1":
            image = np.amax(image) - image
        return image
    except HTTPException:
        raise
    except (AttributeError, KeyError, ValueError, TypeError, RuntimeError):
        raise HTTPException(400, "This DICOM could not be decoded. Export it as PNG or TIFF and try again.")


def decode_image(payload: bytes):
    import cv2
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    if payload[128:132] == b"DICM":
        return decode_dicom(payload)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(payload)) as image:
                if image.format not in {"PNG", "JPEG", "TIFF", "BMP"}:
                    raise HTTPException(415, "Use a PNG, JPEG, TIFF, or BMP image.")
                width, height = image.size
                validate_dimensions(width, height)
                if getattr(image, "n_frames", 1) != 1:
                    raise HTTPException(415, "Use a single-frame image.")
                image.verify()
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "The image dimensions are too large.")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(400, "This file is not a readable image. Try another PNG, JPEG, TIFF, or BMP.")

    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim not in (2, 3):
        raise HTTPException(400, "This image could not be decoded. Try another image.")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise HTTPException(415, "Use a grayscale, RGB, or RGBA image.")
    return image


def select_prediction(detections):
    if not detections:
        return "No Detection", None
    malignant = [d for d in detections if d["p_malig"] >= 0.5]
    selected = max(malignant, key=lambda d: d["p_malig"]) if malignant else max(
        detections, key=lambda d: d["p_benign"]
    )
    probability = float(selected["p_malig"])
    return ("Malignant", probability) if probability >= 0.5 else ("Benign", 1 - probability)


def jpeg_data_uri(rgb):
    import cv2
    height, width = rgb.shape[:2]
    scale = min(1.0, 960 / max(height, width))
    if scale < 1:
        rgb = cv2.resize(rgb, (round(width * scale), round(height * scale)),
                         interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("Could not render the analysis image.")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def format_result(image, out, elapsed):
    import cv2
    import numpy as np
    from inference.pipeline import _normalize_to_uint8

    original = _normalize_to_uint8(image)
    if original.ndim == 2:
        original = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
    elif original.shape[2] == 1:
        original = cv2.cvtColor(original[:, :, 0], cv2.COLOR_GRAY2RGB)
    else:
        original = cv2.cvtColor(original, cv2.COLOR_BGRA2RGB if original.shape[2] == 4 else cv2.COLOR_BGR2RGB)

    detections = out["dets"]
    label, confidence = select_prediction(detections)
    rgb = out["rgb"]
    segmentation = rgb.copy()
    mask = out["mask"] > 0.5
    segmentation[mask] = (rgb[mask] * 0.55 + np.array([220, 40, 40]) * 0.45).astype(np.uint8)
    cam_available = bool(out["cam_available"])
    heatmap = None
    if cam_available:
        heat = cv2.applyColorMap(np.uint8(np.clip(out["cam"], 0, 1) * 255), cv2.COLORMAP_JET)
        heatmap = cv2.addWeighted(out["cam_rgb"], 0.6, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), 0.4, 0)
    boxes = [{"box": list(d["box"]), "confidence": float(d["conf"]), "trace": False}
             for d in detections]
    if not boxes:
        boxes = [{"box": list(d["box_xyxy"]), "confidence": float(d["confidence"]), "trace": True}
                 for d in out.get("low_conf_probe_detections", [])[:3]]
    return {
        "label": label, "confidence": confidence,
        "elapsed_seconds": round(elapsed, 3),
        "size": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
        "detections": [{**d, "box": list(d["box"])} for d in detections],
        "boxes": boxes,
        "segmentation_pixels": int(mask.sum()),
        "cam_available": cam_available,
        "cam_target": "malignant",
        "cam_boxes": out.get("cam_boxes", []),
        "images": {
            "original": jpeg_data_uri(original),
            "segmentation": jpeg_data_uri(segmentation),
            "heatmap": jpeg_data_uri(heatmap) if heatmap is not None else None,
        },
    }


def analyze_payload(payload):
    image = decode_image(payload)
    if not INFERENCE_LOCK.acquire(blocking=False):
        raise HTTPException(429, "Another scan is being processed. Wait a moment and try again.")
    try:
        started = perf_counter()
        output = get_pipeline().predict(image)
        return format_result(image, output, perf_counter() - started)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Model inference failed.")
        raise HTTPException(503, "Analysis could not finish. Please try again in a moment.")
    finally:
        INFERENCE_LOCK.release()


@app.post("/api/analyze")
async def analyze(request: Request):
    content_type = request.headers.get("content-type", "").split(";")[0].lower()
    if content_type not in {"image/png", "image/jpeg", "image/tiff", "image/bmp", "application/dicom", "application/octet-stream"}:
        raise HTTPException(415, "Upload a PNG, JPEG, TIFF, BMP, or uncompressed DICOM image.")
    payload = await read_upload(request)
    return await run_in_threadpool(analyze_payload, payload)


async def read_upload(request):
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            length = int(content_length)
        except ValueError:
            raise HTTPException(400, "The upload size is invalid.")
        if length < 0:
            raise HTTPException(400, "The upload size is invalid.")
        if length > MAX_BYTES:
            raise HTTPException(413, "The file exceeds 4 MB. Choose a smaller image.")
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "The file exceeds 4 MB. Choose a smaller image.")
        payload.extend(chunk)
    if not payload:
        raise HTTPException(400, "Choose an image before starting analysis.")
    return bytes(payload)



class ReportRequest(BaseModel):
    file_name: str = Field(max_length=240)
    generated_at: AwareDatetime
    label: Literal["Benign", "Malignant", "No Detection"]
    confidence: float | None = Field(ge=0, le=1)
    region_count: int = Field(ge=0, le=3)
    elapsed_seconds: float = Field(ge=0, le=3600)
    cam_available: bool
    original: str = Field(max_length=2_000_000)
    segmentation: str = Field(max_length=2_000_000)
    heatmap: str = Field(max_length=2_000_000)


@app.post("/api/report")
async def report(request: Request):
    if request.headers.get("content-type", "").split(";")[0].lower() != "application/json":
        raise HTTPException(415, "Send a JSON analysis report.")
    payload = await read_upload(request)
    try:
        data = ReportRequest.model_validate_json(payload)
        from inference.report import make_report
        pdf = await run_in_threadpool(make_report, data)
    except (ValidationError, ValueError, OSError):
        raise HTTPException(400, "The report data is invalid. Re-run the scan and try again.")
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="breast-tumour-analysis.pdf"'})


app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="assets")
