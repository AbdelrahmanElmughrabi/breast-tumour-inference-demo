# Breast Tumour Analysis Workstation

A working CPU web adaptation of the shared graduation project [Tumor Segmentation Using Deep Learning](https://github.com/dilarasnmz/Tumor-Segmentation-Using-Deep-Learning). The original project and its contributors retain credit for the shared research, models and implementation.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```powershell
uv sync --frozen --group dev
uv run uvicorn app:app --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765. Python 3.12 and CPU-only PyTorch are pinned in the project configuration and lockfile. Docker and a GPU are not required.

## What the app does

Upload a PNG, JPEG, TIFF, BMP, or single-frame, uncompressed grayscale DICOM file (up to 4 MB and 4 million pixels). Review the original scan, segmentation, malignant-class Grad-CAM++ and classification summary. Toggle region boxes and overlays, re-run, analyse another image, or download a PDF of the displayed result.

The app uses profile windowing and CLAHE, then resizes the replicated grayscale crops as defined in the Run 8.31 notebook. Detector settings, expanded crops, saved classifier calibration and malignant-priority voting are preserved. Boxes show crop boundaries; the red overlay comes from the UNet++ segmentation head. An empty mask is reported explicitly. Grad-CAM++ retains the original web/desktop preprocessing, detections and colour blend. Its malignant-class map explains that original input, independently of the current segmentation and classification. It loads the two models once, validates every classifier checkpoint key, and marks missing heatmaps unavailable instead of substituting a segmentation mask. No legacy or synthetic prediction fallback is used.

Uploads and result images are processed in memory. They are not written to a dataset, database, application logs or persistent server storage. PDF export is generated in memory from the currently displayed views.

## Built-in samples

Three test-set full mammograms are included from the linked [1024-pixel Kaggle dataset](https://www.kaggle.com/datasets/abdelrahmanelmugh/cbis-ddsm-1024fixed2). Selecting a thumbnail fetches the original PNG and submits it to the same live upload API; no predictions are stored with the examples. The thumbnail previews are resized and intensity-normalised only for display.

[Sample provenance](assets/samples/manifest.json) records the source file, annotation, dimensions and SHA-256 hash. Source annotations are distinct from model predictions. CBIS-DDSM is attributed to Lee et al. (2016), The Cancer Imaging Archive, [DOI](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY), under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

## Verification

```powershell
uv run python -m unittest discover -s tests -v
uv run python scripts/verify_models.py --image assets/samples/sample-1.png --image assets/samples/sample-2.png --image assets/samples/sample-3.png --require-segmentation
```

[verification/cpu.json](verification/cpu.json) records checks on the three bundled CBIS-DDSM scans: checkpoint hashes, strict loading, CPU timing/memory, segmentation pixels and a blank-scan check. The regression tests check replicated grayscale inputs and preservation of 16-bit precision. [verification/notebook.json](verification/notebook.json) records exact image and crop-tensor equality with the actual Run 8.31 notebook functions for all three samples. Only the three attributed, de-identified sample scans are included.

**Model limitations:** these are functional checks, not a clinical accuracy evaluation. In the bundled sample check, sample 1 (malignant) is predicted benign, sample 2 (malignant) is predicted malignant, and sample 3 (benign) is predicted malignant. Scores vary with input resolution and preprocessing. The exact training provenance of the supplied checkpoint remains unverified. Use this as a research demonstration, never for diagnosis.

## Vercel

Import this repository into Vercel using the FastAPI framework preset and its root directory. The root `app.py` is the entrypoint; static assets are served at `/assets`. The pinned CPU-only dependencies and model files are included, while development environments and verification artifacts are excluded.

PyTorch plus its dependencies can exceed the standard 500 MB Python bundle limit. This deployment therefore depends on Vercel's [large-functions support](https://vercel.com/docs/functions/limitations#large-functions-beta) (up to 5 GB, public beta). Large Functions beta was accepted in a Preview build; set `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` for every deployment environment that runs this app. The app's upload limit stays below the standard request-body limit, and the per-worker inference lock prevents concurrent requests from sharing mutable Grad-CAM state.

A hosted deployment is only verified after a real upload succeeds there. Check `/api/health` for artifact availability; that endpoint does not run model inference.

## Attribution and dependency notices

Original project: https://github.com/dilarasnmz/Tumor-Segmentation-Using-Deep-Learning

The YOLO checkpoint records Ultralytics 8.4.56 and an AGPL-3.0 notice. The deployment uses the official headless Ultralytics distribution at that version. Preserve applicable notices and resolve publication rights before assigning a license to the shared project. This repository does not claim sole authorship or add a new license to the shared work.
