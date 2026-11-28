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

The app preserves Run 8.31 preprocessing, detector settings, expanded crops, filter fusion, classifier calibration and malignant-priority voting. It loads the two models once, validates every classifier checkpoint key, and marks missing heatmaps unavailable instead of substituting a segmentation mask. No legacy or synthetic prediction fallback is used.

Uploads and result images are processed in memory. They are not written to a dataset, database, application logs or persistent server storage. PDF export is generated in memory from the currently displayed views.

## Built-in samples

Three test-set full mammograms are included from the linked [1024-pixel Kaggle dataset](https://www.kaggle.com/datasets/abdelrahmanelmugh/cbis-ddsm-1024fixed2). Selecting a thumbnail fetches the original PNG and submits it to the same live upload API; no predictions are stored with the examples. The thumbnail previews are resized and intensity-normalised only for display.

[Sample provenance](assets/samples/manifest.json) records the source file, annotation, dimensions and SHA-256 hash. Source annotations are distinct from model predictions. CBIS-DDSM is attributed to Lee et al. (2016), The Cancer Imaging Archive, [DOI](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY), under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

## Verification

```powershell
uv run python -m unittest discover -s tests -v
uv run python scripts/verify_models.py --image C:\path\to\research-scan.png --reference-repo C:\path\to\original-project
```

[verification/cpu.json](verification/cpu.json) records local checks on three CBIS-DDSM test scans: checkpoint hashes, strict loading, CPU timing/memory, and agreement with the original pipeline's preprocessing, masks, probabilities and available Grad-CAM. It also checks that a blank scan remains unclassified. Only the three explicitly attributed, de-identified sample scans are included. The full dataset is not included.

The initial Windows benchmark used one PyTorch CPU thread: about 9.4 seconds for the first request, 0.47-0.66 seconds for subsequent requests, and 1,566 MiB peak working set. These measurements are not Vercel performance guarantees.

**Input-version limitation:** the initial check used older 512-pixel project images; one malignant scan was classified as benign with confidence 1.0, matching the original pipeline. The corresponding scan from the linked 1024-pixel dataset was classified as malignant. All three included 1024-pixel samples matched their source annotations in the small functional check recorded in [verification/samples.json](verification/samples.json). These observations are not a clinical accuracy evaluation. The app is a research demonstration and must not be used for diagnosis.

## Vercel

Import this repository into Vercel using the FastAPI framework preset and its root directory. The root `app.py` is the entrypoint; static assets are served at `/assets`. The pinned CPU-only dependencies and model files are included, while development environments and verification artifacts are excluded.

PyTorch plus its dependencies can exceed the standard 500 MB Python bundle limit. This deployment therefore depends on Vercel's [large-functions support](https://vercel.com/docs/functions/limitations#large-functions-beta) (up to 5 GB, public beta). Verify eligibility and enable `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` if required. The app's upload limit stays below the standard request-body limit, and the per-worker inference lock prevents concurrent requests from sharing mutable Grad-CAM state.

A hosted deployment is only verified after a real upload succeeds there. Check `/api/health` for artifact availability; that endpoint does not run model inference.

## Attribution and dependency notices

Original project: https://github.com/dilarasnmz/Tumor-Segmentation-Using-Deep-Learning

The YOLO checkpoint records Ultralytics 8.4.56 and an AGPL-3.0 notice. The deployment uses the official headless Ultralytics distribution at that version. Preserve applicable notices and resolve publication rights before assigning a license to the shared project. This repository does not claim sole authorship or add a new license to the shared work.
