from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

import app as web

client = TestClient(web.app)


def image_bytes(mode="L", size=(64, 64), image_format="PNG"):
    buffer = BytesIO()
    Image.new(mode, size).save(buffer, format=image_format)
    return buffer.getvalue()


class UploadBoundaryTests(TestCase):
    def test_corrupt_and_empty_images_never_load_models(self):
        with patch.object(web, "get_pipeline") as load:
            for payload in (b"", b"not an image"):
                response = client.post("/api/analyze", content=payload,
                                       headers={"content-type": "image/png"})
                self.assertEqual(response.status_code, 400)
            load.assert_not_called()

    def test_rejects_large_files_and_large_dimensions_before_inference(self):
        with patch.object(web, "get_pipeline") as load:
            for payload in (b"x" * (web.MAX_BYTES + 1), image_bytes(size=(2500, 2000))):
                response = client.post("/api/analyze", content=payload,
                                       headers={"content-type": "image/png"})
                self.assertEqual(response.status_code, 413)
            load.assert_not_called()

    def test_rejects_wrong_format_and_tiny_images(self):
        self.assertEqual(client.post("/api/analyze", content=b"hello").status_code, 415)
        for payload, expected in ((image_bytes(image_format="GIF"), 415),
                                  (image_bytes(size=(8, 8)), 400)):
            response = client.post("/api/analyze", content=payload,
                                   headers={"content-type": "image/png"})
            self.assertEqual(response.status_code, expected)

    def test_preserves_sixteen_bit_grayscale_input(self):
        buffer = BytesIO()
        Image.fromarray(np.arange(4096, dtype=np.uint16).reshape(64, 64)).save(buffer, format="PNG")
        decoded = web.decode_image(buffer.getvalue())
        self.assertEqual(decoded.dtype, np.uint16)
        self.assertEqual(int(decoded.max()), 4095)

    def test_parallel_requests_cannot_share_gradcam_state(self):
        web.INFERENCE_LOCK.acquire()
        try:
            response = client.post("/api/analyze", content=image_bytes(),
                                   headers={"content-type": "image/png"})
            self.assertEqual(response.status_code, 429)
        finally:
            web.INFERENCE_LOCK.release()

    def test_inference_failure_releases_lock_and_returns_recoverable_error(self):
        with patch.object(web, "get_pipeline", side_effect=RuntimeError("private detail")):
            response = client.post("/api/analyze", content=image_bytes(),
                                   headers={"content-type": "image/png"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private detail", response.text)
        self.assertFalse(web.INFERENCE_LOCK.locked())
        self.assertEqual(response.headers["cache-control"], "no-store")


class ResultPolicyTests(TestCase):
    def test_voting_preserves_the_desktop_malignant_priority(self):
        detections = [{"p_malig": 0.01, "p_benign": 0.99},
                      {"p_malig": 0.6, "p_benign": 0.4}]
        self.assertEqual(web.select_prediction(detections), ("Malignant", 0.6))
        self.assertEqual(web.select_prediction(detections[:1]), ("Benign", 0.99))
        self.assertEqual(web.select_prediction([]), ("No Detection", None))

    def test_mask_is_never_presented_as_gradcam(self):
        image = np.zeros((64, 64), dtype=np.uint8)
        out = {"rgb": np.zeros((64, 64, 3), dtype=np.uint8),
               "mask": np.ones((64, 64), dtype=np.float32),
               "cam": np.zeros((64, 64), dtype=np.float32),
               "cam_available": False, "dets": []}
        result = web.format_result(image, out, 1)
        self.assertIsNone(result["images"]["heatmap"])
        self.assertIsNone(result["confidence"])
        self.assertFalse(result["cam_available"])
        self.assertEqual(result["segmentation_pixels"], 64 * 64)


class DicomBoundaryTests(TestCase):
    def make_dicom(self, photometric="MONOCHROME2", compressed=False):
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, JPEGBaseline8Bit
        metadata = FileMetaDataset()
        metadata.TransferSyntaxUID = JPEGBaseline8Bit if compressed else ExplicitVRLittleEndian
        dataset = FileDataset(None, {}, file_meta=metadata, preamble=b"\0" * 128)
        dataset.Rows = dataset.Columns = 64
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = photometric
        dataset.BitsAllocated = dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 0
        pixels = np.arange(4096, dtype=np.uint16).reshape(64, 64)
        dataset.PixelData = pixels.tobytes()
        if compressed:
            from pydicom.encaps import encapsulate
            dataset.PixelData = encapsulate([b"invalid compressed frame"])
        buffer = BytesIO()
        dataset.save_as(buffer)
        return buffer.getvalue(), pixels

    def test_monochrome1_is_inverted_like_the_desktop_pipeline(self):
        payload, pixels = self.make_dicom(photometric="MONOCHROME1")
        np.testing.assert_array_equal(web.decode_image(payload), pixels.max() - pixels)

    def test_compressed_dicom_is_rejected_before_pixel_decoding(self):
        payload, _ = self.make_dicom(compressed=True)
        response = client.post("/api/analyze", content=payload,
                               headers={"content-type": "application/dicom"})
        self.assertEqual(response.status_code, 415)
        self.assertIn("compressed", response.json()["detail"])


class ReportExportTests(TestCase):
    def payload(self):
        import base64
        uri = "data:image/jpeg;base64," + base64.b64encode(image_bytes(mode="RGB", image_format="JPEG")).decode()
        return {"file_name": "<research-scan>.png", "generated_at": "2026-11-28T10:00:00+03:00",
                "label": "Benign", "confidence": 0.7, "region_count": 1,
                "elapsed_seconds": 0.5, "cam_available": True,
                "original": uri, "segmentation": uri, "heatmap": uri}

    def test_download_is_a_single_page_pdf_with_the_displayed_result(self):
        from pypdf import PdfReader
        response = client.post("/api/report", json=self.payload())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertIn("attachment", response.headers["content-disposition"])
        pdf = PdfReader(BytesIO(response.content))
        self.assertEqual(len(pdf.pages), 1)
        text = pdf.pages[0].extract_text()
        for expected in ("Benign", "70.0%", "<research-scan>.png", "not a clinical diagnosis"):
            self.assertIn(expected, text)

    def test_report_never_reads_remote_or_local_image_paths(self):
        for image_source in ("https://example.com/image.jpg", "file:///C:/private.jpg",
                             "data:image/jpeg;base64,invalid"):
            payload = self.payload()
            payload["original"] = image_source
            self.assertEqual(client.post("/api/report", json=payload).status_code, 400)
