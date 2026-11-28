from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, MagicMock, patch

import cv2
import numpy as np
import torch

from inference.pipeline import (Run831Pipeline, _load_raw_rgb, _preprocess_for_classifier,
                                _original_heatmap_rgb, _original_heatmap_tensor)


class NotebookPreprocessingTests(TestCase):
    def test_crop_keeps_the_notebook_grayscale_channels_and_normalisation(self):
        # Run8_31_organized.ipynb CropDS uses the already enhanced RGB crop directly.
        gray = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        crop = np.repeat(gray[:, :, None], 3, axis=2)
        actual = _preprocess_for_classifier(crop)
        expected = torch.from_numpy(gray).float() / 127.5 - 1
        self.assertEqual(tuple(actual.shape), (1, 3, 256, 256))
        for channel in actual[0]:
            torch.testing.assert_close(channel, expected)

    def test_sixteen_bit_windowing_matches_notebook_before_quantisation(self):
        image = np.random.default_rng(831).integers(0, 65536, (64, 64), dtype=np.uint16)
        raw = image.astype(np.float32)
        profile = raw > raw.max() * 0.05
        lo, hi = raw[profile].min(), raw[profile].max()
        windowed = (np.clip((raw - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
        expected = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(windowed)
        actual = _load_raw_rgb(image)
        for channel in range(3):
            np.testing.assert_array_equal(actual[:, :, channel], expected)


class OriginalHeatmapTests(TestCase):
    def make_pipeline(self):
        def detection(box):
            boxes = MagicMock()
            boxes.__len__.return_value = 1
            boxes.xyxy = torch.tensor([box], dtype=torch.float32)
            boxes.conf = torch.tensor([0.8])
            return SimpleNamespace(boxes=boxes, orig_shape=(64, 64))

        pipeline = Run831Pipeline("unused.pt", "unused.pth", torch.device("cpu"))
        pipeline._loaded = True
        pipeline._detector = SimpleNamespace(predict=Mock(side_effect=[
            [detection([10, 10, 30, 30])], [detection([32, 32, 48, 48])],
        ]))
        pipeline._classifier = Mock(return_value=(torch.ones(1, 1, 256, 256), torch.tensor([[0., 2.]])))
        pipeline._gradcam = Mock(return_value=np.full((1, 256, 256), 0.75, np.float32))
        return pipeline

    def test_original_heatmap_uses_its_own_input_and_crop_without_changing_segmentation(self):
        image = np.arange(4096, dtype=np.uint16).reshape(64, 64)
        pipeline = self.make_pipeline()
        result = pipeline.predict(image)
        self.assertEqual(result["dets"][0]["box"], (5, 5, 35, 35))
        self.assertEqual(result["dets"][0]["label"], "Malignant")
        self.assertEqual(int((result["mask"] > 0.5).sum()), 30 * 30)
        self.assertEqual(result["cam_boxes"][0]["box"], [28, 28, 52, 52])
        self.assertEqual(int((result["cam"] > 0).sum()), 24 * 24)
        torch.testing.assert_close(pipeline._classifier.call_args.args[0],
                                   _preprocess_for_classifier(_load_raw_rgb(image)[5:35, 5:35]))
        torch.testing.assert_close(pipeline._gradcam.call_args.kwargs["input_tensor"],
                                   _original_heatmap_tensor(_original_heatmap_rgb(image)[28:52, 28:52]))

    def test_heatmap_failure_preserves_segmentation_and_classification(self):
        pipeline = self.make_pipeline()
        with patch.object(pipeline, "_original_heatmap", side_effect=RuntimeError("heatmap failed")):
            result = pipeline.predict(np.zeros((64, 64), dtype=np.uint16))
        self.assertEqual(result["dets"][0]["label"], "Malignant")
        self.assertEqual(int((result["mask"] > 0.5).sum()), 30 * 30)
        self.assertFalse(result["cam_available"])
        self.assertEqual(result["cam_boxes"], [])
