from unittest import TestCase

import cv2
import numpy as np
import torch

from inference.pipeline import _load_raw_rgb, _preprocess_for_classifier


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
