from __future__ import annotations

import io
import unittest

import numpy as np
from PIL import Image

from resnet_chain.image_processing import InvalidImage, preprocess_image


class ImageProcessingTest(unittest.TestCase):
    def test_preprocessing_produces_expected_tensor(self) -> None:
        image = Image.new("RGB", (320, 160), color=(120, 80, 40))
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG")

        tensor = preprocess_image(encoded.getvalue())

        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(tensor.flags.c_contiguous)
        self.assertTrue(np.isfinite(tensor).all())

    def test_invalid_payload_is_rejected(self) -> None:
        with self.assertRaises(InvalidImage):
            preprocess_image(b"not an image")


if __name__ == "__main__":
    unittest.main()
