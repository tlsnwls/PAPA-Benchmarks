from __future__ import annotations

import math
import unittest

from resnet_chain.classification import top_k_softmax


class ClassificationTest(unittest.TestCase):
    def test_top_k_is_sorted_and_bounded(self) -> None:
        logits = [0.0] * 1000
        logits[12] = 3.0
        logits[99] = 2.0
        labels = [f"class-{index}" for index in range(1000)]

        result = top_k_softmax(logits, labels, 5)

        self.assertEqual(result[0]["index"], 12)
        self.assertEqual(result[1]["index"], 99)
        self.assertEqual(len(result), 5)
        self.assertTrue(all(0.0 <= item["score"] <= 1.0 for item in result))
        self.assertGreaterEqual(result[0]["score"], result[-1]["score"])

    def test_non_finite_logits_are_rejected(self) -> None:
        logits = [0.0] * 1000
        logits[0] = math.nan
        with self.assertRaises(ValueError):
            top_k_softmax(logits, ["class"] * 1000, 5)


if __name__ == "__main__":
    unittest.main()

