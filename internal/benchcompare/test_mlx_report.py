import importlib.util
import math
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
class ReportTest(unittest.TestCase):
    def test_metrics(self):
        from mlx_report import compare

        shifted = compare([1002, 1001], [1, 0])
        self.assertEqual(shifted["tv"], 0)
        self.assertLess(shifted["cosine"], 0.995)
        flipped = compare([0, 1], [1, 0])
        self.assertEqual((flipped["goai"], flipped["reference"]), (1, 0))
        self.assertAlmostEqual(flipped["tv"], math.tanh(0.5))
        self.assertEqual(flipped["cosine"], 0)
        self.assertEqual(compare([0], [0])["cosine"], 1)

    def test_invalid(self):
        from mlx_report import compare

        for actual, ref in [([], []), ([1], [1, 2]), ([math.inf], [1]), ([1], [math.nan])]:
            with self.assertRaises(ValueError):
                compare(actual, ref)


if __name__ == "__main__":
    unittest.main()
