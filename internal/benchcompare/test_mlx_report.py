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

    def test_pair_uses_only_common_history(self):
        from mlx_report import first_differences

        calls = []

        def score(prompt, common):
            calls.append((prompt, common))
            return [5, 6, 6.25, 4]

        records = [
            dict(prompt=[1], baseline=[2], candidate=[2]),
            dict(prompt=[1, 0], baseline=[3, 2, 0], candidate=[3, 1, 1]),
            dict(prompt=[3], baseline=[0], candidate=[2]),
        ]
        report = first_differences(records, 4, score)
        self.assertEqual(calls, [([1, 0], [3]), ([3], [])])
        self.assertEqual((report["requests"], report["identical"]), (3, 1))
        first, second = report["differences"]
        self.assertEqual((first["record"], first["position"], first["reference"]), (2, 2, 2))
        self.assertEqual(first["margin"], 0.25)
        self.assertEqual(first["candidate"], dict(token=1, rank=2, gap=0.25))
        self.assertEqual(second["position"], 1)
        self.assertEqual(second["baseline"], dict(token=0, rank=3, gap=1.25))

    def test_pair_ties_and_validation(self):
        from mlx_report import first_differences

        pair = dict(prompt=[0], baseline=[0], candidate=[1])
        row = first_differences([pair], 2, lambda *_: [3, 3])["differences"][0]
        self.assertEqual((row["margin"], row["candidate"]["rank"]), (0, 1))
        for bad in ([], [None], [{}], [dict(pair, prompt=[])], [dict(pair, baseline=[True])],
                    [dict(pair, candidate=[-1])], [dict(pair, candidate=[2])],
                    [dict(pair, candidate=[1, 0])]):
            with self.assertRaises(ValueError):
                first_differences(bad, 2, lambda *_: [1, 2])
        for bad in ([math.nan, 0], [0, math.inf], [1], [[1, 2]]):
            with self.assertRaises(ValueError):
                first_differences([pair], 2, lambda *_: bad)


if __name__ == "__main__":
    unittest.main()
