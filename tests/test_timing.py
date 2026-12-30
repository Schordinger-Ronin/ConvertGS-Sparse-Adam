import unittest

from convertgs.timing import initial_guess, match, median_index


class TestTiming(unittest.TestCase):
    def test_failure_to_match_is_reported(self):
        # A noisy environment: the closest candidate is neither the first nor the last.
        elapsed = iter((2.1, 0.89, 1.2, 1.12))
        pilots = [dict(steps=96, seconds=.096), dict(steps=640, seconds=.64)]

        def repeat(k):
            t = next(elapsed)
            rows = [dict(steps=k, seconds=v) for v in (t + .03, t - .03, t)]
            return dict(steps=k, seconds=t, runs=rows, index=2), f"snapshot {t}"

        result, model = match(1., repeat, pilots)
        self.assertEqual(result["attempts"][0]["steps"], 1000)
        self.assertEqual(result["selected_index"], 1)
        self.assertFalse(result["matched"])
        self.assertEqual(model, "snapshot 0.89")
        self.assertEqual(result["compute_s"], .89)

    def test_invalid_times(self):
        for seconds in (float("nan"), float("inf"), 0, -1):
            with self.assertRaises(ValueError):
                median_index([dict(seconds=seconds)])
            with self.assertRaises(ValueError):
                initial_guess(seconds, [])
        with self.assertRaises(ValueError):
            median_index([dict(seconds=1)] * 2)
