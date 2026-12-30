"""Audit the published timing decisions and the fixed-step LPIPS supplement."""
import csv
import math
from pathlib import Path
from statistics import fmean, median
import unittest

from convertgs.timing import match, median_index


RESULTS = Path(__file__).resolve().parents[1] / "results"
SCENES = set("Train Counter Bonsai Room Kitchen Playground Playroom Church Truck "
             "DrJohnson Flowers Treehill Stump Garden Bicycle".split())


def read_rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = read_rows("classic15.csv")
        cls.timings = read_rows("timing.csv")

    def test_scene_coverage(self):
        self.assertCountEqual([r["scene"] for r in self.summary], SCENES)
        self.assertEqual({r["scene"] for r in self.timings}, SCENES)
        for row in self.summary:
            with self.subTest(scene=row["scene"]):
                self.assertEqual(int(row["3DGS_steps"]), 30_000)
                for method in ("J6", "R69", "Adam"):
                    self.assertEqual(int(row[method + "_n"]), 1_000_000)
                # R69, two pilots, three repeats per candidate, two fixed groups.
                n = sum(r["scene"] == row["scene"] for r in self.timings)
                self.assertEqual(n, 3 + 2 + 3 * int(row["match_attempts"]) + 6)

    def runs(self, scene, method, attempt=1):
        rows = [r for r in self.timings if r["scene"] == scene
                and r["method"] == method and int(r["attempt"]) == attempt]
        rows.sort(key=lambda r: int(r["repetition"]))
        pilots = method == "Adam_pilot"
        self.assertEqual([int(r["repetition"]) for r in rows], [1, 2] if pilots else [1, 2, 3])
        return [dict(r, seconds=float(r["compute_s"]), steps=int(r["steps_or_rounds"]))
                for r in rows]

    def median_run(self, rows):
        i = median_index(rows)
        self.assertEqual(rows[i]["seconds"], median(r["seconds"] for r in rows))
        self.assertEqual([j for j, r in enumerate(rows) if r["is_median"] == "1"], [i])
        return rows[i]

    def test_replay_matched_budget(self):
        for row in self.summary:
            with self.subTest(scene=row["scene"]):
                self.replay(row)

    def replay(self, row):
        scene = row["scene"]
        reference = self.runs(scene, "R69")
        target = self.median_run(reference)
        self.assertEqual({r["steps"] for r in reference}, {int(row["R69_rounds"])})
        pilots = self.runs(scene, "Adam_pilot", 0)
        # Only timings and step counts enter match(). Flags are checked afterwards.
        calls = []

        def replay_group(steps):
            calls.append(steps)
            group = self.runs(scene, "Adam", len(calls))
            self.assertEqual({r["steps"] for r in group}, {steps})
            chosen = self.median_run(group)
            times = [{"seconds": r["seconds"], "steps": steps} for r in group]
            return dict(runs=times, index=group.index(chosen), steps=steps,
                        seconds=chosen["seconds"]), chosen

        short_runs = [{"steps": r["steps"], "seconds": r["seconds"]} for r in pilots]
        result, selected = match(target["seconds"], replay_group, short_runs)
        self.assertTrue(result["matched"])
        self.assertEqual(len(calls), int(row["match_attempts"]))
        self.assertEqual(result["steps"], int(row["Adam_steps"]))
        self.assertEqual(result["compute_s"], float(row["Adam_extra_s"]))
        self.assertAlmostEqual(100 * result["relative_error"], float(row["match_error_pct"]))
        self.assertAlmostEqual(result["search_compute_s"], float(row["Adam_pilot_and_repeats_compute_s"]))
        self.assertAlmostEqual(sum(r["seconds"] for r in reference), float(row["R69_repeats_compute_s"]))
        for method, picked in (("R69", target), ("Adam", selected)):
            scored = [r for r in self.timings if r["scene"] == scene
                      and r["method"] == method and r["used_for_score"] == "1"]
            self.assertEqual([(r["attempt"], r["repetition"]) for r in scored],
                             [(picked["attempt"], picked["repetition"])])
            self.assertEqual(picked["seconds"], float(row[method + "_extra_s"]))
            self.assertEqual(float(picked["d2h_s"]), float(row[method + "_d2h_s"]))
            total = (float(row["pair_load_s"]) + float(row["pair_input_check_s"])
                     + picked["seconds"] + float(picked["d2h_s"]))
            self.assertAlmostEqual(total, float(row[method + "_to_cpu_s"]))

    def test_fixed_steps(self):
        # Historical fixed-step runs score repeat 3, even when it was not the median.
        for row in self.summary:
            for method in ("Full3584", "Sparse3584"):
                with self.subTest(scene=row["scene"], method=method):
                    runs = self.runs(row["scene"], method)
                    self.assertEqual({r["steps"] for r in runs}, {3584})
                    self.assertEqual(int(row[method + "_steps"]), 3584)
                    self.assertEqual([r["used_for_score"] for r in runs], ["0", "0", "1"])
                    seconds = self.median_run(runs)["seconds"]
                    self.assertEqual(seconds, float(row[method + "_compute_s"]))
                    self.assertAlmostEqual(float(row["fixed_load_s"]) + seconds,
                                           float(row[method + "_to_gpu_s"]))

    def test_fixed_replay_metrics(self):
        """Verify paired views, per-scene aggregation and the published macro means."""
        views = read_rows("lpips3584_views.csv")
        self.assertEqual(len(views), 481)
        self.assertEqual({v["scene"] for v in views}, SCENES)
        for row in self.summary:
            with self.subTest(scene=row["scene"]):
                subset = [v for v in views if v["scene"] == row["scene"]]
                self.assertEqual([int(v["heldout_index"]) for v in subset],
                                 list(range(1, int(row["test_views"]) + 1)))
                for method in ("Full3584", "Sparse3584"):
                    for suffix in ("replay_psnr", "replay_ssim", "lpips"):
                        key = f"{method}_{suffix}"
                        values = [float(v[key]) for v in subset]
                        self.assertTrue(all(map(math.isfinite, values)))
                        self.assertAlmostEqual(fmean(values), float(row[key]), places=12)
                self.assertAlmostEqual(float(row["Sparse3584_lpips"]) - float(row["Full3584_lpips"]),
                                       float(row["Sparse_minus_full_lpips"]), places=12)
        for method, label in (("Full3584", "Adam · 全像素"), ("Sparse3584", "稀疏 Adam · ¼ 像素")):
            avg = fmean(float(row[method + "_lpips"]) for row in self.summary)
            for page in (RESULTS.parent / "README.md", RESULTS / "README.md"):
                lines = page.read_text(encoding="utf-8").splitlines()
                header = f"| {label} | 3,584 步 |"
                scores = [line.split("|")[5].strip() for line in lines if line.startswith(header)]
                self.assertEqual(scores, [f"{avg:.4f}"])


if __name__ == "__main__":
    unittest.main()
