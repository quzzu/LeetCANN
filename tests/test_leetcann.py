"""Run from the repository root with python -m unittest discover -s tests -v."""
import random
import unittest

from kernels.squared_relu import run
from tools.index_ops import a3_mark, render


class SquaredReluTests(unittest.TestCase):
    def test_relu_before_square(self):
        self.assertEqual(run.model([-3, -0.5, 0, 0.5, 2, 4], 1), [0, 0, 0, 0.25, 4, 16])

    def test_empty(self):
        self.assertEqual(run.model([], 0), [])
        self.assertEqual([b for _, b, _ in run.variants(0, 8)], [0, 0, 0])

    def test_three_element_tail(self):
        self.assertEqual(list(run.tiles(8195, 2)), [(0, 0, 4096), (0, 8192, 3), (1, 4096, 4096)])
        data = [-1.0] * 8192 + [1.5, -1.0, 2.0]
        self.assertEqual(run.model(data, 2)[-3:], [2.25, 0, 4])

    def test_limits_and_variants(self):
        self.assertEqual(run.variants(8195, 8), [("v1", 1, 1), ("v2", 3, 1), ("v3", 3, 2)])
        for n, cap in [(-1, 1), (2**31, 1), (8, 0), (8, 65)]:
            with self.assertRaises(ValueError):
                run.variants(n, cap)

    def test_random_partitions(self):
        rng = random.Random(17)
        for _ in range(200):
            n = rng.randrange(1, run.TILE * 160)
            cap = rng.randint(1, 64)
            for _, blocks, _ in run.variants(n, cap):
                loads = [0] * blocks
                stop = 0
                plan = sorted(run.tiles(n, blocks), key=lambda item: item[1])
                for block, start, valid in plan:
                    self.assertEqual(start, stop)
                    self.assertEqual(start % 8, 0)
                    self.assertGreater(valid, 0)
                    self.assertLessEqual(valid, run.TILE)
                    loads[block] += 1
                    stop += valid
                self.assertEqual(stop, n)
                self.assertLessEqual(max(loads) - min(loads), 1)

    def test_timer(self):
        events = []
        run.measure(lambda: events.append("call"), lambda: events.append("sync"), 3)
        self.assertEqual(events, ["call"] * 10 + ["sync"] + (["call"] * 3 + ["sync"]) * 5)


class IndexTests(unittest.TestCase):
    def test_markdown(self):
        self.assertEqual(a3_mark("| <term>Atlas A3系列产品</term> | √ |"), "支持")
        self.assertEqual(a3_mark("|Atlas A3系列产品|×|\n|Atlas A2系列产品|√|"), "不支持")

    def test_html(self):
        table = "<tr>\n<td><term>Atlas A3系列产品</term></td>\n<td style='width:100px'>√</td>\n</tr>"
        self.assertEqual(a3_mark(table), "支持")

    def test_missing_is_not_inferred(self):
        self.assertEqual(a3_mark("| Atlas A3 | |\n| Atlas A2 | √ |"), "未识别")

    def test_excluded_rows(self):
        doc = render("123abc", [("a/op1", True, ""), ("a/op2", False, "待确认")])
        accepted, rejected = doc.split("## 待复核")
        self.assertIn("/a/op1/op_kernel", accepted)
        self.assertNotIn("/a/op2", accepted)
        self.assertIn("/a/op2", rejected)


if __name__ == "__main__":
    unittest.main()
