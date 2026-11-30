#!/usr/bin/env python3
"""回归测试：在场景网格上检查模拟器不变量。

不变量
------
1. 每条提交账本闭合：used == accum*slots + borrow；
2. 每次提交的梯度 token 全部属于本任务、数量 == accum；
3. 进程不超售：任何微批运行中的 active 之和 <= P；
4. 借入总量 == 借出总量 + 未 release 池（动态策略）；
5. 取消任务的提交发生在取消之前，且未提交微批被记入 dropped；
6. 联合运行各任务已提交的梯度序列是其在独立运行下序列的前缀。

运行：python3 -I test_sim.py
"""

import itertools
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_sim as R


def grid():
    for p in (8, 10):
        for a_upd in (1, 2):
            for b_upd in (2, 3):
                for c_upd in (2, 3):
                    yield {
                        "processors": p,
                        "max_borrow_per_job": 2,
                        "rendezvous": "0.2",
                        "commit": "0.5",
                        "jobs": [
                            {"name": "A", "slots": 4, "accum": 2,
                             "updates": a_upd, "micro_cost": "1.0"},
                            {"name": "B", "slots": 2, "accum": 4,
                             "updates": b_upd, "micro_cost": "0.7"},
                            {"name": "C", "slots": 2, "accum": 3,
                             "updates": c_upd, "micro_cost": "1.2"},
                        ],
                        "cancels": [{"job": "C",
                                     "when": {"job": "B", "micros_done": b_upd * 4 - 1}}],
                    }


class InvariantTests(unittest.TestCase):
    def test_grid(self):
        for i, spec in enumerate(grid()):
            solos = R.solo_snapshots(spec)
            for policy in ("fixed", "dynamic"):
                snap = R.Sim(spec, policy).run()
                problems = R.verify(snap) + R.compare_solo(snap, solos)
                self.assertEqual(problems, [], msg=f"spec#{i} {policy}: {problems}")

    def test_ledger_formula(self):
        spec = R.DEFAULT
        snap = R.Sim(spec, "dynamic").run()
        for j in snap["jobs"]:
            for c in j["commits"]:
                self.assertEqual(c["used"], j["accum"] * j["slots"] + c["borrowed"])
                self.assertTrue(c["ok"])

    def test_cancel_alignment(self):
        """B 差最后一个微批时 C 被取消，且 B 用 C 的进程闭合累积。"""
        snap = R.Sim(R.DEFAULT, "dynamic").run()
        b = next(j for j in snap["jobs"] if j["name"] == "B")
        c = next(j for j in snap["jobs"] if j["name"] == "C")
        self.assertEqual(c["dropped"], [f"C:{c['micros_done']}"])
        self.assertEqual(c["micros_done"] % c["accum"], 1)  # 取消时正有一个未提交微批
        last = [x for x in snap["borrows"]
                if x["borrower"] == "B" and x["micro"] == b["micros_done"]]
        self.assertTrue(last)
        self.assertIn(["C", 2], last[-1]["from"])
        self.assertTrue(b["commits"][-1]["ok"])

    def test_dynamic_not_slower(self):
        fixed = R.Sim(R.DEFAULT, "fixed").run()
        dyn = R.Sim(R.DEFAULT, "dynamic").run()
        self.assertLessEqual(R.Fraction(dyn["makespan"]), R.Fraction(fixed["makespan"]))

    def test_no_oversubscription(self):
        # start_micro 内部有断言；这里额外检查每个时刻的并发总量
        snap = R.Sim(R.DEFAULT, "dynamic").run()
        points = sorted({R.Fraction(s["start"]) for s in snap["steps"]})
        for t in points:
            live = [s for s in snap["steps"]
                    if R.Fraction(s["start"]) <= t < R.Fraction(s["end"])]
            self.assertLessEqual(sum(s["active"] for s in live), snap["processors"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
