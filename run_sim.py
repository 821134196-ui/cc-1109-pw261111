#!/usr/bin/env python3
"""CPU 训练任务调度模拟器：固定分配 vs 微批间动态借用。

模型
====
* 集群有 P 个 CPU 训练进程。
* 一个任务(job)由 slots 个协同进程构成；一次梯度更新要累积 accum 个微批。
* 每个微批算出的梯度进入该任务**私有的未提交缓冲区**，accum 个微批到齐后
  在 commit 阶段一次性提交。别的任务永远看不到、也改不了这份缓冲。
* 调度器只能在**微批之间**把空闲进程借给别人。这里的“空闲”是严格意义上的
  可回收容量：只有已完成或已取消任务的进程才算出空闲；任务自己的
  rendezvous / commit 同步窗口不算（下一微批马上要用，借出去只会拖慢它）。
    - 借入方在这一微批多出 n 个进程，梯度只记在借入方；
    - 微批结束立即归还，原任务的未提交缓冲原样保留；
    - 出借方在借出期间本来就没有微批在跑，因此不会阻塞。
* 一次更新的用量 = 该更新各微批实际参与进程数之和
                = accum*slots + 本更新借入进程数。提交时逐条对账。
* 任务可在任意时刻被取消：in-flight 微批中止，未提交缓冲整体作废。
  取消点可以按“另一个任务的进度”触发，从而精确演示：
  取消发生的瞬间，另一任务恰好只剩最后一个微批就攒满一次更新，
  它用被取消任务释放出来的进程完成这次累积。

产出
====
1. 固定分配 vs 动态借用：进度、makespan、每任务用量；
2. 每次提交的账本核对（可核对性）；
3. 每个任务“独立运行”的已提交梯度序列 vs 联合运行（梯度归属校验）；
4. 取消事件的对齐与作废明细。

运行：python3 -I run_sim.py [--json]
"""

from __future__ import annotations

import heapq
import json
import sys
from fractions import Fraction

ZERO = Fraction(0)


def fr(x) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


# --------------------------------------------------------------------------- #
# 任务
# --------------------------------------------------------------------------- #
class Job:
    def __init__(self, spec):
        self.name = str(spec["name"])
        self.slots = int(spec["slots"])
        self.accum = int(spec["accum"])
        self.updates = int(spec["updates"])
        self.micros = self.updates * self.accum
        self.dur = fr(spec["micro_cost"])          # 满 slots 时一个微批的耗时
        self.work = fr(self.slots) * self.dur      # 微批固定工作量
        self.release = fr(spec.get("release", "0"))
        self.reset()

    def reset(self):
        self.state = "new"      # new/ready/running/rendezvous/commit/done/cancelled
        self.micro_done = 0
        self.updates_done = 0
        self.buffer = []        # 未提交梯度 token: (job_name, micro_index)
        self.borrowed_total = 0  # 借入进程·微批
        self.lent_total = 0      # 借出进程·微批
        self.lent_out = 0        # 当前借出、尚未归还的进程数
        self.loans = []          # 本微批的借入来源 [(lender_name, n)]
        self.borrowed_now = 0
        self.active = 0
        self.micro_start = ZERO
        self.commits = []
        self.steps = []
        self.cost_total = 0
        self.used_in_update = 0
        self.borrowed_in_update = 0
        self.dropped = []        # 取消时作废的微批 token
        self.cancelled_at = None

    @property
    def live(self):
        return self.state not in ("done", "cancelled")

    @property
    def inflight(self):
        return len(self.buffer)

    @property
    def remaining(self):
        return self.accum - len(self.buffer)


# --------------------------------------------------------------------------- #
# 模拟器
# --------------------------------------------------------------------------- #
class Sim:
    def __init__(self, spec, policy):
        self.P = int(spec["processors"])
        self.max_borrow = int(spec.get("max_borrow_per_job", self.P))
        self.rv = fr(spec.get("rendezvous", "0.2"))    # 微批之间
        self.commit = fr(spec.get("commit", "0.5"))    # 提交阶段
        self.jobs = [Job(j) for j in spec["jobs"]]
        self.cancel_specs = spec.get("cancels", [])
        self.policy = policy
        names = {j.name for j in self.jobs}
        for c in self.cancel_specs:
            if c["job"] not in names:
                raise ValueError(f"cancel 指定了未知任务 {c['job']}")
            trig = c.get("when", {}).get("job")
            if trig and trig not in names:
                raise ValueError(f"cancel 触发条件引用了未知任务 {trig}")
        self.steps = []
        self.borrows = []
        self.t = ZERO
        self.seq = 0
        self.events = []
        self.cancel_times = {}
        self.cancel_context = {}
        self.running_active = 0

    # -- 事件队列 ---------------------------------------------------------- #
    def push(self, t, kind, job):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, job.name))

    def job(self, name):
        for j in self.jobs:
            if j.name == name:
                return j
        raise KeyError(name)

    # -- 主循环 ------------------------------------------------------------ #
    def run(self):
        for j in self.jobs:
            j.reset()
        self.steps, self.borrows, self.events = [], [], []
        self.seq, self.t = 0, ZERO
        self.cancel_times = {}
        self.cancel_context = {}
        self.running_active = 0

        for j in self.jobs:
            if j.release > ZERO:
                self.push(j.release, "release", j)
            else:
                j.state = "ready"

        self.dispatch()
        guard = 0
        while self.events:
            guard += 1
            if guard > 200_000:
                raise RuntimeError("模拟未终止")
            t = self.events[0][0]
            self.t = t
            batch = []
            while self.events and self.events[0][0] == t:
                batch.append(heapq.heappop(self.events))
            for _, _, kind, name in batch:
                job = self.job(name)
                if job.state == "cancelled":
                    continue
                if kind == "cancel":
                    self.on_cancel(job, t)
                elif kind == "release":
                    job.state = "ready"
                elif kind == "micro_end":
                    self.on_micro_end(job, t)
                elif kind == "rv_end":
                    job.state = "ready"
                elif kind == "commit_end":
                    self.on_commit_end(job, t)
                else:
                    raise AssertionError(kind)
            # 进度触发的取消：在事件批次结束时检查，保证发生在微批边界
            self.apply_progress_cancels(t)
            self.dispatch()
        return self.snapshot()

    # -- 取消 -------------------------------------------------------------- #
    def apply_progress_cancels(self, t):
        for c in self.cancel_specs:
            job = self.job(c["job"])
            if not job.live or job.name in self.cancel_times:
                continue
            cond = c.get("when")
            if cond:
                other = self.job(cond["job"])
                if other.micro_done < int(cond["micros_done"]):
                    continue
                self.cancel_context[job.name] = {
                    "trigger": other.name,
                    "trigger_micros": other.micro_done,
                    "trigger_inflight": other.inflight,
                    "trigger_accum": other.accum,
                }
            else:
                if fr(c["at"]) > t:
                    continue
                self.cancel_context[job.name] = {"trigger": None}
            self.on_cancel(job, t)

    def on_cancel(self, j, t):
        if not j.live:
            return
        if j.state == "running":
            self.running_active -= j.active
            self.release_loans(j)
        j.dropped = list(j.buffer)      # 未提交累积整体作废
        j.buffer = []
        j.state = "cancelled"
        j.cancelled_at = t
        j.used_in_update = 0
        j.borrowed_in_update = 0
        self.cancel_times[j.name] = t

    # -- 进程池 ------------------------------------------------------------ #
    def free_pool(self):
        """返回 [[lender_name, avail], ...]：此刻可借出的进程。

        只有已完成(done)与已取消(cancelled)任务的进程才算真正空闲：
        - rendezvous/commit 是任务自己的同步阶段，只是暂时没算矩阵，
          下一微批马上就要用，借出去会把借出方拖慢，因此不当作空闲；
        - 未 release 的任务尚未进入调度，也不借。
        这样“固定分配”和“动态借用”在无空闲时行为完全一致，差异只来自
        真正的空闲容量（例如任务取消后释放的进程）。
        """
        order = {"cancelled": 0, "done": 1}
        entries = []
        for j in self.jobs:
            if j.state not in order:
                continue
            avail = j.slots - j.lent_out
            if avail <= 0:
                continue
            entries.append((order[j.state], j.name, [j.name, avail]))
        entries.sort()
        return [e[2] for e in entries]

    def take(self, pool, want):
        got, remaining = [], want
        for entry in pool:
            if remaining <= 0:
                break
            lender, avail = entry
            if avail <= 0:
                continue
            n = min(avail, remaining)
            entry[1] -= n
            remaining -= n
            self.job(lender).lent_out += n
            self.job(lender).lent_total += n
            got.append((lender, n))
        return got

    # -- 调度 -------------------------------------------------------------- #
    def dispatch(self):
        t = self.t
        ready = [j for j in self.jobs if j.state == "ready" and j.release <= t]
        ready.sort(key=lambda j: (j.remaining, j.name))
        for j in ready:
            want = self.max_borrow if self.policy == "dynamic" else 0
            got = self.take(self.free_pool(), want)
            self.start_micro(j, t, got)
        if any(j.state == "ready" and j.release <= t for j in self.jobs):
            self.dispatch()

    def start_micro(self, j, t, got):
        borrowed = sum(n for _, n in got)
        j.state = "running"
        j.loans = [(l, n) for l, n in got if l is not None]
        j.borrowed_now = borrowed
        j.active = j.slots + borrowed
        self.running_active += j.active
        if self.running_active > self.P:
            raise AssertionError(f"t={t} 进程超售: {self.running_active} > {self.P}")
        j.micro_start = t
        j.borrowed_in_update += borrowed
        j.used_in_update += j.active
        j.borrowed_total += borrowed
        if borrowed:
            self.borrows.append({
                "t": t, "borrower": j.name, "borrowed": borrowed,
                "from": list(j.loans), "micro": j.micro_done + 1,
            })
        self.push(t + j.work / j.active, "micro_end", j)

    def release_loans(self, j):
        for lender_name, n in j.loans:
            lender = self.job(lender_name)
            lender.lent_out -= n
        j.loans = []

    # -- 微批与提交 -------------------------------------------------------- #
    def on_micro_end(self, j, t):
        self.running_active -= j.active
        self.release_loans(j)
        j.micro_done += 1
        token = (j.name, j.micro_done)
        j.buffer.append(token)
        j.cost_total += j.active
        j.steps.append({
            "job": j.name, "micro": j.micro_done,
            "start": j.micro_start, "end": t,
            "active": j.active, "borrowed": j.borrowed_now,
        })
        self.steps.append(j.steps[-1])
        if j.micro_done % j.accum == 0 or j.micro_done == j.micros:
            j.state = "commit"
            self.push(t + self.commit, "commit_end", j)
        else:
            j.state = "rendezvous"
            self.push(t + self.rv, "rv_end", j)

    def on_commit_end(self, j, t):
        tokens = j.buffer
        expected = j.accum * j.slots
        ok = (len(tokens) == j.accum
              and all(name == j.name for name, _ in tokens)
              and j.used_in_update == expected + j.borrowed_in_update)
        j.commits.append({
            "job": j.name, "update": j.updates_done + 1, "at": t,
            "tokens": list(tokens),
            "used": j.used_in_update, "borrowed": j.borrowed_in_update,
            "expected": expected, "ok": ok,
        })
        j.updates_done += 1
        j.buffer = []
        j.used_in_update = 0
        j.borrowed_in_update = 0
        if j.micro_done == j.micros:
            j.state = "done"
        else:
            j.state = "ready"

    # -- 快照 -------------------------------------------------------------- #
    def snapshot(self):
        def s(x):
            return str(x) if isinstance(x, Fraction) else x
        return {
            "policy": self.policy,
            "processors": self.P,
            "makespan": str(max(
                [Fraction(x["end"]) for x in self.steps]
                + [Fraction(c["at"]) for j in self.jobs for c in j.commits]
                + [ZERO])),
            "jobs": [{
                "name": j.name,
                "slots": j.slots,
                "accum": j.accum,
                "updates_planned": j.updates,
                "updates_done": j.updates_done,
                "micros_done": j.micro_done,
                "micros_planned": j.micros,
                "borrowed_total": j.borrowed_total,
                "lent_total": j.lent_total,
                "cost_total": j.cost_total,
                "cancelled_at": s(j.cancelled_at),
                "cancel_context": self.cancel_context.get(j.name),
                "dropped": [f"{n}:{m}" for n, m in j.dropped],
                "commits": [{
                    "job": c["job"], "update": c["update"], "at": s(c["at"]),
                    "used": c["used"], "expected": c["expected"],
                    "borrowed": c["borrowed"], "ok": c["ok"],
                    "tokens": [f"{n}:{m}" for n, m in c["tokens"]],
                } for c in j.commits],
            } for j in self.jobs],
            "steps": [{k: s(v) for k, v in x.items()} for x in self.steps],
            "borrows": [{
                "t": s(b["t"]), "borrower": b["borrower"],
                "borrowed": b["borrowed"],
                "from": [[l, n] for l, n in b["from"]],
                "micro": b["micro"],
            } for b in self.borrows],
        }


# --------------------------------------------------------------------------- #
# 校验
# --------------------------------------------------------------------------- #
def verify(snap):
    problems = []
    for j in snap["jobs"]:
        for c in j["commits"]:
            if not c["ok"]:
                problems.append(f"{c['job']} up{c['update']}: 账本不闭合 "
                                f"used={c['used']} expected={c['expected']}+{c['borrowed']}")
            if len(c["tokens"]) != j["accum"]:
                problems.append(f"{c['job']} up{c['update']}: 梯度 token 数 {len(c['tokens'])}")
            if any(not t.startswith(j["name"] + ":") for t in c["tokens"]):
                problems.append(f"{c['job']} up{c['update']}: 混入其他任务的梯度")
        if j["cancelled_at"] is None:
            if j["micros_done"] != j["micros_planned"]:
                problems.append(f"{j['name']}: 未完成计划 {j['micros_done']}/{j['micros_planned']}")
            if j["updates_done"] != j["micros_done"] // j["accum"]:
                problems.append(f"{j['name']}: 进度不一致")
        else:
            if j["updates_done"] * j["accum"] > j["micros_done"]:
                problems.append(f"{j['name']}: 提交数超过已完成累积")
            if j["micros_done"] % j["accum"] and j["dropped"] == []:
                problems.append(f"{j['name']}: 取消后残留未提交微批且无作废记录")
            if any(Fraction(c["at"]) > Fraction(j["cancelled_at"]) for c in j["commits"]):
                problems.append(f"{j['name']}: 取消后仍提交")
    borrow = sum(j["borrowed_total"] for j in snap["jobs"])
    lend = sum(j["lent_total"] for j in snap["jobs"])
    if snap["policy"] == "dynamic" and borrow != lend:
        problems.append(f"借入 {borrow} != 借出 {lend}")
    if sum(b["borrowed"] for b in snap["borrows"]) != borrow:
        problems.append("借用事件与借入总量不一致")
    return problems


def solo_snapshots(spec):
    out = {}
    for j in spec["jobs"]:
        single = {
            "processors": spec["processors"],
            "rendezvous": spec.get("rendezvous", "0.2"),
            "commit": spec.get("commit", "0.5"),
            "jobs": [j],
            "cancels": [],
        }
        out[j["name"]] = Sim(single, "fixed").run()
    return out


def compare_solo(snap, solos):
    problems = []
    for j in snap["jobs"]:
        solo = solos[j["name"]]["jobs"][0]
        joint = [tuple(c["tokens"]) for c in j["commits"]]
        alone = [tuple(c["tokens"]) for c in solo["commits"]]
        if joint != alone[:len(joint)]:
            problems.append(f"{j['name']}: 联合运行的梯度序列与单独运行不一致")
        if j["cancelled_at"] is None and joint != alone:
            problems.append(f"{j['name']}: 完整梯度序列与单独运行不一致")
    return problems


# --------------------------------------------------------------------------- #
# 场景
# --------------------------------------------------------------------------- #
# 取消触发：B 完成 11 个微批时取消 C。
# * B 的 accum=4，11 = 2×4 + 3，即它正处于第三次更新的第 3 个微批之后，
#   只差最后 1 个微批（12/12）就攒满这次更新；
# * C 的 accum=3，此刻手上有 1 个已完成、未提交的微批，取消时作废；
# * C 释放的 2 个进程正好被 B 的第 12 个微批借走，用于闭合最后一次累积。
DEFAULT = {
    "processors": 8,
    "max_borrow_per_job": 2,
    "rendezvous": "0.2",
    "commit": "0.5",
    "jobs": [
        # A 提前跑完；动态策略下它的 4 个进程会被借给仍在训练的任务
        {"name": "A", "slots": 4, "accum": 2, "updates": 2, "micro_cost": "1.0"},
        # B 最长；最后一次更新只差 1 个微批时正好等到 C 释放的进程
        {"name": "B", "slots": 2, "accum": 4, "updates": 3, "micro_cost": "0.7"},
        # C 中途被取消，未提交的累积作废，释放 2 个进程
        {"name": "C", "slots": 2, "accum": 3, "updates": 3, "micro_cost": "1.2"},
    ],
    "cancels": [{"job": "C", "when": {"job": "B", "micros_done": 11}}],
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    fixed = Sim(DEFAULT, "fixed").run()
    dyn = Sim(DEFAULT, "dynamic").run()
    solos = solo_snapshots(DEFAULT)
    checks = {
        "fixed": verify(fixed) + compare_solo(fixed, solos),
        "dynamic": verify(dyn) + compare_solo(dyn, solos),
    }
    if "--json" in argv:
        print(json.dumps({"fixed": fixed, "dynamic": dyn, "checks": checks},
                         ensure_ascii=False, indent=2))
        return

    for snap in (fixed, dyn):
        print(f"===== {snap['policy']} =====  makespan={snap['makespan']}")
        for j in snap["jobs"]:
            print(f"  {j['name']}: slots={j['slots']} accum={j['accum']} "
                  f"updates={j['updates_done']}/{j['updates_planned']} "
                  f"micros={j['micros_done']}/{j['micros_planned']} "
                  f"借入={j['borrowed_total']} 借出={j['lent_total']} "
                  f"用量={j['cost_total']} 取消@{j['cancelled_at']}")
            if j["dropped"]:
                print(f"      取消作废未提交梯度: {j['dropped']}")
            for c in j["commits"]:
                print(f"      up{c['update']}@{c['at']}: "
                      f"used={c['used']} = {j['accum']}×{j['slots']}"
                      f"+{c['borrowed']}  {'OK' if c['ok'] else 'BAD'}  "
                      f"tokens={c['tokens']}")
        print("  verify:", checks[snap["policy"]] or "全部闭合")
        print()

    print("===== 固定 vs 动态 对照 =====")
    head = f"  {'任务':<4}{'slots':>6}{'accum':>6}{'微批':>8}{'完成更新':>10}{'完成时刻(fixed)':>16}{'完成时刻(dyn)':>14}{'末次提交(fixed)':>16}{'末次提交(dyn)':>14}"
    print(head)
    for name in ("A", "B", "C"):
        jf = next(x for x in fixed["jobs"] if x["name"] == name)
        jd = next(x for x in dyn["jobs"] if x["name"] == name)
        def last_commit(snap, name):
            j = next(x for x in snap["jobs"] if x["name"] == name)
            return j["commits"][-1]["at"] if j["commits"] else "—"
        def done_at(snap, name):
            ends = [Fraction(s["end"]) for s in snap["steps"] if s["job"] == name]
            return str(max(ends)) if ends else "—"
        micros = "%s/%s" % (jf["micros_done"], jf["micros_planned"])
        updates = "%s/%s" % (jf["updates_done"], jf["updates_planned"])
        print(f"  {name:<4}{jf['slots']:>6}{jf['accum']:>6}"
              f"{micros:>8}{updates:>10}"
              f"{done_at(fixed, name):>16}{done_at(dyn, name):>14}"
              f"{last_commit(fixed, name):>16}{last_commit(dyn, name):>14}")
    print(f"  {'合计':<4}{'':>20}  makespan: fixed={fixed['makespan']}  "
          f"dynamic={dyn['makespan']}")
    print()

    print("===== 动态借用明细 =====")
    for b in dyn["borrows"]:
        src = ", ".join(f"{l}×{n}" for l, n in b["from"]) or "-"
        print(f"  t={b['t']:>7}  {b['borrower']} 借 {b['borrowed']} (来自 {src}) "
              f"用于第 {b['micro']} 个微批")
    print()

    print("===== 取消对齐 =====")
    for snap in (fixed, dyn):
        c = next(j for j in snap["jobs"] if j["name"] == "C")
        ctx = c["cancel_context"] or {}
        trig = ctx.get("trigger")
        if trig:
            tjob = next(j for j in snap["jobs"] if j["name"] == trig)
            print(f"  [{snap['policy']}] {trig} 完成 {ctx['trigger_micros']} 个微批"
                  f"（当前更新 {ctx['trigger_inflight']}/{ctx['trigger_accum']}）时"
                  f"取消 C @ t={c['cancelled_at']}；C 作废未提交梯度 {c['dropped']}")
            # C 释放的进程是否被 B 的最后一个微批接管
            used_by = [b for b in snap["borrows"]
                       if b["borrower"] == trig
                       and any(l == "C" for l, _ in b["from"])]
            if used_by:
                b = used_by[0]
                print(f"     {trig} 第 {b['micro']} 个微批（最后一次累积）借到 C 的进程："
                      f"{b['borrowed']} 个，来自 {b['from']}")
            print(f"     {trig} 的提交时刻: {[x['at'] for x in tjob['commits']]}")
    print()

    print("===== 与独立运行的梯度序列对照 =====")
    for name in ("A", "B", "C"):
        for policy, snap in (("fixed", fixed), ("dynamic", dyn)):
            j = next(x for x in snap["jobs"] if x["name"] == name)
            solo = solos[name]["jobs"][0]
            got = [x["tokens"] for x in j["commits"]]
            want = [x["tokens"] for x in solo["commits"]][:len(got)]
            tag = "一致" if got == want else "不一致"
            print(f"  {name}/{policy}: 提交 {len(got)} 次, 独立运行 {len(solo['commits'])} 次 -> {tag}")
        print()


if __name__ == "__main__":
    main()
