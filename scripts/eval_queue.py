"""Run follow-up evaluations as soon as the training runs they need are DONE (idempotent via markers).

Usage: CUDA_VISIBLE_DEVICES=<gpu> python scripts/eval_queue.py [--lane i --lanes n]
Markers: runs/_eval/markers/<job>.done. A failing job is retried once on the next pass, then skipped.
"""
import argparse
import os
import subprocess
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MK = os.path.join(ROOT, "runs", "_eval", "markers")
PY = "/mnt/store/aarora24/mlsp_shadow/venv/bin/python"


def ck(run):
    return f"runs/{run}/last.pt"


def jobs():
    J = []
    for v in ("A3", "A1", "A2"):
        for s in (1, 2):
            r = f"{v}_lr4e-4_s{s}"
            J.append((f"full_{v}_s{s}", [r], f"bash scripts/eval_method.sh {v} {s} ckpt {ck(r)}"))
    for v in ("A3", "A1"):
        for s in (0, 1, 2):
            r = f"{v}_lr4e-4_s{s}"
            J.append((f"rob_{v}_s{s}", [r], f"bash scripts/run_robustness.sh {v} {s} ckpt {ck(r)}"))
    J.append(("rob_B3", [], "bash scripts/run_robustness.sh B3 0 B3"))
    for t in ("16", "64", "global"):
        for s in (0, 1, 2):
            r = f"A3w{t}_lr4e-4_s{s}"
            J.append((f"win_{t}_s{s}", [r], f"{PY} -m eval.run_synth --method ckpt --ckpt {ck(r)} --tag A3w{t} --seed {s} --split test"))
    for s in (0, 1, 2):
        r = f"A3ov_lr4e-4_s{s}"
        J.append((f"ov_s{s}", [r], f"{PY} -m eval.run_synth --method ckpt --ckpt {ck(r)} --tag A3ov --seed {s} --split test"))
    for v in ("A3", "A1", "A2"):
        r = f"{v}long_lr4e-4_s0"
        J.append((f"long_{v}", [r], f"{PY} -m eval.run_synth --method ckpt --ckpt {ck(r)} --tag {v}long --seed 0 --split test"))
    for t in ("tree", "vehicle", "pole"):
        for v in ("A3", "A1"):
            r = f"{v}no{t}_lr4e-4_s0"
            J.append((f"ho_{v}no{t}", [r], f"{PY} -m eval.run_synth --method ckpt --ckpt {ck(r)} --tag {v}no{t} --seed 0 --split test --types {t}"))
            J.append((f"ho_{v}_{t}", [f"{v}_lr4e-4_s0"], f"{PY} -m eval.run_synth --method ckpt --ckpt {ck(v + '_lr4e-4_s0')} --tag {v} --seed 0 --split test --types {t}"))
    for v in ("A3", "A1", "A2"):
        for s in (1, 2):
            r = f"{v}_lr4e-4_s{s}"
            J.append((f"csyn_{v}_s{s}", [r], f"bash scripts/eval_culane_synth.sh {v} {s} ckpt {ck(r)}"))
    # S15 follow-up: 20k-iteration models get the full evaluation over 3 seeds
    for v in ("A3", "A1", "A2"):
        for s in (0, 1, 2):
            r = f"{v}long_lr4e-4_s{s}"
            J.append((f"fulllong_{v}_s{s}", [r], f"bash scripts/eval_method.sh {v}long {s} ckpt {ck(r)}"))
            J.append((f"csynlong_{v}_s{s}", [r], f"bash scripts/eval_culane_synth.sh {v}long {s} ckpt {ck(r)}"))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(MK, exist_ok=True)
    J = [j for i, j in enumerate(jobs()) if i % a.lanes == a.lane]
    fails = {}
    while True:
        pending = [j for j in J if not os.path.exists(os.path.join(MK, j[0] + ".done")) and fails.get(j[0], 0) < 2]
        if not pending:
            break
        ran = False
        for name, needs, cmd in pending:
            if all(os.path.exists(os.path.join(ROOT, "runs", r, "DONE")) for r in needs):
                print(time.strftime("%H:%M"), "run", name, flush=True)
                with open(os.path.join(ROOT, "runs", "_eval", f"q_{name}.log"), "a") as lg:
                    rc = subprocess.call(cmd, shell=True, cwd=ROOT, stdout=lg, stderr=subprocess.STDOUT)
                if rc == 0:
                    open(os.path.join(MK, name + ".done"), "w").close()
                else:
                    fails[name] = fails.get(name, 0) + 1
                    print("FAILED", name, rc, flush=True)
                ran = True
                break
        if not ran:
            time.sleep(60)
    print("all eval jobs finished; failed:", [k for k, v in fails.items() if v >= 2])


if __name__ == "__main__":
    main()
