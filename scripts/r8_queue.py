"""R8 final test evaluations (round 2). Refuses to start until results/final_selection.md is committed to git,
so no round-2 model is evaluated on a test set before the selection is frozen.

Jobs (idempotent via markers runs/_eval/markers_r8/<job>.done; a failing job is retried once):
- converged A1/A2/A3 (tags A1conv/A2conv/A3conv) x 3 seeds: scripts/eval_final.sh (test, test_hard, YOLOP on both,
  CULane shadow/normal_300 with the brightness mask, controlled CULane test)
- Ours x 3 seeds: mask perturbations on test (scripts/run_robustness.sh)
- recipe ablation (v1 data, 50k, clip) A1/A2/A3clip50 x 3 seeds: synthetic test only
- mask-robust model (tag robust, seed 0) and joint model (tag joint, seed 0): eval_final.sh + mask perturbations
- Ours-real: CULane with the chosen mask for the chosen model and for B1/B3 (same mask)
Usage: CUDA_VISIBLE_DEVICES=<g> python scripts/r8_queue.py --lane i --lanes n
"""
import argparse
import json
import os
import subprocess
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MK = os.path.join(ROOT, "runs", "_eval", "markers_r8")
PY = "/mnt/store/aarora24/mlsp_shadow/venv/bin/python"


def frozen():
    r = subprocess.run(["git", "log", "--oneline", "-1", "--", "results/final_selection.md"], cwd=ROOT, capture_output=True, text=True)
    return bool(r.stdout.strip())


def jobs(sel):
    J = []
    runs = sel["runs"]
    ck = lambda group, s: f"runs/{group}_s{s}/last.pt"
    for v in ("A2", "A3", "A1"):
        t = sel["conv"][v]
        for s in (0, 1, 2):
            J.append((f"final_{t}_s{s}", [f"{runs[t]}_s{s}"], f"bash scripts/eval_final.sh {t} {s} ckpt {ck(runs[t], s)}"))
    O = sel["ours"]
    for s in (0, 1, 2):
        J.append((f"rob_{O}_s{s}", [f"{runs[O]}_s{s}"], f"bash scripts/run_robustness.sh {O} {s} ckpt {ck(runs[O], s)}"))
    for v in ("A1", "A2", "A3"):
        t = f"{v}clip50"
        for s in (0, 1, 2):
            J.append((f"recipe_{t}_s{s}", [f"{runs[t]}_s{s}"],
                      f"{PY} -m eval.run_synth --method ckpt --ckpt {ck(runs[t], s)} --tag {t} --seed {s} --split test"))
    for t, mask in (("robust", "est"), ("joint", "self")):
        J.append((f"final_{t}_s0", [f"{runs[t]}_s0"], f"MASK={mask} bash scripts/eval_final.sh {t} 0 ckpt {ck(runs[t], 0)}"))
        J.append((f"rob_{t}_s0", [f"{runs[t]}_s0"], f"bash scripts/run_robustness.sh {t} 0 ckpt {ck(runs[t], 0)}"))
    if sel.get("real_tag") and sel.get("real_mask") not in ("est", "self"):
        rt, rm = sel["real_tag"], sel["real_mask"]
        grp = runs[rt]
        for s in ((0, 1, 2) if rt == O else (0,)):
            J.append((f"real_{rt}_{rm}_s{s}", [f"{grp}_s{s}"], f"MASK={rm} bash scripts/eval_culane_only.sh {rt} {s} ckpt {ck(grp, s)}"))
        for b in ("B1", "B3"):
            J.append((f"real_{b}_{rm}", [], f"MASK={rm} bash scripts/eval_culane_only.sh {b} 0 {b}"))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=1)
    a = ap.parse_args()
    if not frozen():
        raise SystemExit("results/final_selection.md is not committed yet: refusing to evaluate round-2 models on test")
    sel = json.load(open(os.path.join(ROOT, "results", "final_selection.json")))
    os.makedirs(MK, exist_ok=True)
    J = [j for i, j in enumerate(jobs(sel)) if i % a.lanes == a.lane]
    fails = {}
    while True:
        pending = [j for j in J if not os.path.exists(os.path.join(MK, j[0] + ".done")) and fails.get(j[0], 0) < 2]
        if not pending:
            break
        ran = False
        for name, needs, cmd in pending:
            if all(os.path.exists(os.path.join(ROOT, "runs", r, "DONE")) for r in needs):
                print(time.strftime("%H:%M"), "run", name, flush=True)
                with open(os.path.join(ROOT, "runs", "_eval", f"r8_{name}.log"), "a") as lg:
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
    print("all R8 jobs finished; failed:", [k for k, v in fails.items() if v >= 2])


if __name__ == "__main__":
    main()
