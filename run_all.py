"""
Step 3: run every experiment, split across GPUs.

Each group varies ONE setting around the BASE configuration; runs shared between groups
(e.g. the BASE run) are trained once. A run whose summary.json exists is skipped, so the
script can be restarted after an interruption; an interrupted run resumes from its last finished epoch.

    python run_all.py --dry                      # list runs, train nothing
    python run_all.py --gpus 0,1                 # everything
    python run_all.py --groups depth,baselines   # only some groups
"""
import argparse
import os
import queue
import subprocess
import sys
import threading

BASE = dict(model="eitgt", layers=13, heads=8, hidden=128, k=16, pix="mse", alpha=0.90)

GROUPS = {
    "depth":     [dict(layers=L) for L in (4, 8, 13, 16)],
    "heads":     [dict(heads=h) for h in (4, 8, 16)],                            # item 2
    "pe_dim":    [dict(k=k) for k in (8, 16, 32, 64)],                           # item 2
    "inputs":    [{}, dict(no_noser=True), dict(no_pe=True), dict(no_noser=True, no_pe=True)],  # item 3
    "alpha":     [dict(alpha=x) for x in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00)],  # item 4
    "baselines": [dict(model="graph_resnet"), dict(model="graph_resnet", hidden=304),  # 304: ~2.7 M params, as EIT-GT
                  dict(model="graph_unet", layers=0, heads=0, k=0),
                  dict(model="noser", layers=0, heads=0, k=0)],                  # item 5
    # two extra seeds for the configs the main claims rest on (seed 42 = the runs above)
    "seeds":     [dict(c, seed=s) for s in (1, 2) for c in (
                  {}, dict(layers=4), dict(model="graph_resnet"), dict(model="graph_resnet", hidden=304),
                  dict(model="graph_unet", layers=0, heads=0, k=0))],
    # same inputs for the strongest baseline: Graph-ResNet-304 with the Laplacian encoding, three seeds
    "fair":      [dict(model="graph_resnet", hidden=304, base_pe=True, seed=s) for s in (42, 1, 2)],
}


def run_name(cfg):
    seed = f"_s{cfg['seed']}" if cfg.get("seed", 42) != 42 else ""  # seed 42 keeps the original names
    if cfg["model"] != "eitgt":
        return cfg["model"] + (f"_d{cfg['hidden']}" if cfg["hidden"] != BASE["hidden"] else "") + ("_PE" if cfg.get("base_pe") else "") + seed
    n = f"eitgt_L{cfg['layers']}_H{cfg['heads']}_d{cfg['hidden']}_k{cfg['k']}_{cfg['pix']}_a{cfg['alpha']:.2f}"
    return n + ("_noNOSER" if cfg.get("no_noser") else "") + ("_noPE" if cfg.get("no_pe") else "") + seed


def runs_for(groups):
    out = {}
    for g in groups:
        for over in GROUPS[g]:
            cfg = BASE | over
            out.setdefault(run_name(cfg), cfg)
    return out


def cmd(cfg, out, extra):
    c = [sys.executable, "train.py", "--out", out, "--model", cfg["model"], "--pix", cfg["pix"],
         "--alpha", str(cfg["alpha"]), "--hidden", str(cfg["hidden"]), "--seed", str(cfg.get("seed", 42))]
    if cfg["model"] in ("eitgt", "graph_resnet"):
        c += ["--layers", str(cfg["layers"])]
    if cfg.get("base_pe"):
        c += ["--base_pe", "--k", str(cfg["k"])]
    if cfg["model"] == "eitgt":
        c += ["--heads", str(cfg["heads"]), "--k", str(cfg["k"])]
        c += ["--no_noser"] * bool(cfg.get("no_noser")) + ["--no_pe"] * bool(cfg.get("no_pe"))
    return c + extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--runs_dir", default="runs16")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated run names: run just these (overrides --shard)")
    ap.add_argument("--shard", default="0/1", help="split runs over machines: '0/3' here, '1,2/3' on a 2-GPU machine")
    a, extra = ap.parse_known_args()  # anything else (e.g. --epochs 60) is passed to train.py
    runs = runs_for(a.groups.split(","))
    if a.only:
        want = [w.strip() for w in a.only.split(",") if w.strip()]
        unknown = [w for w in want if w not in runs]
        if unknown:
            raise SystemExit(f"--only: unknown run(s) {unknown}; see python run_all.py --dry")
        a.shard = "0/1"
        runs = {w: runs[w] for w in want}
    mine, n = a.shard.split("/")
    mine = {int(i) for i in mine.split(",")}
    assert mine <= set(range(int(n))), f"--shard {a.shard}: indices must be 0..{int(n) - 1}"
    runs = {name: runs[name] for i, name in enumerate(sorted(runs)) if i % int(n) in mine}  # sorted: same split everywhere
    todo = [(n, c) for n, c in runs.items() if not os.path.exists(os.path.join(a.runs_dir, n, "summary.json"))]
    todo.sort(key=lambda nc: nc[0] != run_name(BASE))  # BASE first: every group compares against it
    print(f"{len(runs)} runs in groups [{a.groups}], {len(todo)} still to do")
    for n, c in todo:
        print("  ", n)
    if a.dry or not todo:
        return

    import torch  # only needed here; keeps --dry and analyze.py light
    n_gpu = torch.cuda.device_count()
    gpus = [g for g in a.gpus.split(",") if int(g) < n_gpu]
    if not gpus:
        raise SystemExit(f"--gpus {a.gpus} but this machine has {n_gpu} CUDA device(s)")
    if len(gpus) < len(a.gpus.split(",")):
        print(f"[warning] this machine has {n_gpu} GPU(s); using --gpus {','.join(gpus)}")

    q = queue.Queue()
    for item in todo:
        q.put(item)
    failed = []

    def worker(pos, gpu):
        while True:
            try:
                n, c = q.get_nowait()
            except queue.Empty:
                return
            out = os.path.join(a.runs_dir, n)
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "log.txt"), "a") as log:  # stdout -> log, tqdm (stderr) -> console
                rc = subprocess.run(cmd(c, out, extra + ["--gpu", gpu, "--tqdm_pos", str(pos)]), stdout=log).returncode
            if rc:
                failed.append(n)

    ts = [threading.Thread(target=worker, args=(i, g)) for i, g in enumerate(gpus)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print("\nfailed runs (traceback is on the console, stdout in runs/<name>/log.txt):", failed or "none")


if __name__ == "__main__":
    main()
