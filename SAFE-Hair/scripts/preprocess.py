from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from omegaconf import OmegaConf

from safe_hair.data.canonicalize import prepare_hairstyle
from safe_hair.data.dataset import save_hairstyle
from safe_hair.data.strand_io import read_strands
from safe_hair.scalp import build_template

_G = {}


def usc_ids(name: str):
    m = re.match(r"strands(\d{5})(?:_(\d{5}))?", name)
    return {int(g) for g in m.groups() if g} if m else set()


def init(tpl_cfg, T, min_length, max_root_dist, use_layout):
    import torch

    torch.set_num_threads(1)
    tpl = build_template(tpl_cfg)
    _G.update(tpl=tpl, T=T, min_length=min_length, max_root_dist=max_root_dist)
    _G["layout"] = np.load(tpl.cache_path)["root_layout"] if use_layout and hasattr(tpl, "cache_path") else None


def work(job):
    src, dst, category = job
    if os.path.exists(dst):
        return dst, None
    tpl = _G["tpl"]
    try:
        strands = read_strands(src)
        strands = [tpl.to_canonical(s) for s in strands]
        prep = prepare_hairstyle(tpl, strands, _G["T"], _G["min_length"], _G["max_root_dist"], _G["layout"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        save_hairstyle(dst + ".tmp.npz", prep, meta=dict(src=src, category=category, **prep["stats"]))
        os.replace(dst + ".tmp.npz", dst)
        return dst, prep["stats"]
    except Exception as e:
        return dst, {"error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/safehair.yaml")
    ap.add_argument("--src", action="append", required=True, help="name=dir (repeatable)")
    ap.add_argument("--glob", default="*.data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_usc_ids", default="auto", help="comma separated USC ids held out for validation, or 'auto'")
    ap.add_argument("--n_val_ids", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no_layout", action="store_true", help="do not use the template root layout to infer empty sites")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    jobs_src = []
    for spec in args.src:
        name, d = spec.split("=", 1)
        for fp in sorted(glob.glob(os.path.join(d, "**", args.glob), recursive=True)):
            rel = os.path.relpath(fp, d).split(os.sep)
            category = name if len(rel) == 1 else f"{name}_{rel[0]}"
            jobs_src.append((fp, category))
    print(f"{len(jobs_src)} assets")

    all_ids = sorted({i for fp, _ in jobs_src for i in usc_ids(os.path.basename(fp))})
    if args.val_usc_ids == "auto":
        rng = np.random.default_rng(args.seed)
        val_ids = set(rng.choice(all_ids, size=min(args.n_val_ids, len(all_ids)), replace=False).tolist()) if all_ids else set()
    else:
        val_ids = {int(x) for x in args.val_usc_ids.split(",") if x}
    print(f"validation USC base ids: {sorted(val_ids)}")

    jobs = []
    for fp, category in jobs_src:
        name = os.path.splitext(os.path.basename(fp))[0]
        split = "val" if usc_ids(name) & val_ids else "train"
        jobs.append((fp, os.path.join(args.out, split, category, name + ".npz"), category))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "split_info.json"), "w") as f:
        json.dump(dict(val_usc_ids=sorted(val_ids), n_train=sum(j[1].split(os.sep)[-3] == "train" for j in jobs), n_val=sum(j[1].split(os.sep)[-3] == "val" for j in jobs)), f, indent=1)

    d = cfg.data
    stats = []
    with Pool(args.workers, initializer=init, initargs=(cfg.template, int(d.T), float(d.min_length), float(d.max_root_dist), not args.no_layout)) as pool:
        for k, (dst, st) in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            if st is not None:
                stats.append(dict(file=dst, **st))
                if "error" in st:
                    print("ERROR", dst, st["error"])
            if (k + 1) % 200 == 0:
                print(f"{k + 1}/{len(jobs)}", flush=True)
    with open(os.path.join(args.out, "preprocess_stats.jsonl"), "a") as f:
        for s in stats:
            f.write(json.dumps(s) + "\n")
    ok = [s for s in stats if "error" not in s]
    if ok:
        print("mean stats:", {k: float(np.mean([s[k] for s in ok])) for k in ok[0] if k != "file"})


if __name__ == "__main__":
    main()
