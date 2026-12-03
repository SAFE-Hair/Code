import argparse
import glob
import gzip
import json
import os
import re
import tarfile
from collections import Counter
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_W = {}


def read_data(buf):
    n = int(np.frombuffer(buf[:4], np.int32)[0])
    off, S = 4, []
    for _ in range(n):
        k = int(np.frombuffer(buf[off:off + 4], np.int32)[0])
        off += 4
        if k > 0:
            S.append(np.frombuffer(buf[off:off + 12 * k], np.float32).reshape(k, 3).astype(np.float64))
        off += 12 * k
    return S


def write_data(path, strands):
    parts = [np.int32(len(strands)).tobytes()]
    for s in strands:
        parts.append(np.int32(len(s)).tobytes())
        parts.append(np.ascontiguousarray(s, np.float32).tobytes())
    with open(path + ".tmp", "wb") as f:
        f.write(b"".join(parts))
    os.replace(path + ".tmp", path)


def init():
    import torch

    torch.set_num_threads(1)
    sh = np.load(os.path.join(HERE, "shape.npz"))
    w = dict(np.load(os.path.join(HERE, "warp.npz")))
    w["field"] = torch.from_numpy(w["field"])
    _W.update(w=w, shape_s=float(sh["scale"]), shape_R=sh["R"])


def root_warp(X):
    import torch
    import torch.nn.functional as F

    w = _W["w"]
    Y = torch.tensor(w["s"] * X @ w["R"].T + w["t"], dtype=torch.float32)
    lo = torch.tensor(w["lo"], dtype=torch.float32)
    hi = torch.tensor(w["hi"], dtype=torch.float32)
    g = (2 * (Y - lo) / (hi - lo) - 1).flip(-1).view(1, -1, 1, 1, 3)
    d = F.grid_sample(w["field"], g, align_corners=True, padding_mode="border").view(3, -1).T
    return (Y + d).double().numpy()


def convert(job):
    buf, dst = job
    S = read_data(buf)
    roots = root_warp(np.stack([s[0] for s in S]))
    M = _W["shape_s"] * _W["shape_R"].T
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    write_data(dst, [r + (s - s[0]) @ M for r, s in zip(roots, S)])
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True, help="hair20k.tar.gz of the NEO-head release")
    ap.add_argument("--out", required=True)
    ap.add_argument("--usc_release", default=None, help="optional: root of the USC-head release (<category>/data/*.data)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    usc_rel = {os.path.basename(p): p for p in glob.glob(os.path.join(args.usc_release, "*/data/*.data"))} if args.usc_release else {}
    with gzip.open(os.path.join(HERE, "categories.json.gz"), "rt") as f:
        cat_of = json.load(f)
    base_cat = {}
    for name, c in cat_of.items():
        for i in re.findall(r"_?(\d{5})", name)[:2]:
            base_cat.setdefault(int(i), Counter())[c] += 1

    def category(name):
        if name in cat_of:
            return cat_of[name]
        votes = sum((base_cat.get(int(i), Counter()) for i in re.findall(r"_?(\d{5})", name)[:2]), Counter())
        return votes.most_common(1)[0][0] if votes else None

    stats = Counter()
    pending = []
    with Pool(args.workers, initializer=init) as pool, tarfile.open(args.tar, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".data") or "/usc-hair-mix/" not in m.name:
                stats["skip_other"] += 1
                continue
            name = os.path.basename(m.name)
            if name.endswith("_mirror.data"):
                stats["skip_mirror"] += 1
                continue
            cat = category(name)
            if cat is None:
                stats["no_category"] += 1
                continue
            dst = os.path.join(args.out, cat, "data", name)
            if os.path.exists(dst):
                stats["exists"] += 1
                continue
            if name in usc_rel:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.symlink(os.path.abspath(usc_rel[name]), dst)
                stats["usc_release"] += 1
                continue
            pending.append(pool.apply_async(convert, ((tf.extractfile(m).read(), dst),)))
            stats["converted"] += 1
            if len(pending) > 4 * args.workers:
                pending.pop(0).get()
            if sum(stats.values()) % 1000 == 0:
                print(dict(stats), flush=True)
        for p in pending:
            p.get()
    print("done", dict(stats), flush=True)


if __name__ == "__main__":
    main()
