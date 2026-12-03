import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F


def load(p):
    d = open(p, "rb").read()
    n = np.frombuffer(d[:4], np.int32)[0]
    off, S = 4, []
    for _ in range(n):
        k = np.frombuffer(d[off:off + 4], np.int32)[0]
        off += 4
        S.append(np.frombuffer(d[off:off + 12 * k], np.float32).reshape(k, 3).astype(np.float64))
        off += 12 * k
    return S


def similarity(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    Uu, S, Vt = np.linalg.svd(Xc.T @ Yc)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Uu @ Vt))
    R = (Uu @ D @ Vt).T
    s = (S * np.diag(D)).sum() / (Xc ** 2).sum()
    return s, R, my - s * R @ mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neo_dir", required=True)
    ap.add_argument("--usc_release", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--smooth", type=float, default=1e-2)
    ap.add_argument("--iters", type=int, default=3000)
    args = ap.parse_args()
    G = args.grid
    usc = {os.path.basename(p): p for p in glob.glob(os.path.join(args.usc_release, "*/data/*.data"))}

    def pair(name):
        A, U = load(os.path.join(args.neo_dir, name)), load(usc[name])
        if len(A) != len(U):
            return None
        return np.stack([a[:1] for a in A]), np.stack([u[:1] for u in U])

    names = sorted(n for n in os.listdir(args.neo_dir) if n in usc)
    np.random.default_rng(0).shuffle(names)
    data = [(n, pair(n)) for n in names]
    bad = [n for n, p in data if p is None]
    data = [(n, p) for n, p in data if p is not None]
    print(f"{len(data)} pairs ({len(bad)} with mismatched strand counts)")
    n_test = max(5, len(data) // 7)
    test, train = data[:n_test], data[n_test:]

    Xr = np.concatenate([p[0][:, 0] for _, p in train])
    Yr = np.concatenate([p[1][:, 0] for _, p in train])
    s, R, t = similarity(Xr, Yr)

    def sim(X):
        return s * X @ R.T + t

    P = np.concatenate([sim(p[0][:, 0]) for _, p in train])
    Q = np.concatenate([p[1][:, 0] for _, p in train])
    lo, hi = P.min(0) - 0.01, P.max(0) + 0.01
    Pt, Qt = torch.tensor(P, dtype=torch.float32), torch.tensor(Q, dtype=torch.float32)
    lo_t, hi_t = torch.tensor(lo, dtype=torch.float32), torch.tensor(hi, dtype=torch.float32)
    field = torch.zeros(1, 3, G, G, G, requires_grad=True)

    def warp(X):
        g = (2 * (X - lo_t) / (hi_t - lo_t) - 1).flip(-1).view(1, -1, 1, 1, 3)
        d = F.grid_sample(field, g, align_corners=True, padding_mode="border").view(3, -1).T
        return X + d

    opt = torch.optim.Adam([field], lr=2e-3)
    for it in range(args.iters):
        idx = torch.randint(0, len(Pt), (min(len(Pt), 300000),))
        loss = (warp(Pt[idx]) - Qt[idx]).norm(dim=-1).mean()
        smooth = sum(((field.diff(dim=d)) ** 2).mean() for d in (2, 3, 4))
        opt.zero_grad()
        (loss + args.smooth * smooth * G ** 2).backward()
        opt.step()
        if it % 300 == 0:
            print(f"it {it} train err {loss.item() * 1000:.2f} mm")

    def report(tag, fn):
        r = np.concatenate([np.linalg.norm(fn(A[:, 0]) - U[:, 0], axis=-1) * 1000 for _, (A, U) in test])
        print(f"{tag:>18}: held-out root err mean {r.mean():.3f} p50 {np.median(r):.3f} p95 {np.percentile(r, 95):.3f} max {r.max():.2f} mm")

    report("similarity", sim)
    with torch.no_grad():
        report(f"sim + grid{G}", lambda X: warp(torch.tensor(sim(X), dtype=torch.float32)).numpy())
    np.savez(args.out, s=np.float64(s), R=R, t=t, lo=lo, hi=hi, field=field.detach().numpy())
    json.dump({"train": [n for n, _ in train], "test": [n for n, _ in test]}, open(args.out + ".split.json", "w"))
    print("saved", args.out)


if __name__ == "__main__":
    main()
