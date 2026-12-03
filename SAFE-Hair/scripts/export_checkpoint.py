from __future__ import annotations

import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--note", default="")
    ap.add_argument("--template_cache", default="assets/usc_template.npz", help="template path stored in the config")
    args = ap.parse_args()

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    weights = ck.get("ema") or ck["model"]
    cfg = ck["cfg"]
    fl = cfg["model"]["flow"]
    backbone_trained = fl["dino"] == "none" or int(fl.get("dino_train_blocks", 0)) > 0
    weights = {k: v for k, v in weights.items() if not k.startswith("conditioner.backbone.") or backbone_trained}
    cfg["template"]["cache"] = args.template_cache
    cfg["data"]["root"] = "data/hair20k"
    for k in ("ae_ckpt", "flow_ckpt", "resume"):
        cfg["train"][k] = None
    out = dict(model=weights, ema=None, cfg=cfg, stage=ck["stage"], step=ck["step"], extra=dict(ck.get("extra", {}), note=args.note))
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(out, args.dst)
    n = sum(v.numel() for v in weights.values())
    print(f"{args.dst}: stage={ck['stage']} step={ck['step']} params={n / 1e6:.1f}M size={os.path.getsize(args.dst) / 2**20:.0f}MB")


if __name__ == "__main__":
    main()
