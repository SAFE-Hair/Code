import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from safe_hair.curl import CurlBank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="processed dataset root with <split>/**/*.npz strand files")
    ap.add_argument("--out", default="checkpoints/curl_bank.npz")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n_assets", type=int, default=3000)
    ap.add_argument("--per_asset", type=int, default=64)
    ap.add_argument("--min_length", type=float, default=60.0, help="mm; shorter strands carry no usable curl")
    args = ap.parse_args()
    bank = CurlBank.build(args.data_root, args.split, args.n_assets, args.per_asset, min_length=args.min_length)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    bank.save(args.out)
    print(f"{len(bank.curl)} examples -> {args.out}")


if __name__ == "__main__":
    main()
