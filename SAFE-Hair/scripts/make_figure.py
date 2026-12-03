import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_font(path, size):
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "fonts", "ComicNeue-Regular.ttf")
    for p in [path, here, "DejaVuSans.ttf"]:
        if p and (os.path.exists(p) or not os.path.dirname(p)):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def rounded(im, r):
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, im.width - 1, im.height - 1], r, fill=255)
    out = Image.new("RGBA", im.size, (255, 255, 255, 0))
    out.paste(im, (0, 0), mask)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", nargs="+", action="append", required=True, metavar="IMG PREFIX", help="input image + render prefix per group")
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", nargs="+", default=["front", "side", "back"])
    ap.add_argument("--view_labels", nargs="+", default=None)
    ap.add_argument("--groups", nargs="+", default=None, help="group names (one render prefix per group)")
    ap.add_argument("--per_row", type=int, default=1, help="samples per figure row")
    ap.add_argument("--tile", type=int, default=360, help="tile height in pixels")
    ap.add_argument("--gap", type=int, default=14)
    ap.add_argument("--font", default=None)
    ap.add_argument("--font_size", type=int, default=None)
    ap.add_argument("--margin", type=float, default=0.03, help="extra margin around the union silhouette")
    a = ap.parse_args()

    n_groups = len(a.groups) if a.groups else 1
    labels = a.view_labels or [v.replace("_", " ").title() for v in a.views]
    samples = []
    for s in a.sample:
        assert len(s) == 1 + n_groups, f"--sample needs an image and {n_groups} render prefix(es): {s}"
        samples.append((s[0], s[1:]))

    renders, box = {}, None
    for _, prefixes in samples:
        for pre in prefixes:
            for v in a.views:
                im = Image.open(f"{pre}_{v}.png").convert("RGBA")
                renders[(pre, v)] = im
                al = np.asarray(im)[..., 3]
                ys, xs = np.nonzero(al > 8)
                if len(xs):
                    b = (xs.min(), ys.min(), xs.max(), ys.max())
                    box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
    W0, H0 = next(iter(renders.values())).size
    mx, my = int(a.margin * W0), int(a.margin * H0)
    box = (max(0, box[0] - mx), max(0, box[1] - my), min(W0, box[2] + mx), min(H0, box[3] + my))
    th = a.tile
    tw = int(round(th * (box[2] - box[0]) / (box[3] - box[1])))
    iw = int(th * 0.82)

    def tile(pre, v):
        im = renders[(pre, v)].crop(box).resize((tw, th), Image.LANCZOS)
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, (0, 0), im)
        return bg

    fs = a.font_size or max(14, th // 13)
    font = load_font(a.font, fs)
    g = a.gap
    cols_per_sample = [("Input", iw)] + [(lab, tw) for _ in range(n_groups) for lab in labels]
    sample_w = sum(w for _, w in cols_per_sample) + g * (len(cols_per_sample) - 1)
    group_h = int(fs * 1.6) if a.groups else 0
    head_h = int(fs * 1.8)
    n_rows = (len(samples) + a.per_row - 1) // a.per_row
    W = a.per_row * sample_w + (a.per_row - 1) * 3 * g + 2 * g
    H = group_h + head_h + n_rows * th + (n_rows - 1) * g + 2 * g
    fig = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(fig)

    def centred(text, cx, y):
        w = d.textlength(text, font=font)
        d.text((cx - w / 2, y), text, fill=(0, 0, 0), font=font)

    for k in range(min(a.per_row, len(samples))):
        x = g + k * (sample_w + 3 * g)
        for j, (lab, w) in enumerate(cols_per_sample):
            centred(lab, x + w / 2, g + group_h)
            if a.groups and j >= 1 and (j - 1) % len(labels) == 0:
                gw = len(labels) * tw + (len(labels) - 1) * g
                centred(a.groups[(j - 1) // len(labels)], x + gw / 2, g)
                d.line([(x + 4, g + group_h - 4), (x + gw - 4, g + group_h - 4)], fill=(150, 150, 150), width=1)
            x += w + g
    for i, (img, prefixes) in enumerate(samples):
        r, k = divmod(i, a.per_row)
        x = g + k * (sample_w + 3 * g)
        y = g + group_h + head_h + r * (th + g)
        src = Image.open(img).convert("RGB")
        s = min(src.width, src.height)
        crop = src.crop(((src.width - s) // 2, (src.height - s) // 2, (src.width + s) // 2, (src.height + s) // 2)).resize((th, th), Image.LANCZOS)
        crop = crop.crop(((th - iw) // 2, 0, (th - iw) // 2 + iw, th))
        fig.paste(rounded(crop, th // 22), (x, y), rounded(crop, th // 22))
        x += iw + g
        for pre in prefixes:
            for v in a.views:
                fig.paste(tile(pre, v), (x, y))
                x += tw + g
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.save(a.out, quality=95)
    print("saved", a.out, fig.size)


if __name__ == "__main__":
    main()
