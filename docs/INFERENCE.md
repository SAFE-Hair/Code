# Inference

All commands are run from the [`SAFE-Hair/`](../SAFE-Hair) folder, after the [installation](INSTALL.md).

## Photos

```bash
python -m safe_hair.infer_wild --ckpt checkpoints/safehair_hair20k.pt --image photo.jpg [more.jpg ...] --out outputs/
```

Each photo goes through these steps, in about 40 s on one GPU:

1. **Preprocessing.**
   - The photo is padded to a square, and face parsing gives the hair, face and body masks.
   - 478 MediaPipe landmarks fit the template head and a pinhole camera, with a per-axis head scale.
   - The photo is reframed so that the head fills at most half of the image height (`--fill`), like the training portraits.
2. **Reconstruction.** One-step decoding of the latent scalp field, followed by curl synthesis.
3. **Test-time refinement** (`--no_refine` skips it).
   - Why: the network is trained on synthetic renderings, and on real photos its hair length and volume can be off.
   - The refinement keeps every predicted strand and its follicle.
   - It fits a smooth 3D deformation field and a smooth per-root length factor (`--iters`, default 500).
     The goal is that the projected strands match the hair mask and the Gabor orientation field of the photo.
     During the fit, strands stay outside the head and a coarse torso.
   - Hair length follows the lowest visible hair:
     - When it is above the chin, the hairstyle is treated as short and strands are cut a little below it.
     - Otherwise, back strands that end higher than the visible hair are grown down over the torso.
4. **Hair colour.** The reconstruction is projected into the photo, the front-most hair pixels are sampled, and the colours are filled in along strands.

`--save_raw` also writes the network output before refinement.

## Portraits with a known camera

If you already have the template-head camera of a portrait, `safe_hair.infer` runs the network alone:

```bash
python -m safe_hair.infer --ckpt checkpoints/safehair_hair20k.pt --image portrait.png --camera_json portrait.json --out outputs/
```

The camera file has this format:

```json
{"R": [[...], [...], [...]], "t": [tx, ty, tz], "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], "size": 512}
```

- `R` and `t` map canonical head coordinates (mm) to OpenCV camera coordinates (x right, y down, z forward).
- `K` refers to a square image of side `size`.
- Portraits should show the whole hairstyle, framed like the training portraits (the head about a third of the image height).

**Decoding options** (`infer` block of `configs/safehair.yaml`):
- `t_start = 1`, the default, decodes the one-step latent estimate.
- `t_start = 0` runs `steps` Euler steps from noise.
- `--curl_gain` sets the curl synthesis strength; the default is 1.3, and 0 turns it off.

## Outputs

| file | content |
| :-- | :-- |
| `<name>.npz` | points, follicle ids, scalp UV, occupancy, descriptors, guide families, per-point colours and `hair_color` |
| `<name>.ply`, `.obj` | polylines |
| `<name>.hair`, `.data` | Cem Yuksel `.hair` and USC-HairSalon `.data` |
| `<name>_input.png`, `<name>_camera.json` | network input and its camera (photos only) |
| `<name>_preview.jpg` | preview: photo, network output, mask overlap, refined result from the input camera and three views |

`--frame source` (`safe_hair.infer`) exports in the frame and units of the template mesh (metres).

## Rendering

`scripts/render_blender.py` renders any output `.npz` on a grey mannequin bust.
It uses Blender Cycles (Blender ≥ 4.2) and the Principled Hair BSDF.
By default the hair colour is fitted to the photo, and `--hair_color <hex>` sets it instead.
`--bust holdout` renders the hair alone.
`scripts/make_figure.py` lays the renders out as input | front | side | back.

```bash
blender -b -P scripts/render_blender.py -- --strands outputs/photo.npz --out renders/photo \
    --views front side back --res 1024 --samples 192 [--hair_color auto|3f3832] [--bust mannequin|holdout|none]
python scripts/make_figure.py --out figure.png --sample photo.jpg renders/photo
```
