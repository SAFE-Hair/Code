# Training

All commands are run from the [`SAFE-Hair/`](../SAFE-Hair) folder, after the [installation](INSTALL.md).
To add your own hairstyles, see [Training on more hairstyles](CUSTOM_DATA.md).

## Data

Download [USC-HairSalon](http://www-scf.usc.edu/~liwenhu/SHM/database.html) (343 hairstyles) and the [Hair20K](https://github.com/c-he/perm) release aligned to the AVATAR NEO head.
Neither dataset may be redistributed.

`scripts/neo2usc/convert.py` moves Hair20K onto the USC head.
Strand roots go through a fitted similarity plus displacement-grid warp, with a held-out root error of 0.17 mm, and strand shapes are moved rigidly.
`scripts/preprocess.py` then resamples every hairstyle and records its empty scalp sites.

```bash
python scripts/neo2usc/convert.py --tar hair20k.tar.gz --out $HAIR20K --workers 16
python scripts/preprocess.py --src usc=$USC/hairstyles --src hair20k=$HAIR20K --out data/hair20k \
    --val_usc_ids 6,14,26,60,106,127,240,304,373,379
```

The validation split holds out every asset derived from 10 USC-HairSalon base styles: 9,928 training and 599 validation assets.
Training portraits are rendered on the fly from the 3D assets, with random camera, framing, hair and skin colour, lighting, background, blur and noise.

## Stages

Each stage runs with `torchrun` on all GPUs of one node.
`scripts/train.sh` runs them in order and resumes unfinished stages:

```bash
bash scripts/train.sh runs/safehair          # ae -> flow -> joint -> polish
```

| stage | trains | iterations |
| :-- | :-- | :-: |
| `ae` | field encoder + follicle decoder (L_strand, L_valid, L_desc) | 60k |
| `flow` | scalp conditioner + flow UNet, with the AE and DINOv2 frozen (L_rf) | 120k |
| `joint` | conditioner + flow UNet + last 4 DINOv2 blocks; losses on strands decoded from the one-step estimate + point-set Chamfer | 30k |
| polish | `joint` at lr 3e-5 with Chamfer weight 200 | 10k |

To run a single stage:

```bash
torchrun --standalone --nproc_per_node 8 -m safe_hair.train --config configs/safehair.yaml train.stage=ae train.out_dir=runs/ae
```

Other stages add `train.ae_ckpt=...` (flow) or `train.flow_ckpt=...` (joint).

**Monitoring and export.**
- Validation metrics are written to `val.jsonl` and TensorBoard: Chamfer, F-score@4 mm/40°, invisible-region F-score, silhouette IoU, penetration and root metrics.
- `python -m pytest tests -q` is a data-free check of the whole pipeline on a procedural head.
- Export the EMA weights of a run for inference with `python scripts/export_checkpoint.py runs/safehair/polish/best.pt checkpoints/mine.pt`.
- Rebuild the curl bank from your data with `python scripts/build_curl_bank.py --data_root data/hair20k`.

## Compute

The released checkpoint was trained with batch 8 per GPU on 80 GB GPUs (A800 / H800):

| stage | GPUs | iterations | time |
| :-- | :-: | :-: | :-: |
| `ae` | 8 | 60k | ~1.5 h |
| `flow` | 8 | 120k | ~11 h (~0.33 s/it) |
| `joint` | 2 | 30k | ~5 h (~0.6 s/it) |
| polish | 2 | 10k | ~1.6 h |

In total this is about 110 GPU hours, or about one day on one 8-GPU node.
Portraits are rendered on the GPU during training and the strands are read on every step.
Keep `data.root` on a local disk and give each GPU enough CPU data workers (`data.num_workers`, default 8).
