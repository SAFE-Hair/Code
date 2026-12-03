# Training on more hairstyles

All commands are run from the [`SAFE-Hair/`](../SAFE-Hair) folder.
Read [Training](TRAINING.md) first.

## 1. Align to the template head

Strands must sit on the USC-HairSalon head, in its source frame and units (metres).

- **Hairstyles made on another head:** fit a warp from that head to the USC head and apply it to the strand roots, moving each strand rigidly with its root.
  `scripts/neo2usc/fit_warp.py` does this for the NEO head, from hairstyles that exist on both heads.
- **Only head meshes available:** a similarity ICP of the scalps followed by a displacement grid works too.

Check the root error before training.

## 2. Formats

Supported formats:
- `.data` (USC-HairSalon / Hair20K)
- `.hair` (Cem Yuksel)
- `.npz`, with either a `strands` object array or `pts` with `lengths`

`preprocess.py` matches `--glob` (default `*.data`) in every source.
Run it once per format with the same `--out`:

```bash
python scripts/preprocess.py --src mine=/path/to/hairstyles --glob '*.hair' --out data/mine
```

## 3. Cleaning

- Strands shorter than 5 mm (`data.min_length`) or with roots more than 8 mm from the scalp (`data.max_root_dist`) are dropped.
- Check `preprocess_stats.jsonl` for assets that lose many strands; this usually means bad alignment.
- Dense grooms are fine, since each follicle copies its nearest strand.

## 4. Categories and splits

- Every `--src name=dir`, and every first-level sub-folder of it, becomes a category.
  Sampling is balanced over categories (`data.balance_power`), so put each new collection in its own folder.
- `--val_usc_ids` only routes names of the form `strandsXXXXX…` to validation; any other new data goes to training.
  To validate on new data, preprocess the held-out assets into `<out>/val/<category>/` separately.
- To combine with USC-HairSalon + Hair20K, pass all sources to one `preprocess.py` call, or preprocess them into the same `--out`.

## 5. Which stages to retrain

- **Styles similar to USC-HairSalon / Hair20K:** fine-tune `joint` from the released checkpoint, for example for 10–30k iterations:

  ```bash
  torchrun --standalone --nproc_per_node 8 -m safe_hair.train --config configs/safehair.yaml \
      train.stage=joint train.iters=20000 train.warmup=500 train.lr=3.0e-5 model.flow.dino_train_blocks=4 \
      train.flow_ckpt=checkpoints/safehair_hair20k.pt data.root=data/mine train.out_dir=runs/finetune
  ```

- **Styles the decoder has never seen,** such as very long hair, afros or braids: retrain from `ae` with `bash scripts/train.sh runs/mine data.root=data/mine`.
  - The AE stays frozen afterwards, so its reconstruction error bounds the final accuracy.
  - The validation metrics of the `ae` stage are this reconstruction error; check them before training the flow.
- **In both cases,** rebuild the curl bank from the new data with `python scripts/build_curl_bank.py --data_root data/mine`.

Compute for a full retrain is listed in [Training](TRAINING.md#compute).
