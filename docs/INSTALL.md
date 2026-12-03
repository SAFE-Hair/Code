# Installation

All commands are run from the [`SAFE-Hair/`](../SAFE-Hair) folder.

```bash
cd SAFE-Hair
conda create -n safehair python=3.11 -y && conda activate safehair
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # any CUDA build of torch >= 2.2
pip install -e ".[wild]"     # core + photo preprocessing (OpenCV, MediaPipe, transformers)
```

`pip install -e .` without `[wild]` is enough for training and for inference with a known camera.

These models are downloaded on first use:
- DINOv2 ViT-B/14, through `torch.hub`; set `TORCH_HOME` to a shared directory for offline nodes.
- For photos: the face parser [`jonathandinu/face-parsing`](https://huggingface.co/jonathandinu/face-parsing) and the MediaPipe face landmarker.
  `--parsing_model` and `--landmarker` accept local copies.

## Template head

SAFE-Hair works on the USC-HairSalon head.
Its mesh cannot be redistributed, so build the template once from `head_model.obj` of [USC-HairSalon](http://www-scf.usc.edu/~liwenhu/SHM/database.html):

```bash
python scripts/build_template.py --head $USC/hairstyles/head_model.obj --roots_from $USC/hairstyles \
    --out assets/usc_template.npz
```

The template has the following properties:
- The canonical frame is in millimetres, with x right, y up and z towards the face, and the origin at the centre of the head bounding box.
- `canonical = 1000 · (usc − offset)`; the offset is stored in the template file.
- The scalp UV map is the spherical map used by Perm, restricted to the root footprint of USC-HairSalon.
- The file also stores a signed distance field of the head (for collisions) and a faceless mannequin head with neck (for rendering).

## Checkpoint

Download the released checkpoint from [Hugging Face](https://huggingface.co/WANGAndyYucheng/SAFE-Hair):

```bash
hf download WANGAndyYucheng/SAFE-Hair safehair_hair20k.pt curl_bank.npz --local-dir checkpoints
```

| file | content |
| :-- | :-- |
| `checkpoints/safehair_hair20k.pt` | EMA weights (incl. the fine-tuned DINOv2 blocks) and config, 742 MB |
| `checkpoints/curl_bank.npz` | strand residual bank for curl synthesis, 24 MB |

The released checkpoint is trained on USC-HairSalon + Hair20K only.
A checkpoint trained on more hairstyles is to be released; email [ywangls@connect.ust.hk](mailto:ywangls@connect.ust.hk) to try it.
