<div align="center">

<h1>SAFE-Hair</h1>

<h3>Scalp-Anchored Fields for Exportable Single-View 3D Hair Reconstruction</h3>

<p><b>NeurIPS 2026</b></p>

<p>
<a href="https://wangandyyucheng.github.io/">Yucheng Wang</a><sup>*</sup> &nbsp;·&nbsp;
<a href="https://jacky1128.github.io/">Zedong Wang</a><sup>*</sup> &nbsp;·&nbsp;
<a href="https://scholar.google.com/citations?user=Fjqr0fEAAAAJ">Yuetong Wu</a> &nbsp;·&nbsp;
<a href="https://mayuelala.github.io/">Yue Ma</a> &nbsp;·&nbsp;
<a href="https://www.danxurgb.net/">Dan Xu</a><sup>&dagger;</sup>
</p>

<p>The Hong Kong University of Science and Technology<br>
<sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding author</p>

<p>
<a href="https://safe-hair.github.io/"><img src="https://img.shields.io/badge/Project-Page-2c5fb3?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
<a href="https://arxiv.org/abs/2611.12037"><img src="https://img.shields.io/badge/arXiv-2611.12037-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="#"><img src="https://img.shields.io/badge/NeurIPS-2026-6c4ab6?style=for-the-badge" alt="NeurIPS 2026"></a>
<a href="#-quick-start"><img src="https://img.shields.io/badge/Code-Available-363636?style=for-the-badge&logo=github&logoColor=white" alt="Code"></a>
<a href="https://huggingface.co/WANGAndyYucheng/SAFE-Hair"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoint-ffd21e?style=for-the-badge" alt="Hugging Face"></a>
<a href="https://huggingface.co/spaces/hugging-apps/safe-hair"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Try%20Online-ff9d00?style=for-the-badge" alt="Online Demo"></a>
</p>

<img src="assets/teaser.jpg" width="100%" alt="SAFE-Hair teaser" />

</div>

<br>

> **TL;DR** &nbsp; Instead of predicting unordered strands in image or world space, SAFE-Hair reasons in a **canonical scalp-UV domain**
> shared by all subjects and decodes one strand per persistent follicle. The result is a groom that can be edited, simulated and
> exported straight into production tools.

## 🗓️ Release Plan

- [x] Project page
- [x] Paper on [arXiv](https://arxiv.org/abs/2611.12037)
- [x] Inference code and pretrained checkpoint
- [x] Training code

## 🔍 Method

<div align="center">
<img src="assets/overview.jpg" width="100%" alt="SAFE-Hair pipeline overview" />
</div>

<table>
<tr>
<td width="25%" valign="top"><b>① Scalp-UV conditioning</b><br><sub>Fit a template head, extract DINOv2 features and warp them onto the scalp through the recovered camera.</sub></td>
<td width="25%" valign="top"><b>② Rectified flow</b><br><sub>Transport noise to a latent scalp field <i>Z</i> ∈ ℝ<sup>128×128×64</sup>, completing regions the portrait never shows.</sub></td>
<td width="25%" valign="top"><b>③ Follicle decoding</b><br><sub>Query <i>Z</i> at canonical follicles and grow each strand from its fixed root by forward integration.</sub></td>
<td width="25%" valign="top"><b>④ Validity priors & export</b><br><sub>Attachment, collision and bending priors; strands grouped into guide families for Alembic or engine grooms.</sub></td>
</tr>
</table>

## 🚀 Quick Start

### Installation

```bash
cd SAFE-Hair
conda create -n safehair python=3.11 -y && conda activate safehair
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[wild]"
python scripts/build_template.py --head $USC/hairstyles/head_model.obj --roots_from $USC/hairstyles --out assets/usc_template.npz
hf download WANGAndyYucheng/SAFE-Hair safehair_hair20k.pt curl_bank.npz --local-dir checkpoints
```

See [docs/INSTALL.md](docs/INSTALL.md) for the template head and checkpoint files.

### Inference

```bash
python -m safe_hair.infer_wild --ckpt checkpoints/safehair_hair20k.pt --image photo.jpg --out outputs/
```

Each photo takes about 40 s on one GPU:

1. **Preprocessing.** Face parsing gives the hair, face and body masks; MediaPipe landmarks fit the template head and the camera; the photo is reframed like the training portraits.
2. **Reconstruction.** One-step decoding of the latent scalp field, then curl synthesis.
3. **Test-time refinement.** A smooth deformation field and per-root length factor fit the strands to the hair mask and orientation field of the photo, keeping every follicle (`--no_refine` skips it).
4. **Hair colour.** Colours are sampled from the front-most hair pixels and filled in along strands.

Outputs are `.npz`, `.ply`, `.obj`, `.hair` and `.data` strands plus a preview.
See [docs/INFERENCE.md](docs/INFERENCE.md) for portraits with a known camera, decoding options and Blender rendering.

### Training

```bash
python scripts/neo2usc/convert.py --tar hair20k.tar.gz --out $HAIR20K --workers 16
python scripts/preprocess.py --src usc=$USC/hairstyles --src hair20k=$HAIR20K --out data/hair20k \
    --val_usc_ids 6,14,26,60,106,127,240,304,373,379
bash scripts/train.sh runs/safehair          # ae -> flow -> joint -> polish
python scripts/export_checkpoint.py runs/safehair/polish/best.pt checkpoints/mine.pt
```

| stage | trains | GPUs | iterations | time |
| :-- | :-- | :-: | :-: | :-: |
| `ae` | field encoder + follicle decoder | 8 | 60k | ~1.5 h |
| `flow` | scalp conditioner + flow UNet (AE and DINOv2 frozen) | 8 | 120k | ~11 h |
| `joint` | conditioner + flow UNet + last 4 DINOv2 blocks, strand losses on the one-step estimate | 2 | 30k | ~5 h |
| polish | `joint` at a lower learning rate | 2 | 10k | ~1.6 h |

About 110 GPU hours in total (batch 8 per GPU, 80 GB GPUs); training portraits are rendered on the fly from the 3D assets.
See [docs/TRAINING.md](docs/TRAINING.md) for details, and [docs/CUSTOM_DATA.md](docs/CUSTOM_DATA.md) to train on more hairstyles.

## 📦 Checkpoints

| checkpoint | training hairstyles | status |
| :-- | :-- | :-- |
| [`safehair_hair20k.pt`](https://huggingface.co/WANGAndyYucheng/SAFE-Hair) | [USC-HairSalon](http://www-scf.usc.edu/~liwenhu/SHM/database.html) + [Hair20K](https://github.com/c-he/perm) (public data only) | released |
| SAFE-Hair (extended) | USC-HairSalon + Hair20K + a larger collection with more hairstyles | to be released |

To try the extended checkpoint, email [ywangls@connect.ust.hk](mailto:ywangls@connect.ust.hk).
The released checkpoint inherits the non-commercial terms of its training data.

## 📝 Citation

```bibtex
@inproceedings{wang2026safehair,
  title     = {SAFE-Hair: Scalp-Anchored Fields for Exportable
               Single-View Hair Reconstruction},
  author    = {Wang, Yucheng and Wang, Zedong and Wu, Yuetong
               and Ma, Yue and Xu, Dan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## 🙏 Acknowledgements

We thank the authors of the following works for releasing their code and models:

- **DINOv2**: Learning Robust Visual Features without Supervision.
  Oquab et al. *TMLR 2024*. [[Code]](https://github.com/facebookresearch/dinov2)
- **DiffLocks**: Generating 3D Hair from a Single Image using Diffusion Models.
  Rosu, Wu, Feng, Zheng and Black. *CVPR 2025*. [[Project]](https://radualexandru.github.io/difflocks/) [[Code]](https://github.com/Meshcapade/difflocks)
- **Im2Haircut**: Single-view Strand-based Hair Reconstruction for Human Avatars.
  Sklyarova, Zakharov, Prinzler, Becherini, Black and Thies. *ICCV 2025*. [[Project]](https://im2haircut.is.tue.mpg.de/) [[Code]](https://github.com/Vanessik/Im2Haircut)
