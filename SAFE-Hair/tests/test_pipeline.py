import os

import numpy as np
import pytest
import torch

from safe_hair.data.canonicalize import prepare_hairstyle
from safe_hair.data.dataset import HairDataset, collate, dense_follicle_strands, save_hairstyle
from safe_hair.data.strand_io import synth_hairstyle
from safe_hair.export import export_asset, validate_export
from safe_hair.render.camera import canonical_camera
from safe_hair.render.portrait import synthesize_batch
from safe_hair.system import build_system
from safe_hair.train import Objective, load_cfg

ROOT = os.path.join(os.path.dirname(__file__), "..")
OVERRIDES = [
    "template.kind=procedural",
    "template.grid_res=32",
    "template.num_follicles=1024",
    "data.T=16",
    "model.latent_ch=8",
    "model.ae.hidden=32",
    "model.ae.n_blocks=1",
    "model.decoder.hidden=64",
    "model.decoder.n_layers=2",
    "model.flow.dino=none",
    "model.flow.base_ch=32",
    "model.flow.ch_mult=[1,2]",
    "model.flow.attn_levels=[1]",
    "model.flow.cond_ch=32",
    "model.flow.n_res_blocks=1",
    "render.size=128",
    "render.max_strands=2000",
    "train.follicle_samples=256",
]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    cfg = load_cfg([os.path.join(ROOT, "configs/safehair.yaml")], OVERRIDES)
    root = str(tmp_path_factory.mktemp("data"))
    model = build_system(cfg, with_flow=True)
    tpl = model.template
    rng = np.random.default_rng(0)
    for split, n in (("train", 3), ("val", 1)):
        os.makedirs(os.path.join(root, split, "synth"), exist_ok=True)
        for i in range(n):
            strands, _ = synth_hairstyle(tpl, rng, n_strands=800, n_pts=24)
            prep = prepare_hairstyle(tpl, strands, int(cfg.data.T), 1.0, 8.0)
            save_hairstyle(os.path.join(root, split, "synth", f"{i}.npz"), prep)
    return cfg, model, root


def _batch(cfg, model, root, split="train"):
    ds = HairDataset(root, model.template, split, mirror_aug=True, return_gt=True)
    b = collate([ds[i] for i in range(len(ds))][:2])
    occ, pts = dense_follicle_strands(b, model.decoder.fol_pos, "cpu")
    return b, occ, pts


def test_dataset(setup):
    cfg, model, root = setup
    b, occ, pts = _batch(cfg, model, root)
    assert occ.any() and pts.shape[-2:] == (int(cfg.data.T), 3)
    roots = pts[occ][:, 0]
    assert torch.allclose(roots, model.decoder.fol_pos[None].expand_as(pts[:, :, 0])[occ], atol=1e-4)


@pytest.mark.parametrize("stage", ["ae", "flow", "joint"])
def test_training_step(setup, stage):
    cfg, model, root = setup
    _, occ, pts = _batch(cfg, model, root)
    obj = Objective(model, cfg, stage)
    batch = dict(occ=occ, pts=pts)
    if stage != "ae":
        batch["ren"] = synthesize_batch(model.template, occ, pts, cfg.render, generator=torch.Generator().manual_seed(0))
    loss, logs = obj(batch)
    assert torch.isfinite(loss)
    loss.backward()
    model.zero_grad(set_to_none=True)


def test_inference_and_export(setup, tmp_path):
    cfg, model, root = setup
    model.eval()
    img = torch.rand(1, 3, int(cfg.render.size), int(cfg.render.size))
    out = model.reconstruct(img, canonical_camera(cfg.render), steps=2)
    act = out["occ"][0] > 0.5
    if not act.any():
        act[:10] = True
    files = export_asset(str(tmp_path / "hair"), out["pts"][0][act], out["fol_idx"][act], model.decoder.fol_uv[act], out["occ"][0][act], out["desc"][0][act], n_guides=8)
    assert validate_export(files["npz"])
