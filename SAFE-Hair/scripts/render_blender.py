import argparse
import math
import os
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

MM = 1e-3
DEFAULT_HEX = "3f3832"


def to_bl(p):
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) * MM


def parse():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--strands", nargs="+", required=True)
    ap.add_argument("--out", nargs="+", required=True, help="output prefix per strands file")
    ap.add_argument("--template", default="assets/usc_template.npz")
    ap.add_argument("--views", nargs="+", default=["front", "side", "back"])
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=192)
    ap.add_argument("--strands_total", type=int, default=150000, help="rendered strands incl. interpolated children")
    ap.add_argument("--root_radius", type=float, default=0.045, help="mm")
    ap.add_argument("--tip_radius", type=float, default=0.012, help="mm")
    ap.add_argument("--hair_color", nargs="+", default=["auto"],
                    help="per strands file (or one for all): 'auto' = the per-point colours estimated from the input "
                    "photo (npz 'colors', from safe_hair.infer; falls back to %s) or an sRGB hex" % DEFAULT_HEX)
    ap.add_argument("--no_calib", action="store_true", help="use the colours as shader parameters, without matching "
                    "the rendered hair colour to the photo")
    ap.add_argument("--bust", choices=["mannequin", "holdout", "none"], default="mannequin",
                    help="'holdout' = invisible head that still hides the hair behind it")
    ap.add_argument("--color_model", choices=["melanin", "color"], default="melanin",
                    help="'melanin': physical pigments fitted to the colour (natural hues; the photo's local variation "
                    "becomes a tint); 'color': the colours directly as absorption colour (any hue, saturates for light hair)")
    ap.add_argument("--melanin", type=float, default=None, help="fixed melanin (ignores --hair_color, no calibration)")
    ap.add_argument("--redness", type=float, default=0.1, help="melanin redness with --melanin")
    ap.add_argument("--roughness", type=float, default=0.3)
    ap.add_argument("--frame_top", type=float, default=215.0, help="highest canonical y in frame (mm)")
    ap.add_argument("--frame_bottom", default="-300", help="lowest canonical y in frame (mm); 'auto' fits the hair")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_blend", default=None)
    return ap.parse_args(argv)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    return sc


def setup_render(sc, a):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    cuda = [d for d in prefs.devices if d.type == "CUDA"]
    for d in prefs.devices:
        d.use = False
    if cuda:
        cuda[min(a.gpu, len(cuda) - 1)].use = True
        sc.cycles.device = "GPU"
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 16
    sc.cycles.transparent_max_bounces = 16
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 6
    sc.cycles.transmission_bounces = 16
    sc.cycles.sample_clamp_indirect = 8.0
    sc.render.film_transparent = True
    sc.render.resolution_x = sc.render.resolution_y = a.res
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = -1.2
    sc.cycles_curves.shape = "THICK"
    sc.cycles_curves.subdivisions = 3


def setup_world(sc):
    w = bpy.data.worlds.new("studio")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]

    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "LINEAR"
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapn = nt.nodes.new("ShaderNodeMapping")
    mapn.inputs["Rotation"].default_value = (0, -math.pi / 2, 0)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.25, 0.25, 0.26, 1)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1)
    nt.links.new(coord.outputs["Generated"], mapn.inputs["Vector"])
    nt.links.new(mapn.outputs["Vector"], grad.inputs["Vector"])
    nt.links.new(grad.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.3


def area_light(name, loc, energy, size, color=(1, 1, 1)):
    d = bpy.data.lights.new(name, "AREA")
    d.energy, d.size, d.color = energy, size, color
    d.shape = "DISK"
    o = bpy.data.objects.new(name, d)
    bpy.context.collection.objects.link(o)
    o.location = loc
    direction = Vector((0, 0, 0.05)) - Vector(loc)
    o.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return o


def setup_lights(parent):
    lights = [
        area_light("key", (-0.9, -1.1, 0.9), 75, 0.9),
        area_light("fill", (1.1, -0.8, 0.25), 25, 1.2),
        area_light("rim_l", (-0.8, 1.0, 0.8), 55, 0.6, (0.92, 0.96, 1.0)),
        area_light("rim_r", (0.9, 0.9, 0.6), 40, 0.6, (0.92, 0.96, 1.0)),
        area_light("top", (0.0, 0.0, 1.4), 25, 1.0),
    ]
    for l in lights:
        l.parent = parent


def build_bust(tpl_path):
    t = np.load(tpl_path)
    if "bust_vertices" not in t.files:
        sys.exit(f"{tpl_path} has no mannequin bust; rebuild it with scripts/build_template.py")
    me = bpy.data.meshes.new("bust")
    me.from_pydata(to_bl(t["bust_vertices"]).tolist(), [], t["bust_faces"].tolist())
    me.validate()
    bust = bpy.data.objects.new("bust", me)
    bpy.context.collection.objects.link(bust)
    for p in me.polygons:
        p.use_smooth = True
    mat = bpy.data.materials.new("mannequin")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.46, 0.46, 0.47, 1)
    b.inputs["Roughness"].default_value = 0.42
    b.inputs["Specular IOR Level"].default_value = 0.35
    b.inputs["Subsurface Weight"].default_value = 0.05
    bust.data.materials.append(mat)
    return bust


def densify(pts, total, rng, cols=None):
    n = len(pts)
    if total <= n:
        return pts, cols
    roots = pts[:, 0]
    kd = KDTree(n)
    for i, r in enumerate(roots):
        kd.insert(r.tolist(), i)
    kd.balance()
    m = total - n
    parent = rng.integers(0, n, m)
    s = np.linspace(0, 1, pts.shape[1])[None, :, None]
    out = np.empty((m,) + pts.shape[1:], np.float32)
    cout = None if cols is None else cols[parent].astype(np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=1), axis=-1).sum(-1)
    for j, i in enumerate(parent):
        nb = kd.find_n(roots[i].tolist(), 4)
        ids = [k for _, k, d in nb if k != i and d < 7.0]
        if ids:
            k = ids[rng.integers(0, len(ids))]

            if np.abs(pts[i] - pts[k]).max() < 0.25 * seg[i] + 6.0:
                a = rng.uniform(0.0, 1.0)
                out[j] = (1 - a) * pts[i] + a * pts[k]
                if cout is not None:
                    cout[j] = (1 - a) * cols[i] + a * cols[k]
            else:
                off = rng.normal(0, 0.8, 3)
                out[j] = pts[i] + off * (1 - 0.5 * s[0])
        else:
            out[j] = pts[i] + rng.normal(0, 0.8, 3)

        out[j] += rng.normal(0, 0.35, 3) * s[0] ** 1.5 * min(seg[i], 300) / 100
    return np.concatenate([pts, out], 0), (None if cols is None else np.concatenate([cols, cout], 0))


def info_rand(nt):
    info = next((nd for nd in nt.nodes if nd.bl_idname == "ShaderNodeHairInfo"), None) or nt.nodes.new("ShaderNodeHairInfo")
    return info.outputs["Random"]


def color_attr(cv, nt, name, cols):
    n, T, _ = cols.shape
    ca = cv.attributes.new(name, "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.concatenate([cols.reshape(-1, 3), np.ones((n * T, 1))], 1).astype(np.float32).ravel())
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type, attr.attribute_name = "GEOMETRY", name
    return attr.outputs["Color"]


def build_hair(pts, a, rng, cols=None, target=None):
    pts, cols = densify(pts.astype(np.float32), a.strands_total, rng, cols)
    n, T, _ = pts.shape
    cv = bpy.data.hair_curves.new("hair")
    cv.add_curves([T] * n)
    cv.position_data.foreach_set("vector", to_bl(pts).astype(np.float32).ravel())
    s = np.linspace(0, 1, T)
    rad = (a.root_radius + (a.tip_radius - a.root_radius) * s ** 0.8) * MM
    at = cv.attributes["radius"] if "radius" in cv.attributes else cv.attributes.new("radius", "FLOAT", "POINT")
    at.data.foreach_set("value", np.tile(rad, n).astype(np.float32))
    ob = bpy.data.objects.new("hair", cv)
    bpy.context.collection.objects.link(ob)

    mat = bpy.data.materials.new("hair")
    mat.use_nodes = True
    nt = mat.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    hb = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hb.model = "CHIANG"
    ctrl = None
    if a.melanin is not None or a.color_model == "melanin":
        hb.parametrization = "MELANIN"

        mel = nt.nodes.new("ShaderNodeValue")
        mel.name, mel.outputs[0].default_value = "melanin", a.melanin if a.melanin is not None else 0.5
        white = nt.nodes.new("ShaderNodeValue")
        white.name, white.outputs[0].default_value = "white", 0.0
        gt = nt.nodes.new("ShaderNodeMath")
        gt.operation = "GREATER_THAN"
        nt.links.new(info_rand(nt), gt.inputs[0])
        nt.links.new(white.outputs[0], gt.inputs[1])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(gt.outputs[0], mul.inputs[0])
        nt.links.new(mel.outputs[0], mul.inputs[1])
        nt.links.new(mul.outputs[0], hb.inputs["Melanin"])
        hb.inputs["Melanin Redness"].default_value = a.redness
        hb.inputs["Random Color"].default_value = 0.18
        if cols is not None:
            lr = np.log(cols + 2e-3) - np.log(np.asarray(target, np.float32) + 2e-3)
            tint = np.clip(np.exp(0.5 * (lr - np.percentile(lr.max(-1), 98))), 0, 1)
            nt.links.new(color_attr(cv, nt, "hair_tint", tint), hb.inputs["Tint"])
        ctrl = hb if a.melanin is None else None
    else:
        hb.parametrization = "COLOR"

        gain = nt.nodes.new("ShaderNodeMix")
        gain.data_type, gain.blend_type, gain.clamp_result = "RGBA", "MULTIPLY", True
        gain.inputs["Factor"].default_value = 1.0
        gain.inputs["B"].default_value = (1, 1, 1, 1)
        rand = nt.nodes.new("ShaderNodeMapRange")
        rand.inputs["To Min"].default_value, rand.inputs["To Max"].default_value = 0.8, 1.15
        nt.links.new(info_rand(nt), rand.inputs["Value"])
        var = nt.nodes.new("ShaderNodeMix")
        var.data_type, var.blend_type, var.clamp_result = "RGBA", "MULTIPLY", True
        var.inputs["Factor"].default_value = 1.0
        nt.links.new(color_attr(cv, nt, "hair_col", cols), gain.inputs["A"])
        nt.links.new(gain.outputs["Result"], var.inputs["A"])
        nt.links.new(rand.outputs["Result"], var.inputs["B"])
        nt.links.new(var.outputs["Result"], hb.inputs["Color"])
        ctrl = gain
    hb.inputs["Roughness"].default_value = a.roughness
    hb.inputs["Radial Roughness"].default_value = 0.32
    hb.inputs["Coat"].default_value = 0.05
    hb.inputs["IOR"].default_value = 1.55
    hb.inputs["Random Roughness"].default_value = 0.15
    nt.links.new(info_rand(nt), hb.inputs["Random"])
    nt.links.new(hb.outputs["BSDF"], outn.inputs["Surface"])
    cv.materials.append(mat)
    return ob, pts, ctrl


def srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def robust_color(lin, lo=0.1, hi=0.9):
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    a, b = np.quantile(y, [lo, hi])
    sel = lin[(y >= a) & (y <= b)]
    return np.median(sel if len(sel) else lin, 0)


def render_hair_color(sc, tmp):
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(tmp)
    im.colorspace_settings.name = "Non-Color"
    px = np.array(im.pixels[:], np.float32).reshape(-1, 4)
    bpy.data.images.remove(im)
    sel = px[:, 3] > 0.95
    return np.clip(robust_color(srgb_to_linear(px[sel, :3])), 1e-4, None) if sel.sum() >= 50 else None


def lab(c):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    t = (M @ np.asarray(c, np.float64)) / np.array([0.9505, 1.0, 1.089])
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def hair_feat(c):
    e = 2e-3
    return np.array([np.log(c @ np.array([0.2126, 0.7152, 0.0722])), np.log((c[0] + e) / (c[1] + e)), np.log((c[1] + e) / (c[2] + e))])


def calibrate(sc, rig, bust, ctrl, target, top, bottom, iters=8, res=256, samples=32):
    keep = (sc.render.resolution_x, sc.cycles.samples, sc.render.filepath, sc.render.image_settings.color_depth)
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.cycles.samples = samples
    sc.render.image_settings.color_depth = "16"
    hold = (bust.is_holdout, bust.hide_render)
    bust.is_holdout, bust.hide_render = True, False
    place_camera(sc, rig, "front", top, bottom)
    tmp = os.path.join(tempfile.gettempdir(), f"hair_calib_{os.getpid()}.png")
    target = np.clip(np.asarray(target, np.float64), 1e-3, 1.0)

    if ctrl.bl_idname == "ShaderNodeBsdfHairPrincipled":
        nodes = ctrl.id_data.nodes
        sig = lambda x: 1 / (1 + np.exp(-x))
        logit = lambda p: np.log(p / (1 - p))
        ft = hair_feat(target)
        w0, w_prior = logit(0.01), 0.05
        lo, hi = np.array([-7, -7, -7]), np.array([7, 7, 2.2])

        def setx(x):
            p = sig(x)
            nodes["melanin"].outputs[0].default_value = p[0]
            ctrl.inputs["Melanin Redness"].default_value = p[1]
            nodes["white"].outputs[0].default_value = p[2]

        def ev(x):
            setx(x)
            c = render_hair_color(sc, tmp)
            return (None, None) if c is None else (np.append(hair_feat(c) - ft, w_prior * (x[2] - w0)), c)

        m0 = np.interp(ft[0], np.log([0.005, 0.05, 0.4]), [0.95, 0.55, 0.12])
        r0 = np.interp(ft[1], np.log([1.0, 1.8]), [0.1, 0.6])
        x = np.array([logit(m0), logit(r0), w0])
        r, c = ev(x)
        if r is not None:
            J = np.zeros((4, 3))
            J[3, 2] = w_prior
            for j, h in ((0, 0.4), (1, 0.4), (2, 2.0)):
                J[:3, j] = (ev(x + np.eye(3)[j] * h)[0][:3] - r[:3]) / h
            cost = lambda c: float(np.linalg.norm(lab(c) - lab(target)))
            best = (cost(c), x)
            for it in range(iters):
                p = sig(x)
                print(f"calib {it}: melanin {p[0]:.3f} redness {p[1]:.3f} white {p[2]:.3f} rendered {np.round(c, 4)} "
                      f"target {np.round(target, 4)} dE {cost(c):.2f}", flush=True)
                if cost(c) < 1.5:
                    break
                dx = -np.linalg.solve(J.T @ J + 1e-3 * np.eye(3), J.T @ r)
                dx *= min(1.0, 2.0 / (np.linalg.norm(dx) + 1e-9))
                xn = np.clip(x + dx, lo, hi)
                rn, cn = ev(xn)
                if rn is None:
                    break
                d = xn - x
                J += np.outer(rn - r - J @ d, d) / (d @ d + 1e-9)
                x, r, c = xn, rn, cn
                best = min(best, (cost(c), x), key=lambda b: b[0])
            x = best[1]
            setx(x)
            p = sig(x)
            print(f"calib: melanin {p[0]:.3f} redness {p[1]:.3f} white {p[2]:.3f} (dE {best[0]:.2f})", flush=True)
    else:
        g = np.ones(3)
        for it in range(iters):
            ctrl.inputs["B"].default_value = (*g, 1)
            meas = render_hair_color(sc, tmp)
            if meas is None:
                break
            print(f"calib {it}: gain {np.round(g, 3)} rendered {np.round(meas, 4)} target {np.round(target, 4)}", flush=True)
            if np.abs(np.log(meas / target)).max() < 0.03:
                break
            g = np.clip(g * (target / meas), 0.05, 50.0)
        ctrl.inputs["B"].default_value = (*g, 1)
    sc.render.resolution_x = sc.render.resolution_y = keep[0]
    sc.cycles.samples, sc.render.filepath, sc.render.image_settings.color_depth = keep[1:]
    bust.is_holdout, bust.hide_render = hold


VIEW_DIR = {"front": (0, -1, 0), "back": (0, 1, 0), "side": (1, 0, 0), "side_l": (-1, 0, 0), "three_quarter": (0.7, -0.7, 0)}


def place_camera(sc, rig, view, top, bottom, lens=85.0):
    cam = sc.camera
    cam.data.lens = lens
    cam.data.sensor_width = 36
    h = (top - bottom) * MM
    zc = 0.5 * (top + bottom) * MM
    fov = 2 * math.atan(cam.data.sensor_width / (2 * lens))
    dist = 0.5 * h / math.tan(fov / 2) + 0.12
    d = Vector(VIEW_DIR[view]).normalized()
    cam.location = Vector((0, 0.0, zc)) + d * dist
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    rig.rotation_euler = (0, 0, math.atan2(d.x, -d.y))


def main():
    a = parse()
    assert len(a.out) == len(a.strands), "one --out prefix per --strands file"
    sc = reset_scene()
    setup_render(sc, a)
    setup_world(sc)
    rig = bpy.data.objects.new("light_rig", None)
    sc.collection.objects.link(rig)
    setup_lights(rig)
    camd = bpy.data.cameras.new("cam")
    sc.camera = bpy.data.objects.new("cam", camd)
    sc.collection.objects.link(sc.camera)
    bust = build_bust(a.template)
    bust.is_holdout = a.bust == "holdout"
    bust.hide_render = a.bust == "none"
    colors = a.hair_color * len(a.strands) if len(a.hair_color) == 1 else a.hair_color
    assert len(colors) == len(a.strands), "one --hair_color per --strands file, or a single one"
    rng = np.random.default_rng(a.seed)
    for path, out, hc in zip(a.strands, a.out, colors):
        d = np.load(path, allow_pickle=True)
        pts = d["points"]
        cols = target = None
        if a.melanin is None:
            if hc == "auto" and "colors" in d.files:
                cols = d["colors"].astype(np.float32)
                target = d["hair_color"] if "hair_color" in d.files else robust_color(cols.reshape(-1, 3))
            else:
                hx = DEFAULT_HEX if hc == "auto" else hc.lstrip("#")
                target = srgb_to_linear([int(hx[i:i + 2], 16) / 255 for i in (0, 2, 4)])
                cols = np.broadcast_to(target.astype(np.float32), pts.shape).copy()
        hair, dense, ctrl = build_hair(pts, a, rng, cols, target)
        y = pts[..., 1]
        top = max(a.frame_top, float(y.max()) + 20)
        bottom = min(float(np.percentile(y, 0.2)) - 25, -260.0) if a.frame_bottom == "auto" else float(a.frame_bottom)
        if ctrl is not None and not a.no_calib:
            calibrate(sc, rig, bust, ctrl, target, top, bottom)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        for v in a.views:
            place_camera(sc, rig, v, top, bottom)
            sc.render.filepath = f"{out}_{v}.png"
            bpy.ops.render.render(write_still=True)
            print("wrote", sc.render.filepath, flush=True)
        if a.save_blend:
            bpy.ops.wm.save_as_mainfile(filepath=a.save_blend)
        bpy.data.objects.remove(hair, do_unlink=True)


if __name__ == "__main__":
    main()
