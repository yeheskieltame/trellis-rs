"""Golden output of the original background removal (preprocess_image's resize +
convert("RGB") + rembg.BiRefNet.__call__), fp32 on CPU.

Writes RGB test inputs (example objects composited on non-trivial backgrounds
plus a procedural photo-like scene) to parity/data/birefnet_in*.png, then
parity/data/birefnet.safetensors. Usage: ref_birefnet.py [REPO]"""
import glob, os, sys
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "parity", "data")
torch.set_num_threads(2)
REPO = sys.argv[1] if len(sys.argv) > 1 else "ZhengPeng7/BiRefNet"


def composite(obj_path, w, h, bg, pos, scale):
    obj = Image.open(obj_path).convert("RGBA")
    obj = obj.resize((int(obj.width * scale), int(obj.height * scale)), Image.LANCZOS)
    canvas = Image.fromarray(bg).convert("RGBA")
    canvas.alpha_composite(obj, pos)
    return canvas.convert("RGB")


def make_inputs():
    rng = np.random.default_rng(0)
    examples = sorted(glob.glob(os.path.join(ROOT, "reference/TRELLIS.2/assets/example_image/*.webp")))
    paths = []
    # 1. Diagonal colour gradient, 1200x900 (exercises the 1024 limit and a non-square mask resize).
    yy, xx = np.mgrid[0:900, 0:1200].astype(np.float32)
    t = (xx / 1200 + yy / 900) / 2
    bg = np.stack([60 + 150 * t, 120 + 80 * np.sin(6 * t), 200 - 140 * t], -1).clip(0, 255).astype(np.uint8)
    paths.append(composite(examples[1], 1200, 900, bg, (120, 20), 0.85))
    # 2. Busy pattern: sinusoids, checker and noise, 700x900 portrait.
    yy, xx = np.mgrid[0:900, 0:700].astype(np.float32)
    checker = ((xx // 40 + yy // 40) % 2) * 50
    bg = np.stack([
        110 + 60 * np.sin(xx / 23) + checker,
        90 + 50 * np.cos(yy / 31) + checker * 0.5,
        140 + 40 * np.sin((xx + yy) / 17),
    ], -1) + rng.normal(0, 12, (900, 700, 3))
    paths.append(composite(examples[0], 700, 900, bg.clip(0, 255).astype(np.uint8), (40, 150), 0.8))
    # 3. Procedural photo: shaded sphere with a soft shadow on a wooden table in front of a wall.
    h, w = 600, 800
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wall = np.stack([200 - yy * 0.1, 190 - yy * 0.1, 170 - yy * 0.12], -1)
    grain = 20 * np.sin(xx / 7 + 3 * np.sin(yy / 40)) + rng.normal(0, 6, (h, w))
    table = np.stack([140 + grain, 90 + grain * 0.7, 50 + grain * 0.4], -1)
    img = np.where((yy > 380)[..., None], table, wall)
    cx, cy, r = 420, 300, 130
    shadow = np.exp(-(((xx - cx - 40) / 170) ** 2 + ((yy - 435) / 28) ** 2))
    img = img * (1 - 0.55 * shadow[..., None] * (yy > 380)[..., None])
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    inside = d2 < r * r
    nz = np.sqrt(np.clip(1 - d2 / (r * r), 0, 1))
    nx, ny = (xx - cx) / r, (yy - cy) / r
    light = np.clip(-0.5 * nx - 0.6 * ny + 0.62 * nz, 0, 1)
    spec = np.clip(-0.5 * nx - 0.6 * ny + 0.62 * nz, 0, 1) ** 40
    sphere = np.stack([30 + 200 * light, 60 + 120 * light, 160 + 90 * light], -1) + 255 * spec[..., None]
    img = np.where(inside[..., None], sphere, img) + rng.normal(0, 3, (h, w, 3))
    paths.append(Image.fromarray(img.clip(0, 255).astype(np.uint8)))
    out = []
    for i, im in enumerate(paths):
        p = os.path.join(DATA, f"birefnet_in{i}.png")
        im.save(p)
        out.append(p)
    with open(os.path.join(DATA, "birefnet_images.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    return out


model = AutoModelForImageSegmentation.from_pretrained(REPO, trust_remote_code=True).eval().float()
print("dtype", next(model.parameters()).dtype)
transform_image = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
out = {}
for i, path in enumerate(make_inputs()):
    input = Image.open(path)
    # preprocess_image: limit to 1024, then convert("RGB") before rembg.
    max_size = max(input.size)
    scale = min(1, 1024 / max_size)
    if scale < 1:
        input = input.resize((int(input.width * scale), int(input.height * scale)), Image.Resampling.LANCZOS)
    image = input.convert("RGB")
    image_size = image.size
    resized = transforms.Resize((1024, 1024))(image)
    input_images = transform_image(image).unsqueeze(0)
    with torch.no_grad():
        preds = model(input_images)[-1].sigmoid().cpu()
    pred = preds[0].squeeze()
    pred_pil = transforms.ToPILImage()(pred)
    mask = pred_pil.resize(image_size)
    image.putalpha(mask)
    out[f"limited{i}"] = torch.from_numpy(np.array(input.convert("RGB"))).contiguous()
    out[f"in1024_{i}"] = torch.from_numpy(np.array(resized)).contiguous()
    out[f"pred{i}"] = pred.contiguous()
    out[f"mask1024_{i}"] = torch.from_numpy(np.array(pred_pil)).contiguous()
    out[f"alpha{i}"] = torch.from_numpy(np.array(image)[:, :, 3].copy()).contiguous()
    print(path, image_size, float(pred.mean()))
save_file(out, os.path.join(DATA, "birefnet.safetensors"))
