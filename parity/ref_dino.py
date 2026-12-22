"""Golden output of the original TRELLIS.2 image conditioning (preprocess_image +
DinoV3FeatureExtractor at 512), fp32 on CPU. Usage: ref_dino.py IMAGE..."""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from transformers import DINOv3ViTModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)
SIZE = int(os.environ.get("PARITY_SIZE", "512"))


def preprocess_image(input):
    # Verbatim from Trellis2ImageTo3DPipeline.preprocess_image (alpha path).
    max_size = max(input.size)
    scale = min(1, 1024 / max_size)
    if scale < 1:
        input = input.resize((int(input.width * scale), int(input.height * scale)), Image.Resampling.LANCZOS)
    output = input
    output_np = np.array(output)
    alpha = output_np[:, :, 3]
    bbox = np.argwhere(alpha > 0.8 * 255)
    bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
    center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    size = int(size * 1)
    bbox = center[0] - size // 2, center[1] - size // 2, center[0] + size // 2, center[1] + size // 2
    output = output.crop(bbox)
    output = np.array(output).astype(np.float32) / 255
    output = output[:, :, :3] * output[:, :, 3:4]
    return Image.fromarray((output * 255).astype(np.uint8))


model = DINOv3ViTModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m").eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
out = {}
for i, path in enumerate(sys.argv[1:]):
    pre = preprocess_image(Image.open(path))
    img = pre.resize((SIZE, SIZE), Image.LANCZOS)
    x = torch.from_numpy(np.array(img.convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1)
    x = ((x - mean) / std)[None]
    with torch.no_grad():
        h = model.embeddings(x, bool_masked_pos=None)
        pe = model.rope_embeddings(x)
        for layer in model.layer:
            h = layer(h, position_embeddings=pe)
        cond = F.layer_norm(h, h.shape[-1:])
    out[f"pre{i}"] = torch.from_numpy(np.array(pre)).contiguous()
    out[f"img{i}"] = torch.from_numpy(np.array(img)).contiguous()
    out[f"cond{i}"] = cond[0].contiguous()
    print(path, pre.size, cond.shape, float(cond.std()))
save_file(out, os.path.join(ROOT, "parity", "data", f"dino{'' if SIZE == 512 else SIZE}.safetensors"))
