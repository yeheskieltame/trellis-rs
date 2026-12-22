"""Golden outputs of the original TRELLIS.2 shape SLat decoder for the Rust parity test.

Uses the upstream `SparseUnetVaeDecoder` code with the real shape-decoder weights
(fp16, as upstream). Sparse convolution uses trellis-mac's gather-scatter backend
(`conv_none`, copied into the reference tree) because FlexGEMM needs CUDA.
"""
import glob
import json
import os
import sys

os.environ["SPARSE_CONV_BACKEND"] = "none"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference", "TRELLIS.2"))

import torch
from safetensors.torch import load_file, save_file

from trellis2.modules import sparse as sp
from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder

dev = os.environ.get("PARITY_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(2)

snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--microsoft--TRELLIS.2-4B/snapshots/*/ckpts"))[0]
cfg = json.load(open(f"{snap}/shape_dec_next_dc_f16c32_fp16.json"))["args"]
cfg.pop("resolution")
if os.environ.get("PARITY_FP32"):
    cfg["use_fp16"] = False
model = SparseUnetVaeDecoder(out_channels=7, **cfg)
model.load_state_dict(load_file(f"{snap}/shape_dec_next_dc_f16c32_fp16.safetensors"))
model.eval().to(dev)

# A small solid blob of voxels at 32^3, in C order like the real pipeline.
g = torch.Generator().manual_seed(1)
grid = torch.stack(torch.meshgrid(*[torch.arange(32)] * 3, indexing="ij"), -1).reshape(-1, 3)
center = torch.tensor([16.0, 15.0, 17.0])
r = (grid.float() - center).norm(dim=-1)
coords = grid[(r < 3.2)].int()
feats = torch.randn(coords.shape[0], 32, generator=g) * 3.0
x = sp.SparseTensor(feats=feats.to(dev), coords=torch.cat([torch.zeros_like(coords[:, :1]), coords], 1).to(dev))

with torch.no_grad():
    out, subs = model(x, return_subs=True)

save = {
    "coords": coords,
    "feats": feats,
    "out_coords": out.coords[:, 1:].int().cpu().contiguous(),
    "out_feats": out.feats.float().cpu(),
    "fp32": torch.tensor([0 if cfg["use_fp16"] else 1]),
}
for i, s in enumerate(subs):
    save[f"sub{i}"] = (s.feats > 0).to(torch.uint8).cpu()
os.makedirs(os.path.join(ROOT, "parity", "data"), exist_ok=True)
save_file(save, os.path.join(ROOT, "parity", "data", "decoder.safetensors"))
print("in", coords.shape[0], "voxels -> out", out.coords.shape[0], "voxels on", dev)
