"""Golden output of the original sparse structure decoder (fp32, CPU)."""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference", "TRELLIS.2"))
import torch
from safetensors.torch import load_file, save_file
from trellis2.models.sparse_structure_vae import SparseStructureDecoder

torch.set_num_threads(2)
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--microsoft--TRELLIS-image-large/snapshots/*/ckpts"))[0]
cfg = json.load(open(f"{snap}/ss_dec_conv3d_16l8_fp16.json"))["args"]
cfg["use_fp16"] = False
m = SparseStructureDecoder(**cfg)
m.load_state_dict(load_file(f"{snap}/ss_dec_conv3d_16l8_fp16.safetensors"))
m.eval()
g = torch.Generator().manual_seed(2)
z = torch.randn(1, 8, 16, 16, 16, generator=g)
with torch.no_grad():
    out = m(z)
save_file({"z": z.permute(0, 2, 3, 4, 1).contiguous(), "logits": out[0, 0].contiguous()},
          os.path.join(ROOT, "parity", "data", "ssdec.safetensors"))
print("occupied", (out > 0).sum().item())
