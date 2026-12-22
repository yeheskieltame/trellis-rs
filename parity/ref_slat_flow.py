"""Golden output of the original SLatFlowModel (full depth, float32) on real
cascade token positions. Usage: ref_slat_flow.py RAW.trlvox [ckpt name]"""
import glob, json, os, sys
os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_CONV_BACKEND"] = "none"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference", "TRELLIS.2"))
import numpy as np
import torch
from safetensors.torch import load_file, save_file
import trellis2.modules.sparse as sp
from trellis2.models.structured_latent_flow import SLatFlowModel
from voxstats import load

raw, name = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "slat_flow_imgshape2tex_dit_1_3B_1024_bf16")
dev = os.environ.get("PARITY_DEVICE", "mps")
torch.set_num_threads(2)
res, (c, *_rest) = load(raw)
hr = np.unique(c.reshape(-1, 3) // 16, axis=0)
rng = np.random.default_rng(0)
coords = hr[np.sort(rng.choice(len(hr), size=min(4096, len(hr)), replace=False))].astype(np.int32)

snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--microsoft--TRELLIS.2-4B/snapshots/*/ckpts"))[0]
cfg = json.load(open(f"{snap}/{name}.json"))["args"]
cfg["dtype"] = "float32"
model = SLatFlowModel(**cfg)
missing, unexpected = model.load_state_dict(load_file(f"{snap}/{name}.safetensors"), strict=False)
assert not unexpected and all("rope" in k for k in missing), (missing, unexpected)
model.eval().to(dev)

g = torch.Generator().manual_seed(1)
n = len(coords)
out_ch = cfg["out_channels"]
x = torch.randn(n, out_ch, generator=g)
concat = torch.randn(n, cfg["in_channels"] - out_ch, generator=g) if cfg["in_channels"] > out_ch else None
cond = torch.randn(1, 4101, 1024, generator=g) * 0.5
t = torch.tensor([700.0])
bc = torch.cat([torch.zeros(n, 1, dtype=torch.int32), torch.from_numpy(coords)], 1).to(dev)
with torch.no_grad():
    xs = sp.SparseTensor(feats=x.to(dev), coords=bc)
    cc = sp.SparseTensor(feats=concat.to(dev), coords=bc) if concat is not None else None
    out = model(xs, t.to(dev), cond.to(dev), concat_cond=cc).feats.float().cpu()
d = {"coords": torch.from_numpy(coords), "x": x, "cond": cond, "out": out}
if concat is not None:
    d["concat"] = concat
save_file(d, os.path.join(ROOT, "parity", "data", "slat_flow.safetensors"))
print(name, "tokens", n, "of", len(hr), "out std", out.std().item())
