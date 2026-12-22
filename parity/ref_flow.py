"""Golden outputs of the original TRELLIS.2 flow DiT, for the Rust parity test.

Runs the upstream `SparseStructureFlowModel` code (truncated to a few blocks to
keep it light) with the real ss_flow weights on the Apple GPU (MPS) in bf16,
and saves inputs and outputs to parity/data/flow.safetensors.
"""
import glob
import os
import sys

os.environ["ATTN_BACKEND"] = "sdpa"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference", "TRELLIS.2"))

import json
import torch
from safetensors.torch import load_file, save_file

from trellis2.models.sparse_structure_flow import SparseStructureFlowModel

NUM_BLOCKS = int(os.environ.get("PARITY_BLOCKS", "2"))
dev = os.environ.get("PARITY_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(2)

snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--microsoft--TRELLIS.2-4B/snapshots/*/ckpts"))[0]
cfg = json.load(open(f"{snap}/ss_flow_img_dit_1_3B_64_bf16.json"))["args"]
cfg["num_blocks"] = NUM_BLOCKS
if os.environ.get("PARITY_DTYPE"):
    cfg["dtype"] = os.environ["PARITY_DTYPE"]
model = SparseStructureFlowModel(**cfg)
sd = load_file(f"{snap}/ss_flow_img_dit_1_3B_64_bf16.safetensors")
sd = {k: v for k, v in sd.items() if not k.startswith("blocks.") or int(k.split(".")[1]) < NUM_BLOCKS}
missing, unexpected = model.load_state_dict(sd, strict=False)
assert not unexpected, unexpected
assert all(k == "rope_phases" for k in missing), missing
model.eval().to(dev)

g = torch.Generator().manual_seed(0)
x = torch.randn(2, 8, 16, 16, 16, generator=g)
t = torch.tensor([1000 * 0.83, 1000 * 0.83])
cond = torch.randn(1, 1029, 1024, generator=g) * 0.5
cond = torch.cat([cond, torch.zeros_like(cond)], 0)

with torch.no_grad():
    out = model(x.to(dev), t.to(dev), cond.to(dev)).float().cpu()

os.makedirs(os.path.join(ROOT, "parity", "data"), exist_ok=True)
save_file(
    {
        # channels-last tokens [B, 4096, 8], token n = (i*16 + j)*16 + k
        "x": x.reshape(2, 8, -1).permute(0, 2, 1).contiguous(),
        "t": t,
        "cond": cond,
        "out": out.reshape(2, 8, -1).permute(0, 2, 1).contiguous(),
        "num_blocks": torch.tensor([NUM_BLOCKS]),
        "fp32": torch.tensor([1 if cfg["dtype"] == "float32" else 0]),
    },
    os.path.join(ROOT, "parity", "data", "flow.safetensors"),
)
print("saved", out.shape, "on", dev, "blocks", NUM_BLOCKS, "out std", out.std().item())
