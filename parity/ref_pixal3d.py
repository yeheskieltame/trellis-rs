"""Golden output of Pixal3D's own parts: NAF, the projected features and one full-depth flow step.
Needs `reference/Pixal3D`, `reference/NAF`, and a Python with the real natten library:
  reference/.venv-natten/bin/python parity/ref_pixal3d.py naf     NAF and conditioning (CPU)
  reference/.venv/bin/python parity/ref_pixal3d.py flow           flow models (MPS, float32)
`naf` also writes crates/trellis-core/src/naf.safetensors from the released weights."""
import glob, importlib.util, json, os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF, DATA = os.path.join(ROOT, "reference"), os.path.join(ROOT, "parity", "data")
os.environ.update(ATTN_BACKEND="sdpa", SPARSE_ATTN_BACKEND="sdpa", SPARSE_CONV_BACKEND="none")
import numpy as np, torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
torch.set_num_threads(2)

def camera_and_sampling():
    """ProjGrid from the original file, without its training imports."""
    src = open(f"{REF}/Pixal3D/pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py").read()
    src = src[src.index("def project_points_to_image_batch"):src.index("    def visualize_projection")]
    m = types.ModuleType("proj")
    exec("from typing import *\nimport torch, torch.nn as nn, torch.nn.functional as F\n" + src, m.__dict__)
    return m.ProjGrid

if sys.argv[1] == "naf":
    sys.path.insert(0, f"{REF}/NAF")
    from src.model.naf import NAF
    sd = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, f"{ROOT}/crates/trellis-core/src/naf.safetensors")
    naf = NAF(); naf.load_state_dict(sd); naf.eval()
    g = torch.Generator().manual_seed(0)
    out = {}
    for name, size, target, grid in (("a", 512, 512, 32), ("b", 1024, 512, 64)):
        n = size // 16
        low = F.interpolate(torch.rand(1, 3, 24, 24, generator=g), size=(size, size), mode="bicubic").clamp(0, 1)
        rgb = (low * 255).byte()
        feats = torch.randn(1, 64, n, n, generator=g)
        with torch.no_grad():
            hr = naf(rgb.float() / 255, feats, (target, target))
        P = camera_and_sampling()(grid_resolution=grid, image_resolution=size)
        cam = (torch.tensor([0.5]), torch.tensor([0.5 / np.tan(0.25)], dtype=torch.float32), torch.tensor([1.0]))
        with torch.no_grad():
            lr_p, hr_p = P(feats, *cam, BHWC=False), P(hr, *cam, BHWC=False)
        pick = torch.randperm(grid**3, generator=g)[:5000]
        out |= {f"{name}.rgb": rgb[0].permute(1, 2, 0).float().contiguous(), f"{name}.feats": feats[0].permute(1, 2, 0).contiguous(),
                f"{name}.index": pick.float(), f"{name}.out": torch.cat([lr_p, hr_p], -1)[0][pick].contiguous()}
    save_file(out, f"{DATA}/pixal3d_cond.safetensors")
    print({k: tuple(v.shape) for k, v in out.items()})
else:
    sys.path.insert(0, f"{REF}/Pixal3D")
    import pixal3d.modules.sparse as sp
    from pixal3d.models.structured_latent_flow import SLatFlowModel
    from pixal3d.models.sparse_structure_flow import SparseStructureFlowModel
    snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--TencentARC--Pixal3D/snapshots/*/ckpts"))[0]
    dev, out, g = "mps", {}, torch.Generator().manual_seed(1)
    for key, name in (("ss", "ss_flow_img_dit_1_3B_64_bf16"), ("tex", "slat_flow_imgshape2tex_dit_1_3B_1024_bf16")):
        cfg = json.load(open(f"{snap}/{name}.json"))["args"] | {"dtype": "float32"}
        model = (SparseStructureFlowModel if key == "ss" else SLatFlowModel)(**cfg)
        missing, extra = model.load_state_dict(load_file(f"{snap}/{name}.safetensors"), strict=False)
        assert not extra and all("rope" in k for k in missing), (missing, extra)
        model.eval().to(dev)
        n = 16**3 if key == "ss" else 2000
        coords = torch.cartesian_prod(*[torch.arange(16)] * 3) if key == "ss" else torch.randint(0, 64, (n, 3), generator=g)
        x = torch.randn(n, cfg["in_channels"], generator=g)
        glob_, proj = torch.randn(1, 5, 1024, generator=g), torch.randn(n, cfg.get("proj_in_channels") or 1024, generator=g)
        t = torch.tensor([700.0], device=dev)
        with torch.no_grad():
            if key == "ss":
                y = model(x.T.reshape(1, -1, 16, 16, 16).to(dev), t, {"global": glob_.to(dev), "proj": proj[None].to(dev)})
                y = y[0].reshape(cfg["out_channels"], -1).T
            else:
                c = torch.cat([torch.zeros(n, 1, dtype=torch.int32), coords.int()], 1).to(dev)
                y = model(sp.SparseTensor(feats=x.to(dev), coords=c), t, {"global": glob_.to(dev), "proj": sp.SparseTensor(feats=proj.to(dev), coords=c)}).feats
        out |= {f"{key}.{k}": v.float().cpu().contiguous() for k, v in dict(coords=coords, x=x, cond=glob_, proj=proj, out=y).items()}
        del model
    save_file(out, f"{DATA}/pixal3d_flow.safetensors")
    print({k: tuple(v.shape) for k, v in out.items()})
