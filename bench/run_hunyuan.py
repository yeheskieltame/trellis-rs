"""Run a Hunyuan3D shape model on Apple Silicon (PyTorch MPS), official settings.
run_hunyuan.py <2.0|2.0-turbo|2.1> <out_dir> <image.png>...   (needs reference/.venv-hunyuan)
Only the device is changed. The hierarchical decoder gives the same surface as the default one
without evaluating the empty space."""
import inspect, json, os, resource, sys, tempfile, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
kind, out, images = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
ref = Path(__file__).resolve().parent.parent / "reference"
sys.path.insert(0, str(ref / ("Hunyuan3D-2.1/hy3dshape" if kind == "2.1" else "Hunyuan3D-2")))
# Point it at the files already in the cache; left alone it also fetches every duplicate checkpoint.
os.environ["HF_HUB_OFFLINE"] = "1"
hub, models = Path.home() / ".cache/huggingface/hub", Path(tempfile.mkdtemp())
(models / "tencent").mkdir()
for name in ("Hunyuan3D-2", "Hunyuan3D-2.1"):
    snap = sorted(hub.glob(f"models--tencent--{name}/snapshots/*"))
    if snap: (models / "tencent" / name).symlink_to(snap[-1])
os.environ["HY3DGEN_MODELS"] = str(models)
import torch
from PIL import Image

torch.set_num_threads(2)
torch.utils.serialization.config.load.mmap = True  # 2.1 is one 7.4 GB pickle; do not hold it twice
if kind == "2.1":
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline as P
    from hy3dshape.models.autoencoders.volume_decoders import HierarchicalVolumeDecoding
    repo, sub, kw = "tencent/Hunyuan3D-2.1", "hunyuan3d-dit-v2-1", {"use_safetensors": False}
else:
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline as P
    from hy3dgen.shapegen.models.autoencoders.volume_decoders import HierarchicalVolumeDecoding
    repo, sub, kw = "tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0" + ("-turbo" if "turbo" in kind else ""), {"use_safetensors": True}

t = time.time()
torch.set_default_dtype(torch.float16)  # build in half precision, 16 GB of memory is tight
pipe = P.from_pretrained(repo, subfolder=sub, variant="fp16", device="mps", **kw)
torch.set_default_dtype(torch.float32)
if kind == "2.0-turbo":
    pipe.enable_flashvdm(mc_algo="mc")
else:
    # The original keeps the refined grid points as integers, so every point lands on one corner.
    mod = sys.modules[HierarchicalVolumeDecoding.__module__]
    src = inspect.getsource(HierarchicalVolumeDecoding)
    assert src.count("dtype=next_points.dtype") == 2
    exec(src.replace("dtype=next_points.dtype", "dtype=torch.float32"), mod.__dict__)
    pipe.vae.volume_decoder = mod.HierarchicalVolumeDecoding()
load = time.time() - t
steps = 5 if kind == "2.0-turbo" else 50
out.mkdir(parents=True, exist_ok=True)
for path in images:
    img, marks = Image.open(path).convert("RGBA"), []
    def step(i, t, _):
        torch.mps.synchronize(); marks.append(time.time())
    t0 = time.time()
    mesh = pipe(image=img, num_inference_steps=steps, octree_resolution=384, num_chunks=20000,
                generator=torch.manual_seed(42), callback=step, callback_steps=1, output_type="trimesh", enable_pbar=False)[0]
    total = time.time() - t0
    mesh.export(out / (Path(path).stem + ".glb"))
    print(json.dumps({"model": kind, "image": Path(path).stem, "load_s": round(load, 1), "total_s": round(total, 1),
        "sample_s": round(marks[-1] - t0, 1), "decode_s": round(time.time() - marks[-1], 1), "faces": len(mesh.faces),
        "gpu_gb": round(torch.mps.driver_allocated_memory() / 1e9, 1),
        "rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 1)}), flush=True)
    torch.mps.empty_cache()
