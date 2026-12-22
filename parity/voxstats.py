import sys, numpy as np
def load(p):
    b = open(p, "rb").read(); o = 8 + 4
    res = np.frombuffer(b, np.int32, 1, 8)[0]
    out = []
    for dt in (np.int32, np.float32, np.uint8, np.float32, np.float32):
        n = int(np.frombuffer(b, np.uint64, 1, o)[0]); o += 8
        a = np.frombuffer(b, dt, n, o); o += n * a.itemsize; out.append(a)
    return res, out
if __name__ == "__main__":
    for p in sys.argv[1:]:
        res, (c, v, i, q, a) = load(p)
        a = a.reshape(-1, 6)
        print(p, res, len(a))
        for k, name in enumerate(["r", "g", "b", "metal", "rough", "alpha"]):
            x = a[:, k]; print(f"  {name:6s} mean {x.mean():.3f} std {x.std():.3f} p5 {np.percentile(x,5):.3f} p95 {np.percentile(x,95):.3f}")
