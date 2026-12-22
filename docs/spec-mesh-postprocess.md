# TRELLIS.2 mesh post-processing: implementation spec for a native Rust/Metal port

Scope: the **inference** path only, from the shape-decoder output to the `.glb` written by
`reference/TRELLIS.2/example.py`. Training code paths (`train=True`, `mesh_to_flexible_dual_grid`) are out of scope.

All paths are relative to `reference/` (clones of the upstream repos). Source versions read:

| Repo | Commit | Notes |
|---|---|---|
| `TRELLIS.2` | 75fbf01 (2026-06-05) | `o-voxel/` is vendored in-tree (only `third_party/eigen` is a submodule) |
| `CuMesh` | 12289e1 (2026-05-09) | cloned shallow; `third_party/xatlas` is vendored, `third_party/cubvh` is an empty submodule |
| `FlexGEMM` | 6dd94a8 (2026-04-22) | cloned shallow; provides `grid_sample_3d` |
| `trellis-mac` | d58628f | PyTorch MPS port |
| `trellis2mlx` | 449bfbc | MLX port |
| trimesh | `main`, cloned to a temp dir | `trimesh/exchange/gltf/__init__.py` (GLB writer) |

Notation: `G` = grid resolution (`res`, 512/1024/1536; `1024` for the default `1024_cascade`). "Grid units" means positions where voxel `i` spans `[i, i+1)`.

---

## 0. Global conventions (read first)

**C1. Axis order.**
- Sparse tensor coords are `[batch, c0, c1, c2]`. The decoder passes `coords[:, 1:]` (`TRELLIS.2/trellis2/models/sc_vaes/fdg_vae.py:104`).
- Column `k` of a voxel coord is world axis `k` (x, y, z) everywhere:
  - in extraction: `mesh_vertices = (coords + dual) * voxel_size + aabb_min` (`o-voxel/o_voxel/convert/flexible_dual_grid.py:243`);
  - in attribute sampling (`o-voxel/o_voxel/postprocess.py:264`);
  - in every hash key, flattened as `x*H*D + y*D + z` (`o-voxel/src/hash/hash.cu:192`, `FlexGEMM/flex_gemm/kernels/cuda/grid_sample/grid_sample.cu:180`).
- `intersected[:, k]` refers to an edge **parallel to axis k**.

**C2. World frame.**
- The AABB is always `[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]]`.
- `voxel_size = 1/G`.
- TRELLIS is **Z-up**. The only conversion to glTF (Y-up) happens at export: `(x, y, z) → (x, z, −y)` (§3.12).

**C3. Precision.** All mesh math in the reference is float32 (CUDA). Integer indices are int32. Edge keys are uint64 `(min<<32)|max`.

**C4. Determinism.** CuMesh results depend on GPU atomics in only a few places (§3.4, §3.5 note). To be bit-exact, a port should process adjacency lists in ascending face/edge id. trellis2mlx does the same (`trellis2mlx/trellmlx/canonical_cumesh.py:60-143`).

**C5. End-to-end pipeline** (example.py, `pipeline_type='1024_cascade'`):

1. `decode_shape_slat` → `FlexiDualGridVaeDecoder.forward` → `flexible_dual_grid_to_mesh` (§1)
2. `decode_latent`: `Mesh.fill_holes()` (§2.1) → wrap in `MeshWithVoxel` (§2.2)
3. `mesh.simplify(16777216)` in `example.py:26`. This is a no-op unless the mesh has more than 16.7M faces (§2.3).
4. `o_voxel.postprocess.to_glb(..., decimation_target=1_000_000, texture_size=4096, remesh=True, remesh_band=1, remesh_project=0)` (§3)
5. `glb.export("sample.glb", extension_webp=True)` (§3.12)

---

## 1. `flexible_dual_grid_to_mesh` (inference, `train=False`)

Sources:
- Python: `o-voxel/o_voxel/convert/flexible_dual_grid.py:142-283`
- decoder head: `trellis2/models/sc_vaes/fdg_vae.py:97-110`
- hash: `o-voxel/src/hash/hash.cu:268-295`

There is no C++/CUDA mesh kernel for this direction. It is ~40 lines of torch plus a hash lookup. The C++ `face_from_dual_vertices` (`o-voxel/src/convert/flexible_dual_grid.cpp:418-458`) is unused training-data tooling with different tables; **do not port it**.

### 1.1 Inputs, decoded from the decoder's 7 output channels (`fdg_vae.py:100-102`)

| Name | Shape / dtype | Formula from raw decoder feature `h` |
|---|---|---|
| `coords` | `[N,3]` int32 | sparse coords minus the batch column, values in `[0, G)` |
| `dual_vertices` (offsets) | `[N,3]` f32 | `(1 + 2*m) * sigmoid(h[:,0:3]) - m`, with `m = voxel_margin = 0.5` (default, `fdg_vae.py:63`; the shipped checkpoint config `TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16.json` does not override it), so the range is `[-0.5, 1.5]` in voxel units |
| `intersected` | `[N,3]` bool | `h[:,3:6] > 0` (strict) |
| `quad_lerp` (`split_weight`) | `[N,1]` f32 | `softplus(h[:,6:7])`, torch softplus with beta=1, threshold=20 (`x` if `x>20` else `log1p(exp(x))`) |
| `aabb` | | `[[-.5]*3, [.5]*3]` |
| `grid_size` | | `G` (`self.resolution`, set via `set_resolution(res)`, `trellis2_image_to_3d.py:381`) |

### 1.2 Algorithm (exact)

```
voxel_size = (aabb_max - aabb_min) / G            # f32 per axis = 1/G
hash: key(c) = c0*G*G + c1*G + c2  → voxel index i (insert all N voxels; values = row index)
lookup(c): if any c_k < 0 or c_k >= G → MISSING  (bounds check, hash.cu:287-290); else hash value or MISSING

EDGE_NEIGHBOR_OFFSET[axis][j]   (flexible_dual_grid.py:173-177)
  axis 0 (x-edge): (0,0,0), (0,0,1), (0,1,1), (0,1,0)
  axis 1 (y-edge): (0,0,0), (1,0,0), (1,0,1), (0,0,1)
  axis 2 (z-edge): (0,0,0), (0,1,0), (1,1,0), (1,0,0)

quads = []
for i in 0..N (decoder voxel order):          # boolean-mask order = voxel-major, axis-minor
  for axis in 0,1,2:
    if intersected[i][axis]:
      q = [lookup(coords[i] + EDGE_NEIGHBOR_OFFSET[axis][j]) for j in 0..4]
      if all(q_j != MISSING): quads.push(q)    # quads with a missing neighbour are dropped silently

vertices[i] = (coords[i] + dual_vertices[i]) * voxel_size + aabb_min     # f32, one per voxel (N), incl. unreferenced
```

Meaning of the flag: `intersected[i][a]` says the surface crosses the grid edge **parallel to axis a** that passes through the **max corner** of voxel `i` in the other two axes. That edge is shared by the 4 voxels `coords[i] + offset[a][0..3]`. The training encoder sets exactly this edge (`flexible_dual_grid.cpp:122-149`: edge at `(x_idx+1, y_idx+1)`, voxels `+dx,+dy ∈ {0,1}`). The 4 offsets go around the edge cyclically in the plane of the other two axes.

**Triangulation with `split_weight` (the inference path, `flexible_dual_grid.py:257-265`):**
```
w = split_weight[q]  (4 values)
if w[0]*w[2] > w[1]*w[3]:   tris = (q0,q1,q2), (q0,q2,q3)     # QUAD_SPLIT_1 = [0,1,2,0,2,3], diagonal 0–2
else:                       tris = (q0,q1,q3), (q3,q1,q2)     # QUAD_SPLIT_2 = [0,1,3,3,1,2], diagonal 1–3 (ties → here)
```
- Products are f32 multiplications, and the comparison is strict `>`.
- Output faces are `[2L, 3]` int32, ordered quad by quad, two triangles each, in the order above.

**Winding: there is no orientation rule.** `intersected` is unsigned, so the winding is fixed by the offset tables alone. Every FDG triangle's geometric normal `(v1−v0)×(v2−v0)` points approximately toward **−axis** of its edge, whichever side is outside. Check: x-edge tri `(q0,q1,q2)` with offsets `(0,0,0),(0,0,1),(0,1,1)` gives `(0,0,1)×(0,1,1) = (−1,0,0)`. The y- and z-tables likewise give −y and −z.

Consequences:
- About half of the raw mesh is inward-facing.
- TRELLIS never fixes this on the `remesh=True` path. Narrow-band DC (§3.3) rebuilds topology from an unsigned distance, so orientation is restored there.
- The `remesh=False` path calls `unify_face_orientations` instead (§3.13).
- A bit-exact port must reproduce the winding as-is.

Unused fallback (`split_weight=None`, `flexible_dual_grid.py:244-256`): this is not on the inference path. Ignore its quirk. The same quirk does matter in §3.3.

Dead code: line 222 (`/(2*N) - 0.5`) is overwritten at line 243. Use the line 243 formula.

Mesh construction: `Mesh(vertices, faces)` casts to f32/int32 (`trellis2/representations/mesh/base.py:9-16`).

### 1.3 Port notes
- Bit-exactness of vertex positions depends on the sigmoid's `expf`. CUDA fast `expf` differs by up to ~1 ulp. trellis2mlx emulates the Turing MUFU.EX2 bit-exactly (`trellis2mlx/trellmlx/source_cuda_ex2.py:66-169`, `mesh_extract.py:182-211`). For topology, only `h[:,3:6] > 0` and the `w02 > w13` comparison matter. Plain `f32::exp` is fine unless you need bit-identical vertex positions.
- Any exact hash works (Rust `HashMap<u64,u32>`, or a sorted key array plus binary search). Lookup results are order-independent.
- Out-of-range neighbours (`c+1 == G`) must be MISSING. Do **not** compute a flattened key first, because `(x, y, G)` would alias to `(x, y+1, 0)`.

---

## 2. Cleanup in `decode_latent` / `MeshWithVoxel`

`trellis2/pipelines/trellis2_image_to_3d.py:455-486`:

```
meshes, subs = decode_shape_slat(shape_slat, res)          # list[Mesh] from §1
tex_voxels   = tex_slat_decoder(tex_slat, guide_subs=subs) * 0.5 + 0.5     # line 450
for m, v in zip(meshes, tex_voxels):
    m.fill_holes()                                          # max_hole_perimeter = 3e-2 (world units)
    MeshWithVoxel(m.vertices, m.faces, origin=[-.5]*3, voxel_size=1/res,
                  coords=v.coords[:,1:], attrs=v.feats, voxel_shape=Size([*v.shape, *v.spatial_shape]),
                  layout={'base_color':0:3, 'metallic':3:4, 'roughness':4:5, 'alpha':5:6})
```

`fill_holes` is the **only** cleanup in `decode_latent`. There are no degenerate, duplicate or small-component passes.

### 2.1 `Mesh.fill_holes(max_hole_perimeter=3e-2)`: CuMesh algorithm

Python driver: `trellis2/representations/mesh/base.py:35-57`. It returns early if `num_boundaries == 0` or `num_boundary_loops == 0`.

Kernel: `CuMesh/src/clean_up.cu:450-712`, prerequisites in `CuMesh/src/connectivity.cu`. In world units, 0.03 is about 30.7 voxel edges at G=1024.

**Step A, edges** (`connectivity.cu:105-166`):
- For each face `(a,b,c)`, emit keys `(min<<32)|max` for (a,b), (b,c), (c,a).
- Radix-sort ascending, then run-length-encode. This gives the unique edge list `edges[E]` (sorted ascending by key) and `edge2face_cnt[E]`.

**Step B, boundary** (`:417-462`):
- `boundaries` = indices `e` (ascending) with `edge2face_cnt[e] == 1`.
- `vert_is_boundary[v] = 1` for both endpoints.

**Step C, vertex→edge CSR** (`:330-371`). For each vertex, list incident edge indices. The CUDA order is atomic and nondeterministic; it does not matter here.

**Step D, vertex→boundary CSR** (`:521-574`). For each vertex, list incident boundary ordinals (indices into `boundaries`).

**Step E, `vert_is_manifold[v]`** (`:577-608`). False if any incident edge has `edge2face_cnt > 2`, or if the vertex has more than 2 boundary edges.

**Step F, manifold boundary adjacency** (`:727-815`). For every vertex with `vert_is_manifold && vert_is_boundary`, it has exactly 2 boundary edges `b0, b1`; emit the pair `(b0, b1)`.

**Step G, boundary connected components** (`:863-910`, union-find `shared.cu:14-64`):
- Union boundary ordinals over the pairs from F only. Vertices that are non-manifold or have more than 2 boundary edges do **not** join their edges.
- Relabel components with `compress_ids` (`shared.h:164-251`). New ids are assigned in ascending order of each component's minimum ordinal, because union-find always links high→low with `atomicMin`.

**Step H, loop test** (`:913-1122`):
- A component is a **loop** iff, for **every** boundary edge in it, **each** endpoint has at least one *other* boundary edge (via the vertex→boundary CSR) with the same component id.
- Loops are stored as concatenated lists. Boundary ordinals are sorted by component id with a stable radix sort, so within a loop they are in ascending edge-key order, **not** traversal order.
- Offsets come from RLE plus exclusive scan.

**Step I, fill** (`clean_up.cu:466-711`):
```
for each loop L (in component-id order):
  perimeter = Σ_{edges in L} |p(e.max) − p(e.min)|   (f32, cub segmented sum; order-of-summation differences only)
  if perimeter < max_hole_perimeter  (strict, LessThanOp :443-447):
     center = (Σ_{edges in L} 0.5*(p(e.min)+p(e.max))) / |L|      # mean of edge midpoints (:405-420, :646-682)
     new vertex index = V + (rank of L among filled loops)
     for each edge e in L (stored order): new face = ( e.max , e.min , new_vertex )   # (:423-440): x = e & 0xFFFFFFFF = max, y = e >> 32 = min
vertices += centers (appended), faces += new faces (appended, loop-major, edge order as stored)
```

**Winding quirk:** each fan triangle is `(max_idx, min_idx, center)`, so its orientation depends on vertex index order, not on the neighbouring face. Fan orientation is therefore arbitrary, which matches the arbitrary FDG winding anyway.

Nothing else changes: no unreferenced-vertex removal, no vertex reordering. Every cache is cleared.

### 2.2 `MeshWithVoxel` (`base.py:190-234`)
It is a plain container. The texture attribute volume is:
- `attrs` `[L,6]` f32, already `*0.5+0.5` but **not clamped**;
- `coords` `[L,3]` in `[0,G)`, on the same grid as the shape (`voxel_size = 1/res`).

`query_attrs` is the same trilinear sparse sampler as §3.9. It is used only for rendering, not export.

### 2.3 `mesh.simplify(16777216)` in `example.py:26`
This is `Mesh.simplify` → `CuMesh.simplify(target)` (§3.4) with default options. It returns immediately if `F <= 16,777,216` (`CuMesh/cumesh/cumesh.py:331-333`). It exists only for nvdiffrast's video render. A port can skip it unless F > 2^24.

---

## 3. `o_voxel.postprocess.to_glb` (`o-voxel/o_voxel/postprocess.py:14-331`)

Call arguments from `example.py:33-47`:
- `vertices, faces` = the mesh from §2;
- `attr_volume = attrs [L,6]`, `coords [L,3]`, `attr_layout` = layout;
- `voxel_size = 1/G` (float), `aabb = [[-.5]*3, [.5]*3]`;
- `decimation_target = 1_000_000` (used as a **face** target), `texture_size = 4096`;
- `remesh = True`, `remesh_band = 1`, `remesh_project = 0`;
- chart options left at their defaults: `cone = radians(90)`, `refine_iterations = 0`, `global_iterations = 1`, `smooth_strength = 1` (`:28-31`).

Derived values (`:70-87`):
- `voxel_size = [1/G]*3` (f32);
- `grid_size = round((aabb_max − aabb_min) / voxel_size)`, which is `G`.

### 3.1 Initial hole fill (`:105-113`)
`mesh.init(v, f)` then `mesh.fill_holes(3e-2)`, the same algorithm as §2.1. Prerequisites are computed lazily (`clean_up.cu:452-454` → `get_boundary_loops` → …).

Usually this is a near no-op because decode already filled. Afterwards `vertices, faces = mesh.read()`. **This mesh is the "original surface" O** used for the BVH and for texture reprojection.

### 3.2 BVH (`:122`)
`cumesh.cuBVH(O.v, O.f)` is a triangle BVH supporting `unsigned_distance(points, return_uvw) → (dist, face_id, uvw)`:
- the closest point on the mesh;
- `uvw` = barycentric weights of that closest point on triangle `face_id`, such that `p = Σ uvw_k · v[f[face_id][k]]` (`postprocess.py:255-256`).

The implementation lives in the `cubvh` submodule (`JeffreyXiang/cubvh`, branch `trellis.2`), which is empty in the clone. Any exact closest-point-on-triangle query (Ericson's `ClosestPtPointTriangle`) reproduces the semantics. Ties between equidistant triangles are implementation-defined.

### 3.3 Narrow-band dual-contouring remesh (`:165-182`, `CuMesh/cumesh/remeshing.py:24-252`)

Parameters at the call site:
```
center     = aabb.mean(0) = (0,0,0)
resolution = R = grid_size.max() = G
scale      = (R + 3*band)/R * (aabb extent max) = (G+3)/G          # band = 1
eps        = band * scale / R                                       # ≈ 1 voxel, remeshing.py:100
project_back = 0  → step 8 skipped
```

**Step 1, sparse narrow band, coarse to fine** (`remeshing.py:103-141`):
```
r = R; while r > 32: assert r % 2 == 0; r //= 2          # 1024→32, 1536→24, 512→32
coords = all (i,j,k) in [0,r)^3, ordering 'ij' meshgrid flattened (i slowest)
loop:
  cell = scale / r
  pts  = ((coords + 0.5) / r - 0.5) * scale + center                 # voxel centres
  d    = | UDF_O(pts) - eps |                                          # bvh.unsigned_distance
  coords = coords[d < 0.87 * cell]                                     # keep order
  if r >= R: break
  r *= 2; coords = (coords*2)[:,None,:] + OFFSETS8[None]               # OFFSETS8 order: (0,0,0),(1,0,0),(0,1,0),(1,1,0),(0,0,1),(1,0,1),(0,1,1),(1,1,1)
```
The final `coords` (`Nvox`) are the active voxels at resolution R, in this deterministic order.

**Step 2, grid corner values** (`remeshing.py:149-165`, `CuMesh/src/remesh/svox2vert.cu`):
- The active grid vertices are all corners `c + {0,1}^3` of active voxels. They are generated per voxel (own min corner, plus the other 7 corners when the voxel at that corner is not active); duplicates are possible but harmless.
- For each grid vertex `g` (integer, in `[0,R]`):
  `val(g) = UDF_O((g/R − 0.5)*scale + center) − eps`.
- A port can simply compute `val` for every unique corner. Use a hash keyed with `W=H=D=R+1`.
- Sign convention: `val < 0` means inside the band, `val >= 0` outside.

**Step 3, dual vertex per active voxel** (`CuMesh/src/remesh/simple_dual_contour.cu:28-156`), with `(vx,vy,vz)` = voxel coord:
- For each of the 12 voxel edges (x-edges, then y-edges, then z-edges; for each axis `u∈{0,1}` outer, `v∈{0,1}` inner):
  - let `val1` be the edge's lower end and `val2` the upper end along the axis;
  - if they straddle (`(val1<0 && val2>=0) || (val1>=0 && val2<0)`): `t = −val1/(val2−val1)`, and add the point `(lower corner) + t·axis` (grid units) to the sum.
- `dual = sum/count`. If `count == 0`, use the voxel centre `(vx+.5, vy+.5, vz+.5)`.
- `intersected_dir[axis]` comes from the edge at `u=1, v=1` only, i.e. the edge through the voxel's max corner in the other two axes (the same edge convention as §1):
  - `+1` if `val1<0 && val2>=0`;
  - `−1` if `val1>=0 && val2<0`;
  - else `0`.
- Per axis, the two "other" axes are taken in index order: x-edge → `(y+u, z+v)`, y-edge → `(x+u, z+v)`, z-edge → `(x+u, y+v)`.

**Step 4, quads** (`remeshing.py:190-203`):
- Same `EDGE_NEIGHBOR_OFFSET` table and boolean-mask order (voxel-major, axis-minor) as §1, using `intersected_dir != 0`.
- Look up neighbours in the active-voxel hash with a bounds check (`CuMesh/src/hash/hash.cu:297`).
- Keep a quad iff all 4 neighbours exist. Carry its `dir`.

**Step 5, compaction** (`:206-210`):
- `unique_verts = sorted unique voxel indices used by quads` (`torch.unique` sorts).
- New vertex order is ascending old voxel index. Remap the quads.
- `mesh_vertices = (dual/R − 0.5)*scale + center` (f32).

**Step 6, triangulation, with an exact quirk** (`remeshing.py:79-83, 214-233`):
```
SPLIT_1_N=[0,1,2,0,2,3]  SPLIT_1_P=[0,2,1,0,3,2]  SPLIT_2_N=[0,1,3,3,1,2]  SPLIT_2_P=[0,3,1,3,2,1]
T1 = dir==+1 ? q[SPLIT_1_P] : q[SPLIT_1_N]
T2 = dir==+1 ? q[SPLIT_2_P] : q[SPLIT_2_N]
align(T) = | cross(P[T1]-P[T0], P[T2]-P[T0]) · cross(P[T2]-P[T1], P[T3]-P[T1]) |   # uses elements 0..3 of the 6-vector
tris = align(T1) > align(T2) ? T1 : T2
```
- The intent was "pick the diagonal whose two triangles are best aligned". **As written, the second cross product reads elements 1,2,3 of the 6-index vector**, not the second triangle.
- For T2 those elements are `(q1,q3,q3)` (N) or `(q3,q1,q3)` (P). The second cross product is therefore `cross(a, 0)` = **0**, so `align(T2) == 0` always.
- For T1 both cross products are normals of the same triangle `(q0,q1,q2)`, so `align(T1) = |n|²`, which is > 0 unless that triangle is exactly degenerate in f32.
- **Exact rule: use split 1 (diagonal q0–q2) unless `align(T1)` evaluates to 0 (or NaN), in which case use split 2.** Reproduce the f32 computation literally for bit parity.

**Winding** (consistent here):
- `dir == −1` → the N tables give a normal along −axis. `dir == +1` → the P tables (reversed) give +axis.
- Normals always point from the band (`val<0`) toward the outside (`val>=0`). The DC surface is therefore consistently oriented, pointing away from the thickened band.

**Step 7, output.** `(mesh_vertices f32 [V,3], faces int32 [2L,3])`. `mesh.init(...)` replaces the CuMesh contents. Note that `init` does **not** clear caches (`CuMesh/src/io.cu:110-133`); every consumer below recomputes what it needs.

**Important geometric consequence (derived from the algorithm).** The zero set of `|UDF| − eps` consists of **two offset sheets** at distance `eps` on both sides of O:
- an outer shell, facing outward;
- wherever the object is thicker than about 2 voxels, an inner shell facing *into* the object interior.

Open sheets and thin parts become closed thin shells. Nothing in `to_glb` removes the inner shell. It survives into the GLB (invisible with back-face culling; `doubleSided=false`) and consumes part of the 1M-face budget.

For parity, keep it. As an optional, documented deviation, you can drop components whose faces all point inward: test with a ray-parity/winding check, or compare signed volume with the original. Validate by counting connected components on a CUDA reference GLB.

`project_back > 0` path (not used by example.py): `p −= project_back·(p − closest_point_O(p))` (`remeshing.py:238-250`). Note that the `to_glb` *default* is `0.9`; trellis2mlx route C uses 0.9; example.py passes 0.

### 3.4 Simplification: CuMesh parallel QEM (`postprocess.py:185`, `CuMesh/cumesh/cumesh.py:320-359`, `CuMesh/src/simplify.cu`)

Driver:
```
if F <= target: return                     # target = 1_000_000 faces
thresh = 1e-8; λ_len = 1e-2; λ_skinny = 1e-3
loop:
   (V', F') = simplify_step(λ_len, λ_skinny, thresh)
   if F' <= target: break
   if (F − F')/F < 0.01: thresh *= 10
   F = F'
```
There is no iteration cap. Add one, e.g. 200, in case every cost is ∞.

`simplify_step` (`simplify.cu:531-588`) rebuilds everything from scratch every step:

1. **Vertex→face CSR** (`connectivity.cu:60-95`). For determinism, sort each vertex's list by ascending face id.
2. **Edges** (sorted unique `(min<<32)|max`) and **boundary vertices** (`vert_is_boundary`: endpoint of an edge with face count 1).
3. **Vertex quadric `Q_v`** (`simplify.cu:35-62`):
   - For each incident face `(a,b,c)`: `n = normalize(cross(b−a, c−a))` (via `rsqrtf`), `d = −n·a`.
   - Add the outer product of `(n,d)`, stored as the upper triangle `[00,01,02,03,11,12,13,22,23,33]` (`dtypes.cuh:213-237`).
   - Quadrics are **not** carried across steps.
4. **Edge cost**, for edge `(e0=min, e1=max)` (`:158-225`):
   ```
   w0 = 0.5; if bnd(e0)&&!bnd(e1): w0=1; elif !bnd(e0)&&bnd(e1): w0=0
   v  = w0*p0 + (1−w0)*p1                  # midpoint, never the QEM optimum
   cost = (Q_e0+Q_e1).evaluate(v)          # x^T Q x with x=(v,1); evaluate() order in dtypes.cuh:242-268
        + λ_len * |p1−p0|²
   skinny = 0; n = 0
   for each face t around e0 (then around e1), skipping faces containing the other endpoint:
       old = cross(b−a, c−a) ; new = same with the moved vertex replaced by v
       if old·new < 0 → cost = +∞ (stop)
       s = 4√3·(0.5|new|) / max(|nc−nb|²+|nb−na|²+|nc−na|², 1e-12) ; skinny += 1 − clamp(s,0,1); n++
   cost += λ_skinny * (n>0 ? skinny/n : 0) * |p1−p0|²
   ```
5. **Propagate** (`:269-320`):
   - `key(e) = (u64(f32_bits(cost)) << 32) | e`.
   - For every face around e0 or e1: `face_min[f] = min(face_min[f], key(e))`. This is a 64-bit atomic min; the initial value is `u64::MAX`.
   - Costs are ≥ 0, or +∞, so comparing raw bits as unsigned integers is order-preserving.
6. **Collapse** (`:341-408`). Edge `e` collapses iff `cost <= thresh` **and** `face_min[f] == key(e)` for every face around e0 and e1. These collapses form an independent set. For each:
   - set `p[e0] = v`;
   - mark e1 deleted;
   - delete faces containing both e0 and e1;
   - in faces around e1, replace e1 by e0. Winding is preserved because only the index is replaced.
7. **Compaction** (`:449-528`). Use an exclusive scan over the keep flags for vertices and faces. Order is preserved. Faces are remapped.

There is no duplicate-face, degenerate or manifold cleanup in the remesh branch (`postprocess.py:184-187`).

### 3.5 UV unwrap (`postprocess.py:201-216`, `CuMesh/cumesh/cumesh.py:408-480`)

**(a) Degenerate faces.** `remove_degenerate_faces(abs=1e-24, rel=1e-12)` (`clean_up.cu:331-384`):
- Drop a face if it has a repeated index, or if `area < min(rel·maxEdgeLen², abs)`. Effectively this is only exact-zero area.
- Then remove unreferenced vertices (order-preserving scan, `:143-197`).
- Call the resulting mesh **S**: `S.v [Vs,3]`, `S.f [Fs,3]`.

**(b) GPU chart clustering** (`CuMesh/src/atlas.cu:1071-1210`). Parameters: `cone_thresh = π/2`, `refine_iterations = 0`, `global_iterations = 1`, `smooth = 1`, `area_penalty_weight = 0.1`, `perimeter_area_ratio_weight = 1e-4` (defaults, `cumesh.py:361-369`).
- **Face normals:** `normalize(cross(v1−v0, v2−v0))` (`geometry.cu:40-57`). **Face areas:** `0.5|cross|` (`:10-23`).
- **Face adjacency:** manifold edges only, i.e. edges with exactly 2 faces (`connectivity.cu:643-724`). Edges shared by 3+ faces never connect charts.
- Start with `chart_id[f] = f`, `C = F`. Then repeat until no collapse happens:
  1. **Chart graph** (`atlas.cu:280-423`):
     - For every adjacent face pair in different charts, key = `(min_c<<32)|max_c` and length = shared-edge length.
     - Sort by key, reduce-by-key (sum lengths), and drop the `UINT64_MAX` "same chart" key.
     - `chart_perim[c]` = sum of the lengths of its inter-chart edges.
     - Per-chart edge CSR.
  2. **Normal cones** (`:486-678`):
     - `axis = normalize(Σ face normals)`; if the norm is 0, leave it unnormalized.
     - `half = max_f acos(clamp(axis·n_f))`.
     - `area = Σ face areas`.
  3. **Edge cost** (`:155-195`):
     - `θ = acos(clamp(a0·a1))`; `lo = min(−h0, θ−h1)`; `hi = max(h0, θ+h1)`.
     - `cost = (hi−lo)/2 + 0.1·(A0+A1) + 1e-4·(P0+P1−2·len)²/(A0+A1)`.
  4. **Per-chart minimum** (`:198-222`): the chart's minimum-cost incident edge, ties broken by the smaller edge index. Key `(f32bits<<32)|eid`.
  5. **Collapse** (`:225-277`):
     - Edge `(c0<c1)` collapses iff `cost <= π/2` and neither chart's minimum key is smaller than this edge's key.
     - Set `chart_map[c1] = c0`. The cone update in the kernel is discarded, because cones are recomputed next pass.
  6. If nothing collapsed, stop.
  7. Otherwise renumber `chart_map` with `compress_ids` (dense ids in ascending order of root id) and apply it to the faces.
- **Refine:** skipped (`refine_iterations = 0`).
- **`reassign_chart_ids`** (`:843-887`): split each chart into its manifold-connected components (union-find over manifold adjacency within the same chart), then `compress_ids`. The final chart id order is ascending by the minimum face index in each component.
- **`construct_chart_mesh`** (`:954-1068`):
  - Sort faces by `(chart_id, face_idx)` (stable radix sort).
  - Per chart, chart vertices = unique `(chart, vertex)` pairs in ascending order: `chart_vmap` gives global vertex ids, `chart_vertex_offset` the per-chart ranges.
  - Chart faces use new global ids; subtract `chart_vertex_offset[i]` for local ids (`cumesh.py:454`).

> Our port replaces step (c) with its own flattening and packing (`uv/flatten.rs`, `uv/pack.rs`):
> fewer charts, more texels in use, no C++. Compare with `examples/uv_quality.rs`.

**(c) xatlas per chart** (`cumesh.py:451-474`, binding `CuMesh/third_party/xatlas/binding.cpp`):
- xatlas is **vendored upstream xatlas (jpcy, 2020 API) with the namespace renamed to `cumesh_xatlas`**: `third_party/xatlas/xatlas.cpp`, 10043 lines, MIT.
- Each CuMesh chart `i` is added as a **separate xatlas mesh**, with positions `S.v[chart_vmap_i]` and local faces. No normals or UVs are given.
- `ComputeCharts` with the wrapper defaults (`CuMesh/cumesh/xatlas.py:55-99`): `max_chart_area=0, max_boundary_length=0, normal_deviation_weight=2, roundness_weight=0.01, straightness_weight=6, normal_seam_weight=4, texture_seam_weight=0.5, max_cost=2, max_iterations=1, use_input_mesh_uvs=False, fix_winding=False`.
- `PackCharts` defaults (`:104-145`): `max_chart_size=0, padding=0, texels_per_unit=0, resolution=0, bilinear=True, block_align=False, brute_force=False, rotate_charts=True, rotate_charts_to_axis=True`. With resolution and texels-per-unit both 0, xatlas estimates the scale for an atlas of about **1024×1024**. Gutters are therefore about 1 texel at 1024, i.e. about 4 texels at 4096.
- Output per mesh `i` (`binding.cpp:~110-140`):
  - `xref` (`vmap`);
  - faces;
  - `uv = (v.uv[0]/atlas.width, v.uv[1]/atlas.height)`, normalized separately per axis, so the atlas may be non-square.
- Gather, in chart order `i = 0..C−1`:
  - `vmaps += chart_vmap_i[xref]` (global S vertex ids);
  - `faces += x_faces + running_vertex_count`;
  - `uvs += x_uvs`.
- Final outputs: `out_vertices = S.v[vmaps]`, `out_faces`, `out_uvs [Vo,2]` in `[0,1]`, `out_vmaps`.

### 3.6 Vertex normals (`postprocess.py:215-216`, `CuMesh/src/geometry.cu:74-131`)
These are computed on **S** (unsplit) and gathered through `out_vmaps`, so normals are continuous across UV seams.
```
n_v = Σ_{faces f ∋ v} cross(p1−p0, p2−p0)     (area-weighted, unnormalized sum)
n_v = n_v * rsqrt(|n_v|²); if isnan(n_v.x): n_v = cross of the FIRST incident face (unnormalized!)
```
trimesh re-unitizes normals on export (§3.12).

### 3.7 UV-space rasterization (`postprocess.py:229-246`, nvdiffrast)
```
clip = (u*2−1, v*2−1, 0, 1) per out_vertex
rast[4096,4096,4] = 0
for chunk start s in 0, 100000, ...:
    r = dr.rasterize(ctx, clip, out_faces[s:s+100000], [4096,4096])   # r[...,3] = local_tri+1 (0 = empty)
    covered = r[...,3] > 0;  r[...,3] += s
    rast = where(covered, r, rast)                 # later chunks overwrite earlier ones
mask = rast[...,3] > 0 ;  face(pixel) = rast[...,3] − 1 ;  (rast[...,0], rast[...,1]) = barycentrics (b1, b2), b0 = 1−b1−b2
```
- Pixel `(row r, col c)` is sampled at its centre: `u = (c+0.5)/4096`, `v = (r+0.5)/4096`.
- **Row 0 is `v ≈ 0`** (OpenGL clip convention, y = −1 at row 0). Images are stored with no flip.
- Coverage follows nvdiffrast's CUDA rasterizer (cudaraster-derived, pixel-centre sampling, top-left-style tie rule). Exact edge-tie behaviour is irrelevant after inpainting.
- All `z = 0`. xatlas charts do not overlap, so depth ordering does not matter.

### 3.8 Texel position and reprojection onto O (`postprocess.py:249-256`)
```
pos(pixel) = b0*P[f.0] + b1*P[f.1] + b2*P[f.2]      # P = out_vertices; dr.interpolate (w=1 → linear)
(_, fid, uvw) = BVH_O.unsigned_distance(pos[mask])  # closest point on the ORIGINAL filled mesh O (§3.1)
q = Σ_k uvw_k * O.v[O.f[fid][k]]
```
This corrects for remesh/simplification drift: the colour is taken where O actually is. For DC's inner shell, the closest point is the same surface seen from inside, so it gets the same colour.

### 3.9 Attribute sampling: `flex_gemm.ops.grid_sample.grid_sample_3d(mode='trilinear')`
Sources: `postprocess.py:259-266`, `FlexGEMM/flex_gemm/ops/grid_sample/grid_sample.py:76-123`, kernel `FlexGEMM/flex_gemm/kernels/cuda/grid_sample/grid_sample.cu:149-201`, weighted sum `kernels/triton/grid_sample/indice_weighed_sum_fwd.py:53-54`.
```
g = (q − aabb_min) / voxel_size              # grid units; voxel i centre at i+0.5;  shape (W,H,D) = (G,G,G)
base = floor(g − 0.5)                         # per axis, int
for i in 0..8: x = base + (i&1, (i>>1)&1, (i>>2)&1)
    if 0<=x<G (all axes) and voxel x exists in sparse coords:
        w_i = (1−|g.x−x.x−0.5|)·(1−|g.y−x.y−0.5|)·(1−|g.z−x.z−0.5|) ; idx_i = row of voxel x
    else w_i = 0, idx_i = MISSING
w_i /= max(Σw, 1e-12)                         # renormalize over present corners
attr = Σ_{present} w_i * attrs[idx_i]         # all 6 channels; result is 0 if no corner present
attrs_tex[pixel] = attr (only where mask), else 0
```

### 3.10 Quantization and seam inpainting (`postprocess.py:278-292`)
```
base_color = uint8( clip(attrs[...,0:3]*255, 0, 255) )   # numpy astype → truncation toward 0 (NOT rounding)
metallic   = uint8( clip(attrs[...,3:4]*255, 0, 255) )
roughness  = uint8( clip(attrs[...,4:5]*255, 0, 255) )
alpha      = uint8( clip(attrs[...,5:6]*255, 0, 255) )
unknown = ~mask   (uint8 mask, every uncovered texel, i.e. the whole background, not just a gutter band)
base_color = cv2.inpaint(base_color, unknown, radius=3, cv2.INPAINT_TELEA)   # 3-channel jointly
metallic   = cv2.inpaint(metallic,   unknown, radius=1, TELEA)
roughness  = cv2.inpaint(roughness,  unknown, radius=1, TELEA)
alpha      = cv2.inpaint(alpha,      unknown, radius=1, TELEA)
```
**Telea** (OpenCV `photo/src/inpaint.cpp`) is a fast-marching method:
- Process unknown pixels in increasing arrival time `T` (narrow-band min-heap).
- Each pixel = weighted average over known pixels within `radius`. The weights are direction × distance-level × geometric-distance factors, plus a gradient term.
- Results are written with `saturate_cast<uchar>`.

The FMM order depends only on the mask, so one traversal can serve all four calls with their two radii.

### 3.11 PBR material (`postprocess.py:296-304`)

| glTF field | Content |
|---|---|
| `baseColorTexture` | RGBA8 image `concat(base_color, alpha)`. Alpha is stored but `alphaMode = "OPAQUE"`, so viewers ignore it |
| `baseColorFactor` | `[1,1,1,1]` (trimesh converts uint8 255 → 1.0) |
| `metallicRoughnessTexture` | RGB8 `(R=0, G=roughness, B=metallic)` |
| `metallicFactor` / `roughnessFactor` | `1.0` / `1.0` |
| `doubleSided` | `false` when `remesh=True` (`True if not remesh else False`) |

The values are written as decoded: no gamma conversion, so the base colour is used as-is as sRGB texture data.

### 3.12 Coordinate conversion and GLB writing (`postprocess.py:307-323`, trimesh `exchange/gltf/__init__.py`)
```
vertices: (x, y, z) → (x, z, −y)      # numpy tuple swap is correct: RHS −v[:,1] is materialized first
normals : (x, y, z) → (x, z, −y)
uv      : v → 1 − v                    # to_glb flip …
trimesh.Trimesh(vertices, faces, vertex_normals, process=False, visual=TextureVisuals(uv, material))
```
Then `glb.export("sample.glb", extension_webp=True)`, in trimesh:
- **UV flip again:** `uv[:,1] = 1 − uv[:,1]` (`gltf/__init__.py:946-948`). The net glTF `TEXCOORD_0 = (u, v)` is exactly the unwrap UV, and image row `r` ↔ `v ∈ [r/4096, (r+1)/4096)`. This is consistent with §3.7 (glTF UV origin is the top-left = row 0). **A Rust writer should write raw `(u,v)` and the raster image unflipped.**
- **Rotation:** `(x,y,z)→(x,z,−y)` is a proper rotation (det +1), so face winding (CCW = front in glTF) is unchanged. DC faces stay outward-facing.
- **`NORMAL`:** included because `vertex_normals` is cached, and unitized (`:963-987`).
- **`TEXCOORD_0`:** f32 VEC2.
- **`POSITION`:** f32. Indices are uint32 (trimesh picks the component type).
- **Images** (`:2099-2145`): with `extension_webp=True`, both images are encoded by PIL as **WEBP with PIL defaults = lossy, quality 80** (alpha channel lossless by default). They are written as `mimeType "image/webp"`. Textures are `{"extensions":{"EXT_texture_webp":{"source":i}}}` with **no `source` fallback**, and `EXT_texture_webp` goes in both `extensionsUsed` and `extensionsRequired` (`:766-768, 2247-2253`).
  - Without the flag, images are PNG.
  - For maximum compatibility, a Rust port should default to PNG and treat WebP q80 as the parity option.
- **Material:** `{"pbrMetallicRoughness": {baseColorTexture:{index}, baseColorFactor, metallicFactor, roughnessFactor, metallicRoughnessTexture:{index}}, alphaMode:"OPAQUE", doubleSided:false}` (`:2148-2271`).
- Single mesh, single primitive, single node, identity transform.

### 3.13 `remesh=False` branch (not used by example.py; for completeness)
`postprocess.py:134-162`:
1. `simplify(3T)`
2. `remove_duplicate_faces` (sorted-triple key, keep first, `clean_up.cu:249-328`)
3. `repair_non_manifold_edges` (split vertices across edges with more than 2 faces, `:787-876`)
4. `remove_small_connected_components(1e-5)` (manifold adjacency, `:945-1072`)
5. `fill_holes`
6. `simplify(T)`
7. the same four cleanups again
8. `unify_face_orientations` (`:1075-1252`)

In this branch `doubleSided=true`. trellis2mlx `trellmlx/source_mtlmesh.py:719-986` transcribes it exactly.

---

## 4. What the macOS ports replaced, and which choices kept quality

### 4.1 trellis-mac (`reference/trellis-mac`)

| Step | Replacement | Quality notes |
|---|---|---|
| FDG → mesh | `backends/mesh_extract.py:23-146`, a Python dict instead of the CUDA hash | Same tables and split rule; topology identical. Very slow loop for millions of voxels |
| `Mesh.fill_holes` | **skipped**: the mtlmesh port segfaulted on decoder-sized meshes (`README.md:150`) | Small holes remain |
| to_glb main path | Pedro Naugusto's Metal stack: `mtlmesh` (CuMesh port), `mtlbvh`, `mtldiffrast`, `mtlgemm` (FlexGEMM port), and the `trellis2-apple/o-voxel` fork (`setup.sh:40-44, 101-112`) | Calls `to_glb` with **`remesh=False`** (default) and `decimation_target=200000` (`generate.py:224-235`). It pre-simplifies to 200K faces with `fast_simplification` because the Metal BVH is unstable above ~800K faces (`generate.py:206-221`) |
| grid_sample fallback | dense `torch.nn.functional.grid_sample` with `align_corners=True`, `grid/(W−1)` (`generate.py:172-194`) | Wrong convention (half-voxel shift vs §3.9) and a dense G³ volume; the README itself notes "ring artifacts" (`README.md:146, 157`) |
| KDTree fallback baker | `backends/texture_baker.py`: python `xatlas.parametrize` on the whole mesh; a numpy rasterizer with `uv*(T−1)` and no pixel-centre offset; IDW over the k=8 nearest voxels within 2 voxels instead of trilinear; 8-step box-filter dilation instead of Telea; **applies a gamma of 1/2.2** (`:222`), which the original does not; no axis swap, no normals, no V pre-flip before trimesh's flip | Several deviations. Do **not** use it as a reference |

### 4.2 trellis2mlx (`reference/trellis2mlx`): three finishing routes

**Route A, default (`generate.py`).** In order:
- FDG in numpy, bit-exact (`trellmlx/mesh_extract.py:71-179`), with optional Turing-exact sigmoid.
- Local cleanup (`trellmlx/mesh_cleanup.py`): hole fill = centroid fan, same `(max,min,c)` winding, but `<=` instead of `<`; and **components are filtered before non-manifold splitting**, which deliberately deviates from CuMesh.
- `fast_simplification` (Fast-Quadric) instead of CuMesh QEM.
- `trimesh.repair.fix_normals`.
- python **xatlas on the whole mesh with `max_iterations=0`** (`trellmlx/texture_bake.py:17-52`).
- MLX barycentric UV rasterizer with ε=1e-4 inflated edges (`:545-724`).
- **No BVH reprojection** (samples the simplified surface, `:1084-1093`).
- Trilinear sampler identical to FlexGEMM, except a nearest-voxel fallback where FlexGEMM returns 0 (`:909-1001`).
- `cv2.inpaint` TELEA with the same radii.
- Same axis swap and V flip, but normals from trimesh on the UV-split mesh and `doubleSided=True` (`generate.py:3829-3864`).

**Route B, `--reference-cleanup` / `--qem-backend source-native`.**
- An exact transcription of `to_glb(remesh=False)` on mtlmesh (`trellmlx/source_mtlmesh.py:719-986`).
- A local port of CuMesh QEM (`trellmlx/simplify_qem_metal.py`, Metal kernels for costs, CPU for collapse).
- Deterministic adjacency sorting before each step (`trellmlx/canonical_cumesh.py`). Turing exactness additionally needs an `rsqrt` LUT (`generate.py:1041-1063`).

**Route C, original remesh on Metal** (`trellmlx/source_metal_remesh.py`, `docs/original-metal-remeshing.md`):
- Same stage order as §3: fill → BVH → narrow-band DC → simplify → CuMesh uv_unwrap → vmapped normals → mtldiffrast → BVH reprojection → FlexGEMM sample → TELEA → export.
- Uses `project_back=0.9` in its docs example (`docs/original-metal-remeshing.md:22-28`), not 0.

**Findings in the docs:**
- **xatlas speed (`docs/uv-unwrap.md:16-53`).** `max_iterations=1` on a single big mesh is pathological on voxel-boxy topology: 343 s and up to more than 90 min at ~200K faces, versus 6–19 s with `iter=0`. Coverage cost is about 0.6% (56.65% vs 57.24% at 50K). CuMesh avoids the problem a different way: it pre-clusters into many small charts and runs xatlas per chart, so `iter=1` is cheap. **Keep the CuMesh structure** rather than one big xatlas call.
- **Rejected UV methods (`:58-67`).** Cube projection ("shattered textures") and custom LSCM plus shelf packing (39.7% coverage vs 60.9%, visible seams) were both rejected.
- **BVH (`docs/original-metal-remeshing.md:51-72`).** mtlbvh with a **24-entry traversal stack silently missed more than 4.6M closest-point queries**; 64 entries fixed it. The backend can also return a zero-distance sentinel with an invalid face. Use an unbounded or ≥64 stack and validate.
- **Cleanup order (`docs/validation.md:122-152`).** CuMesh's split-then-filter deletes thin attached sheets (fur, beard): 17K–207K faces lost per asset. Filtering first preserves them. This matters only for the `remesh=False` branch. In the remesh branch DC thickens sheets into closed shells, so it is moot.
- **Simplifier objective (`docs/cross-runtime-causal-forensics.md:90-103`).** Five simplifiers kept 92.4% of the same faces. Loss of hair detail is driven by the error objective, not by arithmetic.
- **Memory (`docs/validation.md:249`).** Expect a large peak at G ≥ 768 (63.8 GiB footprint seen).

**Which choices preserved quality relative to the CUDA original:**
- identical FDG extraction;
- the FlexGEMM-identical trilinear convention;
- Telea inpainting with the same radii;
- the same channel packing and axis/UV conventions;
- route C's BVH reprojection and vmapped normals.

**Which lost quality:**
- no reprojection (route A);
- normals on the UV-split mesh (seams);
- no DC remesh (inconsistent winding left in, hence `doubleSided`);
- a different simplifier;
- trellis-mac's gamma, IDW sampling and the dense `align_corners=True` sampler.

---

## 5. Recommended native Rust implementation

### 5.1 Crates

| Need | Recommendation |
|---|---|
| Parallel CPU | `rayon` 1.12 |
| Metal | `objc2-metal` 0.3 (maintained) or `metal` 0.33 |
| xatlas | **Vendor `CuMesh/third_party/xatlas/xatlas.{cpp,h}`** (the exact version the original uses), build with the `cc` crate, plus a ~60-line C shim for `Create / AddMesh / ComputeCharts / PackCharts / read meshes`. `xatlas-rs` 0.1.3 is from 2019 (pre-2020 API) and should not be used |
| BVH / closest point | Own SAH BVH with a Metal traversal kernel (§5.3). CPU fallback: `bvh` 0.13 for build plus a hand-written closest-point-on-triangle traversal, or `parry3d` 0.31 `TriMesh::project_point` (slower, fine for validation) |
| Simplification | **Port CuMesh `simplify_step` exactly** (§3.4): ~300 lines, embarrassingly parallel. `meshopt` 0.7 (`simplify`) is a fallback only; it keeps vertices on existing positions with a different error metric and changes appearance (cf. trellis2mlx forensics) |
| Images | `image` 0.25 for PNG. For WebP parity: `webp` 0.3 (libwebp; lossy q80). `image`'s own WebP encoder is lossless-only |
| Inpainting | Port OpenCV Telea (`modules/photo/src/inpaint.cpp`, Apache-2.0) to Rust, ~300 lines. Avoid `opencv` 0.102 bindings (a heavy system dependency); keep it as a test oracle only |
| glTF | Write GLB by hand (JSON via `serde_json` plus the binary chunk, 4-byte alignment), or `gltf-json` 1.4 for the typed schema. `gltf` 1.4 is mainly a loader |
| Hash maps | `std::collections::HashMap` / `hashbrown` with `u64` keys; or sorted `Vec<u64>` plus `binary_search` (cache-friendly and deterministic) |

### 5.2 Per-step plan, in pipeline order

| # | Step | Where | Notes |
|---|---|---|---|
| 1 | FDG decode (sigmoid/softplus/threshold) + quads | CPU rayon, or Metal for the sigmoid if the decoder already runs on Metal | O(N), under 1 s for millions of voxels. Keep voxel-major/axis-minor order |
| 2 | fill_holes (§2.1) | CPU | Sorted edges via `par_sort_unstable` on u64 keys, union-find, deterministic. Reproduce the strict `<`, midpoint-mean centre and `(max,min,c)` fan winding |
| 3 | BVH build on O | CPU (rayon binned SAH) | O has several million triangles at G=1024. Flat node array uploaded to Metal |
| 4 | UDF queries (coarse-to-fine band + corner values) | **Metal** | Largest query volume: tens of millions of points. One thread per point, stack ≥ 64. Return `(dist, face, bary)` |
| 5 | DC vertices + quads + split | Metal or rayon | Corner-value hash = sorted keys plus binary search, or a GPU open-addressing table. Reproduce the §3.3 step 6 split rule literally |
| 6 | QEM simplify loop | **Metal** (costs, propagation, collapse flags) + scans | Per step: CSR build (sort by face id), quadric/cost kernel, `atomic_min` on `ulong` keys (MSL 64-bit atomic min/max is available on Apple9+ GPUs, e.g. M3/M4/M5; otherwise two-phase 32-bit), collapse kernel, prefix-scan compaction. ~20–40 steps. Starting from ~several million DC faces to 1M, this is the main CPU-time hotspot otherwise |
| 7 | Degenerate removal + chart clustering | CPU rayon (or Metal) | Iterative graph contraction with sort + reduce-by-key. Each pass is O(E log E); passes shrink quickly |
| 8 | xatlas per chart + pack | CPU (C++; xatlas uses its own thread pool) | Charts are small; packing an atlas of ~1M faces takes seconds to tens of seconds |
| 9 | Vertex normals on S, gather via vmap | CPU rayon | Include the NaN → first-face fallback |
| 10 | UV raster to 4096² | **Metal render pipeline** (hardware rasterizer): vertex position = `(u*2−1, v*2−1, 0, 1)`; fragment outputs `primitive_id+1` (`R32Uint`) and barycentrics (`[[barycentric_coord]]`, `RG32Float`) | Matches nvdiffrast's pixel-centre sampling. **Mind the Metal viewport y-flip**: Metal NDC y=+1 is framebuffer row 0, so either render with `-(v*2−1)` or read rows reversed, so that row 0 ↔ v≈0 as in §3.7. No chunking needed |
| 11 | Texel position → BVH closest point on O → trilinear sample | **Metal** (same BVH kernel as step 4, then a sampling kernel) | Up to ~16.7M texels × ~50% coverage |
| 12 | uint8 quantize (truncate) + Telea ×4 | CPU | One FMM ordering shared by all channels. Expect seconds at 4096² |
| 13 | GLB write | CPU | §3.12 layout; PNG by default, WebP q80 for parity |

### 5.3 Metal kernel design notes
- **Closest-point BVH traversal:**
  - Stack-based, ≥64 entries (trellis2mlx found that 24 misses queries).
  - Prune nodes by `box_dist² >= best²`. Visit the nearer child first.
  - Use exact Ericson point-triangle math in f32.
  - Validate by checking that every vertex of O queries back at distance ≤ 1e-6 (`trellis2mlx/trellmlx/source_metal_remesh.py:68-124`).
- **GPU hash.** For FDG / DC / grid_sample neighbour lookups, use open addressing with Murmur3 finalizer `k % cap` and linear probing at 2× capacity (`o-voxel/src/hash/hash.cuh`). A sorted u64 key array plus binary search in Metal is a simpler alternative with deterministic results.
- **Determinism.** Every GPU atomic used for **lists** (CSR fills) must be followed by a per-segment sort, or built from sorted pairs. Min-key atomics are order-independent by construction.

### 5.4 Validation checklist (against a CUDA reference run with saved intermediates)
1. FDG: identical face count and identical face index arrays, given the same decoder features.
2. fill_holes: the same number of loops filled; new vertices bit-close.
3. DC: identical active-voxel set (sensitive to BVH distance precision near the `0.87·cell` threshold, so allow tiny differences), and quads split along q0–q2.
4. Simplify: face count within a few faces of the target; Hausdorff distance to the CUDA result ≪ 1 voxel.
5. UV: chart counts similar; no overlapping UV triangles (rasterize and count multi-hit pixels).
6. Bake: per-texel colour error small where both are covered. Inpainted background is irrelevant for rendering but should look the same.
7. GLB: passes the Khronos glTF-Validator. The model renders upright in a Y-up viewer (TRELLIS Z-up converted), and front faces are outward with `doubleSided=false`. Count shells to confirm the DC inner shell is present or absent as intended (§3.3).
