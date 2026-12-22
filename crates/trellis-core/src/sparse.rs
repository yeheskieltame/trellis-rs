//! Sparse voxel tensors (batch size one).
//!
//! Coordinates live on the CPU (they drive topology decisions), features on the
//! GPU. Every tensor sharing a coordinate set shares one [`Layout`], which caches
//! the 3x3x3 neighbour table used by the sparse convolutions.

use std::cell::OnceCell;
use std::rc::Rc;

use mlx_rs::Array;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::Result;

/// Per-stage wall-clock profile of the decoders (`TRELLIS_DECODER_PROFILE=1`).
/// Profiling evaluates after every stage, so it serialises CPU and GPU work.
pub mod profile {
    use std::cell::RefCell;
    use std::time::Instant;

    pub fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("TRELLIS_DECODER_PROFILE").is_some())
    }

    thread_local! {
        static TABLE: RefCell<Vec<(String, f64, usize)>> = const { RefCell::new(Vec::new()) };
    }

    /// A stage result whose last array is evaluated before the clock stops.
    pub trait Output {
        fn array(&self) -> &mlx_rs::Array;
    }
    impl Output for mlx_rs::Array {
        fn array(&self) -> &mlx_rs::Array {
            self
        }
    }
    impl<A> Output for (A, mlx_rs::Array) {
        fn array(&self) -> &mlx_rs::Array {
            &self.1
        }
    }

    /// Runs `f`; when profiling, evaluates its result and adds the time to `label`.
    pub fn time<T: Output>(label: impl FnOnce() -> String, f: impl FnOnce() -> crate::Result<T>) -> crate::Result<T> {
        if !enabled() {
            return f();
        }
        let t = Instant::now();
        let r = f()?;
        r.array().eval()?;
        add(&label(), t.elapsed().as_secs_f64());
        Ok(r)
    }

    pub fn add(label: &str, secs: f64) {
        TABLE.with(|t| {
            let mut t = t.borrow_mut();
            match t.iter_mut().find(|e| e.0 == label) {
                Some(e) => {
                    e.1 += secs;
                    e.2 += 1;
                }
                None => t.push((label.to_string(), secs, 1)),
            }
        });
    }

    /// Returns and clears the accumulated `(label, seconds, calls)` rows.
    pub fn take() -> Vec<(String, f64, usize)> {
        TABLE.with(|t| std::mem::take(&mut *t.borrow_mut()))
    }
}

pub struct Layout {
    pub coords: Vec<[i32; 3]>,
    /// Edge length of the voxel grid at this level.
    pub res: i32,
    neighbors: OnceCell<Array>,
}

impl Layout {
    pub fn new(coords: Vec<[i32; 3]>, res: i32) -> Rc<Self> {
        Rc::new(Self { coords, res, neighbors: OnceCell::new() })
    }

    pub fn len(&self) -> usize {
        self.coords.len()
    }

    pub fn is_empty(&self) -> bool {
        self.coords.is_empty()
    }

    /// `[N, 27]` int32 neighbour indices for a 3x3x3 submanifold kernel; a missing
    /// neighbour points at row `N` (a zero row appended by the convolution).
    /// Kernel slot `k = 9 * d0 + 3 * d1 + d2` looks at `coord + (d0 - 1, d1 - 1, d2 - 1)`.
    pub fn neighbors(&self) -> &Array {
        self.neighbors.get_or_init(|| {
            let t = std::time::Instant::now();
            let a = self.build_neighbors();
            if profile::enabled() {
                a.eval().unwrap();
                profile::add(&format!("neighbour table r{}", self.res), t.elapsed().as_secs_f64());
            }
            a
        })
    }

    fn build_neighbors(&self) -> Array {
        {
            let n = self.coords.len();
            let r = self.res as u64 + 2;
            let key = |c: [i32; 3]| ((c[0] + 1) as u64 * r + (c[1] + 1) as u64) * r + (c[2] + 1) as u64;
            let mut map: FxHashMap<u64, u32> = FxHashMap::with_capacity_and_hasher(n * 2, Default::default());
            for (i, c) in self.coords.iter().enumerate() {
                map.insert(key(*c), i as u32);
            }
            let mut table = vec![n as i32; n * 27];
            let coords = &self.coords;
            table.par_chunks_mut(27).zip(coords.par_iter()).for_each(|(row, c)| {
                for d0 in 0..3 {
                    for d1 in 0..3 {
                        for d2 in 0..3 {
                            let nc = [c[0] + d0 - 1, c[1] + d1 - 1, c[2] + d2 - 1];
                            if let Some(&j) = map.get(&key(nc)) {
                                row[(9 * d0 + 3 * d1 + d2) as usize] = j as i32;
                            }
                        }
                    }
                }
            });
            Array::from_slice(&table, &[n as i32, 27])
        }
    }
}

#[derive(Clone)]
pub struct SparseTensor {
    pub layout: Rc<Layout>,
    /// `[N, C]`.
    pub feats: Array,
}

impl SparseTensor {
    pub fn new(layout: Rc<Layout>, feats: Array) -> Self {
        Self { layout, feats }
    }

    pub fn replace(&self, feats: Array) -> Self {
        Self { layout: self.layout.clone(), feats }
    }

    pub fn len(&self) -> usize {
        self.layout.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }
}

/// Which of the 8 children of each voxel exist after a 2x subdivision.
#[derive(Clone)]
pub struct Subdivision {
    /// One byte per parent voxel; bit `s` set means child `s` exists.
    pub mask: Vec<u8>,
}

impl Subdivision {
    /// From `[N, 8]` logits: a child exists where its logit is positive.
    pub fn from_logits(logits: &Array) -> Result<Self> {
        let pos = logits.gt(Array::from_f32(0.0).as_dtype(logits.dtype())?)?.as_dtype(mlx_rs::Dtype::Uint8)?;
        pos.eval()?;
        let flags: &[u8] = pos.as_slice();
        let mask = flags
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| c.iter().enumerate().fold(0u8, |m, (s, &f)| if f != 0 { m | (1 << s) } else { m }))
            .collect();
        Ok(Self { mask })
    }
}

/// The child layout and gather indices of `SparseChannel2Spatial(2)`.
///
/// Children are emitted parent by parent in increasing sub-index `s`; child `s`
/// of parent `c` sits at `2c + (s & 1, (s >> 1) & 1, (s >> 2) & 1)`. The gather
/// index into the `[N * 8, C / 8]` view of the parent features is `8 * parent + s`.
pub fn channel_to_spatial(parent: &Layout, sub: &Subdivision) -> (Rc<Layout>, Array) {
    let total: usize = sub.mask.iter().map(|m| m.count_ones() as usize).sum();
    let mut coords = Vec::with_capacity(total);
    let mut idx = Vec::with_capacity(total);
    for (p, (c, &m)) in parent.coords.iter().zip(&sub.mask).enumerate() {
        for s in 0..8 {
            if m & (1 << s) != 0 {
                coords.push([2 * c[0] + (s & 1), 2 * c[1] + ((s >> 1) & 1), 2 * c[2] + ((s >> 2) & 1)]);
                idx.push((8 * p) as i32 + s);
            }
        }
    }
    let n = idx.len() as i32;
    (Layout::new(coords, parent.res * 2), Array::from_slice(&idx, &[n]))
}
