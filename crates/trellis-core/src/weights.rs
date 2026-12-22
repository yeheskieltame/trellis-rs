//! Safetensors checkpoint access with prefix scoping.

use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use anyhow::{anyhow, Context};
use mlx_rs::{Array, Dtype};

use crate::Result;

/// A loaded checkpoint. Cloning is cheap: the arrays are shared.
#[derive(Clone)]
pub struct Weights {
    map: Rc<HashMap<String, Array>>,
    prefix: String,
}

impl Weights {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let map = Array::load_safetensors(path).with_context(|| format!("loading {}", path.display()))?;
        Ok(Self { map: Rc::new(map), prefix: String::new() })
    }

    /// A safetensors file in memory. Only float32 tensors.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct Entry {
            dtype: String,
            shape: Vec<i32>,
            data_offsets: [usize; 2],
        }
        let (len, rest) = bytes.split_at_checked(8).context("truncated safetensors")?;
        let (head, data) = rest.split_at_checked(u64::from_le_bytes(len.try_into()?) as usize).context("truncated safetensors")?;
        let entries: HashMap<String, serde_json::Value> = serde_json::from_slice(head)?;
        let mut map = HashMap::new();
        for (name, e) in entries.into_iter().filter(|(k, _)| k != "__metadata__") {
            let e: Entry = serde_json::from_value(e)?;
            anyhow::ensure!(e.dtype == "F32", "{name} is {}, not F32", e.dtype);
            let raw = data.get(e.data_offsets[0]..e.data_offsets[1]).context("truncated safetensors")?;
            let v: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            map.insert(name, Array::from_slice(&v, &e.shape));
        }
        Ok(Self::from_map(map))
    }

    pub fn from_map(map: HashMap<String, Array>) -> Self {
        Self { map: Rc::new(map), prefix: String::new() }
    }

    /// A view where every key is looked up under `prefix.`.
    pub fn sub(&self, prefix: impl AsRef<str>) -> Self {
        let p = prefix.as_ref();
        let prefix = if self.prefix.is_empty() { p.to_string() } else { format!("{}.{p}", self.prefix) };
        Self { map: self.map.clone(), prefix }
    }

    fn full(&self, key: &str) -> String {
        if self.prefix.is_empty() {
            key.to_string()
        } else {
            format!("{}.{key}", self.prefix)
        }
    }

    pub fn contains(&self, key: &str) -> bool {
        self.map.contains_key(&self.full(key))
    }

    pub fn get(&self, key: &str) -> Result<Array> {
        let k = self.full(key);
        self.map.get(&k).cloned().ok_or_else(|| anyhow!("missing weight `{k}`"))
    }

    /// The weight cast to `dtype` (no copy when it already matches).
    pub fn get_as(&self, key: &str, dtype: Dtype) -> Result<Array> {
        let a = self.get(key)?;
        Ok(if a.dtype() == dtype { a } else { a.as_dtype(dtype)? })
    }

    pub fn opt_as(&self, key: &str, dtype: Dtype) -> Result<Option<Array>> {
        if self.contains(key) {
            self.get_as(key, dtype).map(Some)
        } else {
            Ok(None)
        }
    }

    pub fn keys(&self) -> Vec<String> {
        let mut k: Vec<String> =
            self.map.keys().filter(|k| self.prefix.is_empty() || k.starts_with(&format!("{}.", self.prefix))).cloned().collect();
        k.sort();
        k
    }
}
