//! Rigging: a skeleton placed by shape, skin weights measured through the body, and a skinned GLB.

pub mod motion;
pub mod play;
pub mod skeleton;
pub mod skin;
pub mod solid;
pub mod write;

pub use play::Puppet;
pub use skeleton::{find_skeleton, Bone, Kind, Skeleton};
pub use skin::Weights;
pub use solid::Solid;

/// Voxels along the longest side.
pub const RESOLUTION: usize = 128;
