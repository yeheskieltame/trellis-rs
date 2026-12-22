//! Lets every binary, test and example of this crate find libmlx.dylib: next to itself (a packaged
//! release) or in this checkout's `.mlx-dist`, wherever Cargo puts the binary.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let mlx = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.mlx-dist/mlx/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{mlx}");
    }
}
