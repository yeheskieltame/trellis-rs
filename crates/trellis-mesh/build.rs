fn main() {
    println!("cargo:rerun-if-changed=xatlas/xatlas.cpp");
    println!("cargo:rerun-if-changed=xatlas/xatlas.h");
    println!("cargo:rerun-if-changed=xatlas/shim.cpp");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .define("NDEBUG", None)
        .warnings(false)
        .file("xatlas/xatlas.cpp")
        .file("xatlas/shim.cpp")
        .compile("cumesh_xatlas");
}
