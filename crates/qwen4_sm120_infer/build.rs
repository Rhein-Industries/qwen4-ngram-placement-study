use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/qwen4_sm120_kernels.cu");
    println!("cargo:rerun-if-env-changed=QWEN4_CUDA_ARCH");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let obj_path = out_dir.join("qwen4_sm120_kernels.o");
    let lib_path = out_dir.join("libqwen4_sm120.a");
    let arch = env::var("QWEN4_CUDA_ARCH").unwrap_or_else(|_| "sm_120a".to_string());

    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "-std=c++17",
            &format!("-arch={}", arch),
            "--use_fast_math",
            "-Xcompiler",
            "-fPIC",
            "-c",
            "cuda/qwen4_sm120_kernels.cu",
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke nvcc");
    assert!(status.success(), "nvcc compilation failed for arch={}", arch);

    let ar_status = Command::new("ar")
        .args(["crus", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("Failed to invoke ar");
    assert!(ar_status.success(), "ar archive creation failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=static=qwen4_sm120");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
