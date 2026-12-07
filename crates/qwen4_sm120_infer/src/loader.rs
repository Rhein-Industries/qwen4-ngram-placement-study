//! Adaptive flat-binary weight streaming benchmark (O_DIRECT / unbuffered vs buffered I/O).
//! Projects full 22.5 GiB NVFP4 model cold-start latency on the live host NVMe/storage device.

use std::fs::{self, File};
#[cfg(target_os = "linux")]
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct LoaderBenchResult {
    pub test_file_mib: f64,
    pub buffered_gbs: f64,
    pub direct_gbs: f64,
    pub projected_22_5gb_cold_start_s: f64,
}

#[cfg(target_os = "linux")]
fn read_direct_linux(path: &Path, total_bytes: usize) -> Option<f64> {
    use std::os::unix::fs::OpenOptionsExt;
    const O_DIRECT: i32 = 0o0040000;
    let mut f = OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path).ok()?;
    // 4 MiB aligned buffer (4096-byte alignment for O_DIRECT)
    let chunk = 4 * 1024 * 1024;
    let layout = std::alloc::Layout::from_size_align(chunk, 4096).ok()?;
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        return None;
    }
    let buf = unsafe { std::slice::from_raw_parts_mut(ptr, chunk) };
    let t0 = Instant::now();
    let mut read_tot = 0usize;
    while read_tot < total_bytes {
        match f.read(buf) {
            Ok(0) => break,
            Ok(n) => read_tot += n,
            Err(_) => {
                unsafe { std::alloc::dealloc(ptr, layout) };
                return None;
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    unsafe { std::alloc::dealloc(ptr, layout) };
    Some((read_tot as f64 / 1e9) / dt.max(1e-6))
}

#[cfg(not(target_os = "linux"))]
fn read_direct_linux(_path: &Path, _total_bytes: usize) -> Option<f64> {
    None
}

pub fn benchmark_flat_binary_loader(scratch_dir: &Path, size_mib: usize) -> LoaderBenchResult {
    let _ = fs::create_dir_all(scratch_dir);
    let path = scratch_dir.join("qwen4_flat_shard_bench.bin");
    let total_bytes = size_mib * 1024 * 1024;

    // Write flat pre-packed binary file once
    {
        let mut f = File::create(&path).expect("create flat bench file");
        let block = vec![0x3Cu8; 4 * 1024 * 1024];
        let mut written = 0usize;
        while written < total_bytes {
            let n = (total_bytes - written).min(block.len());
            f.write_all(&block[..n]).expect("write flat bench");
            written += n;
        }
        let _ = f.sync_all();
    }

    // 1. Standard buffered sequential read
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let t0 = Instant::now();
    {
        let mut f = File::open(&path).expect("open flat bench");
        let mut got = 0usize;
        while got < total_bytes {
            let n = f.read(&mut buf).expect("read flat bench");
            if n == 0 {
                break;
            }
            got += n;
        }
    }
    let buffered_gbs = (total_bytes as f64 / 1e9) / t0.elapsed().as_secs_f64().max(1e-6);

    // 2. O_DIRECT aligned flat binary streaming (Linux NVMe)
    let direct_gbs = read_direct_linux(&path, total_bytes).unwrap_or(buffered_gbs);

    let _ = fs::remove_file(&path);
    let best_gbs = direct_gbs.max(0.5);
    let projected_s = (22.5 * 1.073741824) / best_gbs + 0.706; // 22.5 GiB NVFP4 + 706ms non-weight overhead

    LoaderBenchResult {
        test_file_mib: size_mib as f64,
        buffered_gbs,
        direct_gbs,
        projected_22_5gb_cold_start_s: projected_s,
    }
}
