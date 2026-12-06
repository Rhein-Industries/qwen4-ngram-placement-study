//! qwen4_sm120_infer — Zero-Python Rust + NVIDIA Blackwell (sm_120a) CUDA micro-engine prototype
//! for Qwen4-35B-A3B-NVFP4.

mod drafter;
mod loader;

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use drafter::{DraftStats, HybridNgramDrafter};
use loader::benchmark_flat_binary_loader;

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Debug, Clone)]
struct CudaBenchResults {
    gpu_name: [u8; 128],
    sm_count: i32,
    l2_cache_bytes: i32,
    vram_total_gib: f64,
    theoretical_bw_gbs: f64,
    hc_unfused_us: f64,
    hc_fused_eager_us: f64,
    hc_fused_graph_us: f64,
    hc_fused_graph_pdl_us: f64,
    ssm_unpinned_cold_us: f64,
    ssm_l2_pinned_us: f64,
    ssm_l2_speedup: f64,
    draft_bf16_cold_us: f64,
    draft_fp8_cold_us: f64,
    draft_fp4_cold_us: f64,
    draft_fp8_vs_fp4_ratio: f64,
    lm_head_bf16_us: f64,
    lm_head_bf16_gbs: f64,
    lm_head_bf16_pct_peak: f64,
    lm_head_fp8_us: f64,
    lm_head_fp8_gbs: f64,
    lm_head_fp8_pct_peak: f64,
    ple_uva_bf16_b1_us: f64,
    ple_uva_fp8_b1_us: f64,
    ple_uva_fp8_b8_us: f64,
    ple_host_gather_dma_fp8_b8_us: f64,
    reject_sample_b8_us: f64,
}

#[cfg(feature = "cuda")]
extern "C" {
    fn run_sm120_benchmarks(out: *mut CudaBenchResults) -> i32;
}

/// Minimal dependency-free JSON string field extractor for JSONL eval files.
fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\":", key);
    let idx = line.find(&needle)?;
    let rest = line[idx + needle.len()..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut i = 1usize;
    let mut out = String::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'"' => { out.push('"'); i += 2; }
                b'\\' => { out.push('\\'); i += 2; }
                b'n' => { out.push('\n'); i += 2; }
                b't' => { out.push('\t'); i += 2; }
                b'r' => { out.push('\r'); i += 2; }
                b'u' if i + 5 < bytes.len() => {
                    if let Ok(code) = u32::from_str_radix(&rest[i + 2..i + 6], 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    i += 6;
                }
                other => { out.push(other as char); i += 2; }
            }
        } else if b == b'"' {
            return Some(out);
        } else {
            let ch = rest[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

fn load_eval_pairs(path: &Path, src_key: &str, tgt_key: &str) -> Vec<(String, String)> {
    let Ok(f) = File::open(path) else { return Vec::new(); };
    let mut pairs = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if let (Some(s), Some(t)) = (extract_json_str(&line, src_key), extract_json_str(&line, tgt_key)) {
            pairs.push((s, t));
        }
    }
    pairs
}

#[cfg(feature = "cuda")]
fn cstr_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).to_string()
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn fmt_draft_json(d: &DraftStats) -> String {
    format!(
        "{{\"workload\":\"{}\",\"n\":{},\"target_tokens\":{},\"verify_steps\":{},\"mean_accept_length\":{:.3},\"draft_hit_rate\":{:.4},\"mean_draft_latency_us\":{:.3}}}",
        json_escape(&d.workload),
        d.num_examples,
        d.total_target_tokens,
        d.total_verify_steps,
        d.mean_accept_length,
        d.draft_hit_rate,
        d.mean_draft_latency_us
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut prod_dir = PathBuf::from("data/qwen4_prod");
    let mut out_json = PathBuf::from("results/qwen4_v2/node4_rust_sm120/rust_sm120_benchmarks.json");
    let mut loader_mib: usize = 512;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prod-dir" if i + 1 < args.len() => { prod_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--out" if i + 1 < args.len() => { out_json = PathBuf::from(&args[i + 1]); i += 2; }
            "--loader-mib" if i + 1 < args.len() => { loader_mib = args[i + 1].parse().unwrap_or(512); i += 2; }
            _ => { i += 1; }
        }
    }

    // 1. Pure Rust Input-Span N-gram + Structural JSON Drafter Benchmarks on ALL 996 Public Test Rows
    let mut drafter = HybridNgramDrafter::new(8);
    let gec_pairs = load_eval_pairs(&prod_dir.join("eval_gec_12l_test.jsonl"), "source", "assistant");
    let json_pairs = load_eval_pairs(&prod_dir.join("eval_gec_explained_test.jsonl"), "source", "assistant");
    let mt_pairs = load_eval_pairs(&prod_dir.join("eval_mt_66p_test.jsonl"), "source", "assistant");

    let d_gec = drafter.evaluate_corpus("eurogec_12l_test", &gec_pairs, false);
    let d_json = drafter.evaluate_corpus("explained_json_test", &json_pairs, true);
    let d_mt = drafter.evaluate_corpus("euromt_66p_test", &mt_pairs, false);

    eprintln!(
        "[rust_drafter] GEC tau={:.2} ({:.2} us/step) | JSON tau={:.2} ({:.2} us/step) | MT tau={:.2} ({:.2} us/step)",
        d_gec.mean_accept_length, d_gec.mean_draft_latency_us,
        d_json.mean_accept_length, d_json.mean_draft_latency_us,
        d_mt.mean_accept_length, d_mt.mean_draft_latency_us,
    );

    // 2. Flat Binary Loader (O_DIRECT vs Buffered) Benchmark
    let scratch = out_json.parent().unwrap_or(Path::new("/tmp"));
    let ldr = benchmark_flat_binary_loader(scratch, loader_mib);
    eprintln!(
        "[rust_loader] {} MiB | buffered={:.2} GB/s | O_DIRECT={:.2} GB/s | proj 22.5 GiB cold boot={:.2}s",
        ldr.test_file_mib, ldr.buffered_gbs, ldr.direct_gbs, ldr.projected_22_5gb_cold_start_s
    );

    // 3. Blackwell sm_120a CUDA Kernels (when compiled with --features cuda)
    #[allow(unused_mut)]
    let mut cuda_json = String::from("null");

    #[cfg(feature = "cuda")]
    {
        let mut res = CudaBenchResults {
            gpu_name: [0u8; 128],
            sm_count: 0, l2_cache_bytes: 0, vram_total_gib: 0.0, theoretical_bw_gbs: 0.0,
            hc_unfused_us: 0.0, hc_fused_eager_us: 0.0, hc_fused_graph_us: 0.0, hc_fused_graph_pdl_us: 0.0,
            ssm_unpinned_cold_us: 0.0, ssm_l2_pinned_us: 0.0, ssm_l2_speedup: 0.0,
            draft_bf16_cold_us: 0.0, draft_fp8_cold_us: 0.0, draft_fp4_cold_us: 0.0, draft_fp8_vs_fp4_ratio: 0.0,
            lm_head_bf16_us: 0.0, lm_head_bf16_gbs: 0.0, lm_head_bf16_pct_peak: 0.0,
            lm_head_fp8_us: 0.0, lm_head_fp8_gbs: 0.0, lm_head_fp8_pct_peak: 0.0,
            ple_uva_bf16_b1_us: 0.0, ple_uva_fp8_b1_us: 0.0, ple_uva_fp8_b8_us: 0.0, ple_host_gather_dma_fp8_b8_us: 0.0,
            reject_sample_b8_us: 0.0,
        };
        let rc = unsafe { run_sm120_benchmarks(&mut res as *mut CudaBenchResults) };
        assert_eq!(rc, 0, "run_sm120_benchmarks failed with rc={}", rc);
        let gpu = cstr_to_string(&res.gpu_name);
        eprintln!(
            "[cuda_sm120] {} ({} SMs, {:.1} MiB L2, {:.1} GB/s peak)\n\
             [cuda_sm120] HC 80-blk: unfused={:.1}us -> fused={:.1}us -> graph={:.1}us -> graph+PDL={:.1}us\n\
             [cuda_sm120] 30L SSM L2 pin: cold={:.1}us -> pinned={:.1}us ({:.2}x)\n\
             [cuda_sm120] Cold-L2 5L drafter: BF16={:.1}us | FP8={:.1}us | FP4={:.1}us (FP4/FP8={:.2}x)\n\
             [cuda_sm120] lm_head 248K: BF16={:.1}us ({:.1} GB/s, {:.1}% peak) | FP8={:.1}us ({:.1} GB/s, {:.1}% peak)\n\
             [cuda_sm120] Host-RAM PLE 16-head: UVA_BF16_B1={:.1}us | UVA_FP8_B1={:.1}us | UVA_FP8_B8={:.1}us | HostGather+DMA_B8={:.1}us\n\
             [cuda_sm120] Stateless T=0.2 RejectSample B=8: {:.1}us",
            gpu, res.sm_count, res.l2_cache_bytes as f64 / (1024.0 * 1024.0), res.theoretical_bw_gbs,
            res.hc_unfused_us, res.hc_fused_eager_us, res.hc_fused_graph_us, res.hc_fused_graph_pdl_us,
            res.ssm_unpinned_cold_us, res.ssm_l2_pinned_us, res.ssm_l2_speedup,
            res.draft_bf16_cold_us, res.draft_fp8_cold_us, res.draft_fp4_cold_us, res.draft_fp8_vs_fp4_ratio,
            res.lm_head_bf16_us, res.lm_head_bf16_gbs, res.lm_head_bf16_pct_peak,
            res.lm_head_fp8_us, res.lm_head_fp8_gbs, res.lm_head_fp8_pct_peak,
            res.ple_uva_bf16_b1_us, res.ple_uva_fp8_b1_us, res.ple_uva_fp8_b8_us, res.ple_host_gather_dma_fp8_b8_us,
            res.reject_sample_b8_us,
        );
        cuda_json = format!(
            "{{\
                \"gpu_name\":\"{}\",\
                \"sm_count\":{},\
                \"l2_cache_mib\":{:.2},\
                \"vram_total_gib\":{:.2},\
                \"theoretical_bw_gbs\":{:.2},\
                \"hyper_connections_80blk_b8\":{{\"unfused_us\":{:.2},\"fused_eager_us\":{:.2},\"fused_graph_us\":{:.2},\"fused_graph_pdl_us\":{:.2},\"speedup_unfused_to_graph_pdl\":{:.2}}},\
                \"deltanet_30l_ssm_l2_pin\":{{\"unpinned_cold_us\":{:.2},\"l2_pinned_us\":{:.2},\"speedup\":{:.3}}},\
                \"cold_l2_5l_drafter_b8\":{{\"bf16_us\":{:.2},\"fp8_us\":{:.2},\"fp4_block16_us\":{:.2},\"fp4_over_fp8_ratio\":{:.3}}},\
                \"lm_head_248k_gddr7\":{{\"bf16_us\":{:.2},\"bf16_gbs\":{:.2},\"bf16_pct_peak\":{:.2},\"fp8_us\":{:.2},\"fp8_gbs\":{:.2},\"fp8_pct_peak\":{:.2}}},\
                \"host_ram_ple_gather\":{{\"uva_bf16_b1_us\":{:.2},\"uva_fp8_b1_us\":{:.2},\"uva_fp8_b8_us\":{:.2},\"host_gather_dma_fp8_b8_us\":{:.2}}},\
                \"stateless_rejection_sample_b8_us\":{:.2}\
            }}",
            json_escape(&gpu), res.sm_count, res.l2_cache_bytes as f64 / (1024.0 * 1024.0),
            res.vram_total_gib, res.theoretical_bw_gbs,
            res.hc_unfused_us, res.hc_fused_eager_us, res.hc_fused_graph_us, res.hc_fused_graph_pdl_us,
            res.hc_unfused_us / res.hc_fused_graph_pdl_us.max(1e-6),
            res.ssm_unpinned_cold_us, res.ssm_l2_pinned_us, res.ssm_l2_speedup,
            res.draft_bf16_cold_us, res.draft_fp8_cold_us, res.draft_fp4_cold_us, res.draft_fp8_vs_fp4_ratio,
            res.lm_head_bf16_us, res.lm_head_bf16_gbs, res.lm_head_bf16_pct_peak,
            res.lm_head_fp8_us, res.lm_head_fp8_gbs, res.lm_head_fp8_pct_peak,
            res.ple_uva_bf16_b1_us, res.ple_uva_fp8_b1_us, res.ple_uva_fp8_b8_us, res.ple_host_gather_dma_fp8_b8_us,
            res.reject_sample_b8_us
        );
    }

    let full_json = format!(
        "{{\n  \"rust_hybrid_drafter\": [\n    {},\n    {},\n    {}\n  ],\n  \"flat_binary_loader\": {{\"test_file_mib\":{:.1},\"buffered_gbs\":{:.2},\"direct_gbs\":{:.2},\"projected_22_5gb_cold_start_s\":{:.2}}},\n  \"blackwell_sm120_cuda\": {}\n}}\n",
        fmt_draft_json(&d_gec),
        fmt_draft_json(&d_json),
        fmt_draft_json(&d_mt),
        ldr.test_file_mib, ldr.buffered_gbs, ldr.direct_gbs, ldr.projected_22_5gb_cold_start_s,
        cuda_json
    );

    if let Some(parent) = out_json.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut f = File::create(&out_json).expect("write output json");
    f.write_all(full_json.as_bytes()).expect("write json bytes");
    println!("{}", full_json);
}
