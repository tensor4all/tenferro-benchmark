//! Controlled benchmark harness for p428.1 (keyaki first-touch evaluation).
//!
//! Covers tenferro-rs#3517/#3527 (main + redesign/one-route) and
//! t4a-private-gemm-x86#71 integration with per-row provenance, /proc/self/stat
//! minflt, output digest verification, and immediate fsync per row.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::time::Instant;

use tenferro_cpu::{CpuEngine, Pool};
use tenferro_tensor::{
    DotGeneralConfig, ElementwiseReadOp, Tensor, TensorDot, TensorElementwise, TensorRead,
    TensorWrite,
};

fn read_trimmed(path: &str) -> String {
    std::fs::read_to_string(path)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

fn proc_self_minflt() -> i64 {
    let s = std::fs::read_to_string("/proc/self/stat").expect("read /proc/self/stat");
    let rparen = s.rfind(')').expect("parse /proc/self/stat ')'");
    let after = &s[rparen + 2..];
    let fields: Vec<&str> = after.split_whitespace().collect();
    // fields[0] is state (field 3), so field 10 (minflt) is index 7.
    fields[7].parse::<i64>().expect("parse minflt from /proc/self/stat")
}

fn ru_minflt() -> i64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    assert_eq!(rc, 0, "getrusage(RUSAGE_SELF) failed");
    unsafe { usage.assume_init().ru_minflt as i64 }
}

fn cpus_allowed_list() -> String {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
                return rest.trim().to_string();
            }
        }
    }
    "unknown".to_string()
}

fn parse_cpu_list(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                for c in lo..=hi {
                    out.push(c);
                }
            }
        } else if let Ok(c) = p.parse::<usize>() {
            out.push(c);
        }
    }
    out
}

fn sample_mhz(cpus: &[usize]) -> (f64, f64, f64) {
    let mut vals = Vec::with_capacity(cpus.len());
    for &c in cpus {
        let path = format!("/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq");
        if let Ok(txt) = std::fs::read_to_string(&path) {
            if let Ok(khz) = txt.trim().parse::<f64>() {
                vals.push(khz / 1000.0);
            }
        }
    }
    if vals.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    vals.sort_by(f64::total_cmp);
    let min = vals[0];
    let max = vals[vals.len() - 1];
    let med = vals[vals.len() / 2];
    (med, min, max)
}

fn slice_digest_f64(xs: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in xs {
        let b = x.to_bits();
        h = h.rotate_left(7).wrapping_add(b);
    }
    h
}

fn fill_deterministic(len: usize, seed: usize) -> Vec<f64> {
    // Fast, deterministic, non-constant values without division.
    let mut v = Vec::with_capacity(len);
    for i in 0..len {
        let x = (((i.wrapping_add(seed)) & 63) as f64) * 0.015625 + 0.125;
        v.push(x);
    }
    v
}

fn make_engine(threads: usize, output_mode: &str) -> CpuEngine {
    let mut engine = if threads <= 1 {
        CpuEngine::serial()
    } else {
        CpuEngine::new(
            Pool::builder()
                .threads(threads)
                .build()
                .expect("benchmark pool"),
        )
    };
    if output_mode == "fresh" {
        engine.set_buffer_pool_limit_bytes(0);
    }
    engine
}

struct Args {
    build_label: String,
    git_head: String,
    gemm_head: String,
    lock_sha: String,
    bin_sha: String,
    suite: String,
    op: String,
    shapes: Vec<(usize, usize, usize, String)>,
    threads: usize,
    output_mode: String,
    arm: String,
    round: usize,
    order: String,
    reps: usize,
    warmup: usize,
    out: String,
}

fn parse_shape_str(s: &str) -> (usize, usize, usize, String) {
    let parts: Vec<usize> = s
        .split('x')
        .map(|p| p.parse::<usize>().expect("parse shape dim"))
        .collect();
    assert_eq!(parts.len(), 3, "shape must be MxKxN, got {s}");
    (parts[0], parts[1], parts[2], s.to_string())
}

fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().collect();
    let mut build_label = "unknown".to_string();
    let mut git_head = "unknown".to_string();
    let mut gemm_head = "unknown".to_string();
    let mut lock_sha = "unknown".to_string();
    let mut bin_sha = "unknown".to_string();
    let mut suite = "default".to_string();
    let mut op = "dot".to_string();
    let mut shapes: Vec<(usize, usize, usize, String)> = Vec::new();
    let mut threads: usize = 1;
    let mut output_mode = "fresh".to_string();
    let mut arm = "default".to_string();
    let mut round: usize = 0;
    let mut order = "fwd".to_string();
    let mut reps: usize = 1;
    let mut warmup: usize = 1;
    let mut out = "rows.tsv".to_string();

    let mut i = 1;
    while i < argv.len() {
        let key = argv[i].as_str();
        let val = argv.get(i + 1).expect("missing flag value");
        match key {
            "--build-label" => build_label = val.clone(),
            "--git-head" => git_head = val.clone(),
            "--gemm-head" => gemm_head = val.clone(),
            "--lock-sha" => lock_sha = val.clone(),
            "--bin-sha" => bin_sha = val.clone(),
            "--suite" => suite = val.clone(),
            "--op" => op = val.clone(),
            "--shapes" => {
                for s in val.split(',') {
                    if !s.is_empty() {
                        shapes.push(parse_shape_str(s));
                    }
                }
            }
            "--mibs" => {
                for s in val.split(',') {
                    if !s.is_empty() {
                        let mib: usize = s.parse().expect("parse mib");
                        let bytes = mib * 1024 * 1024;
                        let m = 500usize;
                        let k = 2000usize;
                        let n = (bytes / (m * std::mem::size_of::<f64>())).max(1);
                        shapes.push((m, k, n, format!("{mib}MiB:{m}x{k}x{n}")));
                    }
                }
            }
            "--threads" => threads = val.parse().expect("parse threads"),
            "--output-mode" => output_mode = val.clone(),
            "--arm" => arm = val.clone(),
            "--round" => round = val.parse().expect("parse round"),
            "--order" => order = val.clone(),
            "--reps" => reps = val.parse().expect("parse reps"),
            "--warmup" => warmup = val.parse().expect("parse warmup"),
            "--out" => out = val.clone(),
            other => panic!("unknown flag: {other}"),
        }
        i += 2;
    }
    assert!(!shapes.is_empty(), "must specify --shapes or --mibs");
    Args {
        build_label,
        git_head,
        gemm_head,
        lock_sha,
        bin_sha,
        suite,
        op,
        shapes,
        threads,
        output_mode,
        arm,
        round,
        order,
        reps,
        warmup,
        out,
    }
}

const HEADER: &str = "suite\tbuild_label\tarm\top\tshape_label\tm\tk\tn\tbytes\tpages\toutput_mode\tft_mode\tgemm_71_strips\tpool_cap_env\tthreads\tround\torder\trep\telapsed_ms\tgflops\tminflt\tru_minflt\tminflt_per_page\tdigest\thost\tgovernor\tboost\tmhz_med\tmhz_min\tmhz_max\tnproc\tcpus_allowed\tgit_head\tgemm_head\tlock_sha\tbin_sha\n";

fn open_and_ensure_header(path: &str) -> File {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("open output TSV");
    if file.metadata().expect("stat output TSV").len() == 0 {
        file.write_all(HEADER.as_bytes()).expect("write TSV header");
        file.flush().expect("flush header");
        file.sync_all().expect("fsync header");
    }
    file
}

fn main() {
    let args = parse_args();
    let host = read_trimmed("/etc/hostname");
    let governor = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    let boost = read_trimmed("/sys/devices/system/cpu/cpufreq/boost");
    let cpus_allowed = cpus_allowed_list();
    let cpu_ids = parse_cpu_list(&cpus_allowed);
    let nproc = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(0);
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let ft_mode = std::env::var("TENFERRO_FIRST_TOUCH_MODE").unwrap_or_else(|_| "unset".into());
    let gemm_71_strips = std::env::var("GEMM_71_STRIPS").unwrap_or_else(|_| "unset".into());
    let pool_cap_env = std::env::var("TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES")
        .unwrap_or_else(|_| "default".into());

    let mut out_file = open_and_ensure_header(&args.out);

    let config = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };

    for &(m, k, n, ref shape_label) in &args.shapes {
        let bytes = m * n * std::mem::size_of::<f64>();
        let pages = bytes.div_ceil(page_size);

        let (lhs, rhs) = if args.op == "dot" {
            (
                Tensor::from_vec_col_major(vec![m, k], fill_deterministic(m * k, 1)).unwrap(),
                Tensor::from_vec_col_major(vec![k, n], fill_deterministic(k * n, 7)).unwrap(),
            )
        } else {
            (
                Tensor::from_vec_col_major(vec![m, n], fill_deterministic(m * n, 1)).unwrap(),
                Tensor::from_vec_col_major(vec![m, n], fill_deterministic(m * n, 7)).unwrap(),
            )
        };

        let mut engine = make_engine(args.threads, &args.output_mode);
        let mut kept: Option<Tensor> = if args.output_mode == "kept" {
            Some(Tensor::from_vec_col_major(vec![m, n], vec![0.0_f64; m * n]).unwrap())
        } else {
            None
        };

        let run_once = |engine: &mut CpuEngine, kept: &mut Option<Tensor>| -> Option<Tensor> {
            if args.op == "dot" {
                let l = TensorRead::from_tensor(&lhs);
                let r = TensorRead::from_tensor(&rhs);
                if let Some(out) = kept.as_mut() {
                    engine
                        .dot_general_read_into(l, r, &config, TensorWrite::from_tensor(out))
                        .unwrap();
                    None
                } else {
                    Some(engine.dot_general_read(l, r, &config).unwrap())
                }
            } else {
                let a = TensorRead::from_tensor(&lhs);
                let b = TensorRead::from_tensor(&rhs);
                if let Some(out) = kept.as_mut() {
                    engine
                        .elementwise_read_into(
                            ElementwiseReadOp::Add,
                            &[a, b],
                            TensorWrite::from_tensor(out),
                        )
                        .unwrap();
                    None
                } else {
                    Some(engine.add_read(a, b).unwrap())
                }
            }
        };

        for _ in 0..args.warmup {
            let out = run_once(&mut engine, &mut kept);
            std::hint::black_box(out);
        }

        for rep in 0..args.reps {
            let f0 = proc_self_minflt();
            let r0 = ru_minflt();
            let t0 = Instant::now();
            let out_opt = run_once(&mut engine, &mut kept);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            let f1 = proc_self_minflt();
            let r1 = ru_minflt();

            let digest = if let Some(ref out) = out_opt {
                slice_digest_f64(out.as_slice::<f64>().expect("f64 output slice"))
            } else {
                let kref = kept.as_ref().expect("kept tensor");
                slice_digest_f64(kref.as_slice::<f64>().expect("f64 kept slice"))
            };
            drop(out_opt);

            let (mhz_med, mhz_min, mhz_max) = sample_mhz(&cpu_ids);
            let minflt = f1 - f0;
            let ru_flt = r1 - r0;
            let minflt_per_page = minflt as f64 / pages as f64;
            let gflops = if args.op == "dot" {
                (2.0 * (m as f64) * (k as f64) * (n as f64)) / (elapsed_ms * 1e6)
            } else {
                ((m as f64) * (n as f64)) / (elapsed_ms * 1e6)
            };

            let row = format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.2}\t{}\t{}\t{:.3}\t{:016x}\t{}\t{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                args.suite,
                args.build_label,
                args.arm,
                args.op,
                shape_label,
                m,
                k,
                n,
                bytes,
                pages,
                args.output_mode,
                ft_mode,
                gemm_71_strips,
                pool_cap_env,
                args.threads,
                args.round,
                args.order,
                rep,
                elapsed_ms,
                gflops,
                minflt,
                ru_flt,
                minflt_per_page,
                digest,
                host,
                governor,
                boost,
                mhz_med,
                mhz_min,
                mhz_max,
                nproc,
                cpus_allowed,
                args.git_head,
                args.gemm_head,
                args.lock_sha,
                args.bin_sha,
            );
            out_file.write_all(row.as_bytes()).expect("write TSV row");
            out_file.flush().expect("flush TSV row");
            out_file.sync_all().expect("fsync TSV row");
        }
    }
}
