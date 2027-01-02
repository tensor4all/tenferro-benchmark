use std::cell::RefCell;
use std::collections::HashMap;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use tenferro_cpu::faer::{linalg::matmul::matmul, Accum, MatMut, MatRef, Par};
use tenferro_cpu::{take_last_dot_route, CpuEngine, Pool};
use tenferro_tensor::{
    DotGeneralConfig, Tensor, TensorDot, TensorRead, TensorView, TensorViewMut, TensorWrite,
    TypedTensorView, TypedTensorViewMut,
};

thread_local! {
    static SERIAL_ENGINE: RefCell<CpuEngine> = RefCell::new(CpuEngine::serial());
}

const SENTINEL_F64: f64 = 1.23456789e9_f64;

#[derive(Clone, Copy, Debug)]
struct Shape {
    m: usize,
    k: usize,
    n: usize,
}

impl Shape {
    fn parse(s: &str) -> Result<Self, String> {
        let parts: Vec<&str> = s.split('x').collect();
        if parts.len() != 3 {
            return Err(format!("invalid shape '{s}', expected MxKxN"));
        }
        let m = parts[0].parse().map_err(|e| format!("bad m in '{s}': {e}"))?;
        let k = parts[1].parse().map_err(|e| format!("bad k in '{s}': {e}"))?;
        let n = parts[2].parse().map_err(|e| format!("bad n in '{s}': {e}"))?;
        Ok(Self { m, k, n })
    }

    fn label(&self) -> String {
        format!("{}x{}x{}", self.m, self.k, self.n)
    }

    fn flops(&self) -> f64 {
        2.0 * (self.m as f64) * (self.k as f64) * (self.n as f64)
    }

    fn c_bytes(&self) -> usize {
        self.m * self.n * std::mem::size_of::<f64>()
    }

    fn c_pages(&self) -> usize {
        self.c_bytes().div_ceil(4096)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    A,
    B,
    C,
    D,
}

impl Arm {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "a" | "A" => Ok(Self::A),
            "b" | "B" => Ok(Self::B),
            "c" | "C" => Ok(Self::C),
            "d" | "D" => Ok(Self::D),
            _ => Err(format!("invalid arm '{s}', expected a|b|c|d")),
        }
    }

    fn code(self) -> &'static str {
        match self {
            Self::A => "a_dot_fresh",
            Self::B => "b_dot_into",
            Self::C => "c_panels_into",
            Self::D => "d_colmat_direct",
        }
    }

    fn alloc_behavior(self) -> &'static str {
        match self {
            Self::A => "fresh_output_reset_pool",
            Self::B => "reused_pretouched_dst",
            Self::C => "reused_pretouched_dst_panels",
            Self::D => "reused_pretouched_dst_colmat",
        }
    }
}

struct SendMutPtr(*mut f64);
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    #[inline]
    fn ptr(&self) -> *mut f64 {
        self.0
    }
}

fn dot_config() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    }
}

fn build_engine(threads: usize) -> CpuEngine {
    if threads <= 1 {
        CpuEngine::serial()
    } else {
        let pool = Pool::builder()
            .threads(threads)
            .build()
            .expect("failed to build threadteam pool");
        CpuEngine::try_new(pool).expect("failed to reserve threadteam team")
    }
}

#[inline]
fn val_a(idx: usize) -> f64 {
    let x = (idx.wrapping_mul(2654435761) ^ 0x5555_5555) % 1009;
    (x as f64) / 503.0 - 1.0
}

#[inline]
fn val_b(idx: usize) -> f64 {
    let x = (idx.wrapping_mul(40503) ^ 0xaaaa_aaaa) % 1009;
    (x as f64) / 503.0 - 1.0
}

fn make_a(m: usize, k: usize) -> Tensor {
    let len = m * k;
    let mut data = Vec::with_capacity(len);
    for i in 0..len {
        data.push(val_a(i));
    }
    Tensor::from_vec_col_major(vec![m, k], data).expect("make_a")
}

fn make_b_1t(k: usize, n: usize) -> Tensor {
    let len = k * n;
    let mut data = Vec::with_capacity(len);
    for i in 0..len {
        data.push(val_b(i));
    }
    Tensor::from_vec_col_major(vec![k, n], data).expect("make_b_1t")
}

fn make_c_touched(m: usize, n: usize) -> Tensor {
    let len = m * n;
    let data = vec![SENTINEL_F64; len];
    Tensor::from_vec_col_major(vec![m, n], data).expect("make_c_touched")
}

fn fill_sentinel(engine: &mut CpuEngine, threads: usize, c: &mut Tensor) {
    let slice = c.as_slice_mut::<f64>().expect("c slice mut");
    let len = slice.len();
    if threads <= 1 || len < 65536 {
        slice.fill(SENTINEL_F64);
        return;
    }
    let ptr = SendMutPtr(slice.as_mut_ptr());
    let mut exec = engine.exec().expect("exec for fill_sentinel");
    let mut token = exec.token();
    token
        .team(|team| {
            team.run(|idx, size| {
                let lo = (len * idx) / size;
                let hi = (len * (idx + 1)) / size;
                unsafe {
                    let s = std::slice::from_raw_parts_mut(ptr.ptr().add(lo), hi - lo);
                    s.fill(SENTINEL_F64);
                }
            });
        })
        .expect("team for fill_sentinel");
}

fn read_ru_minflt() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    if rc == 0 && ru.ru_minflt >= 0 {
        ru.ru_minflt as u64
    } else {
        0
    }
}

fn read_proc_minflt() -> u64 {
    let Ok(s) = fs::read_to_string("/proc/self/stat") else {
        return 0;
    };
    let Some(rparen) = s.rfind(')') else {
        return 0;
    };
    let fields: Vec<&str> = s[rparen + 2..].split_whitespace().collect();
    fields.get(7).and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn read_cpus_allowed_list() -> String {
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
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
                out.extend(lo..=hi);
            }
        } else if let Ok(c) = p.parse::<usize>() {
            out.push(c);
        }
    }
    out
}

fn read_cpu_mhz(allowed_cpus: &[usize]) -> (f64, f64, f64) {
    let mut vals: Vec<f64> = Vec::with_capacity(allowed_cpus.len());
    for &c in allowed_cpus {
        let p = format!("/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq");
        if let Ok(txt) = fs::read_to_string(p) {
            if let Ok(khz) = txt.trim().parse::<f64>() {
                vals.push(khz / 1000.0);
            }
        }
    }
    if vals.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = vals[0];
    let max = *vals.last().unwrap();
    let med = vals[vals.len() / 2];
    (med, min, max)
}

fn read_sysfs_trimmed(path: &str) -> String {
    fs::read_to_string(path)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

fn read_loadavg_1m() -> String {
    fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().map(|v| v.to_string()))
        .unwrap_or_else(|| "unknown".to_string())
}

fn read_schedstat_map() -> HashMap<u64, u64> {
    let mut map = HashMap::new();
    let Ok(entries) = fs::read_dir("/proc/self/task") else {
        return map;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Ok(tid) = name.to_string_lossy().parse::<u64>() else {
            continue;
        };
        let path = entry.path().join("schedstat");
        if let Ok(content) = fs::read_to_string(path) {
            if let Some(first) = content.split_whitespace().next() {
                if let Ok(run_ns) = first.parse::<u64>() {
                    map.insert(tid, run_ns);
                }
            }
        }
    }
    map
}

struct ThreadActivity {
    active_ge_50pct: usize,
    cpu_wall_ratio: f64,
}

fn summarize_activity(
    before: &HashMap<u64, u64>,
    after: &HashMap<u64, u64>,
    wall_ns: u64,
) -> ThreadActivity {
    let mut deltas: Vec<u64> = Vec::with_capacity(after.len());
    for (&tid, &a_ns) in after {
        let b_ns = before.get(&tid).copied().unwrap_or(0);
        deltas.push(a_ns.saturating_sub(b_ns));
    }
    deltas.sort_unstable();
    let total_cpu: u64 = deltas.iter().copied().sum();
    let max_ns = deltas.last().copied().unwrap_or(0);
    let t50 = max_ns / 2;
    let active_ge_50pct = if max_ns == 0 {
        0
    } else {
        deltas.iter().filter(|&&d| d >= t50 && d > 0).count()
    };
    let cpu_wall_ratio = if wall_ns > 0 {
        (total_cpu as f64) / (wall_ns as f64)
    } else {
        0.0
    };
    ThreadActivity {
        active_ge_50pct,
        cpu_wall_ratio,
    }
}

fn format_route(route: Option<tenferro_cpu::DotRoute>) -> String {
    match route {
        Some(r) => format!(
            "alg={:?};reason={:?};fixed={:?};exec={:?}",
            r.algorithm, r.reason, r.fixed_kernel, r.execution
        )
        .replace('\t', " ")
        .replace('\n', " "),
        None => "none".to_string(),
    }
}

fn max_abs_and_rel_diff(x: &Tensor, y: &Tensor) -> (f64, f64) {
    let xs = x.as_slice::<f64>().expect("x slice");
    let ys = y.as_slice::<f64>().expect("y slice");
    assert_eq!(xs.len(), ys.len());
    let mut max_abs = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for (&a, &b) in xs.iter().zip(ys.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        let m = a.abs().max(b.abs());
        if m > max_ref {
            max_ref = m;
        }
    }
    let rel = if max_ref > 0.0 {
        max_abs / max_ref
    } else {
        max_abs
    };
    (max_abs, rel)
}

fn run_arm_a(
    engine: &mut CpuEngine,
    a: &Tensor,
    b: &Tensor,
    cfg: &DotGeneralConfig,
) -> (f64, String, Tensor, u64, u64, ThreadActivity) {
    engine.reset_buffer_pool();
    let _ = take_last_dot_route();
    let s0 = read_schedstat_map();
    let pf0 = read_proc_minflt();
    let ru0 = read_ru_minflt();
    let t0 = Instant::now();
    let out = engine
        .dot_general_read(TensorRead::from_tensor(a), TensorRead::from_tensor(b), cfg)
        .expect("arm a dot_general_read failed");
    let elapsed = t0.elapsed();
    let ru1 = read_ru_minflt();
    let pf1 = read_proc_minflt();
    let s1 = read_schedstat_map();
    let route = format_route(take_last_dot_route());
    let act = summarize_activity(&s0, &s1, elapsed.as_nanos() as u64);
    (
        elapsed.as_secs_f64() * 1000.0,
        route,
        out,
        ru1.saturating_sub(ru0),
        pf1.saturating_sub(pf0),
        act,
    )
}

fn run_arm_b(
    engine: &mut CpuEngine,
    a: &Tensor,
    b: &Tensor,
    c: &mut Tensor,
    cfg: &DotGeneralConfig,
) -> (f64, String, u64, u64, ThreadActivity) {
    let _ = take_last_dot_route();
    let s0 = read_schedstat_map();
    let pf0 = read_proc_minflt();
    let ru0 = read_ru_minflt();
    let t0 = Instant::now();
    engine
        .dot_general_read_into(
            TensorRead::from_tensor(a),
            TensorRead::from_tensor(b),
            cfg,
            TensorWrite::from_tensor(c),
        )
        .expect("arm b dot_general_read_into failed");
    let elapsed = t0.elapsed();
    let ru1 = read_ru_minflt();
    let pf1 = read_proc_minflt();
    let s1 = read_schedstat_map();
    let route = format_route(take_last_dot_route());
    let act = summarize_activity(&s0, &s1, elapsed.as_nanos() as u64);
    (
        elapsed.as_secs_f64() * 1000.0,
        route,
        ru1.saturating_sub(ru0),
        pf1.saturating_sub(pf0),
        act,
    )
}

fn run_arm_c(
    engine: &mut CpuEngine,
    threads: usize,
    shape: Shape,
    a: &Tensor,
    b: &Tensor,
    c: &mut Tensor,
    cfg: &DotGeneralConfig,
) -> (f64, String, u64, u64, ThreadActivity) {
    let Shape { m, k, n } = shape;
    let panel_w = n.div_ceil(3 * threads).max(1);
    let num_panels = n.div_ceil(panel_w);
    let b_slice = b.as_slice::<f64>().expect("b slice");
    let c_slice = c.as_slice_mut::<f64>().expect("c slice mut");
    let c_ptr = SendMutPtr(c_slice.as_mut_ptr());
    let next_panel = AtomicUsize::new(0);
    let panel0_route: Mutex<Option<String>> = Mutex::new(None);

    let s0 = read_schedstat_map();
    let pf0 = read_proc_minflt();
    let ru0 = read_ru_minflt();
    let t0 = Instant::now();

    let worker_body = || {
        SERIAL_ENGINE.with(|cell| {
            let mut serial = cell.borrow_mut();
            let a_read = TensorRead::from_tensor(a);
            loop {
                let p = next_panel.fetch_add(1, Ordering::Relaxed);
                if p >= num_panels {
                    break;
                }
                let col_start = p * panel_w;
                let col_end = (col_start + panel_w).min(n);
                let w = col_end - col_start;
                let b_panel = &b_slice[col_start * k..col_end * k];
                let c_panel = unsafe {
                    std::slice::from_raw_parts_mut(c_ptr.ptr().add(col_start * m), w * m)
                };
                let b_view = TypedTensorView::from_slice([k, w], [1, k as isize], 0, b_panel)
                    .expect("b panel view");
                let c_view = TypedTensorViewMut::from_slice([m, w], [1, m as isize], 0, c_panel)
                    .expect("c panel view mut");
                if p == 0 {
                    let _ = take_last_dot_route();
                }
                serial
                    .dot_general_read_into(
                        a_read.clone(),
                        TensorRead::from_view(TensorView::F64(b_view)),
                        cfg,
                        TensorWrite::from_view(TensorViewMut::F64(c_view)),
                    )
                    .expect("arm c panel dot_general_read_into failed");
                if p == 0 {
                    let r = format_route(take_last_dot_route());
                    *panel0_route.lock().unwrap() = Some(r);
                }
            }
        });
    };

    if threads <= 1 {
        worker_body();
    } else {
        let mut exec = engine.exec().expect("exec for arm c");
        let mut token = exec.token();
        token
            .team(|team| {
                team.run(|_idx, _size| {
                    worker_body();
                });
            })
            .expect("team for arm c");
    }

    let elapsed = t0.elapsed();
    let ru1 = read_ru_minflt();
    let pf1 = read_proc_minflt();
    let s1 = read_schedstat_map();
    let act = summarize_activity(&s0, &s1, elapsed.as_nanos() as u64);
    let last_w = n - (num_panels - 1) * panel_w;
    let route = format!(
        "panels={num_panels};w={panel_w};last_w={last_w};p0=({})",
        panel0_route
            .into_inner()
            .unwrap()
            .unwrap_or_else(|| "none".to_string())
    );
    (
        elapsed.as_secs_f64() * 1000.0,
        route,
        ru1.saturating_sub(ru0),
        pf1.saturating_sub(pf0),
        act,
    )
}

fn run_arm_d(
    engine: &mut CpuEngine,
    threads: usize,
    shape: Shape,
    a: &Tensor,
    b: &Tensor,
    c: &mut Tensor,
) -> (f64, String, u64, u64, ThreadActivity) {
    let Shape { m, k, n } = shape;
    let a_slice = a.as_slice::<f64>().expect("a slice");
    let b_slice = b.as_slice::<f64>().expect("b slice");
    let c_slice = c.as_slice_mut::<f64>().expect("c slice mut");
    let a_mat = MatRef::from_column_major_slice(a_slice, m, k);
    let b_mat = MatRef::from_column_major_slice(b_slice, k, n);
    let c_mat = MatMut::from_column_major_slice_mut(c_slice, m, n);

    let s0 = read_schedstat_map();
    let pf0 = read_proc_minflt();
    let ru0 = read_ru_minflt();
    let t0 = Instant::now();
    if threads <= 1 {
        matmul(c_mat, Accum::Replace, a_mat, b_mat, 1.0_f64, Par::Seq);
    } else {
        let mut exec = engine.exec().expect("exec for arm d");
        let mut token = exec.token();
        token
            .team(|team| {
                matmul(c_mat, Accum::Replace, a_mat, b_mat, 1.0_f64, Par::Team(team));
            })
            .expect("team for arm d");
    }
    let elapsed = t0.elapsed();
    let ru1 = read_ru_minflt();
    let pf1 = read_proc_minflt();
    let s1 = read_schedstat_map();
    let act = summarize_activity(&s0, &s1, elapsed.as_nanos() as u64);
    let route = if threads <= 1 {
        "colmat::matmul(Par::Seq)".to_string()
    } else {
        format!("colmat::matmul(Par::Team({threads}))")
    };
    (
        elapsed.as_secs_f64() * 1000.0,
        route,
        ru1.saturating_sub(ru0),
        pf1.saturating_sub(pf0),
        act,
    )
}

fn write_header_if_empty(path: &PathBuf, header: &str) -> BufWriter<File> {
    let need_header = fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("open output file");
    let mut w = BufWriter::new(file);
    if need_header {
        writeln!(w, "{header}").expect("write header");
        w.flush().expect("flush header");
    }
    w
}

struct HostMeta {
    cpus_allowed: String,
    allowed_cpus: Vec<usize>,
    boost: String,
    governor: String,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut build_label = String::from("v0191");
    let mut shape_str = String::from("500x2000x250000");
    let mut threads: usize = 1;
    let mut arms_str = String::from("a,b,c,d");
    let mut repeats: usize = 3;
    let mut out_path = PathBuf::from("rows.tsv");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--build" => {
                i += 1;
                build_label = args[i].clone();
            }
            "--shape" => {
                i += 1;
                shape_str = args[i].clone();
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("bad --threads");
            }
            "--arms" => {
                i += 1;
                arms_str = args[i].clone();
            }
            "--repeats" => {
                i += 1;
                repeats = args[i].parse().expect("bad --repeats");
            }
            "--out" => {
                i += 1;
                out_path = PathBuf::from(&args[i]);
            }
            other => {
                panic!("unknown argument: {other}");
            }
        }
        i += 1;
    }

    let shape = Shape::parse(&shape_str).expect("invalid --shape");
    let arms: Vec<Arm> = arms_str
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| Arm::parse(s).expect("invalid arm"))
        .collect();

    let cpus_allowed = read_cpus_allowed_list();
    let allowed_cpus = parse_cpu_list(&cpus_allowed);
    let host = HostMeta {
        cpus_allowed,
        allowed_cpus,
        boost: read_sysfs_trimmed("/sys/devices/system/cpu/cpufreq/boost"),
        governor: read_sysfs_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
    };

    let header = "build\tshape\tm\tk\tn\tc_bytes\tc_pages\tthreads\tarm\trepeat\torder\twall_ms\tgflops\tru_minflt\tproc_minflt\tflt_per_page\tmax_abs_diff\tmax_rel_diff\tact50\tcpu_wall\tmhz_med\tmhz_min\tmhz_max\tcpus_allowed\tboost\tgovernor\tloadavg_1m\talloc_behavior\tselected_route";
    let mut out = write_header_if_empty(&out_path, header);

    // Setup (untimed): build engine, warm thread pool and per-worker SERIAL_ENGINE +
    // packing buffers at the target (m, k) so lazy allocations never land in rep 0,
    // then allocate A, B, C_ref, C_work and compute reference output C_ref via colmat.
    let mut engine = build_engine(threads);
    let cfg = dot_config();

    {
        let wm = shape.m.min(500);
        let wk = shape.k;
        let wn = shape.n.min((3 * threads * 32).max(64)).max(1);
        let wshape = Shape { m: wm, k: wk, n: wn };
        let wa = make_a(wm, wk);
        let wb = make_b_1t(wk, wn);
        let mut wc = make_c_touched(wm, wn);
        let _ = run_arm_d(&mut engine, threads, wshape, &wa, &wb, &mut wc);
        let _ = run_arm_b(&mut engine, &wa, &wb, &mut wc, &cfg);
        let _ = run_arm_c(&mut engine, threads, wshape, &wa, &wb, &mut wc, &cfg);
    }

    let a = make_a(shape.m, shape.k);
    let b = make_b_1t(shape.k, shape.n);
    let mut c_ref = make_c_touched(shape.m, shape.n);
    // Reference output (untimed warmup): direct colmat product into c_ref.
    let _ = run_arm_d(&mut engine, threads, shape, &a, &b, &mut c_ref);

    let mut c_work = make_c_touched(shape.m, shape.n);

    for rep in 0..repeats {
        let rev = rep % 2 == 1;
        let order_label = if rev { "rev" } else { "fwd" };
        let arm_order: Vec<Arm> = if rev {
            arms.iter().copied().rev().collect()
        } else {
            arms.clone()
        };

        for arm in arm_order {
            let (wall_ms, route, ru_minflt, proc_minflt, act, max_abs, max_rel) = match arm {
                Arm::A => {
                    let (ms, r, out_a, ru, pf, act) = run_arm_a(&mut engine, &a, &b, &cfg);
                    let (ma, mr) = max_abs_and_rel_diff(&out_a, &c_ref);
                    drop(out_a);
                    (ms, r, ru, pf, act, ma, mr)
                }
                Arm::B => {
                    fill_sentinel(&mut engine, threads, &mut c_work);
                    let (ms, r, ru, pf, act) = run_arm_b(&mut engine, &a, &b, &mut c_work, &cfg);
                    let (ma, mr) = max_abs_and_rel_diff(&c_work, &c_ref);
                    (ms, r, ru, pf, act, ma, mr)
                }
                Arm::C => {
                    fill_sentinel(&mut engine, threads, &mut c_work);
                    let (ms, r, ru, pf, act) =
                        run_arm_c(&mut engine, threads, shape, &a, &b, &mut c_work, &cfg);
                    let (ma, mr) = max_abs_and_rel_diff(&c_work, &c_ref);
                    (ms, r, ru, pf, act, ma, mr)
                }
                Arm::D => {
                    fill_sentinel(&mut engine, threads, &mut c_work);
                    let (ms, r, ru, pf, act) =
                        run_arm_d(&mut engine, threads, shape, &a, &b, &mut c_work);
                    let (ma, mr) = max_abs_and_rel_diff(&c_work, &c_ref);
                    (ms, r, ru, pf, act, ma, mr)
                }
            };

            assert!(
                max_rel.is_finite() && max_rel < 1e-12,
                "correctness check failed for build={build_label} shape={} t={threads} arm={} rep={rep}: max_abs={max_abs:e} max_rel={max_rel:e}",
                shape.label(),
                arm.code()
            );

            let mhz = read_cpu_mhz(&host.allowed_cpus);
            let load1 = read_loadavg_1m();
            let gflops = if wall_ms > 0.0 {
                shape.flops() / (wall_ms * 1e6)
            } else {
                0.0
            };
            let flt_per_page = (ru_minflt as f64) / (shape.c_pages().max(1) as f64);

            writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.3}\t{}\t{}\t{:.4}\t{:.6e}\t{:.6e}\t{}\t{:.3}\t{:.1}\t{:.1}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{}",
                build_label,
                shape.label(),
                shape.m,
                shape.k,
                shape.n,
                shape.c_bytes(),
                shape.c_pages(),
                threads,
                arm.code(),
                rep,
                order_label,
                wall_ms,
                gflops,
                ru_minflt,
                proc_minflt,
                flt_per_page,
                max_abs,
                max_rel,
                act.active_ge_50pct,
                act.cpu_wall_ratio,
                mhz.0,
                mhz.1,
                mhz.2,
                host.cpus_allowed,
                host.boost,
                host.governor,
                load1,
                arm.alloc_behavior(),
                route
            )
            .expect("write row");
            out.flush().expect("flush row");
        }
    }
}
