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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    A,
    B,
    C,
    D,
    E,
    F,
    G,
}

impl Arm {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "a" | "A" => Ok(Self::A),
            "b" | "B" => Ok(Self::B),
            "c" | "C" => Ok(Self::C),
            "d" | "D" => Ok(Self::D),
            "e" | "E" => Ok(Self::E),
            "f" | "F" => Ok(Self::F),
            "g" | "G" => Ok(Self::G),
            _ => Err(format!("invalid arm '{s}', expected a|b|c|d|e|f|g")),
        }
    }

    fn code(self) -> &'static str {
        match self {
            Self::A => "a_dot_fresh",
            Self::B => "b_dot_into",
            Self::C => "c_panels_serial_into",
            Self::D => "d_colmat_direct",
            Self::E => "e_dot_into_fresh_zero",
            Self::F => "f_panels_fresh_zero",
            Self::G => "g_dot_pooled",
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

fn make_b_1t(k: usize, n: usize) -> (Tensor, u64) {
    let f0 = read_minflt();
    let len = k * n;
    let mut data = Vec::with_capacity(len);
    for i in 0..len {
        data.push(val_b(i));
    }
    let f1 = read_minflt();
    let t = Tensor::from_vec_col_major(vec![k, n], data).expect("make_b_1t");
    (t, f1.saturating_sub(f0))
}

fn make_b_all(engine: &mut CpuEngine, threads: usize, k: usize, n: usize) -> (Tensor, u64) {
    if threads <= 1 {
        return make_b_1t(k, n);
    }
    let f0 = read_minflt();
    let len = k * n;
    // Allocate uninitialized pages so the calling thread never faults B's pages before workers touch them.
    let mut data: Vec<f64> = Vec::with_capacity(len);
    let ptr = SendMutPtr(data.as_mut_ptr());
    {
        let mut exec = engine.exec().expect("exec for make_b_all");
        let mut token = exec.token();
        token
            .team(|team| {
                team.run(|idx, size| {
                    let col_start = (n * idx) / size;
                    let col_end = (n * (idx + 1)) / size;
                    let elem_start = col_start * k;
                    let elem_end = col_end * k;
                    unsafe {
                        let base = ptr.ptr();
                        for i in elem_start..elem_end {
                            base.add(i).write(val_b(i));
                        }
                    }
                });
            })
            .expect("team for make_b_all");
    }
    unsafe {
        data.set_len(len);
    }
    let f1 = read_minflt();
    let t = Tensor::from_vec_col_major(vec![k, n], data).expect("make_b_all");
    (t, f1.saturating_sub(f0))
}

fn make_c_touched(m: usize, n: usize) -> Tensor {
    let len = m * n;
    // Non-zero fill forces physical backing of every 4 KiB page before timing.
    let data = vec![1.0_f64; len];
    Tensor::from_vec_col_major(vec![m, n], data).expect("make_c_touched")
}

fn read_minflt() -> u64 {
    let Ok(s) = fs::read_to_string("/proc/self/stat") else {
        return 0;
    };
    let Some(rparen) = s.rfind(')') else {
        return 0;
    };
    let fields: Vec<&str> = s[rparen + 2..].split_whitespace().collect();
    // After ')': index 0 is state (field 3), so field 10 (minflt) is index 7.
    fields.get(7).and_then(|v| v.parse().ok()).unwrap_or(0)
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
    tids_total: usize,
    active_ge_50pct: usize,
    active_ge_10pct: usize,
    active_ge_1pct: usize,
    cpu_wall_ratio: f64,
    max_tid_ms: f64,
    med_active_tid_ms: f64,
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
    let t10 = max_ns / 10;
    let t1 = (max_ns / 100).max(100_000); // >=1% of max and >=0.1ms
    let active_ge_50pct = if max_ns == 0 {
        0
    } else {
        deltas.iter().filter(|&&d| d >= t50 && d > 0).count()
    };
    let active_ge_10pct = if max_ns == 0 {
        0
    } else {
        deltas.iter().filter(|&&d| d >= t10 && d > 0).count()
    };
    let active_ge_1pct = if max_ns == 0 {
        0
    } else {
        deltas.iter().filter(|&&d| d >= t1).count()
    };
    let active_vals: Vec<u64> = deltas
        .iter()
        .copied()
        .filter(|&d| d >= t10 && d > 0)
        .collect();
    let med_active_ns = if active_vals.is_empty() {
        0
    } else {
        active_vals[active_vals.len() / 2]
    };
    let cpu_wall_ratio = if wall_ns > 0 {
        (total_cpu as f64) / (wall_ns as f64)
    } else {
        0.0
    };
    ThreadActivity {
        tids_total: deltas.len(),
        active_ge_50pct,
        active_ge_10pct,
        active_ge_1pct,
        cpu_wall_ratio,
        max_tid_ms: (max_ns as f64) / 1e6,
        med_active_tid_ms: (med_active_ns as f64) / 1e6,
    }
}

fn read_cpu_mhz() -> (f64, f64, f64) {
    let mut vals: Vec<f64> = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if let Some(rest) = s.strip_prefix("cpu") {
                if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                    let p = entry.path().join("cpufreq/scaling_cur_freq");
                    if let Ok(txt) = fs::read_to_string(p) {
                        if let Ok(khz) = txt.trim().parse::<f64>() {
                            vals.push(khz / 1000.0);
                        }
                    }
                }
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

fn run_arm_a(
    engine: &mut CpuEngine,
    a: &Tensor,
    b: &Tensor,
    cfg: &DotGeneralConfig,
) -> (f64, String, Tensor, u64, ThreadActivity) {
    engine.reset_buffer_pool();
    let _ = take_last_dot_route();
    let f0 = read_minflt();
    let s0 = read_schedstat_map();
    let t0 = Instant::now();
    let out = engine
        .dot_general_read(TensorRead::from_tensor(a), TensorRead::from_tensor(b), cfg)
        .expect("arm a dot_general_read failed");
    let elapsed = t0.elapsed();
    let s1 = read_schedstat_map();
    let f1 = read_minflt();
    let route = format_route(take_last_dot_route());
    let wall_ns = elapsed.as_nanos() as u64;
    let act = summarize_activity(&s0, &s1, wall_ns);
    (elapsed.as_secs_f64() * 1000.0, route, out, f1.saturating_sub(f0), act)
}

fn run_arm_b(
    engine: &mut CpuEngine,
    a: &Tensor,
    b: &Tensor,
    c: &mut Tensor,
    cfg: &DotGeneralConfig,
) -> (f64, String, u64, ThreadActivity) {
    let _ = take_last_dot_route();
    let f0 = read_minflt();
    let s0 = read_schedstat_map();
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
    let s1 = read_schedstat_map();
    let f1 = read_minflt();
    let route = format_route(take_last_dot_route());
    let wall_ns = elapsed.as_nanos() as u64;
    let act = summarize_activity(&s0, &s1, wall_ns);
    (elapsed.as_secs_f64() * 1000.0, route, f1.saturating_sub(f0), act)
}

fn run_arm_c(
    engine: &mut CpuEngine,
    threads: usize,
    shape: Shape,
    a: &Tensor,
    b: &Tensor,
    c: &mut Tensor,
    cfg: &DotGeneralConfig,
) -> (f64, String, u64, ThreadActivity) {
    let Shape { m, k, n } = shape;
    let panel_w = n.div_ceil(3 * threads).max(1);
    let num_panels = n.div_ceil(panel_w);
    let b_slice = b.as_slice::<f64>().expect("b slice");
    let c_slice = c.as_slice_mut::<f64>().expect("c slice mut");
    let c_ptr = SendMutPtr(c_slice.as_mut_ptr());
    let next_panel = AtomicUsize::new(0);
    let panel0_route: Mutex<Option<String>> = Mutex::new(None);

    let f0 = read_minflt();
    let s0 = read_schedstat_map();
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
    let s1 = read_schedstat_map();
    let f1 = read_minflt();
    let wall_ns = elapsed.as_nanos() as u64;
    let act = summarize_activity(&s0, &s1, wall_ns);
    let last_w = n - (num_panels - 1) * panel_w;
    let route = format!(
        "panels={num_panels};w={panel_w};last_w={last_w};p0=({})",
        panel0_route
            .into_inner()
            .unwrap()
            .unwrap_or_else(|| "none".to_string())
    );
    (elapsed.as_secs_f64() * 1000.0, route, f1.saturating_sub(f0), act)
}

fn run_arm_d(
    engine: &mut CpuEngine,
    threads: usize,
    shape: Shape,
    a: &Tensor,
    b: &Tensor,
    c: &mut Tensor,
) -> (f64, String, u64, ThreadActivity) {
    let Shape { m, k, n } = shape;
    let a_slice = a.as_slice::<f64>().expect("a slice");
    let b_slice = b.as_slice::<f64>().expect("b slice");
    let c_slice = c.as_slice_mut::<f64>().expect("c slice mut");
    let a_mat = MatRef::from_column_major_slice(a_slice, m, k);
    let b_mat = MatRef::from_column_major_slice(b_slice, k, n);
    let c_mat = MatMut::from_column_major_slice_mut(c_slice, m, n);

    let f0 = read_minflt();
    let s0 = read_schedstat_map();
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
    let s1 = read_schedstat_map();
    let f1 = read_minflt();
    let wall_ns = elapsed.as_nanos() as u64;
    let act = summarize_activity(&s0, &s1, wall_ns);
    let route = if threads <= 1 {
        "colmat::matmul(Par::Seq)".to_string()
    } else {
        format!("colmat::matmul(Par::Team({threads}))")
    };
    (elapsed.as_secs_f64() * 1000.0, route, f1.saturating_sub(f0), act)
}

fn run_arm_e(
    engine: &mut CpuEngine,
    shape: Shape,
    a: &Tensor,
    b: &Tensor,
    cfg: &DotGeneralConfig,
) -> (f64, String, Tensor, u64, ThreadActivity) {
    let _ = take_last_dot_route();
    let f0 = read_minflt();
    let s0 = read_schedstat_map();
    let t0 = Instant::now();
    let mut c = Tensor::from_vec_col_major(
        vec![shape.m, shape.n],
        vec![0.0_f64; shape.m * shape.n],
    )
    .expect("arm e fresh zero c");
    engine
        .dot_general_read_into(
            TensorRead::from_tensor(a),
            TensorRead::from_tensor(b),
            cfg,
            TensorWrite::from_tensor(&mut c),
        )
        .expect("arm e dot_general_read_into failed");
    let elapsed = t0.elapsed();
    let s1 = read_schedstat_map();
    let f1 = read_minflt();
    let route = format_route(take_last_dot_route());
    let wall_ns = elapsed.as_nanos() as u64;
    let act = summarize_activity(&s0, &s1, wall_ns);
    (elapsed.as_secs_f64() * 1000.0, route, c, f1.saturating_sub(f0), act)
}

fn run_arm_f(
    engine: &mut CpuEngine,
    threads: usize,
    shape: Shape,
    a: &Tensor,
    b: &Tensor,
    cfg: &DotGeneralConfig,
) -> (f64, String, Tensor, u64, ThreadActivity) {
    let Shape { m, k, n } = shape;
    let panel_w = n.div_ceil(3 * threads).max(1);
    let num_panels = n.div_ceil(panel_w);
    let b_slice = b.as_slice::<f64>().expect("b slice");
    let next_panel = AtomicUsize::new(0);
    let panel0_route: Mutex<Option<String>> = Mutex::new(None);

    let f0 = read_minflt();
    let s0 = read_schedstat_map();
    let t0 = Instant::now();

    let mut c = Tensor::from_vec_col_major(vec![m, n], vec![0.0_f64; m * n])
        .expect("arm f fresh zero c");
    {
        let c_slice = c.as_slice_mut::<f64>().expect("c slice mut");
        let c_ptr = SendMutPtr(c_slice.as_mut_ptr());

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
                    let c_view =
                        TypedTensorViewMut::from_slice([m, w], [1, m as isize], 0, c_panel)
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
                        .expect("arm f panel dot_general_read_into failed");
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
            let mut exec = engine.exec().expect("exec for arm f");
            let mut token = exec.token();
            token
                .team(|team| {
                    team.run(|_idx, _size| {
                        worker_body();
                    });
                })
                .expect("team for arm f");
        }
    }

    let elapsed = t0.elapsed();
    let s1 = read_schedstat_map();
    let f1 = read_minflt();
    let wall_ns = elapsed.as_nanos() as u64;
    let act = summarize_activity(&s0, &s1, wall_ns);
    let last_w = n - (num_panels - 1) * panel_w;
    let route = format!(
        "panels={num_panels};w={panel_w};last_w={last_w};p0=({})",
        panel0_route
            .into_inner()
            .unwrap()
            .unwrap_or_else(|| "none".to_string())
    );
    (elapsed.as_secs_f64() * 1000.0, route, c, f1.saturating_sub(f0), act)
}

fn run_arm_g(
    engine: &mut CpuEngine,
    a: &Tensor,
    b: &Tensor,
    cfg: &DotGeneralConfig,
) -> (f64, String, Tensor, u64, ThreadActivity) {
    let _ = take_last_dot_route();
    let f0 = read_minflt();
    let s0 = read_schedstat_map();
    let t0 = Instant::now();
    let out = engine
        .dot_general_read(TensorRead::from_tensor(a), TensorRead::from_tensor(b), cfg)
        .expect("arm g dot_general_read failed");
    let elapsed = t0.elapsed();
    let s1 = read_schedstat_map();
    let f1 = read_minflt();
    let route = format_route(take_last_dot_route());
    let wall_ns = elapsed.as_nanos() as u64;
    let act = summarize_activity(&s0, &s1, wall_ns);
    (elapsed.as_secs_f64() * 1000.0, route, out, f1.saturating_sub(f0), act)
}

fn max_abs_and_rel_diff(x: &Tensor, y: &Tensor) -> (f64, f64) {
    let xs = x.as_slice::<f64>().expect("x slice");
    let ys = y.as_slice::<f64>().expect("y slice");
    assert_eq!(xs.len(), ys.len());
    let mut max_abs = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for (&a, &b) in xs.iter().zip(ys.iter()) {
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

struct RowCtx<'a> {
    version: &'a str,
    mode: &'a str,
    b_touch: &'a str,
    shape: Shape,
    threads: usize,
    b_touch_minflt: u64,
}

#[allow(clippy::too_many_arguments)]
fn emit_row(
    out: &mut BufWriter<File>,
    ctx: &RowCtx<'_>,
    arm: Arm,
    repeat: usize,
    order: &str,
    wall_ms: f64,
    minflt: u64,
    act: &ThreadActivity,
    mhz: (f64, f64, f64),
    route: &str,
) {
    let gflops = if wall_ms > 0.0 {
        ctx.shape.flops() / (wall_ms * 1e6)
    } else {
        0.0
    };
    writeln!(
        out,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.1}\t{:.1}\t{:.1}\t{}",
        ctx.version,
        ctx.mode,
        ctx.b_touch,
        ctx.shape.label(),
        ctx.shape.m,
        ctx.shape.k,
        ctx.shape.n,
        ctx.threads,
        arm.code(),
        repeat,
        order,
        wall_ms,
        gflops,
        minflt,
        ctx.b_touch_minflt,
        act.tids_total,
        act.active_ge_50pct,
        act.active_ge_10pct,
        act.active_ge_1pct,
        act.cpu_wall_ratio,
        act.max_tid_ms,
        act.med_active_tid_ms,
        mhz.0,
        mhz.1,
        mhz.2,
        route
    )
    .expect("write row");
    out.flush().expect("flush row");
}

#[allow(clippy::too_many_arguments)]
fn run_cell(
    out: &mut BufWriter<File>,
    verify_out: &mut BufWriter<File>,
    version: &str,
    mode: &str,
    b_touch: &str,
    b_touch_minflt: u64,
    shape: Shape,
    threads: usize,
    arms: &[Arm],
    repeats: usize,
    do_verify: bool,
    engine: &mut CpuEngine,
    a: &Tensor,
    b: &Tensor,
    c_buf: &mut Tensor,
) {
    let cfg = dot_config();
    let ctx = RowCtx {
        version,
        mode,
        b_touch,
        shape,
        threads,
        b_touch_minflt,
    };

    // Warmup & optional full-output correctness check.
    if do_verify {
        let mut c_ref = make_c_touched(shape.m, shape.n);
        let (_, _, _, _) = run_arm_b(engine, a, b, &mut c_ref, &cfg);
        if arms.contains(&Arm::C) {
            let (_, _, _, _) = run_arm_c(engine, threads, shape, a, b, c_buf, &cfg);
            let (ma, mr) = max_abs_and_rel_diff(&c_ref, c_buf);
            writeln!(
                verify_out,
                "{version}\t{mode}\t{b_touch}\t{}\t{threads}\tb_vs_c\t{ma:.6e}\t{mr:.6e}",
                shape.label()
            )
            .unwrap();
            verify_out.flush().unwrap();
            assert!(
                mr < 1e-12,
                "b vs c mismatch at {} t={threads}: max_abs={ma:e} rel={mr:e}",
                shape.label()
            );
        }
        if arms.contains(&Arm::A) {
            let (_, _, out_a, _, _) = run_arm_a(engine, a, b, &cfg);
            let (ma, mr) = max_abs_and_rel_diff(&c_ref, &out_a);
            drop(out_a);
            writeln!(
                verify_out,
                "{version}\t{mode}\t{b_touch}\t{}\t{threads}\tb_vs_a\t{ma:.6e}\t{mr:.6e}",
                shape.label()
            )
            .unwrap();
            verify_out.flush().unwrap();
            assert!(
                mr < 1e-12,
                "b vs a mismatch at {} t={threads}: max_abs={ma:e} rel={mr:e}",
                shape.label()
            );
        }
        if arms.contains(&Arm::D) {
            let (_, _, _, _) = run_arm_d(engine, threads, shape, a, b, c_buf);
            let (ma, mr) = max_abs_and_rel_diff(&c_ref, c_buf);
            writeln!(
                verify_out,
                "{version}\t{mode}\t{b_touch}\t{}\t{threads}\tb_vs_d\t{ma:.6e}\t{mr:.6e}",
                shape.label()
            )
            .unwrap();
            verify_out.flush().unwrap();
            assert!(
                mr < 1e-12,
                "b vs d mismatch at {} t={threads}: max_abs={ma:e} rel={mr:e}",
                shape.label()
            );
        }
        if arms.contains(&Arm::E) {
            let (_, _, out_e, _, _) = run_arm_e(engine, shape, a, b, &cfg);
            let (ma, mr) = max_abs_and_rel_diff(&c_ref, &out_e);
            drop(out_e);
            writeln!(
                verify_out,
                "{version}\t{mode}\t{b_touch}\t{}\t{threads}\tb_vs_e\t{ma:.6e}\t{mr:.6e}",
                shape.label()
            )
            .unwrap();
            verify_out.flush().unwrap();
            assert!(
                mr < 1e-12,
                "b vs e mismatch at {} t={threads}: max_abs={ma:e} rel={mr:e}",
                shape.label()
            );
        }
        if arms.contains(&Arm::F) {
            let (_, _, out_f, _, _) = run_arm_f(engine, threads, shape, a, b, &cfg);
            let (ma, mr) = max_abs_and_rel_diff(&c_ref, &out_f);
            drop(out_f);
            writeln!(
                verify_out,
                "{version}\t{mode}\t{b_touch}\t{}\t{threads}\tb_vs_f\t{ma:.6e}\t{mr:.6e}",
                shape.label()
            )
            .unwrap();
            verify_out.flush().unwrap();
            assert!(
                mr < 1e-12,
                "b vs f mismatch at {} t={threads}: max_abs={ma:e} rel={mr:e}",
                shape.label()
            );
        }
        if arms.contains(&Arm::G) {
            let (_, _, out_g, _, _) = run_arm_g(engine, a, b, &cfg);
            let (ma, mr) = max_abs_and_rel_diff(&c_ref, &out_g);
            drop(out_g);
            writeln!(
                verify_out,
                "{version}\t{mode}\t{b_touch}\t{}\t{threads}\tb_vs_g\t{ma:.6e}\t{mr:.6e}",
                shape.label()
            )
            .unwrap();
            verify_out.flush().unwrap();
            assert!(
                mr < 1e-12,
                "b vs g mismatch at {} t={threads}: max_abs={ma:e} rel={mr:e}",
                shape.label()
            );
        }
    } else {
        // Lightweight warmup of plan cache & pool (skip extra full-cost warmup on 1t large shapes).
        if !(threads == 1 && shape.n >= 50_000) {
            for &arm in arms {
                match arm {
                    Arm::A => {
                        let (_, _, out_a, _, _) = run_arm_a(engine, a, b, &cfg);
                        drop(out_a);
                    }
                    Arm::B => {
                        let _ = run_arm_b(engine, a, b, c_buf, &cfg);
                    }
                    Arm::C => {
                        let _ = run_arm_c(engine, threads, shape, a, b, c_buf, &cfg);
                    }
                    Arm::D => {
                        let _ = run_arm_d(engine, threads, shape, a, b, c_buf);
                    }
                    Arm::E => {
                        let (_, _, out_e, _, _) = run_arm_e(engine, shape, a, b, &cfg);
                        drop(out_e);
                    }
                    Arm::F => {
                        let (_, _, out_f, _, _) = run_arm_f(engine, threads, shape, a, b, &cfg);
                        drop(out_f);
                    }
                    Arm::G => {
                        let (_, _, out_g, _, _) = run_arm_g(engine, a, b, &cfg);
                        drop(out_g);
                    }
                }
            }
        }
    }

    // Alternating ABBA schedule: even repeat = forward arm order, odd repeat = reversed arm order.
    for rep in 0..repeats {
        let rev = rep % 2 == 1;
        let order_str = if rev { "rev" } else { "fwd" };
        let seq: Vec<Arm> = if rev {
            arms.iter().rev().copied().collect()
        } else {
            arms.to_vec()
        };
        for arm in seq {
            let mhz_before = read_cpu_mhz();
            let (wall_ms, route, minflt, act) = match arm {
                Arm::A => {
                    let (ms, r, out_a, mf, act) = run_arm_a(engine, a, b, &cfg);
                    drop(out_a);
                    (ms, r, mf, act)
                }
                Arm::B => run_arm_b(engine, a, b, c_buf, &cfg),
                Arm::C => run_arm_c(engine, threads, shape, a, b, c_buf, &cfg),
                Arm::D => run_arm_d(engine, threads, shape, a, b, c_buf),
                Arm::E => {
                    let (ms, r, out_e, mf, act) = run_arm_e(engine, shape, a, b, &cfg);
                    drop(out_e);
                    (ms, r, mf, act)
                }
                Arm::F => {
                    let (ms, r, out_f, mf, act) = run_arm_f(engine, threads, shape, a, b, &cfg);
                    drop(out_f);
                    (ms, r, mf, act)
                }
                Arm::G => {
                    let (ms, r, out_g, mf, act) = run_arm_g(engine, a, b, &cfg);
                    drop(out_g);
                    (ms, r, mf, act)
                }
            };
            let mhz_after = read_cpu_mhz();
            let mhz = (
                0.5 * (mhz_before.0 + mhz_after.0),
                mhz_before.1.min(mhz_after.1),
                mhz_before.2.max(mhz_after.2),
            );
            emit_row(out, &ctx, arm, rep, order_str, wall_ms, minflt, &act, mhz, &route);
            eprintln!(
                "[{version} {mode} {b_touch} {} t={threads} rep={rep}({order_str}) {}] {wall_ms:.2} ms ({:.1} GF/s) active50={} active10={} cpu/wall={:.2} minflt={minflt} mhz={:.0} route={route}",
                shape.label(),
                arm.code(),
                shape.flops() / (wall_ms * 1e6),
                act.active_ge_50pct,
                act.active_ge_10pct,
                act.cpu_wall_ratio,
                mhz.0,
            );
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut version = String::from("unknown");
    let mut mode = String::from("rehearsal");
    let mut shapes_arg = String::from("64x128x1024");
    let mut threads_arg = String::from("1,8,16,32,64");
    let mut arms_arg = String::from("a,b,c,d");
    let mut repeats: usize = 5;
    let mut out_path = PathBuf::from("rows.tsv");
    let mut verify_path = PathBuf::from("verify.tsv");
    let mut verify_threads: Vec<usize> = vec![64];

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                version = args[i].clone();
            }
            "--mode" => {
                i += 1;
                mode = args[i].clone();
            }
            "--shapes" => {
                i += 1;
                shapes_arg = args[i].clone();
            }
            "--threads" => {
                i += 1;
                threads_arg = args[i].clone();
            }
            "--arms" => {
                i += 1;
                arms_arg = args[i].clone();
            }
            "--repeats" => {
                i += 1;
                repeats = args[i].parse().expect("bad --repeats");
            }
            "--out" => {
                i += 1;
                out_path = PathBuf::from(&args[i]);
            }
            "--verify-out" => {
                i += 1;
                verify_path = PathBuf::from(&args[i]);
            }
            "--verify-threads" => {
                i += 1;
                verify_threads = args[i]
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().expect("bad --verify-threads"))
                    .collect();
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let shapes: Vec<Shape> = shapes_arg
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| Shape::parse(s).unwrap())
        .collect();
    let threads_list: Vec<usize> = threads_arg
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().expect("bad threads"))
        .collect();
    let arms: Vec<Arm> = arms_arg
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| Arm::parse(s).unwrap())
        .collect();

    let header = "version\tmode\tb_touch\tshape\tm\tk\tn\tthreads\tarm\trepeat\torder\twall_ms\tgflops\tminflt\tb_touch_minflt\ttids_total\tactive_ge_50pct\tactive_ge_10pct\tactive_ge_1pct\tcpu_wall_ratio\tmax_tid_ms\tmed_active_tid_ms\tmhz_med\tmhz_min\tmhz_max\troute";
    let verify_header = "version\tmode\tb_touch\tshape\tthreads\tpair\tmax_abs_diff\trel_max_diff";
    let mut out = write_header_if_empty(&out_path, header);
    let mut verify_out = write_header_if_empty(&verify_path, verify_header);

    match mode.as_str() {
        "first_touch" => {
            for &shape in &shapes {
                let a = make_a(shape.m, shape.k);
                let mut c_buf = make_c_touched(shape.m, shape.n);
                for &threads in &threads_list {
                    let mut engine = build_engine(threads);
                    // Mode 1: B first-touched by 1 thread
                    {
                        let (b1, mf1) = make_b_1t(shape.k, shape.n);
                        run_cell(
                            &mut out,
                            &mut verify_out,
                            &version,
                            "first_touch",
                            "1t",
                            mf1,
                            shape,
                            threads,
                            &arms,
                            repeats,
                            false,
                            &mut engine,
                            &a,
                            &b1,
                            &mut c_buf,
                        );
                        drop(b1);
                    }
                    // Mode 2: B freshly allocated and first-touched by all threads
                    {
                        let (ball, mfall) = make_b_all(&mut engine, threads, shape.k, shape.n);
                        run_cell(
                            &mut out,
                            &mut verify_out,
                            &version,
                            "first_touch",
                            "all",
                            mfall,
                            shape,
                            threads,
                            &arms,
                            repeats,
                            false,
                            &mut engine,
                            &a,
                            &ball,
                            &mut c_buf,
                        );
                        drop(ball);
                    }
                }
            }
        }
        _ => {
            for &shape in &shapes {
                let a = make_a(shape.m, shape.k);
                let (b, b_minflt) = make_b_1t(shape.k, shape.n);
                let mut c_buf = make_c_touched(shape.m, shape.n);
                for &threads in &threads_list {
                    let mut engine = build_engine(threads);
                    let do_verify = verify_threads.contains(&threads);
                    run_cell(
                        &mut out,
                        &mut verify_out,
                        &version,
                        &mode,
                        "1t",
                        b_minflt,
                        shape,
                        threads,
                        &arms,
                        repeats,
                        do_verify,
                        &mut engine,
                        &a,
                        &b,
                        &mut c_buf,
                    );
                }
            }
        }
    }
}
