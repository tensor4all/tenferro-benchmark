//! Measurement probe for the dlinalg-rs Hermitian eigensolver (issue #14).
//!
//! One invocation is one cell: a process grid, a thread budget per rank, a
//! matrix order and tile/band/block settings. It times the standard and
//! generalized eigensolvers and their individual stages on the public API.
//! Input preparation, input copies for each repeat and setup of the stage
//! intermediates are untimed.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use dlinalg::{
    Axis, BulgeBlocks, Distribution, Matrix, MatrixMut, band_to_tridiagonal,
    bt_band_to_tridiagonal, bt_reduction_to_band, cholesky, gen_to_std,
    hermitian_eigensolver, hermitian_generalized_eigensolver,
    hermitian_generalized_eigensolver_factorized, mpi::Grid, reduction_to_band,
    solve_lower_adjoint, tridiagonal_eigen,
};
use dlinalg_flow::{Options, Stats};
use mpi::collective::SystemOperation;
use mpi::environment::Threading;
use mpi::topology::SimpleCommunicator;
use mpi::traits::*;
use threadteam::{Exec, Pool};

const ALL_STAGES: &[&str] = &[
    "reduction_to_band",
    "band_to_tridiagonal",
    "tridiagonal_eigen",
    "bt_band_to_tridiag",
    "bt_reduction_to_band",
    "standard_full",
    "cholesky",
    "gen_to_std",
    "solve_lower_adjoint",
    "generalized_full",
    "generalized_factorized_full",
];

struct Config {
    cell: String,
    revision_dlinalg: String,
    revision_probe: String,
    host: String,
    nproc_all: usize,
    measured_cpus: String,
    threads: usize,
    grid_rows: i32,
    grid_cols: i32,
    n: usize,
    tile: usize,
    band: usize,
    chunk: Option<usize>,
    distributed: Option<usize>,
    repeats: usize,
    warmup: usize,
    stages: Vec<String>,
    dtype: String,
    verify: bool,
    out: Option<String>,
}

fn default_band(tile: usize) -> usize {
    // Mirrors eigensolver::band_size in dlinalg-rs.
    let mut divisor = tile / 100;
    while divisor > 1 {
        if tile % divisor == 0 {
            return tile / divisor;
        }
        divisor -= 1;
    }
    tile
}

impl Config {
    fn parse() -> Self {
        let mut cfg = Self {
            cell: "cell".into(),
            revision_dlinalg: "unknown".into(),
            revision_probe: "unknown".into(),
            host: read_trim("/proc/sys/kernel/hostname").unwrap_or_else(|| "unknown".into()),
            nproc_all: online_cpu_count(),
            measured_cpus: String::new(),
            threads: 1,
            grid_rows: 1,
            grid_cols: 1,
            n: 256,
            tile: 64,
            band: 64,
            chunk: None,
            distributed: None,
            repeats: 1,
            warmup: 0,
            stages: ALL_STAGES.iter().map(|s| (*s).to_string()).collect(),
            dtype: "f64".into(),
            verify: false,
            out: None,
        };
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut i = 0;
        while i < args.len() {
            let key = args[i].as_str();
            if key == "--verify" {
                cfg.verify = true;
                i += 1;
                continue;
            }
            let val = args.get(i + 1).unwrap_or_else(|| panic!("missing value for {key}"));
            match key {
                "--cell" => cfg.cell = val.clone(),
                "--revision-dlinalg" => cfg.revision_dlinalg = val.clone(),
                "--revision-probe" => cfg.revision_probe = val.clone(),
                "--host" => cfg.host = val.clone(),
                "--nproc-all" => cfg.nproc_all = val.parse().expect("nproc_all"),
                "--measured-cpus" => cfg.measured_cpus = val.clone(),
                "--threads" => cfg.threads = val.parse().expect("threads"),
                "--grid-rows" => cfg.grid_rows = val.parse().expect("grid_rows"),
                "--grid-cols" => cfg.grid_cols = val.parse().expect("grid_cols"),
                "--n" => cfg.n = val.parse().expect("n"),
                "--tile" => cfg.tile = val.parse().expect("tile"),
                "--band" => cfg.band = val.parse().expect("band"),
                "--chunk" => cfg.chunk = Some(val.parse().expect("chunk")),
                "--distributed" => cfg.distributed = Some(val.parse().expect("distributed")),
                "--repeats" => cfg.repeats = val.parse().expect("repeats"),
                "--warmup" => cfg.warmup = val.parse().expect("warmup"),
                "--stages" => {
                    cfg.stages = val
                        .split(',')
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .collect()
                }
                "--dtype" => cfg.dtype = val.clone(),
                "--out" => cfg.out = Some(val.clone()),
                other => panic!("unknown argument {other}"),
            }
            i += 2;
        }
        if cfg.band == 0 {
            cfg.band = default_band(cfg.tile);
        }
        assert_eq!(cfg.dtype, "f64", "this probe measures f64 only");
        cfg
    }
}

fn read_trim(path: &str) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn expand_cpu_list(list: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in list.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if let Some((lo, hi)) = part.split_once('-') {
            let lo: usize = lo.parse().expect("cpu range lo");
            let hi: usize = hi.parse().expect("cpu range hi");
            out.extend(lo..=hi);
        } else {
            out.push(part.parse().expect("cpu"));
        }
    }
    out
}

fn compress_cpus(cpus: &[usize]) -> String {
    let mut sorted = cpus.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut parts = Vec::new();
    let mut i = 0;
    while i < sorted.len() {
        let start = sorted[i];
        let mut end = start;
        while i + 1 < sorted.len() && sorted[i + 1] == end + 1 {
            i += 1;
            end = sorted[i];
        }
        if start == end {
            parts.push(format!("{start}"));
        } else {
            parts.push(format!("{start}-{end}"));
        }
        i += 1;
    }
    parts.join(",")
}

fn online_cpu_count() -> usize {
    read_trim("/sys/devices/system/cpu/online")
        .map(|s| expand_cpu_list(&s).len())
        .unwrap_or(1)
}

fn local_cpu_ms() -> f64 {
    // /proc/self/stat utime+stime are fields 14 and 15 after the comm field.
    let Ok(text) = fs::read_to_string("/proc/self/stat") else {
        return 0.0;
    };
    let Some(pos) = text.rfind(')') else {
        return 0.0;
    };
    let rest: Vec<&str> = text[pos + 1..].split_whitespace().collect();
    if rest.len() < 13 {
        return 0.0;
    }
    let utime: f64 = rest[11].parse().unwrap_or(0.0);
    let stime: f64 = rest[12].parse().unwrap_or(0.0);
    // Linux USER_HZ is 100 on x86_64.
    (utime + stime) * 10.0
}

fn all_reduce_max_f64(world: &SimpleCommunicator, x: f64) -> f64 {
    let mut out = [0.0_f64];
    world.all_reduce_into(&[x], &mut out, SystemOperation::max());
    out[0]
}

fn all_reduce_sum_f64(world: &SimpleCommunicator, x: f64) -> f64 {
    let mut out = [0.0_f64];
    world.all_reduce_into(&[x], &mut out, SystemOperation::sum());
    out[0]
}

fn all_reduce_sum_u64(world: &SimpleCommunicator, x: u64) -> u64 {
    let mut out = [0_u64];
    world.all_reduce_into(&[x], &mut out, SystemOperation::sum());
    out[0]
}

fn all_reduce_max_u64(world: &SimpleCommunicator, x: u64) -> u64 {
    let mut out = [0_u64];
    world.all_reduce_into(&[x], &mut out, SystemOperation::max());
    out[0]
}

fn global_stats(world: &SimpleCommunicator, s: Stats) -> Stats {
    Stats {
        participants: all_reduce_max_u64(world, s.participants as u64) as usize,
        team_refused: all_reduce_max_u64(world, u64::from(s.team_refused)) != 0,
        tasks: all_reduce_sum_u64(world, s.tasks as u64) as usize,
        expansions: all_reduce_sum_u64(world, s.expansions as u64) as usize,
        comms: all_reduce_sum_u64(world, s.comms as u64) as usize,
        gangs: all_reduce_sum_u64(world, s.gangs as u64) as usize,
        peak_outer: all_reduce_max_u64(world, s.peak_outer as u64) as usize,
    }
}

fn measure<F, R>(world: &SimpleCommunicator, f: F) -> (f64, f64, R)
where
    F: FnOnce() -> R,
{
    world.barrier();
    let cpu0 = local_cpu_ms();
    let start = Instant::now();
    let result = f();
    let secs = start.elapsed().as_secs_f64();
    let cpu1 = local_cpu_ms();
    let wall_ms = all_reduce_max_f64(world, secs) * 1000.0;
    let cpu_ms = all_reduce_sum_f64(world, (cpu1 - cpu0).max(0.0));
    (wall_ms, cpu_ms, result)
}

fn random(i: usize, j: usize, salt: u64) -> f64 {
    let mut x = (i as u64) << 32 ^ j as u64 ^ salt << 48 ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
}

#[derive(Clone, Copy)]
enum Kind {
    Hermitian,
    PositiveDefinite,
}

fn entry(kind: Kind, n: usize, i: usize, j: usize) -> f64 {
    if i < j {
        return f64::NAN;
    }
    match kind {
        Kind::Hermitian => random(i, j, 1),
        Kind::PositiveDefinite => {
            if i == j {
                n as f64 + 1.0 + random(i, j, 3)
            } else {
                random(i, j, 3)
            }
        }
    }
}

fn fill_local(dist: Distribution, kind: Kind, ld: usize, buf: &mut [f64]) {
    let n = dist.rows.len();
    let (rows, cols) = dist.local_shape();
    for j in 0..cols {
        let gj = dist.cols.global_element(j).expect("local column");
        for i in 0..rows {
            let gi = dist.rows.global_element(i).expect("local row");
            buf[i + j * ld] = entry(kind, n, gi, gj);
        }
    }
}

fn new_buffer(dist: Distribution) -> Vec<f64> {
    let (rows, cols) = dist.local_shape();
    vec![0.0; rows.max(1) * cols]
}

fn distribution(n: usize, tile: usize, grid: &Grid<'_>) -> Distribution {
    let (nr, nc) = grid.shape();
    let (r, c) = grid.coords();
    let axis = |ranks: i32, rank: i32| Axis::new(n, tile, tile, ranks as usize, rank as usize, 0, 0);
    Distribution {
        rows: axis(nr, r),
        cols: axis(nc, c),
    }
}

struct Ctx {
    cfg: Config,
    ranks: usize,
    mhz_min: f64,
    mhz_med: f64,
    mhz_max: f64,
    rows: Vec<String>,
}

impl Ctx {
    fn emit(
        &mut self,
        world: &SimpleCommunicator,
        stage: &str,
        repeat: usize,
        wall_ms: f64,
        cpu_ms: f64,
        stats: Stats,
        overlapped_steps: usize,
        concurrent_steps: usize,
        info: usize,
        verify: &str,
    ) {
        let s = global_stats(world, stats);
        if world.rank() != 0 {
            return;
        }
        let chunk = self
            .cfg
            .chunk
            .map(|v| v.to_string())
            .unwrap_or_else(|| "default".into());
        let distributed = self
            .cfg
            .distributed
            .map(|v| v.to_string())
            .unwrap_or_else(|| "default".into());
        let total_cores = self.ranks * self.cfg.threads;
        let fields = [
            self.cfg.revision_dlinalg.clone(),
            self.cfg.revision_probe.clone(),
            self.cfg.cell.clone(),
            self.cfg.host.clone(),
            self.cfg.nproc_all.to_string(),
            format!("{:.1}", self.mhz_min),
            format!("{:.1}", self.mhz_med),
            format!("{:.1}", self.mhz_max),
            self.cfg.dtype.clone(),
            self.cfg.n.to_string(),
            self.cfg.tile.to_string(),
            self.cfg.band.to_string(),
            chunk,
            distributed,
            self.cfg.grid_rows.to_string(),
            self.cfg.grid_cols.to_string(),
            self.ranks.to_string(),
            self.cfg.threads.to_string(),
            total_cores.to_string(),
            stage.to_string(),
            repeat.to_string(),
            format!("{wall_ms:.3}"),
            format!("{cpu_ms:.1}"),
            s.tasks.to_string(),
            s.expansions.to_string(),
            s.comms.to_string(),
            s.gangs.to_string(),
            s.participants.to_string(),
            s.peak_outer.to_string(),
            u8::from(s.team_refused).to_string(),
            overlapped_steps.to_string(),
            concurrent_steps.to_string(),
            info.to_string(),
            verify.to_string(),
            "1".to_string(),
        ];
        self.rows.push(fields.join("\t"));
    }
}

fn header() -> &'static str {
    "revision_dlinalg\trevision_probe\tcell\thost\tnproc_all\tmhz_min\tmhz_median\tmhz_max\tdtype\tn\ttile\tband\tchunk\tdistributed\tgrid_rows\tgrid_cols\tranks\tthreads\ttotal_cores\tstage\trepeat\twall_ms\tcpu_ms_sum\ttasks\texpansions\tcomms\tgangs\tparticipants\tpeak_outer\tteam_refused\toverlapped_steps\tconcurrent_steps\tinfo\tverify\tok"
}

fn median_u64(vals: &mut [u64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable();
    let mid = vals.len() / 2;
    if vals.len() % 2 == 0 {
        (vals[mid - 1] + vals[mid]) as f64 / 2.0
    } else {
        vals[mid] as f64
    }
}

fn local_trace(dist: Distribution, ld: usize, buf: &[f64]) -> f64 {
    let (rows, cols) = dist.local_shape();
    let mut sum = 0.0;
    for j in 0..cols {
        let gj = dist.cols.global_element(j).expect("local column");
        for i in 0..rows {
            let gi = dist.rows.global_element(i).expect("local row");
            if gi == gj {
                sum += buf[i + j * ld];
            }
        }
    }
    sum
}

fn check_eigs(values: &[f64], n: usize, expected_sum: Option<f64>) -> bool {
    if values.len() != n {
        return false;
    }
    if values.iter().any(|x| !x.is_finite()) {
        return false;
    }
    if !values.windows(2).all(|w| w[0] <= w[1]) {
        return false;
    }
    if let Some(expected) = expected_sum {
        let actual: f64 = values.iter().sum();
        let tol = 1e-6 * (1.0 + expected.abs());
        if (actual - expected).abs() > tol {
            return false;
        }
    }
    true
}

fn main() {
    let cfg = Config::parse();
    let cpus = expand_cpu_list(&cfg.measured_cpus);
    let (universe, _) =
        mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
    let world = universe.world();
    let rank = world.rank() as usize;
    let ranks = world.size() as usize;
    assert_eq!(
        ranks,
        (cfg.grid_rows * cfg.grid_cols) as usize,
        "grid {}x{} does not match {} MPI ranks",
        cfg.grid_rows,
        cfg.grid_cols,
        ranks
    );

    // Give each rank its own slice of the measured CPUs. The threadteam pool
    // inherits this affinity, so every participant of the rank stays inside it.
    if !cpus.is_empty() && cfg.threads > 0 && cpus.len() >= ranks * cfg.threads {
        let slice = &cpus[rank * cfg.threads..(rank + 1) * cfg.threads];
        let mask = compress_cpus(slice);
        let pid = std::process::id().to_string();
        let _ = Command::new("taskset")
            .args(["-pc", &mask, &pid])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let allowed = read_trim("/proc/self/status")
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("Cpus_allowed_list:"))
                    .map(|l| l.split_once(':').map(|(_, v)| v.trim().to_string()))
                    .unwrap_or(None)
            })
            .unwrap_or_default();
        eprintln!(
            "rank={rank} pinned={mask} cpus_allowed={allowed} threads={}",
            cfg.threads
        );
    }

    // Sample scaling_cur_freq while the cell runs (rank 0 only).
    let stop_sampler = Arc::new(AtomicBool::new(false));
    let mhz_samples = Arc::new(Mutex::new(Vec::<u64>::new()));
    let sampler = if rank == 0 {
        let stop = stop_sampler.clone();
        let samples = mhz_samples.clone();
        let sample_cpus = if cpus.is_empty() {
            read_trim("/sys/devices/system/cpu/online")
                .map(|s| expand_cpu_list(&s))
                .unwrap_or_else(|| vec![0])
        } else {
            cpus.clone()
        };
        Some(std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let mut vals = Vec::new();
                for cpu in &sample_cpus {
                    if let Ok(text) = fs::read_to_string(format!(
                        "/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"
                    )) {
                        if let Ok(khz) = text.trim().parse::<u64>() {
                            vals.push(khz);
                        }
                    }
                }
                if !vals.is_empty() {
                    let mean = vals.iter().sum::<u64>() / vals.len() as u64;
                    samples.lock().unwrap().push(mean);
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }))
    } else {
        None
    };

    let grid = Grid::new(&universe, cfg.grid_rows, cfg.grid_cols).expect("MPI grid");
    let pool = Pool::builder()
        .threads(cfg.threads)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .expect("threadteam pool");
    let mut exec = Exec::new(&pool, cfg.threads).expect("threadteam exec");

    let n = cfg.n;
    let tile = cfg.tile;
    let band = cfg.band;
    let dist = distribution(n, tile, &grid);
    let (local_rows, _local_cols) = dist.local_shape();
    let ld = local_rows.max(1);
    let mut a_base = new_buffer(dist);
    fill_local(dist, Kind::Hermitian, ld, &mut a_base);
    let mut b_base = new_buffer(dist);
    fill_local(dist, Kind::PositiveDefinite, ld, &mut b_base);

    let has = |name: &str| cfg.stages.iter().any(|s| s == name);
    let need_band = has("band_to_tridiagonal")
        || has("tridiagonal_eigen")
        || has("bt_band_to_tridiag")
        || has("bt_reduction_to_band");
    let need_tri = has("tridiagonal_eigen")
        || has("bt_band_to_tridiag")
        || has("bt_reduction_to_band");
    let need_ztri = has("bt_band_to_tridiag")
        || has("bt_reduction_to_band")
        || has("solve_lower_adjoint");
    let need_zbt = has("bt_reduction_to_band");
    let need_l = has("gen_to_std")
        || has("solve_lower_adjoint")
        || has("generalized_factorized_full");

    // Untimed setup of the stage inputs.
    let mut a_band: Option<Vec<f64>> = None;
    let mut taus: Option<Vec<Vec<f64>>> = None;
    if need_band {
        let mut work = a_base.clone();
        let reduction = {
            let mut ma = MatrixMut::from_scalapack(dist, &mut work, ld);
            reduction_to_band(&mut exec, Options::default(), &grid, &mut ma, band)
        };
        taus = Some(reduction.taus);
        a_band = Some(work);
    }

    let mut tri_diagonal: Option<Vec<f64>> = None;
    let mut tri_off_diagonal: Option<Vec<f64>> = None;
    let mut reflectors: Option<Matrix<f64>> = None;
    if need_tri {
        let mut work = a_band.clone().expect("band setup");
        let tri = {
            let ma = MatrixMut::from_scalapack(dist, &mut work, ld);
            band_to_tridiagonal(
                &mut exec,
                Options::default(),
                &grid,
                &ma,
                band,
                BulgeBlocks::default(),
            )
            .expect("band_to_tridiagonal setup")
        };
        tri_diagonal = Some(tri.diagonal);
        tri_off_diagonal = Some(tri.off_diagonal);
        reflectors = Some(tri.reflectors);
    }

    let mut z_tri: Option<Vec<f64>> = None;
    if need_ztri {
        let mut z = new_buffer(dist);
        let (diag, off) = (
            tri_diagonal.as_ref().expect("tri diagonal"),
            tri_off_diagonal.as_ref().expect("tri off diagonal"),
        );
        {
            let mut mz = MatrixMut::from_scalapack(dist, &mut z, ld);
            let _ = tridiagonal_eigen(&mut exec, Options::default(), &grid, diag, off, &mut mz);
        }
        z_tri = Some(z);
    }

    let mut z_bt: Option<Vec<f64>> = None;
    if need_zbt {
        let mut z = z_tri.clone().expect("z_tri setup");
        let refl = reflectors.as_ref().expect("reflectors setup");
        {
            let mut mz = MatrixMut::from_scalapack(dist, &mut z, ld);
            let _ = bt_band_to_tridiagonal(
                &mut exec,
                Options::default(),
                &grid,
                band,
                &mut mz,
                refl,
            );
        }
        z_bt = Some(z);
    }

    let mut l_base: Option<Vec<f64>> = None;
    if need_l {
        let mut b = b_base.clone();
        {
            let mut mb = MatrixMut::from_scalapack(dist, &mut b, ld);
            let report = cholesky(&mut exec, Options::default(), &grid, &mut mb);
            assert_eq!(report.info, 0, "setup cholesky failed");
        }
        l_base = Some(b);
    }

    // MHz statistics so far; the sampler continues through the measurements.
    let mut samples_now: Vec<u64> = if rank == 0 {
        mhz_samples.lock().unwrap().clone()
    } else {
        Vec::new()
    };
    let (mut mhz_min, mut mhz_med, mut mhz_max) = if samples_now.is_empty() {
        let fallback = read_trim("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        (fallback as f64 / 1000.0, fallback as f64 / 1000.0, fallback as f64 / 1000.0)
    } else {
        let min = *samples_now.iter().min().unwrap();
        let max = *samples_now.iter().max().unwrap();
        let med = median_u64(&mut samples_now);
        (min as f64 / 1000.0, med / 1000.0, max as f64 / 1000.0)
    };

    let mut ctx = Ctx {
        cfg: cfg.clone_without_stages(),
        ranks,
        mhz_min,
        mhz_med,
        mhz_max,
        rows: Vec::new(),
    };

    let total_iters = cfg.warmup + cfg.repeats;
    let blocks = BulgeBlocks {
        chunk: cfg.chunk,
        distributed: cfg.distributed,
    };
    let trace_local = local_trace(dist, ld, &a_base);
    let trace_sum = all_reduce_sum_f64(&world, trace_local);

    for stage in &cfg.stages {
        match stage.as_str() {
            "reduction_to_band" => {
                for it in 0..total_iters {
                    let mut work = a_base.clone();
                    let (wall, cpu, result) = measure(&world, || {
                        let mut ma = MatrixMut::from_scalapack(dist, &mut work, ld);
                        reduction_to_band(&mut exec, Options::default(), &grid, &mut ma, band)
                    });
                    if it >= cfg.warmup {
                        ctx.emit(&world, stage, it - cfg.warmup, wall, cpu, result.stats, 0, 0, 0, "n/a");
                    }
                }
            }
            "band_to_tridiagonal" => {
                for it in 0..total_iters {
                    let mut work = a_band.clone().expect("a_band");
                    let (wall, cpu, result) = measure(&world, || {
                        let ma = MatrixMut::from_scalapack(dist, &mut work, ld);
                        band_to_tridiagonal(
                            &mut exec,
                            Options::default(),
                            &grid,
                            &ma,
                            band,
                            blocks,
                        )
                        .expect("band_to_tridiagonal")
                    });
                    if it >= cfg.warmup {
                        ctx.emit(&world, stage, it - cfg.warmup, wall, cpu, result.stats, 0, 0, 0, "n/a");
                    }
                }
            }
            "tridiagonal_eigen" => {
                let diag = tri_diagonal.as_ref().expect("tri diagonal");
                let off = tri_off_diagonal.as_ref().expect("tri off diagonal");
                for it in 0..total_iters {
                    let mut z = new_buffer(dist);
                    let (wall, cpu, result) = measure(&world, || {
                        let mut mz = MatrixMut::from_scalapack(dist, &mut z, ld);
                        tridiagonal_eigen(&mut exec, Options::default(), &grid, diag, off, &mut mz)
                    });
                    if it >= cfg.warmup {
                        ctx.emit(&world, stage, it - cfg.warmup, wall, cpu, result.stats, 0, 0, 0, "n/a");
                    }
                }
            }
            "bt_band_to_tridiag" => {
                let refl = reflectors.as_ref().expect("reflectors");
                for it in 0..total_iters {
                    let mut z = z_tri.clone().expect("z_tri");
                    let (wall, cpu, stats) = measure(&world, || {
                        let mut mz = MatrixMut::from_scalapack(dist, &mut z, ld);
                        bt_band_to_tridiagonal(
                            &mut exec,
                            Options::default(),
                            &grid,
                            band,
                            &mut mz,
                            refl,
                        )
                    });
                    if it >= cfg.warmup {
                        ctx.emit(&world, stage, it - cfg.warmup, wall, cpu, stats, 0, 0, 0, "n/a");
                    }
                }
            }
            "bt_reduction_to_band" => {
                let refl = reflectors.as_ref().expect("reflectors");
                let _ = refl;
                let taus = taus.as_ref().expect("taus");
                let mut v_work = a_band.clone().expect("a_band");
                let mv = MatrixMut::from_scalapack(dist, &mut v_work, ld);
                for it in 0..total_iters {
                    let mut z = z_bt.clone().expect("z_bt");
                    let (wall, cpu, stats) = measure(&world, || {
                        let mut mz = MatrixMut::from_scalapack(dist, &mut z, ld);
                        bt_reduction_to_band(
                            &mut exec,
                            Options::default(),
                            &grid,
                            band,
                            &mut mz,
                            &mv,
                            taus,
                        )
                    });
                    if it >= cfg.warmup {
                        ctx.emit(&world, stage, it - cfg.warmup, wall, cpu, stats, 0, 0, 0, "n/a");
                    }
                }
            }
            "standard_full" => {
                for it in 0..total_iters {
                    let mut a = a_base.clone();
                    let mut z = new_buffer(dist);
                    let (wall, cpu, result) = measure(&world, || {
                        let mut ma = MatrixMut::from_scalapack(dist, &mut a, ld);
                        let mut mz = MatrixMut::from_scalapack(dist, &mut z, ld);
                        hermitian_eigensolver(
                            &mut exec,
                            Options::default(),
                            &grid,
                            &mut ma,
                            &mut mz,
                            0..n,
                        )
                        .expect("hermitian_eigensolver")
                    });
                    if it >= cfg.warmup {
                        let ok = check_eigs(&result.eigenvalues, n, Some(trace_sum));
                        let verify = if ok { "pass" } else { "fail" };
                        ctx.emit(&world, stage, it - cfg.warmup, wall, cpu, result.stats, 0, 0, 0, verify);
                    }
                }
            }
            "cholesky" => {
                for it in 0..total_iters {
                    let mut b = b_base.clone();
                    let (wall, cpu, report) = measure(&world, || {
                        let mut mb = MatrixMut::from_scalapack(dist, &mut b, ld);
                        cholesky(&mut exec, Options::default(), &grid, &mut mb)
                    });
                    if it >= cfg.warmup {
                        ctx.emit(
                            &world,
                            stage,
                            it - cfg.warmup,
                            wall,
                            cpu,
                            report.stats,
                            report.overlapped_steps,
                            report.concurrent_steps,
                            report.info,
                            "n/a",
                        );
                    }
                }
            }
            "gen_to_std" => {
                let l = l_base.as_ref().expect("l_base");
                for it in 0..total_iters {
                    let mut a = a_base.clone();
                    let mut ml_buf = l.clone();
                    let (wall, cpu, stats) = measure(&world, || {
                        let mut ma = MatrixMut::from_scalapack(dist, &mut a, ld);
                        let mut ml = MatrixMut::from_scalapack(dist, &mut ml_buf, ld);
                        gen_to_std(&mut exec, Options::default(), &grid, &mut ma, &mut ml)
                    });
                    if it >= cfg.warmup {
                        ctx.emit(&world, stage, it - cfg.warmup, wall, cpu, stats, 0, 0, 0, "n/a");
                    }
                }
            }
            "solve_lower_adjoint" => {
                let l = l_base.as_ref().expect("l_base");
                let z_rhs = z_tri.clone().expect("z_tri");
                for it in 0..total_iters {
                    let mut ml_buf = l.clone();
                    let mut z = z_rhs.clone();
                    let (wall, cpu, stats) = measure(&world, || {
                        let mut ml = MatrixMut::from_scalapack(dist, &mut ml_buf, ld);
                        let mut mz = MatrixMut::from_scalapack(dist, &mut z, ld);
                        solve_lower_adjoint(&mut exec, Options::default(), &grid, &mut ml, &mut mz)
                    });
                    if it >= cfg.warmup {
                        ctx.emit(&world, stage, it - cfg.warmup, wall, cpu, stats, 0, 0, 0, "n/a");
                    }
                }
            }
            "generalized_full" => {
                for it in 0..total_iters {
                    let mut a = a_base.clone();
                    let mut b = b_base.clone();
                    let mut z = new_buffer(dist);
                    let (wall, cpu, result) = measure(&world, || {
                        let mut ma = MatrixMut::from_scalapack(dist, &mut a, ld);
                        let mut mb = MatrixMut::from_scalapack(dist, &mut b, ld);
                        let mut mz = MatrixMut::from_scalapack(dist, &mut z, ld);
                        hermitian_generalized_eigensolver(
                            &mut exec,
                            Options::default(),
                            &grid,
                            &mut ma,
                            &mut mb,
                            &mut mz,
                            0..n,
                        )
                        .expect("hermitian_generalized_eigensolver")
                    });
                    if it >= cfg.warmup {
                        let ok = check_eigs(&result.eigenvalues, n, None);
                        let verify = if ok { "pass" } else { "fail" };
                        ctx.emit(&world, stage, it - cfg.warmup, wall, cpu, result.stats, 0, 0, 0, verify);
                    }
                }
            }
            "generalized_factorized_full" => {
                let l = l_base.as_ref().expect("l_base");
                for it in 0..total_iters {
                    let mut a = a_base.clone();
                    let mut ml_buf = l.clone();
                    let mut z = new_buffer(dist);
                    let (wall, cpu, result) = measure(&world, || {
                        let mut ma = MatrixMut::from_scalapack(dist, &mut a, ld);
                        let mut ml = MatrixMut::from_scalapack(dist, &mut ml_buf, ld);
                        let mut mz = MatrixMut::from_scalapack(dist, &mut z, ld);
                        hermitian_generalized_eigensolver_factorized(
                            &mut exec,
                            Options::default(),
                            &grid,
                            &mut ma,
                            &mut ml,
                            &mut mz,
                            0..n,
                        )
                        .expect("hermitian_generalized_eigensolver_factorized")
                    });
                    if it >= cfg.warmup {
                        let ok = check_eigs(&result.eigenvalues, n, None);
                        let verify = if ok { "pass" } else { "fail" };
                        ctx.emit(&world, stage, it - cfg.warmup, wall, cpu, result.stats, 0, 0, 0, verify);
                    }
                }
            }
            other => panic!("unknown stage {other}"),
        }
    }

    // Stop the sampler and recompute the cell-level MHz range over the whole run.
    stop_sampler.store(true, Ordering::Relaxed);
    if let Some(handle) = sampler {
        let _ = handle.join();
    }
    if rank == 0 {
        let mut all = mhz_samples.lock().unwrap().clone();
        if !all.is_empty() {
            mhz_min = *all.iter().min().unwrap() as f64 / 1000.0;
            mhz_max = *all.iter().max().unwrap() as f64 / 1000.0;
            mhz_med = median_u64(&mut all) / 1000.0;
        }
    }

    let out_path = ctx.cfg.out.clone();
    if rank == 0 {
        let mut out: Box<dyn Write> = match out_path {
            Some(path) if path != "-" => Box::new(BufWriter::new(
                fs::File::create(&path).expect("create output file"),
            )),
            _ => Box::new(BufWriter::new(io::stdout())),
        };
        writeln!(out, "{}", header()).expect("write header");
        for line in &ctx.rows {
            // Rewrite the cell-level MHz columns with the full-run sampler range.
            let mut cols: Vec<String> = line.split('\t').map(|s| s.to_string()).collect();
            if cols.len() >= 8 {
                cols[5] = format!("{mhz_min:.1}");
                cols[6] = format!("{mhz_med:.1}");
                cols[7] = format!("{mhz_max:.1}");
            }
            writeln!(out, "{}", cols.join("\t")).expect("write row");
        }
        out.flush().expect("flush output");
    }

    world.barrier();
    let verify_failures = if rank == 0 {
        ctx.rows.iter().filter(|l| l.ends_with("\tfail\t1")).count()
    } else {
        0
    };
    let total_failures = all_reduce_sum_u64(&world, verify_failures as u64);
    if total_failures > 0 {
        eprintln!("ERROR: {total_failures} verification failures");
        std::process::exit(1);
    }
}

impl Config {
    fn clone_without_stages(&self) -> Self {
        Self {
            cell: self.cell.clone(),
            revision_dlinalg: self.revision_dlinalg.clone(),
            revision_probe: self.revision_probe.clone(),
            host: self.host.clone(),
            nproc_all: self.nproc_all,
            measured_cpus: self.measured_cpus.clone(),
            threads: self.threads,
            grid_rows: self.grid_rows,
            grid_cols: self.grid_cols,
            n: self.n,
            tile: self.tile,
            band: self.band,
            chunk: self.chunk,
            distributed: self.distributed,
            repeats: self.repeats,
            warmup: self.warmup,
            stages: self.stages.clone(),
            dtype: self.dtype.clone(),
            verify: self.verify,
            out: self.out.clone(),
        }
    }
}
