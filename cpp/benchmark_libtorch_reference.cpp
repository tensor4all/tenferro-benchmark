// LibTorch C++ reference for the CPU latency suites (tenferro-benchmark#548).
//
// One process measures one operation at one size on one thread. The sampling
// scheme mirrors src/bin/perf_issue_case.rs: explicit initialization, warmup
// batches, calibration toward a target wall-clock interval, then retained-output
// samples. Inputs, output allocation for the `_out` form and validation are
// outside the clock; an allocating operation keeps its result until the clock
// stops.
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kRetentionBudgetBytes = 512ull << 20;
constexpr std::size_t kCalibrationMaxIterations = 1ull << 20;

struct Args {
    std::string op;
    std::string arm;
    std::string case_id;
    int64_t n = 4;
    int threads = 1;
    int warmups = 3;
    int samples = 15;
    uint64_t target_ns = 2'000'000;
    std::string output;
};

struct Sample {
    std::size_t sample_index;
    uint64_t elapsed_ns;
    std::size_t iterations;
};

struct Measurement {
    std::size_t iterations = 0;
    uint64_t calibrated_ns = 0;
    std::vector<Sample> samples;
};

[[noreturn]] void usage_error(const std::string& message) {
    throw std::invalid_argument(message);
}

uint64_t parse_u64(const std::string& value, const std::string& key) {
    std::size_t consumed = 0;
    unsigned long long parsed = 0;
    try {
        parsed = std::stoull(value, &consumed);
    } catch (const std::exception&) {
        usage_error("invalid value for " + key + ": " + value);
    }
    if (consumed != value.size()) {
        usage_error("invalid value for " + key + ": " + value);
    }
    return static_cast<uint64_t>(parsed);
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                usage_error(std::string("missing value for ") + what);
            }
            return argv[++i];
        };
        if (key == "--op") {
            args.op = next("--op");
        } else if (key == "--arm") {
            args.arm = next("--arm");
        } else if (key == "--case-id") {
            args.case_id = next("--case-id");
        } else if (key == "--n") {
            args.n = static_cast<int64_t>(parse_u64(next("--n"), "--n"));
        } else if (key == "--threads") {
            args.threads = static_cast<int>(parse_u64(next("--threads"), "--threads"));
        } else if (key == "--warmups") {
            args.warmups = static_cast<int>(parse_u64(next("--warmups"), "--warmups"));
        } else if (key == "--samples") {
            args.samples = static_cast<int>(parse_u64(next("--samples"), "--samples"));
        } else if (key == "--target-ns") {
            args.target_ns = parse_u64(next("--target-ns"), "--target-ns");
        } else if (key == "--output") {
            args.output = next("--output");
        } else {
            usage_error("unknown argument: " + key);
        }
    }
    if (args.op.empty()) {
        usage_error("--op is required");
    }
    if (args.n < 1) {
        usage_error("--n must be positive");
    }
    if (args.threads < 1 || args.warmups < 0 || args.samples < 1) {
        usage_error("--threads, --warmups and --samples must be valid");
    }
    if (args.op == "exp_chain" && args.arm.empty()) {
        usage_error("--arm is required for --op exp_chain");
    }
    return args;
}

torch::Tensor data(int64_t n, uint64_t seed) {
    const int64_t len = n * n;
    std::vector<double> values;
    values.reserve(static_cast<std::size_t>(len));
    // Same generator and seeds as the tenferro-rs arm's `values()` in
    // src/bin/perf_issue_case.rs, so both sides see identical operands.
    for (int64_t i = 0; i < len; ++i) {
        const uint64_t x = (static_cast<uint64_t>(i) * 2'654'435'761ULL
            + seed * 97ULL)
            % 2001ULL;
        values.push_back((static_cast<double>(x) / 1000.0 - 1.0) * 0.5);
    }
    return torch::from_blob(
               values.data(),
               {n, n},
               torch::TensorOptions().dtype(torch::kFloat64))
        .clone();
}

double max_relative_error(const torch::Tensor& got, const std::vector<double>& want) {
    if (got.numel() != static_cast<int64_t>(want.size())) {
        throw std::runtime_error("result element count differs from the host reference");
    }
    const double* actual = got.data_ptr<double>();
    double worst = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(actual[i])) {
            return std::numeric_limits<double>::infinity();
        }
        const double error = std::abs(actual[i] - want[i]) / std::max(std::abs(want[i]), 1.0);
        worst = std::max(worst, error);
    }
    return worst;
}

Measurement measure_batches(
    const Args& args,
    std::size_t retained_bytes,
    const std::function<uint64_t(std::size_t)>& batch) {
    const std::size_t cap = std::clamp<std::size_t>(
        kRetentionBudgetBytes / std::max<std::size_t>(retained_bytes, 1),
        1,
        kCalibrationMaxIterations);

    for (int i = 0; i < args.warmups; ++i) {
        batch(1);
    }

    const auto calibration_start = std::chrono::steady_clock::now();
    std::size_t iterations = 1;
    uint64_t calibrated_ns = 0;
    while (true) {
        const uint64_t elapsed = batch(iterations);
        if (elapsed >= args.target_ns || iterations >= cap) {
            calibrated_ns = elapsed;
            break;
        }
        if (std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - calibration_start)
                .count()
            >= 5'000'000'000LL) {
            throw std::runtime_error("calibration deadline exceeded");
        }
        iterations = std::min(iterations * 2, cap);
    }

    Measurement measurement;
    measurement.iterations = iterations;
    measurement.calibrated_ns = calibrated_ns;
    measurement.samples.reserve(static_cast<std::size_t>(args.samples));
    for (int sample_index = 0; sample_index < args.samples; ++sample_index) {
        const uint64_t elapsed_ns = batch(iterations);
        if (elapsed_ns == 0) {
            throw std::runtime_error("timed sample elapsed zero nanoseconds");
        }
        measurement.samples.push_back(
            Sample{static_cast<std::size_t>(sample_index), elapsed_ns, iterations});
    }
    return measurement;
}

/// An allocating operation: every result is retained until the clock stops.
Measurement measure_allocating(
    const Args& args,
    std::size_t retained_bytes,
    const std::function<torch::Tensor()>& op) {
    {
        auto initialized = op();
        volatile auto sink = initialized.numel();
        (void)sink;
    }
    const auto batch = [&](std::size_t iterations) -> uint64_t {
        std::vector<torch::Tensor> outputs;
        outputs.reserve(iterations);
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            outputs.push_back(op());
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
                                 .count();
        asm volatile("" : : "g"(&outputs) : "memory");
        return static_cast<uint64_t>(elapsed);
    };
    return measure_batches(args, retained_bytes, batch);
}

/// A caller-owned output operation: the output buffer is reused and stays alive.
Measurement measure_into(
    const Args& args,
    std::size_t retained_bytes,
    const std::function<void()>& op) {
    op();
    const auto batch = [&](std::size_t iterations) -> uint64_t {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            op();
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
                                 .count();
        return static_cast<uint64_t>(elapsed);
    };
    return measure_batches(args, retained_bytes, batch);
}

std::string json_escape(const std::string& value) {
    std::ostringstream out;
    for (const char c : value) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: out << c; break;
        }
    }
    return out.str();
}

std::string render(
    const Args& args,
    const std::string& case_id,
    const std::string& validation_kind,
    double max_rel_error,
    const Measurement& measurement) {
    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"suite_id\":\"cpu/libtorch_reference\""
        << ",\"case_id\":\"" << json_escape(case_id) << "\""
        << ",\"backend\":\"libtorch-cpp\""
        << ",\"op\":\"" << json_escape(args.op) << "\""
        << ",\"n\":" << args.n
        << ",\"dtype\":\"f64\""
        << ",\"threads_requested\":" << args.threads
        << ",\"correctness_status\":\"passed\""
        << ",\"validation_kind\":\"" << json_escape(validation_kind) << "\""
        << ",\"max_rel_error\":" << max_rel_error
        << ",\"calibration\":{\"target_ns\":" << args.target_ns
        << ",\"iterations\":" << measurement.iterations
        << ",\"elapsed_ns\":" << measurement.calibrated_ns << "}"
        << ",\"samples\":[";
    for (std::size_t i = 0; i < measurement.samples.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        const auto& sample = measurement.samples[i];
        out << "{\"sample_index\":" << sample.sample_index
            << ",\"elapsed_ns\":" << sample.elapsed_ns
            << ",\"iterations\":" << sample.iterations << "}";
    }
    out << "]}";
    return out.str();
}


torch::Tensor f32_data() {
    const std::vector<float> values = {0.1f, 0.2f, 0.3f, 0.4f};
    return torch::from_blob(
               const_cast<float*>(values.data()),
               {2, 2},
               torch::TensorOptions().dtype(torch::kFloat32))
        .clone();
}

double max_relative_error_f32(const torch::Tensor& got, const std::vector<double>& want) {
    if (got.numel() != static_cast<int64_t>(want.size())) {
        throw std::runtime_error("result element count differs from the host reference");
    }
    const float* actual = got.data_ptr<float>();
    double worst = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(actual[i])) {
            return std::numeric_limits<double>::infinity();
        }
        const double error = std::abs(static_cast<double>(actual[i]) - want[i])
            / std::max(std::abs(want[i]), 1.0);
        worst = std::max(worst, error);
    }
    return worst;
}

std::vector<double> exp_reference() {
    return {std::exp(0.1), std::exp(0.2), std::exp(0.3), std::exp(0.4)};
}

std::string read_cpus_allowed_list() {
    std::ifstream status("/proc/self/status");
    if (!status.is_open()) {
        return {};
    }
    std::string line;
    const std::string prefix = "Cpus_allowed_list:";
    while (std::getline(status, line)) {
        if (line.rfind(prefix, 0) == 0) {
            std::string value = line.substr(prefix.size());
            const auto first = value.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) {
                return {};
            }
            const auto last = value.find_last_not_of(" \t\r\n");
            return value.substr(first, last - first + 1);
        }
    }
    return {};
}

std::string render_exp_chain(
    const Args& args,
    const std::string& case_id,
    const std::string& validation_kind,
    double max_rel_error,
    const std::string& cpus_allowed_list,
    const Measurement& measurement) {
    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"suite_id\":\"cpu/latency\""
        << ",\"case_id\":\"" << json_escape(case_id) << "\""
        << ",\"backend\":\"libtorch-cpp\""
        << ",\"op\":\"exp_chain\""
        << ",\"arm\":\"" << json_escape(args.arm) << "\""
        << ",\"n\":" << args.n
        << ",\"dtype\":\"f32\""
        << ",\"shape\":[2,2]"
        << ",\"threads_requested\":" << args.threads
        << ",\"threads_actual\":" << at::get_num_threads();
    if (!cpus_allowed_list.empty()) {
        out << ",\"cpus_allowed_list\":\"" << json_escape(cpus_allowed_list) << "\"";
    } else {
        out << ",\"cpus_allowed_list\":null";
    }
    out << ",\"correctness_status\":\"passed\""
        << ",\"validation_kind\":\"" << json_escape(validation_kind) << "\""
        << ",\"max_rel_error\":" << max_rel_error
        << ",\"calibration\":{\"target_ns\":" << args.target_ns
        << ",\"iterations\":" << measurement.iterations
        << ",\"elapsed_ns\":" << measurement.calibrated_ns << "}"
        << ",\"samples\":[";
    for (std::size_t i = 0; i < measurement.samples.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        const auto& sample = measurement.samples[i];
        out << "{\"sample_index\":" << sample.sample_index
            << ",\"elapsed_ns\":" << sample.elapsed_ns
            << ",\"iterations\":" << sample.iterations << "}";
    }
    out << "]}";
    return out.str();
}

int run_exp_chain(const Args& args) {
    const std::string cpus_allowed_list = read_cpus_allowed_list();
    const std::int64_t n = args.n;
    if (n < 1) {
        usage_error("--n must be positive");
    }
    const auto want = exp_reference();
    const std::size_t bytes = 4 * sizeof(float);
    double max_rel_error = 0.0;
    std::string validation_kind =
        (args.arm == "backward" || args.arm == "forward_backward_eager_tracked")
            ? "single_step_gradient" : "single_step_exp";
    Measurement measurement;

    if (args.arm == "forward_direct_vs_inference") {
        // Inference mode removes autograd view tracking and version-counter bumps,
        // not ATen eager dispatch or allocation.
        c10::InferenceMode inference_mode(true);
        const auto x = f32_data();
        {
            max_rel_error = max_relative_error_f32(at::exp(x), want);
            const auto op = [&]() {
                auto cur = x;
                for (std::int64_t i = 0; i < n; ++i) {
                    cur = at::exp(cur);
                }
                return cur;
            };
            // The guard is installed outside calibration and timing.
            measurement = measure_allocating(args, bytes, op);
        }
    } else if (args.arm == "forward_eager_untracked" || args.arm == "forward_eager_tracked") {
        auto x = f32_data();
        if (args.arm == "forward_eager_tracked") {
            x = x.requires_grad_(true);
        }
        max_rel_error = max_relative_error_f32(at::exp(x), want);
        const auto op = [&]() {
            auto cur = x;
            for (std::int64_t i = 0; i < n; ++i) {
                cur = at::exp(cur);
            }
            return cur;
        };
        measurement = measure_allocating(args, bytes, op);
    } else if (args.arm == "forward_backward_eager_tracked") {
        const auto step = [](const torch::Tensor& leaf, std::int64_t count) {
            auto cur = at::exp(leaf);
            for (std::int64_t i = 1; i < count; ++i) {
                cur = at::exp(cur);
            }
            auto loss = cur.sum();
            loss.backward();
            return std::make_pair(std::move(cur), std::move(loss));
        };
        const auto leaf = f32_data().requires_grad_(true);
        step(leaf, 1);
        max_rel_error = max_relative_error_f32(leaf.grad(), want);
        const auto batch = [&](std::size_t iterations) -> uint64_t {
            std::vector<torch::Tensor> leaves;
            std::vector<std::pair<torch::Tensor, torch::Tensor>> outputs;
            leaves.reserve(iterations);
            outputs.reserve(iterations);
            for (std::size_t i = 0; i < iterations; ++i) {
                leaves.push_back(f32_data().requires_grad_(true));
            }
            const auto start = std::chrono::steady_clock::now();
            for (const auto& input : leaves) {
                outputs.push_back(step(input, n));
            }
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
        };
        batch(1);
        // Budget estimated retained memory, not operations: 256 bytes per exp node.
        const auto retained_bytes = static_cast<std::size_t>(n) * 256;
        measurement = measure_batches(args, retained_bytes, batch);
    } else if (args.arm == "backward") {
        {
            auto leaf = f32_data().requires_grad_(true);
            auto loss = at::exp(leaf).sum();
            loss.backward();
            max_rel_error = max_relative_error_f32(leaf.grad(), want);
        }
        auto leaf = f32_data().requires_grad_(true);
        auto cur = leaf;
        for (std::int64_t i = 0; i < n; ++i) {
            cur = at::exp(cur);
        }
        auto loss = cur.sum();
        const auto step = [&]() { loss.backward(at::Tensor(), true, false); };
        measurement = measure_into(args, static_cast<std::size_t>(n) * 256, step);
    } else {
        usage_error("unknown --arm: " + args.arm);
    }

    if (!std::isfinite(max_rel_error) || max_rel_error > 1e-6) {
        throw std::runtime_error(
            "numerical check failed: relative error " + std::to_string(max_rel_error));
    }
    const std::string case_id =
        args.case_id.empty() ? args.arm + "_n" + std::to_string(args.n) : args.case_id;
    const std::string document =
        render_exp_chain(args, case_id, validation_kind, max_rel_error, cpus_allowed_list, measurement);
    std::cout << document << "\n";
    if (!args.output.empty()) {
        std::ofstream out(args.output);
        if (!out) {
            throw std::runtime_error("cannot open --output: " + args.output);
        }
        out << document << "\n";
    }
    return 0;
}

int run(const Args& args) {
    at::set_num_threads(args.threads);
    at::set_num_interop_threads(1);
    if (args.op == "exp_chain") {
        return run_exp_chain(args);
    }
    c10::InferenceMode inference_mode(true);

    const int64_t n = args.n;
    const std::size_t matrix_bytes = static_cast<std::size_t>(n * n) * sizeof(double);
    double max_rel_error = 0.0;
    std::string validation_kind = "numerical";
    Measurement measurement;

    if (args.op == "dot_general_into") {
        const auto a = data(n, 120);
        const auto b = data(n, 121);
        auto out = at::empty({n, n}, torch::TensorOptions().dtype(torch::kFloat64));
        const auto a_acc = a.accessor<double, 2>();
        const auto b_acc = b.accessor<double, 2>();
        std::vector<double> want(static_cast<std::size_t>(n * n), 0.0);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                double sum = 0.0;
                for (int64_t k = 0; k < n; ++k) {
                    sum += a_acc[i][k] * b_acc[k][j];
                }
                want[static_cast<std::size_t>(i * n + j)] = sum;
            }
        }
        auto step = [&]() { at::mm_out(out, a, b); };
        measurement = measure_into(args, matrix_bytes, step);
        max_rel_error = max_relative_error(out, want);
    } else if (args.op == "add") {
        const auto a = data(n, 120);
        const auto b = data(n, 121);
        const auto a_acc = a.accessor<double, 2>();
        const auto b_acc = b.accessor<double, 2>();
        std::vector<double> want(static_cast<std::size_t>(n * n), 0.0);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                want[static_cast<std::size_t>(i * n + j)] = a_acc[i][j] + b_acc[i][j];
            }
        }
        const auto op = [&]() { return at::add(a, b); };
        measurement = measure_allocating(args, matrix_bytes, op);
        max_rel_error = max_relative_error(op(), want);
    } else if (args.op == "scale_real") {
        const auto a = data(n, 120);
        const auto a_acc = a.accessor<double, 2>();
        std::vector<double> want(static_cast<std::size_t>(n * n), 0.0);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                want[static_cast<std::size_t>(i * n + j)] = 2.0 * a_acc[i][j];
            }
        }
        const auto op = [&]() { return at::mul(a, 2.0); };
        measurement = measure_allocating(args, matrix_bytes, op);
        max_rel_error = max_relative_error(op(), want);
    } else if (args.op == "reduce_sum_all") {
        const auto a = data(n, 120);
        const auto a_acc = a.accessor<double, 2>();
        double want = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                want += a_acc[i][j];
            }
        }
        const auto op = [&]() { return at::sum(a); };
        measurement = measure_allocating(args, sizeof(double), op);
        max_rel_error = max_relative_error(op(), std::vector<double>{want});
    } else if (args.op == "mm") {
        const auto a = data(n, 120);
        const auto b = data(n, 121);
        const auto a_acc = a.accessor<double, 2>();
        const auto b_acc = b.accessor<double, 2>();
        std::vector<double> want(static_cast<std::size_t>(n * n), 0.0);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                double sum = 0.0;
                for (int64_t k = 0; k < n; ++k) {
                    sum += a_acc[i][k] * b_acc[k][j];
                }
                want[static_cast<std::size_t>(i * n + j)] = sum;
            }
        }
        const auto op = [&]() { return at::mm(a, b); };
        measurement = measure_allocating(args, matrix_bytes, op);
        max_rel_error = max_relative_error(op(), want);
    } else if (args.op == "add_out") {
        const auto a = data(n, 120);
        const auto b = data(n, 121);
        auto out = at::empty({n, n}, torch::TensorOptions().dtype(torch::kFloat64));
        const auto a_acc = a.accessor<double, 2>();
        const auto b_acc = b.accessor<double, 2>();
        std::vector<double> want(static_cast<std::size_t>(n * n), 0.0);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                want[static_cast<std::size_t>(i * n + j)] = a_acc[i][j] + b_acc[i][j];
            }
        }
        auto step = [&]() { at::add_out(out, a, b); };
        measurement = measure_into(args, matrix_bytes, step);
        max_rel_error = max_relative_error(out, want);
    } else if (args.op == "exp") {
        const auto a = data(n, 120);
        const auto a_acc = a.accessor<double, 2>();
        std::vector<double> want(static_cast<std::size_t>(n * n), 0.0);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                want[static_cast<std::size_t>(i * n + j)] = std::exp(a_acc[i][j]);
            }
        }
        const auto op = [&]() { return at::exp(a); };
        measurement = measure_allocating(args, matrix_bytes, op);
        max_rel_error = max_relative_error(op(), want);
    } else if (args.op == "sum_axis") {
        // Row-major [n, n]: axis 1 is the contiguous axis, so out[i] sums the
        // row whose flat offsets are i*n .. i*n+n-1.
        const auto a = data(n, 120);
        const auto a_acc = a.accessor<double, 2>();
        std::vector<double> want(static_cast<std::size_t>(n), 0.0);
        for (int64_t i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int64_t j = 0; j < n; ++j) {
                sum += a_acc[i][j];
            }
            want[static_cast<std::size_t>(i)] = sum;
        }
        const auto op = [&]() { return at::sum(a, 1); };
        measurement = measure_allocating(args, static_cast<std::size_t>(n) * sizeof(double), op);
        max_rel_error = max_relative_error(op(), want);
    } else if (args.op == "t_contiguous") {
        const auto a = data(n, 120);
        const auto a_acc = a.accessor<double, 2>();
        std::vector<double> want(static_cast<std::size_t>(n * n), 0.0);
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                want[static_cast<std::size_t>(i * n + j)] = a_acc[j][i];
            }
        }
        const auto op = [&]() { return a.transpose(0, 1).contiguous(); };
        measurement = measure_allocating(args, matrix_bytes, op);
        max_rel_error = max_relative_error(op(), want);
    } else if (args.op == "empty") {
        // The allocation floor: no arithmetic touches the result, so the check
        // is metadata (shape, size and dtype) rather than numerical.
        validation_kind = "metadata";
        const auto op = [&]() {
            return at::empty({n, n}, torch::TensorOptions().dtype(torch::kFloat64));
        };
        measurement = measure_allocating(args, matrix_bytes, op);
        const auto sample = op();
        if (sample.sizes() != at::IntArrayRef({n, n}) || sample.scalar_type() != at::kDouble
            || sample.numel() != n * n) {
            throw std::runtime_error("at::empty returned the wrong shape, size or dtype");
        }
    } else {
        usage_error("unknown --op: " + args.op);
    }

    if (!std::isfinite(max_rel_error) || max_rel_error > 1e-12) {
        throw std::runtime_error("numerical check failed: relative error "
            + std::to_string(max_rel_error));
    }

    const std::string case_id = args.case_id.empty()
        ? args.op + "_f64_n" + std::to_string(args.n)
        : args.case_id;
    const std::string document =
        render(args, case_id, validation_kind, max_rel_error, measurement);
    std::cout << document << "\n";
    if (!args.output.empty()) {
        std::ofstream out(args.output);
        if (!out) {
            throw std::runtime_error("cannot open --output: " + args.output);
        }
        out << document << "\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse_args(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "benchmark_libtorch_reference: " << error.what() << "\n";
        return 1;
    }
}
