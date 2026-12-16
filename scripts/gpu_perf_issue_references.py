"""Matched CUDA PyTorch references for the dispatch/readback regression cases."""
import os
import time


def fixture(case, device):
    import torch
    p = case['params']
    kind = case['kind']

    def values(n, seed, dtype, *, decode=False):
        # Match Rust's f32 arithmetic for the decode fixture, f64 otherwise.
        i = torch.arange(n, dtype=torch.int64, device=device)
        v = ((i * 2654435761 + seed * 97) % 2001).to(dtype) / 1000 - 1
        return v if decode else v * 0.5

    if kind == 'cholesky_staging':
        n = p['n']
        dtype = torch.float64 if case['dtype'] == 'f64' else torch.float32
        i = torch.arange(n, device=device)[:,None]
        j = torch.arange(n, device=device)[None,:]
        a = ((torch.minimum(i,j)*7+torch.maximum(i,j)*13) % 31).double()/128-0.1
        a.diagonal().fill_(n)
        a = a.to(dtype).contiguous()
        op = lambda: torch.linalg.cholesky(a)
        def check(out):
            torch.testing.assert_close(out @ out.T, a,
                                       rtol=1e-10 if dtype == torch.float64 else 1e-4,
                                       atol=1e-10 if dtype == torch.float64 else 1e-4)
        return op, check, n*n*a.element_size()
    if kind == 'prepared_decode':
        din, dout, length = p['in'], p['out'], p['len']
        # Rust: compact column-major x[in,len], W[in,out], result[len,out].
        x = values(din*length, 1, torch.float32, decode=True).reshape(length, din)
        w = values(din*dout, 2, torch.float32, decode=True).reshape(dout, din).T
        op = lambda: torch.matmul(x, w)
        expected = x.double() @ w.double()
        def check(out):
            torch.testing.assert_close(out.double(), expected, rtol=1e-3, atol=1e-3)
        return op, check, length*dout*4
    if kind == 'standard_batched_matmul':
        n, batch = p['n'], p['batch']
        # Keep native contiguous row-major operands with the same logical values.
        a = values(n*n*batch, 31, torch.float64).reshape(batch,n,n).transpose(1,2).contiguous()
        b = values(n*n*batch, 32, torch.float64).reshape(batch,n,n).transpose(1,2).contiguous()
        op = lambda: torch.bmm(a, b)
        # CPU scalar contractions are independent of the CUDA bmm route.
        ah, bh = a.cpu(), b.cpu()
        expected = torch.empty_like(ah)
        for batch_id in range(batch):
            for i in range(n):
                for j in range(n):
                    expected[batch_id,i,j] = sum(float(ah[batch_id,i,k])*float(bh[batch_id,k,j]) for k in range(n))
        def check(out):
            torch.testing.assert_close(out.cpu(), expected, rtol=1e-10, atol=1e-10)
        return op, check, n*n*batch*8
    if kind == 'linalg_readback_latency':
        n, operation = p['n'], p['op']
        a = values(n*n, 81, torch.float64).reshape(n,n).T.contiguous()
        a.diagonal().add_(n)
        b = values(n, 82, torch.float64).reshape(n,1)
        if operation == 'solve':
            op = lambda: torch.linalg.solve(a,b)
            def check(out):
                torch.testing.assert_close(a @ out, b, rtol=1e-10, atol=1e-10)
            return op, check, n*8
        if operation == 'qr':
            op = lambda: torch.linalg.qr(a)
            def check(out):
                q,r = out
                torch.testing.assert_close(q @ r, a, rtol=1e-10, atol=1e-10)
                torch.testing.assert_close(q.T @ q, torch.eye(n,device=device,dtype=a.dtype), rtol=1e-10, atol=1e-10)
            return op, check, 2*n*n*8
    if kind == 'high_rank_permute':
        rank, dim = int(p['rank']), int(p['dim'])
        elements = dim ** rank
        shape = [dim] * rank
        perm = tuple(reversed(range(rank)))
        x = values(elements, 3015, torch.float64).reshape(shape)
        op = lambda: x.permute(perm).contiguous()
        def check(out):
            if tuple(out.shape) != tuple(shape):
                raise AssertionError(f'high_rank_permute shape {tuple(out.shape)} != {tuple(shape)}')
            if not out.is_contiguous():
                raise AssertionError('high_rank_permute output is not contiguous')
            ref = x.permute(perm)
            # Check corners and strided probes without materializing a second full copy.
            flat_out = out.reshape(-1)
            probes = [0, elements - 1]
            stride = 1
            for _ in range(rank):
                if stride < elements:
                    probes.append(stride)
                stride *= dim
            step = max(elements // 64, 1)
            for t in range(64):
                probes.append((t * step) % elements)
            for out_idx in probes:
                idx = []
                rem = out_idx
                for _ in range(rank):
                    idx.append(rem % dim)
                    rem //= dim
                idx.reverse()
                torch.testing.assert_close(flat_out[out_idx], ref[tuple(idx)], rtol=1e-12, atol=1e-12)
        return op, check, elements * 8
    if kind == 'cutensor_workspace_borrow':
        n = int(p['n'])
        complex_dtype = case['dtype'] == 'c64'
        if complex_dtype:
            ar = values(n * n, 2998, torch.float64)
            ai = values(n * n, 2999, torch.float64)
            br = values(n * n, 3000, torch.float64)
            bi = values(n * n, 3001, torch.float64)
            a = torch.complex(ar, ai).reshape(n, n).T.contiguous()
            b = torch.complex(br, bi).reshape(n, n).T.contiguous()
            elem_bytes = 16
        else:
            a = values(n * n, 2998, torch.float64).reshape(n, n).T.contiguous()
            b = values(n * n, 2999, torch.float64).reshape(n, n).T.contiguous()
            elem_bytes = 8
        op = lambda: torch.matmul(a, b)
        ah, bh = a.cpu(), b.cpu()
        probes = [((t * 37) % n, (t * 91) % n) for t in range(min(64, n * n))]
        expected = [torch.dot(ah[i], bh[:, j]) for i, j in probes]
        def check(out):
            got = out.cpu()
            for (i, j), exp in zip(probes, expected):
                torch.testing.assert_close(got[i, j], exp, rtol=1e-10, atol=1e-10)
        return op, check, n * n * elem_bytes
    if kind == 'cutensor_workspace_retention':
        shapes = [int(n) for n in p['shapes']]
        complex_dtype = case['dtype'] == 'c64'
        elem_bytes = 16 if complex_dtype else 8
        def run_shape(idx, n):
            seed = 3010 + idx * 4
            if complex_dtype:
                ar = values(n * n, seed, torch.float64)
                ai = values(n * n, seed + 1, torch.float64)
                br = values(n * n, seed + 2, torch.float64)
                bi = values(n * n, seed + 3, torch.float64)
                a = torch.complex(ar, ai).reshape(n, n).T.contiguous()
                b = torch.complex(br, bi).reshape(n, n).T.contiguous()
            else:
                a = values(n * n, seed, torch.float64).reshape(n, n).T.contiguous()
                b = values(n * n, seed + 1, torch.float64).reshape(n, n).T.contiguous()
            out = torch.matmul(a, b)
            return a, b, out
        def op():
            # Returns the last shape's output for fixture smoke tests.
            last = None
            for idx, n in enumerate(shapes):
                a, b, out = run_shape(idx, n)
                last = (a, b, out)
            return last[2]
        def check(out):
            n = shapes[-1]
            a, b, _ = run_shape(len(shapes) - 1, n)
            ah, bh, gh = a.cpu(), b.cpu(), out.cpu()
            for t in range(min(16, n * n)):
                i, j = (t * 37) % n, (t * 91) % n
                torch.testing.assert_close(gh[i, j], torch.dot(ah[i], bh[:, j]), rtol=1e-10, atol=1e-10)
        return op, check, max(shapes) ** 2 * elem_bytes
    if kind == 'axpby_read_into_accum':
        n = int(p['n'])
        alpha = float(p.get('alpha', 0.5))
        beta = float(p.get('beta', 1.0))
        x = values(n, 6381, torch.float64)
        y_seed = values(n, 6382, torch.float64)
        expected = beta * y_seed + alpha * x
        destinations = []
        next_index = [0]

        def prepare(count):
            reused = len(destinations)
            while len(destinations) < count:
                destinations.append(y_seed.clone())
            for destination in destinations[:min(count, reused)]:
                destination.copy_(y_seed)
            next_index[0] = 0

        def op():
            index = next_index[0]
            next_index[0] += 1
            destination = destinations[index]
            if beta == 1.0:
                destination.add_(x, alpha=alpha)
            elif beta == 0.0:
                torch.mul(x, alpha, out=destination)
            else:
                destination.mul_(beta).add_(x, alpha=alpha)
            return destination

        op.prepare = prepare
        prepare(1)

        def check(out):
            torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)

        return op, check, n * 8
    if kind == 'gather_single_axis':
        rows, cols = (int(v) for v in p['shape'])
        axis = int(p.get('axis', 0))
        x = values(rows * cols, 3109, torch.float64).reshape(cols, rows).T.contiguous()
        size = x.shape[axis]
        positions = torch.arange(size // 2, dtype=torch.int64, device=device) * 2
        op = lambda: torch.index_select(x, axis, positions)
        expected = x[:, 0::2] if axis == 1 else x[0::2, :]

        def check(out):
            torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)

        return op, check, (rows * cols // 2) * 8
    raise ValueError(f'unsupported CUDA reference kind: {kind}')


def _run_cutensor_workspace_retention(case, device):
    import torch
    p = case['params']
    shapes = [int(n) for n in p['shapes']]
    complex_dtype = case['dtype'] == 'c64'
    dev = f'cuda:{device}'

    def vals(n, seed):
        i = torch.arange(n, dtype=torch.int64, device=dev)
        return (((i * 2654435761 + seed * 97) % 2001).to(torch.float64) / 1000 - 1) * 0.5

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated_start = int(torch.cuda.memory_allocated(device))
    per_cycle = []
    for idx, n in enumerate(shapes):
        seed = 3010 + idx * 4
        if complex_dtype:
            a = torch.complex(vals(n * n, seed), vals(n * n, seed + 1)).reshape(n, n).T.contiguous()
            b = torch.complex(vals(n * n, seed + 2), vals(n * n, seed + 3)).reshape(n, n).T.contiguous()
        else:
            a = vals(n * n, seed).reshape(n, n).T.contiguous()
            b = vals(n * n, seed + 1).reshape(n, n).T.contiguous()
        out = torch.matmul(a, b)
        torch.cuda.synchronize(device)
        peak_bytes = int(torch.cuda.max_memory_allocated(device))
        ah, bh, gh = a.cpu(), b.cpu(), out.cpu()
        for t in range(min(16, n * n)):
            i, j = (t * 37) % n, (t * 91) % n
            torch.testing.assert_close(gh[i, j], torch.dot(ah[i], bh[:, j]), rtol=1e-10, atol=1e-10)
        del out, a, b, ah, bh, gh
        torch.cuda.synchronize(device)
        after_bytes = int(torch.cuda.memory_allocated(device))
        per_cycle.append(dict(
            shape=n,
            max_memory_allocated_bytes=peak_bytes,
            memory_allocated_after_shape_bytes=after_bytes,
            retained_bytes=after_bytes - allocated_start,
        ))
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    allocated_after_drop = int(torch.cuda.memory_allocated(device))
    return dict(
        correctness_status='passed',
        samples=[],
        execution_path='pytorch',
        scope=dict(timer=[], outside_timer=['everything (a state diagnostic, no timing)']),
        dtype=case['dtype'],
        shapes_count=len(shapes),
        allocated_bytes_start=allocated_start,
        peak_allocated_bytes=peak_allocated,
        allocated_bytes_after_drop=allocated_after_drop,
        retained_bytes_after_drop=allocated_after_drop - allocated_start,
        per_cycle=per_cycle,
    )


def run(case, config, correctness_only=False, device=0):
    import torch
    torch.cuda.set_device(device)
    if case.get('measurement_scope') == 'state_diagnostic' and case['kind'] == 'cutensor_workspace_retention':
        return _run_cutensor_workspace_retention(case, device)
    op, check, retained_bytes = fixture(case, f'cuda:{device}')
    first = op()  # Explicit lazy initialization even with zero warmups.
    check(first)
    torch.cuda.synchronize(device)
    del first
    row = dict(correctness_status='passed', samples=[], execution_path='pytorch',
               scope=dict(timer=['one public PyTorch CUDA operation', 'batch-edge device synchronization'],
                          outside_timer=['fixture, upload and layout conversion', 'lazy initialization',
                                         'validation and download', 'retention allocation and output destruction']))
    if correctness_only:
        return row
    ramp_ms = int(os.environ.get('GPU_BENCH_CLOCK_RAMP_MS', '300'))
    deadline = time.perf_counter() + ramp_ms/1000
    while time.perf_counter() < deadline:
        if hasattr(op, 'prepare'):
            op.prepare(1)
        output = op()
        torch.cuda.synchronize(device)
        del output
    row['clock_ramp_ms'] = ramp_ms

    def batch(count):
        if hasattr(op, 'prepare'):
            op.prepare(count)
            torch.cuda.synchronize(device)
        outputs = [None]*count
        start = time.perf_counter_ns()
        for i in range(count):
            outputs[i] = op()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter_ns()-start
        del outputs
        return elapsed

    for _ in range(config['warmups']):
        batch(1)
    target = int(config['min_runtime_ms']*1_000_000)
    cap = min(1 << 16, max(1, (1 << 30)//max(retained_bytes, 1)))
    iterations = 1
    deadline = time.monotonic() + 30
    while batch(iterations) < target and iterations < cap:
        if time.monotonic() > deadline:
            raise RuntimeError('GPU reference calibration deadline exceeded')
        iterations = min(iterations*2, cap)
    row['calibration'] = dict(target_ns=target, iterations=iterations)
    row['samples'] = [dict(sample_index=i, elapsed_ns=batch(iterations), iterations=iterations)
                      for i in range(config['runs'])]
    return row
