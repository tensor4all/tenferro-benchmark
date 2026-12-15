"""Prepared native framework arms for the existing perf_issues API follow-ups."""
from __future__ import annotations
from public_api_candidates import PreparedOperation

SUITE = "cpu/neural_public_api"
ELEMENTWISE_NAMES = ("erf", "sigmoid", "silu", "softplus", "gelu", "gelu_tanh")
AXIS_NAMES = ("reduce_mean", "softmax", "log_softmax", "masked_softmax", "layer_norm", "rms_norm", "take_along_axis")
LAYOUT_CLASSES = ("contiguous_axis", "strided_axis")
NAMES = (
    *ELEMENTWISE_NAMES,
    *(f"{op}_{cls}" for op in AXIS_NAMES for cls in LAYOUT_CLASSES),
)


def _split_case_name(name: str) -> tuple[str, str | None]:
    for cls in LAYOUT_CLASSES:
        suffix = f"_{cls}"
        if name.endswith(suffix):
            return name[: -len(suffix)], cls
    return name, None


def fixture(m, n, layout_class: str | None = None):
    """Build native row-major fixtures paired by physical memory access pattern.

    ``(m, n)`` is the workload geometry: ``m`` outer slices of length ``n``.
    - Elementwise / ``contiguous_axis``: row-major ``(m, n)``, operated along ``axis=1`` (stride 1).
    - ``strided_axis``: row-major ``(n, m)``, operated along ``axis=0`` (stride ``m``).
    """
    import numpy as np
    p = np.arange(m * n, dtype=np.int64)
    x = (.75 * ((p * 1837 + 335) % 2048 - 1024) / 1024 + ((p % m * 13 + p // m * 7) % 31) / 32 - .5).astype(np.float32)
    x_2d = x.reshape(m, n, order="F").copy()
    mask_2d = (p % 3 == 0).reshape(m, n, order="F").copy()
    index_2d = ((p * 37 + 11) % n).reshape(m, n, order="F").copy()
    if layout_class == "strided_axis":
        return np.ascontiguousarray(x_2d.T), np.ascontiguousarray(mask_2d.T), np.ascontiguousarray(index_2d.T)
    return np.ascontiguousarray(x_2d), np.ascontiguousarray(mask_2d), np.ascontiguousarray(index_2d)


def reference(op, x, mask, indices, axis=1):
    import numpy as np
    from scipy.special import erf, expit
    x = x.astype(np.float64)
    if op == "erf": return erf(x)
    if op == "sigmoid": return expit(x)
    if op == "silu": return x * expit(x)
    if op == "softplus": return np.logaddexp(0, x)
    if op == "gelu": return .5 * x * (1 + erf(x / np.sqrt(2)))
    if op == "gelu_tanh": return .5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + .044715 * x ** 3)))
    if op == "take_along_axis": return np.take_along_axis(x, indices, axis=axis)
    if op == "reduce_mean": return np.mean(x, axis=axis)
    if op in ("layer_norm", "rms_norm"):
        center = np.mean(x, axis=axis, keepdims=True) if op == "layer_norm" else 0
        return (x - center) / np.sqrt(np.mean((x - center) ** 2, axis=axis, keepdims=True) + 1e-5)
    if op == "masked_softmax": x = np.where(mask, x, -np.inf)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    if op == "log_softmax": return shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
    return np.exp(shifted) / np.exp(shifted).sum(axis=axis, keepdims=True)


def cases(framework, shapes=((1024, 64), (4096, 256))):
    rows = []
    for m, n in shapes:
        for name in NAMES:
            op, cls = _split_case_name(name)
            axis = None if cls is None else (1 if cls == "contiguous_axis" else 0)
            note = "public operation; eps=1e-5; affine=none; setup/validation=untimed"
            if cls is not None:
                note = f"public operation; layout_class={cls}; row_major_axis={axis}; eps=1e-5; affine=none; setup/validation=untimed"
            if framework == "pytorch" and op == "masked_softmax":
                reason = "no matching direct boolean-masked softmax with specified zero outputs; composition excluded"
                if cls is not None:
                    reason = f"layout_class={cls}; {reason}"
                rows.append((SUITE, name, "f32", f"{m}x{n}", reason, None))
                continue
            if framework == "jax" and op == "rms_norm":
                note += "; direct jax.nn.standardize(mean=0, algorithm=stable) matches non-affine RMS norm"

            def setup(op=op, cls=cls, axis=axis, m=m, n=n):
                import numpy as np
                source, mask_data, index_data = fixture(m, n, layout_class=cls)
                expected = reference(op, source, mask_data, index_data, axis=1 if axis is None else axis)
                if framework == "pytorch":
                    import torch
                    from torch.nn import functional as f
                    x = torch.from_numpy(source); mask = torch.from_numpy(mask_data); indices = torch.from_numpy(index_data)
                    norm_x = x.transpose(0, 1) if axis == 0 else x
                    funcs = {
                        "erf": lambda: torch.erf(x),
                        "sigmoid": lambda: torch.sigmoid(x),
                        "silu": lambda: f.silu(x),
                        "softplus": lambda: f.softplus(x),
                        "gelu": lambda: f.gelu(x, approximate="none"),
                        "gelu_tanh": lambda: f.gelu(x, approximate="tanh"),
                        "reduce_mean": lambda: torch.mean(x, dim=axis),
                        "softmax": lambda: f.softmax(x, dim=axis),
                        "log_softmax": lambda: f.log_softmax(x, dim=axis),
                        "layer_norm": lambda: f.layer_norm(norm_x, (n,), eps=1e-5),
                        "rms_norm": lambda: f.rms_norm(norm_x, (n,), eps=1e-5),
                        "take_along_axis": lambda: torch.take_along_dim(x, indices, dim=axis),
                    }
                    expected_torch = expected.T if (op in ("layer_norm", "rms_norm") and axis == 0) else expected

                    def validate(out):
                        np.testing.assert_allclose(out.numpy(), expected_torch, rtol=2e-5, atol=2e-5)

                    return funcs[op], validate

                import jax
                import jax.numpy as jnp
                from jax.scipy.special import erf
                x = jnp.asarray(source); mask = jnp.asarray(mask_data); indices = jnp.asarray(index_data)
                funcs = {
                    "erf": lambda x, m, i: erf(x),
                    "sigmoid": lambda x, m, i: jax.nn.sigmoid(x),
                    "silu": lambda x, m, i: jax.nn.silu(x),
                    "softplus": lambda x, m, i: jax.nn.softplus(x),
                    "gelu": lambda x, m, i: jax.nn.gelu(x, approximate=False),
                    "gelu_tanh": lambda x, m, i: jax.nn.gelu(x, approximate=True),
                    "reduce_mean": lambda x, m, i: jnp.mean(x, axis=axis),
                    "softmax": lambda x, m, i: jax.nn.softmax(x, axis=axis),
                    "log_softmax": lambda x, m, i: jax.nn.log_softmax(x, axis=axis),
                    "masked_softmax": lambda x, m, i: jax.nn.softmax(x, axis=axis, where=m),
                    "layer_norm": lambda x, m, i: jax.nn.standardize(x, axis=axis, epsilon=1e-5, algorithm="stable"),
                    "rms_norm": lambda x, m, i: jax.nn.standardize(x, axis=axis, mean=0., epsilon=1e-5, algorithm="stable"),
                    "take_along_axis": lambda x, m, i: jnp.take_along_axis(x, i, axis=axis),
                }
                func = funcs[op]
                if op == "masked_softmax":
                    fn = jax.jit(lambda a, b: func(a, b, None))
                    operation = lambda: fn(x, mask)
                elif op == "take_along_axis":
                    fn = jax.jit(lambda a, b: func(a, None, b))
                    operation = lambda: fn(x, indices)
                else:
                    fn = jax.jit(lambda a: func(a, None, None))
                    operation = lambda: fn(x)

                def validate(out):
                    np.testing.assert_allclose(np.asarray(jax.block_until_ready(out)), expected, rtol=2e-5, atol=2e-5)

                return operation, validate

            rows.append((SUITE, name, "f32", f"{m}x{n}", note, PreparedOperation(setup, 64 if m == 1024 else 8)))
    return rows
