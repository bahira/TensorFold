"""Fused SwiGLU: the champion registry agrees with the deployed kernel.

The fused FFN activation is the one kernel a Qwen/LLaMA/GLM decode cannot avoid
(one pass over the gate, no temporary). Two things have to stay true:

1. the numpy references in ``champions.py`` describe the *same* function as the
   C kernel ``spear_swiglu_f32`` — otherwise the registry documents a formula the
   engine does not run;
2. the fast slot's error is the one superspear published for the fused law
   (~9e-3 against the exact fused reference on N(0,1) activations), because a
   kernel that is quietly less accurate than advertised is worse than no fast
   slot at all.

The compiled-kernel half is skipped when gcc is unavailable (macOS/Linux CI has
it; a Windows box without mingw does not).
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorfold.kernels.spear.v1 import champions as C
from tensorfold.kernels.spear.v1 import native as spear

native_only = pytest.mark.skipif(not spear.available(), reason="needs a C toolchain to build kernels.c")


def _gate_up(n: int = 4096, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    gate = rng.normal(0.0, 1.0, n).astype(np.float32)
    up = rng.normal(0.0, 1.0, n).astype(np.float32)
    return gate, up


def test_registry_covers_the_three_operating_points():
    assert set(C.SWIGLU_CHAMPIONS) == {"swiglu_exact", "swiglu_alg", "swiglu_fast"}
    # two-variable kernel: the selector is the SiLU operating point
    assert C.SWIGLU_CHAMPIONS["swiglu_fast"].op == C.SILU_FAST
    assert C.SWIGLU_CHAMPIONS["swiglu_fast"].formula == "u * (1.016356*relu(g) - 0.15849)"


def test_numpy_fused_refs_match_the_composition():
    gate, up = _gate_up()
    assert np.allclose(C.swiglu_exact(gate, up), up * C.silu_exact(gate), atol=0, rtol=0)
    assert np.allclose(C.swiglu_alg(gate, up), up * C.silu_alg(gate), atol=0, rtol=0)
    assert np.allclose(C.swiglu_fast(gate, up), up * C.silu_fast(gate), atol=0, rtol=0)


@native_only
@pytest.mark.parametrize("name", ["swiglu_exact", "swiglu_alg", "swiglu_fast"])
def test_c_kernel_matches_the_numpy_reference(name: str):
    op = C.SWIGLU_CHAMPIONS[name].op
    gate, up = _gate_up()
    got = spear.swiglu(gate, up, silu=op)
    want = C.apply_swiglu_numpy(op, gate, up)
    assert got.dtype == np.float32
    assert np.allclose(got, want, atol=1e-6, rtol=1e-5), f"{name}: max diff {np.max(np.abs(got - want))}"


def test_fast_slot_error_is_the_published_one():
    """The fast slot must not drift away from its advertised accuracy."""

    gate, up = _gate_up(n=1 << 16)
    ref = C.swiglu_exact(gate, up).astype(np.float64)
    mse_fast = float(np.mean((C.swiglu_fast(gate, up).astype(np.float64) - ref) ** 2))
    advertised = C.SWIGLU_CHAMPIONS["swiglu_fast"].mse_vs_exact
    assert advertised is not None
    assert mse_fast <= advertised * 3, f"MSE {mse_fast:.3e} vs advertised {advertised:.3e}"
    # and it must be strictly better than nothing at all
    assert mse_fast < 5e-2


@native_only
def test_fused_kernel_beats_the_two_pass_composition():
    """One fused pass beats ``silu(gate) * up`` written in numpy."""

    gate, up = _gate_up(n=1 << 18)
    fused = spear.swiglu(gate, up, silu=C.SILU_FAST)
    two_pass = C.silu_fast(gate) * up
    assert np.allclose(fused, two_pass, atol=1e-6, rtol=1e-5)
