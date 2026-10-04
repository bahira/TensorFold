# spear/v1

SuperSpear Hall-of-Fame GELU, SiLU and sigmoid, compiled as AVX-512 C, plus a VNNI int8 GEMV
for CPU decode. Formulas: [bahira/superspear](https://github.com/bahira/superspear). Method and
numbers: [the SPEAR CPU recipe](../../../../../docs/recipes/spear-cpu.md).

```python
from tensorfold.kernels.spear import v1 as spear
y = spear.act("gelu_alg", x)          # evolved algebraic, no erf
y = spear.gemv_i8(spear.pack_i8(W), x)  # VNNI int8

# fused SwiGLU — the Qwen/LLaMA/GLM FFN. The operating point IS the SiLU slot;
# "fast" is a 4-unit kernel (u·(1.016356·relu(g) − 0.15849)), see champions.SWIGLU_CHAMPIONS.
y = spear.swiglu(gate, up, silu="silu_fast")

from tensorfold.kernels.spear.v1 import cuda as spear_cuda
y = spear_cuda.swiglu(gate, up, silu="silu_alg")  # Triton, notebook GPU
```

The fused records live in `champions.SWIGLU_CHAMPIONS` with numpy references
(`swiglu_exact` / `swiglu_alg` / `swiglu_fast`). They carry no ctypes op id because the kernel is
two-variable: `spear_swiglu_f32` selects on the SiLU operating point instead. Parity between the
numpy references and the compiled kernel is enforced by `tests/cpu/test_spear_swiglu.py`.
