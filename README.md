# `zebra-core`

**Zero-float, division-free, low-SRAM C99 and pure-Python integer geometry, persistent homology, and packed selective classification.**

`zebra-core` provides a standalone ANSI C99 embedded inference engine (`zebra_infer.h` / `zebra_infer.c`), an offline zero-float C99 OpenMP trainer (`zebra_train.c`), a bit-exact pure-Python stdlib reference (`zebra_core.reference`), and Learn-Then-Test (LTT) selective risk calibration (`zebra_core.calibration`).

## Key Verified Guarantees

| Property | Measured Value | Verification |
|---|---|---|
| **Inference IEEE-754 float instructions** | **`0`** | `objdump -d zebra_infer.o` |
| **Inference hardware division instructions (`sdiv`/`udiv`/`div`/`idiv`)** | **`0`** | `objdump -d zebra_infer.o` |
| **Fixed working SRAM (`sizeof(zebra_workspace_t)`)** | **`10,168 B` (`9.93 KiB`)** | `< 16 KiB`, zero `malloc` |
| **Compiled inference code size (`-Os`)** | **`19,063 B` (`18.6 KiB` `.text`)** | `size zebra_infer.o` (`gcc -Os`, x86\_64) |
| **Undefined Behavior (`-Wall -Wextra -Werror -fsanitize=undefined`)** | **`0` UB violations** | GCC & Clang UBSan pass |
| **C99 vs Pure-Python Reference & JSON Replay Parity** | **`100%` bit-exact** | Tested across `int3`, `int4`, `int6`, Stage-2 & OOD gate |
| **MNIST 60k/10k Zero-Float Accuracy (`11,794 B < 12 KB` raw)** | **`99.38%` (`hw=8`, CV-selected) / `99.45%` (`hw=6`)** | 1-core end-to-end: `192–196 µs/glyph` (incl. weight unpacking & OOD gate) |
| **LTT Selective Risk Control ($\alpha=0.002, \delta=0.05$)** | **`99.91%–99.94%` accepted acc @ `96.3%` coverage** | Calibrated strictly on training OOF |
| **Zero-Shot USPS (`2,007`) Transfer** | **`95.77%–96.01%` Top-1, `89.0%` accept (`99.22%` accepted acc)** | Brightness-invariant canonical OOD gate |
| **Zero-Shot Printed Digits (`10` fonts)** | **`100.0%` (`100/100`) Top-1** | Frozen MNIST model |
| **Optical Digits (`1,797`, 5-fold)** | **`99.11%` in `4,754 B` (`< 5 KB`)** | Zero floats |

*Transparency note:* Offline training (`zebra_train.c`) is strictly zero-float and UB-free, and uses standard integer division (`/`) for Gram centering, fixed-point Gauss–Seidel updates, and bias recovery. The embedded inference unit (`zebra_infer.c`) contains strictly **zero** `/` or `%` operators, **zero** hardware division instructions, and **zero** floating-point instructions.

## Architecture Overview

1. **Integer Moment Canonicalization:** Shift-only deskewing and aspect-preserving bilinear resampling onto a `28×28` `uint8` grid.
2. **White-Box Integer Geometry (`512D` base):**
   - Cross-multiplied division-free Felzenszwalb–Huttenlocher squared Euclidean Distance Transform (SDF + medial core)
   - $O(HW)$ 257-bucket Dial minimax depression-depth field $H(x) = B(x) - I(x)$, obeying the provably sharp Lipschitz bounds $\|B(I)-B(J)\|_\infty \le \|I-J\|_\infty$ and $\|H(I)-H(J)\|_\infty \le 2\|I-J\|_\infty$
   - 8-ray prefix-max optical depth and 4 cardinal open cavities ($C_N, C_S, C_E, C_W$)
   - Pascal `[1, 2, 1]` integer Hessian (ridge, $\det H$, Stokes $2\theta$ director) and 8-direction rectified oriented gradients
3. **Zero-Byte Streaming FWHT Lifting & Direct Packed Accumulation:** Deterministic SplitMix64-signed 512-point Fast Walsh–Hadamard Transform + ReLU + pairwise CountSketch lifting to $D = 3072$, accumulating directly from packed `int3`/`int4`/`int6` weights without ever unpacking the weight matrix into RAM.
4. **Canonicalized Brightness-Invariant OOD Gate & LTT Calibration:** Combines raw physical range checks, 6 canonicalized brightness-invariant shape statistics, predicted-class vs. strongest-competitor 128-bit `k=32` k-WTA prototype agreement, and margin-energy scoring calibrated via finite-sample Clopper–Pearson Learn-Then-Test.
5. **Optional 180-Byte Stage-2 Pairwise Geometric Resolver:** Implements morphological gap-closing radius ($E_{r-1}(D_r)$), Zhang–Suen skeleton endpoint tangent continuation, and 256-bucket Union-Find Elder-Rule persistence (`45 pairs × 4 int8 = 180 B`, keeping total binary size at `11,974 B < 12 KB`).

## Quickstart

```bash
pip install -e '.[dev]'
pytest -W error tests/test_zebra_core.py
```

```python
import numpy as np
from zebra_core import (
    ZebraCoreModel,
    audit_embedded_c99_binary,
    fit_zebra_core_c99,
    infer_packed_c99,
)

# Verify 0 float instrs, 0 div instrs, <12 KiB SRAM, and UBSan on your compiler
print(audit_embedded_c99_binary())

# Train a <12 KB zero-float classifier (X_train: int32 [N, 784], y_train: int32 [N])
model, info = fit_zebra_core_c99(
    X_train, y_train,
    total_dim=3072, weight_bits=3,
    rel_lam_pct=1, pct_num=197, pct_den=200,
    margin_reweight_passes=1, hard_weight=6, mid_weight=2,
)
blob = model.to_binary_bytes()  # 11,794 bytes (Stage-1) or 11,974 bytes (+180 B Stage-2)

# Run embedded C99 packed inference (zero unpacked weight buffer, <10 KiB workspace)
results, elapsed_s = infer_packed_c99(model, X_test, single_core=True)

# Or run bit-exact pure-Python stdlib inference (zero NumPy/C dependencies)
reloaded = ZebraCoreModel.from_binary_bytes(blob)
py_res = reloaded.predict_one_int(X_test[0].tolist())
assert py_res["pred"] == results[0].pred and py_res["margin"] == results[0].margin
```

## Standalone Embedded C99 Usage

Copy `src/zebra_core/csrc/zebra_infer.h` and `src/zebra_core/csrc/zebra_infer.c` into any C99 firmware project:

```c
#include "zebra_infer.h"

static zebra_workspace_t ws; /* 10,168 bytes static SRAM, zero heap */

void classify_glyph(const uint8_t *model_blob, size_t blob_len, const int32_t img[784]) {
    zebra_result_t res;
    if (zebra_infer_packed_one(model_blob, blob_len, img, &ws, &res) == 0) {
        if (!res.abstain) {
            /* Use res.pred with full margin & reject_reason audit trace */
        }
    }
}
```

## License

MIT License. See [LICENSE](LICENSE).

## Paper and licensing

[Read the paper](paper/main.pdf). Run `python3 -B -W error paper/verify_paper.py` after installing the development dependencies. The figure generator requires separate experiment results in JSON format.

Code is licensed under [MIT](LICENSE). The manuscript and figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Contact: jouni@helminen.co
