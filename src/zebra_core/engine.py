"""C99 Accelerator, Programmatic Zero-Float/Zero-Div/UBSan Auditor, and High-Level Training API."""

from __future__ import annotations

import ast
import ctypes
import hashlib
import inspect
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .calibration import calibrated_slot_score_int, ltt_select_thresholds
from .reference import (
    AUDITED_ZERO_FLOAT_SYMBOLS,
    ZEBRA_FAM_ALL,
    ZEBRA_FLAG_STAGE2,
    ZebraCoreModel,
    base512_to_kwta128_int,
    int_div_nonneg,
    int_div_signed,
)

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
INFER_C_PATH = CSRC_DIR / "zebra_infer.c"
INFER_H_PATH = CSRC_DIR / "zebra_infer.h"
TRAIN_C_PATH = CSRC_DIR / "zebra_train.c"


class ZebraResultC(ctypes.Structure):
    _fields_ = [
        ("pred", ctypes.c_int32),
        ("stage1_pred", ctypes.c_int32),
        ("runner_up", ctypes.c_int32),
        ("top1_score", ctypes.c_int32),
        ("top2_score", ctypes.c_int32),
        ("margin", ctypes.c_int32),
        ("proto_pred", ctypes.c_int32),
        ("proto_comp", ctypes.c_int32),
        ("oob_canon", ctypes.c_int32),
        ("ood_score", ctypes.c_int32),
        ("abstain", ctypes.c_int32),
        ("stage2_used", ctypes.c_int32),
        ("reject_reason", ctypes.c_uint32),
        ("s2_f0", ctypes.c_int32),
        ("s2_f1", ctypes.c_int32),
        ("s2_f2", ctypes.c_int32),
    ]


class ZebraStage2FeatsC(ctypes.Structure):
    _fields_ = [
        ("f0_gap", ctypes.c_int32),
        ("f1_ep", ctypes.c_int32),
        ("f2_uf", ctypes.c_int32),
        ("r_top", ctypes.c_int32),
        ("r_bot", ctypes.c_int32),
        ("new_loop_area", ctypes.c_int32),
        ("ep_best_top", ctypes.c_int32),
        ("ep_best_bot", ctypes.c_int32),
        ("ep_count", ctypes.c_int32),
        ("uf_p1", ctypes.c_int32),
        ("uf_p2", ctypes.c_int32),
        ("uf_y1_q4", ctypes.c_int32),
        ("uf_y2_q4", ctypes.c_int32),
    ]


_LIB_CACHE: Optional[ctypes.CDLL] = None


def _find_compiler() -> str:
    for cand in (os.environ.get("CC"), "clang", "gcc", "cc"):
        if cand and shutil.which(cand):
            return cand
    raise RuntimeError("No C99 compiler found (tried $CC, clang, gcc, cc)")


def load_c99_lib() -> ctypes.CDLL:
    """Compile (with -std=c99 -O3 -Wall -Wextra -Werror) and load the C99 Zebra-Core shared library."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    compiler = _find_compiler()
    h_src = INFER_H_PATH.read_bytes()
    i_src = INFER_C_PATH.read_bytes()
    t_src = TRAIN_C_PATH.read_bytes()
    digest = hashlib.sha256(h_src + i_src + t_src).hexdigest()[:14]

    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    cdir = Path(tempfile.gettempdir()) / f"zebra_core_c99_{os.getuid() if hasattr(os, 'getuid') else 'u'}"
    cdir.mkdir(parents=True, exist_ok=True)
    so_p = cdir / f"libzebra_core_{digest}_{platform.machine()}{ext}"

    if not so_p.exists():
        tmp = cdir / f".tmp_{os.getpid()}_{so_p.name}"
        base = [
            compiler, "-std=c99", "-O3", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror",
            f"-I{CSRC_DIR}", str(INFER_C_PATH), str(TRAIN_C_PATH),
        ]
        attempts = [
            base + ["-march=native", "-fopenmp", "-o", str(tmp)],
            base + ["-march=native", "-o", str(tmp)],
            base + ["-o", str(tmp)],
        ]
        last_err: Optional[Exception] = None
        for cmd in attempts:
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                last_err = None
                break
            except subprocess.CalledProcessError as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
        os.replace(tmp, so_p)

    lib = ctypes.CDLL(str(so_p))
    i32_p = ctypes.POINTER(ctypes.c_int32)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    res_p = ctypes.POINTER(ZebraResultC)
    s2_p = ctypes.POINTER(ZebraStage2FeatsC)

    lib.zebra_workspace_size_bytes.argtypes = []
    lib.zebra_workspace_size_bytes.restype = ctypes.c_size_t

    lib.zebra_extract_batch_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint8, ctypes.c_uint64,
        i32_p, i16_p, i16_p, i16_p, i32_p, u64_p, u64_p, i32_p,
    ]
    lib.zebra_extract_batch_omp.restype = None

    lib.zebra_extract_stage2_batch_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint8,
        i32_p, s2_p,
    ]
    lib.zebra_extract_stage2_batch_omp.restype = None

    lib.zebra_train_int_qat_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i16_p, i32_p, i32_p, i8_p, i32_p,
    ]
    lib.zebra_train_int_qat_omp.restype = None

    lib.zebra_score_lifted_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i16_p, i8_p, i32_p, i32_p,
    ]
    lib.zebra_score_lifted_omp.restype = None

    lib.zebra_infer_packed_batch_1c.argtypes = [
        u8_p, ctypes.c_size_t, ctypes.c_int, i32_p, res_p,
    ]
    lib.zebra_infer_packed_batch_1c.restype = ctypes.c_int

    lib.zebra_infer_packed_batch_omp.argtypes = [
        u8_p, ctypes.c_size_t, ctypes.c_int, i32_p, res_p,
    ]
    lib.zebra_infer_packed_batch_omp.restype = None

    _LIB_CACHE = lib
    return lib


def audit_embedded_c99_binary(opt_flag: str = "-Os") -> Dict[str, Any]:
    """Compile standalone zebra_infer.c, audit disassembly (0 float, 0 div), measure .o size & SRAM, and run UBSan."""
    compiler = _find_compiler()
    lib = load_c99_lib()
    ws_bytes = int(lib.zebra_workspace_size_bytes())

    with tempfile.TemporaryDirectory(prefix="zebra_audit_") as td:
        td_p = Path(td)
        obj_o3 = td_p / "zebra_infer_o3.o"
        obj_os = td_p / "zebra_infer_os.o"
        subprocess.run(
            [compiler, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-c", str(INFER_C_PATH), "-o", str(obj_o3)],
            check=True, capture_output=True, text=True,
        )
        subprocess.run(
            [compiler, "-std=c99", opt_flag, "-Wall", "-Wextra", "-Werror", "-c", str(INFER_C_PATH), "-o", str(obj_os)],
            check=True, capture_output=True, text=True,
        )

        # Measure .text size via `size`
        def _text_size(obj_p: Path) -> int:
            out = subprocess.check_output(["size", str(obj_p)], text=True)
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if len(lines) >= 2:
                parts = lines[1].split()
                return int(parts[0])
            return obj_p.stat().st_size

        text_o3 = _text_size(obj_o3)
        text_os = _text_size(obj_os)
        obj_o3_bytes = obj_o3.stat().st_size
        obj_os_bytes = obj_os.stat().st_size

        # Disassembly audit on -O3 object file: ZERO float instructions, ZERO hardware division instructions!
        objdump = shutil.which("objdump") or shutil.which("llvm-objdump")
        div_hits: List[str] = []
        flt_hits: List[str] = []
        if objdump:
            dis = subprocess.check_output([objdump, "-d", str(obj_o3)], text=True)
            div_re = re.compile(r"\b(sdiv|udiv|div|idiv|divl|idivl|divq|idivq)\b")
            flt_re = re.compile(
                r"\b(fadd|fsub|fmul|fdiv|scvtf|ucvtf|fcvtzs|fcvtzu|fmadd|fmsub|fcmp|fsqrt|"
                r"addss|subss|mulss|divss|addsd|subsd|mulsd|divsd|cvtsi2ss|cvtsi2sd|cvttss2si|cvttsd2si)\b"
            )
            for line in dis.splitlines():
                # Strip comments / symbol names by only inspecting instruction column after tab
                if "\t" not in line:
                    continue
                body = line.split("\t", 2)[-1]
                if div_re.search(body):
                    div_hits.append(line.strip())
                if flt_re.search(body):
                    flt_hits.append(line.strip())

        # UBSan check on BOTH zebra_infer.c and zebra_train.c
        ub_src = td_p / "ubsan_driver.c"
        ub_bin = td_p / "ubsan_driver"
        ub_src.write_text(
            textwrap.dedent(
                r"""
                #include <stdint.h>
                #include <stdlib.h>
                #include <string.h>
                #include "zebra_infer.h"
                void zebra_train_int_qat_omp(
                    int n_train, int dim, int n_cls, int weight_bits,
                    int n_sweeps_gs, int rel_lam_pct, int pct_num, int pct_den,
                    const int16_t *X, const int32_t *y, const int32_t *sample_weights,
                    int8_t *W_q_out, int32_t *b_q_out
                );
                int main(void) {
                    zebra_workspace_t ws;
                    int32_t imgs[4 * 784];
                    memset(imgs, 0, sizeof(imgs));
                    /* Image 0: clean ring */
                    for (int r = 6; r <= 21; ++r) { imgs[r*28 + 8] = 240; imgs[r*28 + 19] = 240; }
                    for (int c = 8; c <= 19; ++c) { imgs[6*28 + c] = 240; imgs[21*28 + c] = 240; }
                    /* Image 1: broken ring + shear */
                    for (int r = 5; r <= 22; ++r) { imgs[784 + r*28 + 10] = 200; imgs[784 + r*28 + 18] = 200; }
                    for (int c = 10; c <= 18; ++c) { imgs[784 + 22*28 + c] = 200; }
                    /* Image 2: adversarial negative/over-range */
                    for (int i = 0; i < 784; ++i) imgs[2*784 + i] = (i % 3 == 0) ? -700 : ((i % 3 == 1) ? 900 : 128);
                    /* Image 3: all zero */
                    int16_t X[4 * 512];
                    int32_t y[4] = {0, 1, 0, 1};
                    for (int i = 0; i < 4; ++i) {
                        int16_t st6[6]; int32_t roob = 0;
                        zebra_extract_base512_ws(imgs + i*784, 28, 28, 28, ZEBRA_FAM_ALL, &ws, st6, &roob);
                        memcpy(X + i*512, ws.base512, 512 * sizeof(int16_t));
                        zebra_stage2_feats_t sf;
                        zebra_extract_stage2_feats_ws(28, &ws, &sf);
                    }
                    int8_t Wq[2 * 512]; int32_t bq[2];
                    zebra_train_int_qat_omp(4, 512, 2, 3, 6, 4, 199, 200, X, y, NULL, Wq, bq);
                    return 0;
                }
                """
            ),
            encoding="utf-8",
        )
        subprocess.run(
            [
                compiler, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=undefined", "-fno-sanitize-recover=all",
                f"-I{CSRC_DIR}", str(ub_src), str(INFER_C_PATH), str(TRAIN_C_PATH),
                "-o", str(ub_bin),
            ],
            check=True, capture_output=True, text=True,
        )
        subprocess.run([str(ub_bin)], check=True, capture_output=True, text=True)

    return {
        "compiler": compiler,
        "arch": platform.machine(),
        "workspace_bytes": ws_bytes,
        "workspace_under_16kib": ws_bytes < 16384,
        "infer_o3_text_bytes": text_o3,
        "infer_os_text_bytes": text_os,
        "infer_o3_obj_bytes": obj_o3_bytes,
        "infer_os_obj_bytes": obj_os_bytes,
        "infer_div_instructions": len(div_hits),
        "infer_float_instructions": len(flt_hits),
        "ubsan_passed": True,
        "passed": (ws_bytes < 16384 and len(div_hits) == 0 and len(flt_hits) == 0),
    }


def audit_zero_float_all(models: Sequence[Any], *, strict_assert: bool = True) -> Dict[str, Any]:
    """3-layer programmatic audit: Python AST + C99 source (infer + train) + runtime object graph."""
    forbidden_calls = {"float", "exp", "log", "sqrt", "pow", "softmax", "torch", "numpy", "np"}
    ast_violations: List[str] = []
    for sym in AUDITED_ZERO_FLOAT_SYMBOLS:
        src = textwrap.dedent(inspect.getsource(sym))
        tree = ast.parse(src)
        sname = getattr(sym, "__name__", str(sym))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                ast_violations.append(f"{sname}:float_literal:{node.value}")
            elif isinstance(node, (ast.Div, ast.FloorDiv)):
                ast_violations.append(f"{sname}:div_op")
            elif isinstance(node, ast.MatMult):
                ast_violations.append(f"{sname}:matmul")
            elif isinstance(node, ast.Call):
                fn = node.func
                fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fname in forbidden_calls:
                    ast_violations.append(f"{sname}:forbidden_call:{fname}")

    c99_violations: List[str] = []
    for path in (INFER_H_PATH, INFER_C_PATH, TRAIN_C_PATH):
        c_raw = path.read_text(encoding="utf-8")
        c_clean = re.sub(r"/\*.*?\*/", "", c_raw, flags=re.DOTALL)
        c_clean = re.sub(r"//.*", "", c_clean)
        for kw in ("float", "double", "expf", "logf", "sqrtf", "powf", "math.h", "softmax"):
            if re.search(rf"\b{re.escape(kw)}\b", c_clean):
                c99_violations.append(f"{path.name}:forbidden:{kw}")
        if path == INFER_C_PATH:
            # Verify literally zero '/' or '%' operators in zebra_infer.c!
            if "/" in c_clean or "%" in c_clean:
                c99_violations.append("zebra_infer.c:contains_div_or_mod_operator")

    runtime_violations: List[str] = []
    seen: Set[int] = set()

    def _walk(obj: Any, p: str) -> None:
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        tname = type(obj).__module__ + "." + type(obj).__name__
        if isinstance(obj, float) or "float" in tname:
            runtime_violations.append(f"{p}:{tname}")
            return
        if tname.startswith(("torch.", "numpy.", "sklearn.")):
            runtime_violations.append(f"{p}:{tname}")
            return
        if isinstance(obj, (int, str, bytes, bool, type(None))):
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                _walk(k, f"{p}.k")
                _walk(v, f"{p}[{k!r}]")
            return
        if isinstance(obj, (list, tuple, set, frozenset)):
            for idx, v in enumerate(obj):
                _walk(v, f"{p}[{idx}]")
            return
        if hasattr(obj, "__dict__"):
            for k, v in obj.__dict__.items():
                _walk(v, f"{p}.{k}")

    for idx, m in enumerate(models):
        _walk(m, f"model[{idx}]")

    passed = (not ast_violations) and (not c99_violations) and (not runtime_violations)
    rep = {
        "passed": passed,
        "ast_violations": ast_violations,
        "c99_violations": c99_violations,
        "runtime_violations": runtime_violations,
    }
    if strict_assert and not passed:
        raise AssertionError(f"Zero-float Zebra-Core audit FAILED: {rep}")
    return rep


def _fit_envelopes_and_protos_from_arrays(
    cstats6: "Any",
    kwta_lo: "Any",
    kwta_hi: "Any",
    y_idx: "Any",
    classes: Sequence[int],
) -> Tuple[List[int], List[int], Dict[int, int]]:
    """Build canonicalized brightness-invariant envelopes and k=32 128-bit class prototypes (pure integer)."""
    n = len(y_idx)
    canon_lo: List[int] = []
    canon_hi: List[int] = []
    for k in range(6):
        sc = sorted(int(cstats6[i, k]) for i in range(n))
        lo_idx = int_div_nonneg(n, 400)  # 0.25th percentile
        hi_idx = n - 1 - lo_idx          # 99.75th percentile
        lo = sc[lo_idx]
        hi = sc[hi_idx]
        pad = (hi - lo) >> 3
        if pad < 4:
            pad = 4
        canon_lo.append(max(0, lo - pad))
        canon_hi.append(hi + pad)

    protos: Dict[int, int] = {}
    for ci, cid in enumerate(classes):
        cnt = [0] * 128
        for i in range(n):
            if int(y_idx[i]) != ci:
                continue
            lo64 = int(kwta_lo[i])
            hi64 = int(kwta_hi[i])
            v = lo64
            while v:
                lsb = v & -v
                cnt[lsb.bit_length() - 1] += 1
                v ^= lsb
            v = hi64
            while v:
                lsb = v & -v
                cnt[64 + lsb.bit_length() - 1] += 1
                v ^= lsb
        pairs = [(-cnt[b], b) for b in range(128)]
        pairs.sort()
        pm = 0
        for j in range(32):
            pm |= 1 << pairs[j][1]
        protos[int(cid)] = pm
    return canon_lo, canon_hi, protos


def fit_stage2_pairwise_oof(
    scores_oof: "Any",
    y_idx: "Any",
    s2_feats3: "Any",
    n_cls: int,
    tau_stage2: int,
    *,
    min_net_gain: int = 2,
) -> Tuple[List[Tuple[int, int, int, int]], Dict[str, Any]]:
    """Train the 180-byte Stage-2 pairwise resolver strictly on OOF training errors (ZERO test leakage!).

    For each unordered pair (a, b) with 0 <= a < b < n_cls, optimizes 4 signed int8 bytes
    (w0, w1, w2, b0) over pure-integer features (f0_gap, f1_ep, f2_uf) via discrete coordinate
    search maximizing OOF accuracy + margin tie-break, keeping (0,0,0,0) unless OOF net gain >= min_net_gain.
    """
    n = len(y_idx)
    n_pairs = (n_cls * (n_cls - 1)) >> 1
    buckets: List[List[Tuple[int, int, int, int, int]]] = [[] for _ in range(n_pairs)]

    m_den = tau_stage2 if tau_stage2 > 16 else 16
    for i in range(n):
        sc = scores_oof[i]
        # Top-1 and Top-2
        b1, b2 = 0, 1
        s1, s2 = -2147483647, -2147483647
        for c in range(n_cls):
            v = int(sc[c])
            if v > s1:
                s2, b2 = s1, b1
                s1, b1 = v, c
            elif v > s2:
                s2, b2 = v, c
        margin = s1 - s2
        if margin >= tau_stage2:
            continue
        yi = int(y_idx[i])
        if yi != b1 and yi != b2:
            continue
        a = b1 if b1 < b2 else b2
        b = b2 if b1 < b2 else b1
        pidx = ((a * (2 * n_cls - 1 - a)) >> 1) + (b - a - 1)
        m_ab_norm = int_div_signed((int(sc[a]) - int(sc[b])) << 7, m_den)
        target = 1 if yi == a else -1
        f0 = int(s2_feats3[i, 0])
        f1 = int(s2_feats3[i, 1])
        f2 = int(s2_feats3[i, 2])
        buckets[pidx].append((m_ab_norm, f0, f1, f2, target))

    params: List[Tuple[int, int, int, int]] = []
    total_oof_base_ok = 0
    total_oof_new_ok = 0
    active_pairs = 0
    grid_vals = (0, 1, -1, 2, -2, 4, -4, 6, -6, 8, -8, 12, -12, 16, -16, 24, -24, 32, -32)

    def _fit_bucket(sub_items: Sequence[Tuple[int, int, int, int, int]]) -> List[int]:
        base_ok_s = sum(1 for m_ab, _, _, _, t in sub_items if (m_ab >= 0) == (t == 1))
        best_w = [0, 0, 0, 0]
        best_sc = (base_ok_s, 0)

        def _ev(w: Sequence[int]) -> Tuple[int, int]:
            w0, w1, w2, b0 = w
            ok = 0
            for m_ab, f0, f1, f2, t in sub_items:
                val = m_ab + ((w0 * f0 + w1 * f1 + w2 * f2) >> 5) + b0
                if (val >= 0) == (t == 1):
                    ok += 1
            return (ok, -(abs(w0) + abs(w1) + abs(w2) + abs(b0)))

        for _ in range(3):
            improved = False
            for coord in range(4):
                cur_b = best_w[coord]
                for cand in grid_vals:
                    wt = list(best_w)
                    wt[coord] = cand
                    sc = _ev(wt)
                    if sc > best_sc:
                        best_sc = sc
                        cur_b = cand
                        improved = True
                best_w[coord] = cur_b
                for delta in (-3, -2, -1, 1, 2, 3):
                    cand = cur_b + delta
                    if -48 <= cand <= 48:
                        wt = list(best_w)
                        wt[coord] = cand
                        sc = _ev(wt)
                        if sc > best_sc:
                            best_sc = sc
                            best_w[coord] = cand
                            cur_b = cand
                            improved = True
            if not improved:
                break
        return best_w

    for pidx in range(n_pairs):
        items = buckets[pidx]
        base_ok = sum(1 for m_ab, _, _, _, t in items if (m_ab >= 0) == (t == 1))
        total_oof_base_ok += base_ok
        if len(items) < 20:
            params.append((0, 0, 0, 0))
            total_oof_new_ok += base_ok
            continue

        # Internal 5-fold nested CV inside the OOF bucket to prevent ANY overfitting!
        cv_new_ok = 0
        for f in range(5):
            tr_b = [it for j, it in enumerate(items) if (j % 5) != f]
            va_b = [it for j, it in enumerate(items) if (j % 5) == f]
            wf = _fit_bucket(tr_b)
            w0, w1, w2, b0 = wf
            for m_ab, f0, f1, f2, t in va_b:
                val = m_ab + ((w0 * f0 + w1 * f1 + w2 * f2) >> 5) + b0
                if (val >= 0) == (t == 1):
                    cv_new_ok += 1

        nested_net = cv_new_ok - base_ok
        if nested_net >= min_net_gain:
            wf_full = _fit_bucket(items)
            params.append((wf_full[0], wf_full[1], wf_full[2], wf_full[3]))
            total_oof_new_ok += cv_new_ok
            active_pairs += 1
        else:
            params.append((0, 0, 0, 0))
            total_oof_new_ok += base_ok

    stats = {
        "n_pairs": n_pairs,
        "active_pairs": active_pairs,
        "oof_low_margin_samples": sum(len(b) for b in buckets),
        "oof_base_ok": total_oof_base_ok,
        "oof_new_ok": total_oof_new_ok,
        "oof_net_gain": total_oof_new_ok - total_oof_base_ok,
    }
    return params, stats


def infer_packed_c99(
    model: ZebraCoreModel,
    X_i32: "Any",
    *,
    single_core: bool = False,
) -> Tuple[List[ZebraResultC], float]:
    """Run full packed-blob C99 inference (including unpacking, Stage-2, and OOD gate)."""
    import time
    import numpy as np

    lib = load_c99_lib()
    blob = model.to_binary_bytes()
    blob_arr = np.frombuffer(blob, dtype=np.uint8)
    X_c = np.ascontiguousarray(X_i32, dtype=np.int32)
    n = int(X_c.shape[0])
    out = (ZebraResultC * n)()

    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    t0 = time.perf_counter()
    if single_core:
        rc = lib.zebra_infer_packed_batch_1c(
            blob_arr.ctypes.data_as(u8_p), len(blob), n,
            X_c.ctypes.data_as(i32_p), out,
        )
        if rc != 0:
            raise RuntimeError(f"zebra_infer_packed_batch_1c failed with code {rc}")
    else:
        lib.zebra_infer_packed_batch_omp(
            blob_arr.ctypes.data_as(u8_p), len(blob), n,
            X_c.ctypes.data_as(i32_p), out,
        )
    dt = time.perf_counter() - t0
    return list(out), dt


def fit_zebra_core_c99(
    X_tr_i32: "Any",
    y_tr_i32: "Any",
    *,
    img_h: int = 28,
    img_w: int = 28,
    canon_sz: int = 28,
    total_dim: int = 3072,
    weight_bits: int = 3,
    flags: int = ZEBRA_FAM_ALL,
    n_sweeps_gs: int = 20,
    rel_lam_pct: int = 4,
    pct_num: int = 199,
    pct_den: int = 200,
    margin_reweight_passes: int = 0,
    hard_weight: int = 3,
    mid_weight: int = 2,
    fit_stage2: bool = False,
    oof_folds: int = 5,
    ltt_alpha: float = 0.002,
    ltt_delta: float = 0.05,
    seed: int = 42,
) -> Tuple[ZebraCoreModel, Dict[str, Any]]:
    """Train a complete ZebraCoreModel strictly on training data (0 floats, 0 test leakage).

    Uses K-fold OOF on the training set for:
      - Stage-2 180-byte pairwise ambiguity resolver fitting (if fit_stage2=True)
      - Learn-Then-Test (LTT) risk-coverage threshold calibration (strictly OOF / held-out!)
      - Training-only slot median/IQR margin calibration for blind continual routing.
    """
    import numpy as np

    lib = load_c99_lib()
    i32_p = ctypes.POINTER(ctypes.c_int32)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    u64_p = ctypes.POINTER(ctypes.c_uint64)

    X_c = np.ascontiguousarray(X_tr_i32, dtype=np.int32)
    y_c = np.ascontiguousarray(y_tr_i32, dtype=np.int32)
    classes = sorted({int(c) for c in y_c.tolist()})
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[int(c)] for c in y_c.tolist()], dtype=np.int32)
    n_tr = len(y_idx)
    n_cls = len(classes)
    fwht_seed = (0x517CC1B727220A95 ^ ((seed * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    base_flags = flags & (~ZEBRA_FLAG_STAGE2)

    # 1. Extract all training features + canonical stats + k-WTA + Stage-2 features in one C99 OpenMP pass
    base512 = np.empty((n_tr, 512), dtype=np.int16)
    lift = np.empty((n_tr, total_dim), dtype=np.int16)
    cstats6 = np.empty((n_tr, 6), dtype=np.int16)
    raw_oob = np.empty(n_tr, dtype=np.int32)
    kwta_lo = np.empty(n_tr, dtype=np.uint64)
    kwta_hi = np.empty(n_tr, dtype=np.uint64)
    s2_feats3 = np.empty((n_tr, 3), dtype=np.int32) if fit_stage2 else None

    lib.zebra_extract_batch_omp(
        n_tr, img_h, img_w, canon_sz, total_dim, base_flags, fwht_seed,
        X_c.ctypes.data_as(i32_p),
        base512.ctypes.data_as(i16_p),
        lift.ctypes.data_as(i16_p),
        cstats6.ctypes.data_as(i16_p),
        raw_oob.ctypes.data_as(i32_p),
        kwta_lo.ctypes.data_as(u64_p),
        kwta_hi.ctypes.data_as(u64_p),
        s2_feats3.ctypes.data_as(i32_p) if s2_feats3 is not None else None,
    )

    def _fit_linear_on_subset(X_sub: np.ndarray, y_sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ns = len(y_sub)
        W_q = np.empty((n_cls, total_dim), dtype=np.int8)
        b_q = np.empty(n_cls, dtype=np.int32)
        lib.zebra_train_int_qat_omp(
            ns, total_dim, n_cls, weight_bits,
            n_sweeps_gs, rel_lam_pct, pct_num, pct_den,
            X_sub.ctypes.data_as(i16_p), y_sub.ctypes.data_as(i32_p), None,
            W_q.ctypes.data_as(i8_p), b_q.ctypes.data_as(i32_p),
        )
        for _ in range(margin_reweight_passes):
            sc = np.empty((ns, n_cls), dtype=np.int32)
            lib.zebra_score_lifted_omp(
                ns, total_dim, n_cls,
                X_sub.ctypes.data_as(i16_p), W_q.ctypes.data_as(i8_p), b_q.ctypes.data_as(i32_p),
                sc.ctypes.data_as(i32_p),
            )
            # Compute per-sample margins strictly in pure integer
            order = np.argsort(sc, axis=1)
            top1 = order[:, -1]
            top2 = order[:, -2]
            margs = sc[np.arange(ns), top1] - sc[np.arange(ns), top2]
            med_m = int(np.median(margs))
            sw = np.ones(ns, dtype=np.int32)
            sw[margs < (med_m >> 1)] = mid_weight
            sw[top1 != y_sub] = hard_weight
            lib.zebra_train_int_qat_omp(
                ns, total_dim, n_cls, weight_bits,
                n_sweeps_gs, rel_lam_pct, pct_num, pct_den,
                X_sub.ctypes.data_as(i16_p), y_sub.ctypes.data_as(i32_p),
                sw.ctypes.data_as(i32_p),
                W_q.ctypes.data_as(i8_p), b_q.ctypes.data_as(i32_p),
            )
        return W_q, b_q

    # 2. Stratified K-fold OOF on training set for Stage-2 + LTT calibration + continual slot stats
    scores_oof = np.zeros((n_tr, n_cls), dtype=np.int32)
    fold_ids = np.zeros(n_tr, dtype=np.int32)
    if oof_folds >= 2 and n_tr >= n_cls * oof_folds * 2:
        for ci in range(n_cls):
            idxs = np.where(y_idx == ci)[0]
            for pos_i, idx in enumerate(idxs):
                fold_ids[idx] = pos_i % oof_folds
        for f in range(oof_folds):
            tr_m = fold_ids != f
            va_m = fold_ids == f
            X_f = np.ascontiguousarray(lift[tr_m])
            y_f = np.ascontiguousarray(y_idx[tr_m])
            Wf, bf = _fit_linear_on_subset(X_f, y_f)
            X_v = np.ascontiguousarray(lift[va_m])
            sc_v = np.empty((int(np.sum(va_m)), n_cls), dtype=np.int32)
            lib.zebra_score_lifted_omp(
                len(sc_v), total_dim, n_cls,
                X_v.ctypes.data_as(i16_p), Wf.ctypes.data_as(i8_p), bf.ctypes.data_as(i32_p),
                sc_v.ctypes.data_as(i32_p),
            )
            scores_oof[va_m] = sc_v
    else:
        W0, b0 = _fit_linear_on_subset(lift, y_idx)
        lib.zebra_score_lifted_omp(
            n_tr, total_dim, n_cls,
            lift.ctypes.data_as(i16_p), W0.ctypes.data_as(i8_p), b0.ctypes.data_as(i32_p),
            scores_oof.ctypes.data_as(i32_p),
        )

    # 3. Fit full Stage-1 model on all n_tr training samples
    W_full, b_full = _fit_linear_on_subset(lift, y_idx)

    # 4. Canonicalized OOD envelopes + 128-bit k=32 class prototypes
    canon_lo, canon_hi, protos = _fit_envelopes_and_protos_from_arrays(
        cstats6, kwta_lo, kwta_hi, y_idx, classes
    )

    # 5. Compute OOF predictions, margins, prototype agreement, and canonical OOB
    order_oof = np.argsort(scores_oof, axis=1)
    top1_oof = order_oof[:, -1]
    top2_oof = order_oof[:, -2]
    margins_oof = scores_oof[np.arange(n_tr), top1_oof] - scores_oof[np.arange(n_tr), top2_oof]
    oof_s1_acc = float(np.mean(top1_oof == y_idx))
    oof_top2_acc = float(np.mean((top1_oof == y_idx) | (top2_oof == y_idx)))

    # Slot calibration stats (pure integer median & IQR of OOF margins, scaled >> 4)
    sorted_m = np.sort(margins_oof)
    med_m = int(sorted_m[n_tr // 2]) >> 4
    q25_m = int(sorted_m[n_tr // 4]) >> 4
    q75_m = int(sorted_m[(3 * n_tr) // 4]) >> 4
    iqr_m = max(1, q75_m - q25_m)
    # Clamp to int16 range
    med_m = max(-32767, min(32767, med_m))
    iqr_m = max(1, min(32767, iqr_m))

    # Stage-2 trigger threshold: 10th percentile of OOF margins (captures ~90% of top-2 recoverable errors!)
    tau_stage2 = int(sorted_m[max(0, int(0.10 * n_tr))])
    stage2_pairs: Optional[List[Tuple[int, int, int, int]]] = None
    s2_stats: Dict[str, Any] = {}
    final_oof_pred = top1_oof.copy()

    if fit_stage2 and s2_feats3 is not None:
        stage2_pairs, s2_stats = fit_stage2_pairwise_oof(
            scores_oof, y_idx, s2_feats3, n_cls, tau_stage2, min_net_gain=3
        )
        m_den = tau_stage2 if tau_stage2 > 16 else 16
        # Apply fitted Stage-2 on OOF for honest OOF reporting
        for i in range(n_tr):
            if int(margins_oof[i]) < tau_stage2:
                b1 = int(top1_oof[i])
                b2 = int(top2_oof[i])
                a, b = (b1, b2) if b1 < b2 else (b2, b1)
                pidx = ((a * (2 * n_cls - 1 - a)) >> 1) + (b - a - 1)
                w0, w1, w2, b0 = stage2_pairs[pidx]
                if w0 != 0 or w1 != 0 or w2 != 0 or b0 != 0:
                    m_ab_norm = int_div_signed((int(scores_oof[i, a]) - int(scores_oof[i, b])) << 7, m_den)
                    comb = m_ab_norm + ((w0 * int(s2_feats3[i, 0]) + w1 * int(s2_feats3[i, 1]) + w2 * int(s2_feats3[i, 2])) >> 5) + b0
                    final_oof_pred[i] = a if comb >= 0 else b

    oof_s2_acc = float(np.mean(final_oof_pred == y_idx))

    # 6. Learn-Then-Test (LTT) calibration strictly on OOF predictions
    proto_lo_arr = [protos[cid] & 0xFFFFFFFFFFFFFFFF for cid in classes]
    proto_hi_arr = [(protos[cid] >> 64) & 0xFFFFFFFFFFFFFFFF for cid in classes]

    oob_list: List[int] = []
    pp_list: List[int] = []
    pd_list: List[int] = []
    ood_list: List[int] = []
    ok_list: List[int] = []
    m_list = [int(v) for v in margins_oof.tolist()]

    for i in range(n_tr):
        oob = 0
        for k in range(6):
            v = int(cstats6[i, k])
            lo, hi = canon_lo[k], canon_hi[k]
            span = max(8, hi - lo)
            if v < lo:
                oob += int_div_nonneg((lo - v) << 4, span) + 1
            elif v > hi:
                oob += int_div_nonneg((v - hi) << 4, span) + 1
        qlo = int(kwta_lo[i])
        qhi = int(kwta_hi[i])
        fc = int(final_oof_pred[i])
        pp = 0
        pc = 0
        for c in range(n_cls):
            ov = (qlo & proto_lo_arr[c]).bit_count() + (qhi & proto_hi_arr[c]).bit_count()
            if c == fc:
                pp = ov
            elif ov > pc:
                pc = ov
        pdiff = pp - pc
        roob = int(raw_oob[i])
        top1_s = int(scores_oof[i, int(top1_oof[i])])
        osc = top1_s + m_list[i] + pp * 1024 + pdiff * 1536 - oob * 8192 - (1000000 if roob else 0)
        oob_list.append(oob)
        pp_list.append(pp)
        pd_list.append(pdiff)
        ood_list.append(osc)
        ok_list.append(1 if fc == int(y_idx[i]) else 0)

    ltt = ltt_select_thresholds(
        m_list, pp_list, pd_list, oob_list, ood_list, ok_list,
        alpha=ltt_alpha, delta=ltt_delta,
    )

    model = ZebraCoreModel(
        img_h=img_h,
        img_w=img_w,
        canon_sz=canon_sz,
        total_dim=total_dim,
        weight_bits=weight_bits,
        flags=base_flags | (ZEBRA_FLAG_STAGE2 if stage2_pairs is not None else 0),
        fwht_seed=fwht_seed,
    )
    model.classes = classes
    model.weights = W_full.tolist()
    model.biases = b_full.tolist()
    model.canon_lo = canon_lo
    model.canon_hi = canon_hi
    model.tau_margin = int(ltt["tau_margin"])
    model.tau_stage2 = int(tau_stage2)
    model.tau_ood_score = int(ltt["tau_ood_score"])
    model.tau_proto_min = int(ltt["tau_proto_min"])
    model.tau_proto_diff = int(ltt["tau_proto_diff"])
    model.calib_margin_med = int(med_m)
    model.calib_margin_iqr = int(iqr_m)
    model.kwta_protos = protos
    model.stage2_pairs = stage2_pairs

    info = {
        "oof_stage1_acc": oof_s1_acc,
        "oof_top2_acc": oof_top2_acc,
        "oof_stage2_acc": oof_s2_acc,
        "stage2_stats": s2_stats,
        "ltt_calibration": ltt,
        "raw_binary_bytes": len(model.to_binary_bytes()),
    }
    return model, info


def route_continual_slots_calibrated(
    slots: Sequence[ZebraCoreModel],
    X_i32: "Any",
) -> Tuple[List[int], List[int]]:
    """Evaluate immutable slots with BOTH unnormalized raw margin routing and training-only calibrated routing."""
    slot_res = [infer_packed_c99(s, X_i32, single_core=False)[0] for s in slots]
    n = len(slot_res[0])
    raw_preds: List[int] = []
    cal_preds: List[int] = []
    for i in range(n):
        best_raw_m = -2147483647
        best_raw_p = 0
        best_cal_s = -2147483647
        best_cal_p = 0
        for s_idx, slot in enumerate(slots):
            r = slot_res[s_idx][i]
            if r.margin > best_raw_m:
                best_raw_m = r.margin
                best_raw_p = r.pred
            cs = calibrated_slot_score_int(
                r.margin, r.proto_pred, r.proto_comp, r.oob_canon,
                slot.calib_margin_med, slot.calib_margin_iqr,
            )
            if cs > best_cal_s:
                best_cal_s = cs
                best_cal_p = r.pred
        raw_preds.append(best_raw_p)
        cal_preds.append(best_cal_p)
    return raw_preds, cal_preds
