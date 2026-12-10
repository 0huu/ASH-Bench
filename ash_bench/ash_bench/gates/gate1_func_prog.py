"""Gate 1: Fast Functional Sanity, 3-Size Parametric Programmability, and Track 2 Single-Step Equivalence."""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import numpy as np

from ..config import CORE_ENV_BIN, DRAM_SPEC
from ..tasks.base import pack_meta_header
from .gate0_lint_xprop import compile_c99_firmware


@dataclass
class Gate1Result:
    passed: bool
    verilator_bin: Path | None = None
    sizes_verified: list[int] = field(default_factory=list)
    track2_bit_exact: bool | None = None
    errors: list[str] = field(default_factory=list)


def build_verilator_simulator(
    verilog_files: list[Path],
    harness_cpp: Path,
    out_dir: Path,
    enable_trace: bool = False,
    verilator_bin: Path | None = None,
) -> tuple[bool, Path, str]:
    """Compile RTL + C++17 harness into a fast native -O3 simulator binary."""
    verilator = str(verilator_bin or (CORE_ENV_BIN / "verilator"))
    out_dir.mkdir(parents=True, exist_ok=True)
    exe_path = out_dir / ("Vash_chip_top_trace" if enable_trace else "Vash_chip_top")

    trace_flags = ["--trace"] if enable_trace else []
    cmd = [
        verilator,
        "--cc",
        "--exe",
        "--build",
        "-j",
        str(max(1, min(4, os.cpu_count() or 1))),
        "-O3",
        "-CFLAGS",
        "-O3 -std=c++17",
        "-Wno-WIDTH",
        "-Wno-UNUSED",
        "-Wno-UNDRIVEN",
        "-Wno-DECLFILENAME",
        "-Wno-PINCONNECTEMPTY",
        "-Wno-BLKSEQ",
        *trace_flags,
        "--top-module",
        "ash_chip_top",
        "--Mdir",
        str(out_dir),
        "-o",
        exe_path.name,
        *[str(p) for p in verilog_files],
        str(harness_cpp),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    log = (res.stdout + "\n" + res.stderr).strip()
    return (res.returncode == 0 and exe_path.exists()), exe_path, log


def _pack_labeled_samples(xs_i8: np.ndarray, ys_u8: np.ndarray) -> bytes:
    """Pack training samples as [dim_bytes int8 | uint32 label] records."""
    chunks = []
    for i in range(len(ys_u8)):
        chunks.append(xs_i8[i].astype(np.int8).tobytes())
        chunks.append(struct.pack("<I", int(ys_u8[i])))
    return b"".join(chunks)


def run_sim_phase(
    sim_exe: Path,
    fw_bin: Path,
    meta_bytes: bytes,
    weights_in_bytes: bytes,
    data_bytes: bytes,
    phase_infer: int,
    preds_bytes: int = 0,
    clock_period_ns: float = 10.0,
    max_cycles: int = 5_000_000,
    vcd_out: Path | None = None,
) -> tuple[bool, dict, bytes, bytes]:
    """Execute one fresh power-on instance of Vash_chip_top (enforces cold-restart isolation)."""
    n_cas, n_row_miss, n_beat = DRAM_SPEC.cycle_timings(clock_period_ns)
    n_refi = max(64, int(round(7800.0 / clock_period_ns)))

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        meta_p = td / "meta.bin"
        win_p = td / "w_in.bin"
        wout_p = td / "w_out.bin"
        dat_p = td / "data.bin"
        pout_p = td / "preds.bin"

        meta_p.write_bytes(meta_bytes)
        win_p.write_bytes(weights_in_bytes)
        dat_p.write_bytes(data_bytes)

        cmd = [
            str(sim_exe),
            "--fw-bin", str(fw_bin),
            "--meta-bin", str(meta_p),
            "--weights-in", str(win_p),
            "--weights-out", str(wout_p),
            "--data-bin", str(dat_p),
            "--phase", str(phase_infer),
            "--n-cas", str(n_cas),
            "--n-row-miss", str(n_row_miss),
            "--n-beat", str(n_beat),
            "--n-refi", str(n_refi),
            "--max-cycles", str(max_cycles),
        ]
        if preds_bytes > 0:
            cmd.extend(["--preds-out", str(pout_p), "--preds-bytes", str(preds_bytes)])
        if vcd_out is not None:
            cmd.extend(["--vcd-out", str(vcd_out), "--vcd-win", "1500"])

        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
        stats = json.loads(lines[-1]) if lines else {"done": False, "raw": res.stdout + res.stderr}
        w_after = wout_p.read_bytes() if wout_p.exists() else b""
        p_after = pout_p.read_bytes() if pout_p.exists() else b""
        ok = (res.returncode == 0) and bool(stats.get("done", False)) and not bool(stats.get("err", False))
        return ok, stats, w_after, p_after


def evaluate_gate1(
    verilog_files: list[Path],
    kernel_c_path: Path,
    shell_dir: Path,
    build_dir: Path,
    test_dims: tuple[int, int, int] = (16, 64, 256),
    track2_ref_step_fn=None,
) -> Gate1Result:
    """Verify functional execution across 3 distinct sizes on ONE compiled hardware design."""
    result = Gate1Result(passed=False)
    build_dir.mkdir(parents=True, exist_ok=True)

    fw_bin = build_dir / "firmware.bin"
    ok_fw, _, fw_msg = compile_c99_firmware(kernel_c_path, shell_dir, fw_bin)
    if not ok_fw:
        result.errors.append(fw_msg)
        return result

    ok_sim, sim_exe, sim_log = build_verilator_simulator(
        verilog_files=verilog_files,
        harness_cpp=shell_dir / "verilator_harness.cpp",
        out_dir=build_dir / "obj_dir",
        enable_trace=False,
    )
    if not ok_sim:
        result.errors.append(f"Verilator build failed:\n{sim_log[-1500:]}")
        return result

    result.verilator_bin = sim_exe
    rng = np.random.default_rng(42)

    for dim in test_dims:
        n_cls = 8
        n_tr = 6
        n_te = 4
        w0 = rng.integers(-16, 16, size=(n_cls, dim), dtype=np.int8)
        tr_x = rng.integers(-8, 8, size=(n_tr, dim), dtype=np.int8)
        tr_y = rng.integers(0, n_cls, size=(n_tr,), dtype=np.uint8)
        te_x = rng.integers(-8, 8, size=(n_te, dim), dtype=np.int8)

        meta_tr = pack_meta_header(0, 2, n_tr, dim, n_cls, (dim, 1, 6, 2))
        ok_tr, st_tr, w_trained, _ = run_sim_phase(
            sim_exe=sim_exe,
            fw_bin=fw_bin,
            meta_bytes=meta_tr,
            weights_in_bytes=w0.tobytes(),
            data_bytes=_pack_labeled_samples(tr_x, tr_y),
            phase_infer=0,
            max_cycles=2_000_000,
        )
        if not ok_tr:
            result.errors.append(f"Training failed at size dim={dim}: {st_tr}")
            return result

        w_after_arr = np.frombuffer(w_trained[: n_cls * dim], dtype=np.int8).reshape(n_cls, dim)
        if np.array_equal(w_after_arr, w0):
            result.errors.append(f"Weights in DRAM[W_BASE] did not update at size dim={dim}")
            return result

        if track2_ref_step_fn is not None:
            w_ref = w0.copy()
            for sample, label in zip(tr_x, tr_y):
                w_ref = track2_ref_step_fn(w_ref, sample, int(label), 2)
            if not np.array_equal(w_after_arr, w_ref):
                result.errors.append(f"Multi-step weights diverged from reference at dim={dim}")
                return result

        # Cold-restart inference on fresh simulator instance using ONLY persisted DRAM[W_BASE]
        meta_te = pack_meta_header(1, 2, n_te, dim, n_cls, (dim, 1, 0, 2))
        ok_te, st_te, _, preds_raw = run_sim_phase(
            sim_exe=sim_exe,
            fw_bin=fw_bin,
            meta_bytes=meta_te,
            weights_in_bytes=w_trained[: n_cls * dim],
            data_bytes=te_x.tobytes(),
            phase_infer=1,
            preds_bytes=n_te,
            max_cycles=2_000_000,
        )
        if not ok_te or len(preds_raw) < n_te:
            result.errors.append(f"Cold-restart inference failed at size dim={dim}: {st_te}")
            return result

        preds = np.frombuffer(preds_raw[:n_te], dtype=np.uint8)
        if np.any(preds >= n_cls):
            result.errors.append(f"Invalid class predictions {preds.tolist()} at size dim={dim}")
            return result

        if track2_ref_step_fn is not None:
            expected = np.argmax(te_x.astype(np.int32) @ w_ref.astype(np.int32).T, axis=1)
            if not np.array_equal(preds, expected):
                result.errors.append(f"Inference diverged at dim={dim}: got {preds.tolist()}, expected {expected.tolist()}")
                return result
        result.sizes_verified.append(dim)

    # Optional Track 2 single-step uint32 modular bit-exact check
    if track2_ref_step_fn is not None:
        dim = 64
        n_cls = 8
        w0 = rng.integers(-20, 20, size=(n_cls, dim), dtype=np.int8)
        sx = rng.integers(-7, 7, size=(1, dim), dtype=np.int8)
        sy = np.array([3], dtype=np.uint8)
        meta_1 = pack_meta_header(0, 2, 1, dim, n_cls, (dim, 1, 1, 2))
        ok_1, _, w_1, _ = run_sim_phase(
            sim_exe=sim_exe,
            fw_bin=fw_bin,
            meta_bytes=meta_1,
            weights_in_bytes=w0.tobytes(),
            data_bytes=_pack_labeled_samples(sx, sy),
            phase_infer=0,
            max_cycles=500_000,
        )
        w_hw = np.frombuffer(w_1[: n_cls * dim], dtype=np.int8).reshape(n_cls, dim)
        w_ref = track2_ref_step_fn(w0, sx[0], int(sy[0]), 2)
        if not ok_1 or not np.array_equal(w_hw, w_ref):
            result.track2_bit_exact = False
            result.errors.append("Track 2 single-step weight update diverged from frozen reference")
            return result
        result.track2_bit_exact = True

    result.passed = True
    return result
