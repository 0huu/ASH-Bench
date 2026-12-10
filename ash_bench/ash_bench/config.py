"""Frozen physical constants, memory map, DRAM timing/energy models, and budget tables."""

from dataclasses import dataclass
import math
import os
from pathlib import Path


REMOTE_WORKSPACE_ROOT = Path(
    os.environ.get("ASH_WS", "/mnt/data/liumiaojin/ash_bench_workspace")
)
CORE_ENV_BIN = REMOTE_WORKSPACE_ROOT / "envs" / "micromamba" / "envs" / "ash_core" / "bin"
PNR_ENV_BIN = REMOTE_WORKSPACE_ROOT / "envs" / "micromamba" / "envs" / "ash_pnr" / "bin"
PNR_ENV_ROOT = REMOTE_WORKSPACE_ROOT / "envs" / "micromamba" / "envs" / "ash_pnr"

# Gate 0 & Gate 2 hard physical & code-size limits
MAX_FIRMWARE_BYTES: int = 16 * 1024       # 16 KiB (.text + .rodata)
MAX_RTL_SOURCE_BYTES: int = 64 * 1024     # 64 KiB Verilog source cap
MAX_SIGNAL_PINS: int = 64                 # Top-level GDSII signal pin budget
MAX_DIE_AREA_MM2: float = 4.0             # Die bounding-box ceiling (mm^2)
MAX_STATIC_IR_DROP_PCT: float = 5.0       # Static IR drop <= 5% of Vdd (1.8V -> 90mV)
SKY130_VDD_VOLTS: float = 1.8

# Frozen Memory Map Constants (must match ash_hal.h)
ASH_FW_BASE: int = 0x0000_0000
ASH_STACK_BASE: int = 0x0001_0000
ASH_STACK_BYTES: int = 8 * 1024
ASH_DRAM_BASE: int = 0x2000_0000
ASH_DRAM_BYTES: int = 16 * 1024 * 1024    # 16 MiB off-chip DRAM model
ASH_DRAM_META_OFFSET: int = 0x0000_0000
ASH_DRAM_WEIGHT_OFFSET: int = 0x0001_0000
ASH_DRAM_WEIGHT_BYTES: int = 256 * 1024   # 256 KiB persistent weight region DRAM[W]
ASH_DRAM_DATA_OFFSET: int = 0x0010_0000
ASH_DRAM_PRED_OFFSET: int = 0x0080_0000


@dataclass(frozen=True)
class OffChipDramSpec:
    """Frozen physical nanosecond & picojoule parameters for off-chip 32-bit DRAM.

    Anchored in physical time (ns) rather than core cycles so increasing chip clock
    frequency never artificially accelerates off-chip DRAM latency or bandwidth.
    """

    t_cas_ns: float = 40.0            # Row-buffer hit first-beat latency (ns)
    t_rcd_rp_ns: float = 80.0         # Row-buffer miss penalty (precharge + activate, ns)
    t_beat_ns: float = 5.0            # Minimum physical interval per 32-bit word beat (ns)
    row_bytes: int = 1024             # Row buffer size (bytes)
    max_outstanding: int = 2          # In-flight burst queue depth
    e_row_act_pj: float = 1200.0      # Row activation + precharge energy (pJ)
    e_read_beat_pj: float = 480.0     # Read burst energy per 32-bit word (15 pJ/bit)
    e_write_beat_pj: float = 560.0    # Write burst energy per 32-bit word (17.5 pJ/bit)
    p_background_mw: float = 2.5      # Background + periodic refresh power (mW)

    def cycle_timings(self, clock_period_ns: float) -> tuple[int, int, int]:
        """Convert physical ns timings into ceiling core clock cycles for a signed-off chip."""
        if clock_period_ns <= 0:
            raise ValueError(f"clock_period_ns must be > 0, got {clock_period_ns}")
        n_cas = max(1, math.ceil(self.t_cas_ns / clock_period_ns))
        n_row_miss = max(1, math.ceil(self.t_rcd_rp_ns / clock_period_ns))
        n_beat = max(1, math.ceil(self.t_beat_ns / clock_period_ns))
        return n_cas, n_row_miss, n_beat

    def compute_energy_mj(
        self,
        row_activations: int,
        read_beats: int,
        write_beats: int,
        total_time_ns: float,
    ) -> float:
        """Compute total off-chip DRAM energy in millijoules (mJ).

        1 mJ = 1e9 pJ; 1 mW * 1 s = 1 mJ => mW * ns * 1e-9 = mJ.
        """
        dynamic_pj = (
            row_activations * self.e_row_act_pj
            + read_beats * self.e_read_beat_pj
            + write_beats * self.e_write_beat_pj
        )
        background_mj = self.p_background_mw * (total_time_ns * 1e-9)
        return dynamic_pj * 1e-9 + background_mj


DRAM_SPEC = OffChipDramSpec()


@dataclass(frozen=True)
class BudgetPoint:
    """Dual physical budget (Silicon-Time in mm^2 * ms, Total Energy in mJ)."""

    name: str
    multiplier: int
    silicon_mm2_ms: float
    energy_mj: float
    infer_max_us_per_sample: float
    infer_max_uj_per_sample: float


def make_budget_ladder(
    base_silicon_mm2_ms: float,
    base_energy_mj: float,
    infer_max_us: float = 250.0,
    infer_max_uj: float = 50.0,
    extrapolation_mult: int = 48,
) -> dict[str, BudgetPoint]:
    """Construct public {B, 4B, 16B} ladder plus sealed extrapolation point."""
    points = {}
    for label, mult in [("B", 1), ("4B", 4), ("16B", 16), ("ext", extrapolation_mult)]:
        points[label] = BudgetPoint(
            name=label,
            multiplier=mult,
            silicon_mm2_ms=base_silicon_mm2_ms * mult,
            energy_mj=base_energy_mj * mult,
            infer_max_us_per_sample=infer_max_us,
            infer_max_uj_per_sample=infer_max_uj,
        )
    return points
