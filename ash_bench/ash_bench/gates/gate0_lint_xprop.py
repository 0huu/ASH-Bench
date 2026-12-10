"""Gate 0: Static RTL safety, size limits, lint, latch/loop checks, and valid-qualified 4-state X check."""

from dataclasses import dataclass, field
from pathlib import Path
import re
import json
import subprocess
import tempfile

from ..config import CORE_ENV_BIN, MAX_FIRMWARE_BYTES, MAX_RTL_SOURCE_BYTES


FORBIDDEN_VERILOG_PATTERNS: list[tuple[str, str]] = [
    (r"\$fopen\b", "Forbidden file I/O system task $fopen"),
    (r"\$fread\b", "Forbidden file I/O system task $fread"),
    (r"\$fscanf\b", "Forbidden file I/O system task $fscanf"),
    (r"\$readmemh\b", "Forbidden external memory file load $readmemh"),
    (r"\$readmemb\b", "Forbidden external memory file load $readmemb"),
    (r"\$system\b", "Forbidden shell escape $system"),
    (r"\bdpi\b|import\s+\"DPI", "Forbidden DPI-C foreign import"),
    (r"\breal\b|\brealtime\b", "Non-synthesizable floating-point wire/reg type"),
    (r"\bforce\b|\brelease\b|\bdeassign\b", "Non-synthesizable procedural force/release"),
    (r"#\s*\d+", "Non-synthesizable delay control (#delay)"),
]


def _strip_verilog_comments(src: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", no_block)


@dataclass
class Gate0Result:
    passed: bool
    rtl_bytes: int = 0
    firmware_bytes: int = 0
    inferred_latches: int = 0
    combinational_loops: int = 0
    xprop_checked_cycles: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def check_rtl_static_rules(rtl_source: str) -> list[str]:
    errors: list[str] = []
    encoded_len = len(rtl_source.encode("utf-8"))
    if encoded_len > MAX_RTL_SOURCE_BYTES:
        errors.append(
            f"RTL source size {encoded_len} B exceeds limit {MAX_RTL_SOURCE_BYTES} B"
        )
    stripped = _strip_verilog_comments(rtl_source)
    for pattern, reason in FORBIDDEN_VERILOG_PATTERNS:
        if re.search(pattern, stripped):
            errors.append(reason)
    return errors


def compile_c99_firmware(
    kernel_c_path: Path,
    shell_dir: Path,
    out_bin_path: Path,
    clang_bin: Path | None = None,
    ld_lld_bin: Path | None = None,
    objcopy_bin: Path | None = None,
) -> tuple[bool, int, str]:
    """Compile pure C99 kernel with -fwrapv into RV32IM binary and enforce <= 16 KiB limit."""
    clang = str(clang_bin or (CORE_ENV_BIN / "clang"))
    ld_lld = str(ld_lld_bin or (CORE_ENV_BIN / "ld.lld"))
    objcopy = str(objcopy_bin or (CORE_ENV_BIN / "llvm-objcopy"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        crt0_o = tmp_dir / "crt0.o"
        kern_o = tmp_dir / "kernel.o"
        elf_path = tmp_dir / "firmware.elf"

        base_flags = [
            "--target=riscv32-unknown-elf",
            "-march=rv32im",
            "-mabi=ilp32",
            "-ffreestanding",
            "-nostdlib",
            "-fno-builtin",
        ]
        r1 = subprocess.run(
            [clang, *base_flags, "-c", str(shell_dir / "crt0.S"), "-o", str(crt0_o)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r1.returncode != 0:
            return False, 0, f"crt0.S assembly failed:\n{r1.stderr}"

        r2 = subprocess.run(
            [
                clang,
                *base_flags,
                "-std=c99",
                "-O2",
                "-fwrapv",
                "-fno-strict-aliasing",
                "-Wall",
                "-Wextra",
                f"-I{shell_dir}",
                "-c",
                str(kernel_c_path),
                "-o",
                str(kern_o),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r2.returncode != 0:
            return False, 0, f"C99 kernel compilation failed:\n{r2.stderr}"

        r3 = subprocess.run(
            [
                ld_lld,
                "-T",
                str(shell_dir / "linker.ld"),
                str(crt0_o),
                str(kern_o),
                "-o",
                str(elf_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r3.returncode != 0:
            return False, 0, f"Firmware link failed (check <=16 KiB limit or undefined symbols):\n{r3.stderr}"

        r4 = subprocess.run(
            [objcopy, "-O", "binary", str(elf_path), str(out_bin_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r4.returncode != 0:
            return False, 0, f"llvm-objcopy failed:\n{r4.stderr}"

        fw_size = out_bin_path.stat().st_size
        if fw_size > MAX_FIRMWARE_BYTES:
            return (
                False,
                fw_size,
                f"Firmware binary size {fw_size} B exceeds {MAX_FIRMWARE_BYTES} B limit",
            )
        return True, fw_size, r2.stderr.strip()


def run_verilator_lint(
    verilog_files: list[Path],
    top_module: str = "ash_chip_top",
    verilator_bin: Path | None = None,
) -> tuple[bool, str]:
    verilator = str(verilator_bin or (CORE_ENV_BIN / "verilator"))
    cmd = [
        verilator,
        str(Path(__file__).resolve().parents[1] / "shell/picorv32_lint.vlt"),
        "--lint-only",
        "-Wall",
        "-Wno-DECLFILENAME",
        "-Wno-UNUSED",
        "-Wno-UNDRIVEN",
        "--top-module",
        top_module,
        *[str(p) for p in verilog_files],
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    return res.returncode == 0, (res.stdout + "\n" + res.stderr).strip()


def run_yosys_structural_check(
    verilog_files: list[Path],
    top_module: str = "ash_chip_top",
    yosys_bin: Path | None = None,
) -> tuple[bool, int, int, str]:
    """Run Yosys hierarchy/proc/check to reject inferred latches and combinational loops."""
    yosys = str(yosys_bin or (CORE_ENV_BIN / "yosys"))
    reads = "\n".join(f"read_verilog -sv {p}" for p in verilog_files)
    with tempfile.TemporaryDirectory() as tmp:
        netlist = Path(tmp) / "structural.json"
        script = f"""
{reads}
hierarchy -check -top {top_module}
proc
flatten
opt_clean
write_json {netlist}
check -assert
scc -expect 0
"""
        res = subprocess.run([yosys, "-q", "-p", script], capture_output=True, text=True, timeout=60)
        log = (res.stdout + "\n" + res.stderr).strip()
        # Quiet Yosys omits 'stat' output; count actual cells, never infer zero
        # latches from an empty successful log.
        latches = 0
        if netlist.exists():
            modules = json.loads(netlist.read_text())["modules"]
            latches = sum(
                "latch" in cell["type"].lower()
                for module in modules.values() for cell in module.get("cells", {}).values()
            )
        elif res.returncode == 0:
            return False, 0, 0, "Yosys did not produce a structural netlist"

    loop_matches = re.findall(r"Found logic loop|combinational loop", log, flags=re.I)
    loops = len(loop_matches)
    multi_drv = re.findall(r" conflicting drivers|multiple drivers", log, flags=re.I)

    ok = (res.returncode == 0) and (latches == 0) and (loops == 0) and (len(multi_drv) == 0)
    return ok, latches, loops, log


def run_iverilog_valid_xprop_check(
    verilog_files: list[Path],
    xprop_tb_path: Path,
    firmware_hex_path: Path,
    iverilog_bin: Path | None = None,
    vvp_bin: Path | None = None,
) -> tuple[bool, int, str]:
    """Run 4-state Icarus Verilog simulation checking X/Z ONLY on control & valid-qualified payloads."""
    iverilog = str(iverilog_bin or (CORE_ENV_BIN / "iverilog"))
    vvp = str(vvp_bin or (CORE_ENV_BIN / "vvp"))

    with tempfile.TemporaryDirectory() as tmp:
        sim_out = Path(tmp) / "xprop.vvp"
        c_res = subprocess.run(
            [
                iverilog,
                "-g2005-sv",
                "-s",
                "ash_xprop_tb",
                "-o",
                str(sim_out),
                *[str(p) for p in verilog_files],
                str(xprop_tb_path),
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )
        if c_res.returncode != 0:
            return False, 0, f"iverilog compile failed:\n{c_res.stderr}"

        r_res = subprocess.run(
            [vvp, str(sim_out), f"+FW_HEX={firmware_hex_path}"],
            capture_output=True,
            text=True,
            timeout=45,
        )
        out = (r_res.stdout + "\n" + r_res.stderr).strip()
        m = re.search(r"XPROP_PASS cycles=(\d+)", out)
        if r_res.returncode == 0 and m and "XPROP_ERROR" not in out:
            return True, int(m.group(1)), out
        return False, 0, out
