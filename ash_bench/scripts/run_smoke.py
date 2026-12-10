"""Run the existing Gate 0/1 checks; never interpret this as physical signoff."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import traceback

import ash_bench
import pythondata_cpu_picorv32
from ash_bench.gates import gate0_lint_xprop as g0
from ash_bench.gates.gate1_func_prog import evaluate_gate1
from ash_bench.baselines.m1_smoke_chip.plan_and_ref import reference_single_step_t2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = Path(ash_bench.__file__).parent
    shell = root / 'shell'
    candidate = root / 'baselines/m1_smoke_chip'
    pico = Path(pythondata_cpu_picorv32.data_location) / 'picorv32.v'
    files = [shell / 'ash_chip_top.v', shell / 'sram_macros.v',
             shell / 'ash_coord_prng.v', candidate / 'chip_core.v', pico]
    report = {'passed': False, 'scope': 'deployment_gate0_gate1_smoke',
              'gate2': 'not_run', 'gate3': 'not_run'}
    try:
        errors = g0.check_rtl_static_rules((candidate / 'chip_core.v').read_text())
        report['static_errors'] = errors
        if errors:
            return 1
        fw = out / 'firmware.bin'
        ok, size, log = g0.compile_c99_firmware(candidate / 'kernel.c', shell, fw)
        report['firmware'] = {'passed': ok, 'bytes': size, 'log': log}
        if not ok:
            return 1
        raw = fw.read_bytes()
        raw += b'\0' * (-len(raw) % 4)
        hexfile = out / 'firmware.hex'
        hexfile.write_text(''.join(f'{int.from_bytes(raw[i:i+4], "little"):08x}\n'
                                   for i in range(0, len(raw), 4)))
        ok_lint, lint = g0.run_verilator_lint(files)
        ok_struct, latches, loops, structural = g0.run_yosys_structural_check(files)
        ok_x, cycles, xlog = g0.run_iverilog_valid_xprop_check(
            files, shell / 'ash_xprop_tb.v', hexfile)
        report['gate0'] = {'passed': ok_lint and ok_struct and ok_x,
                           'lint': lint, 'structural': structural,
                           'latches': latches, 'loops': loops,
                           'xprop': xlog, 'xprop_cycles': cycles}
        if not report['gate0']['passed']:
            return 1
        result = evaluate_gate1(files, candidate / 'kernel.c', shell, out / 'gate1',
                                track2_ref_step_fn=reference_single_step_t2)
        report['gate1'] = asdict(result)
        report['passed'] = result.passed
        return 0 if result.passed else 1
    except Exception:
        report['error'] = traceback.format_exc()
        return 1
    finally:
        text = json.dumps(report, indent=2, default=str)
        (out / 'smoke.json').write_text(text + '\n')
        print(text, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
