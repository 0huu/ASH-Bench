"""Route a completed TT precheck using old CTS and a current OpenROAD router.

Diagnostic only: the upstream SRAM timing model is analytical, not signoff.
A precheck is required; all intermediate Tcl, databases and logs are retained.
"""
import argparse
import json
from pathlib import Path
import subprocess
from ash_bench.config import PNR_ENV_BIN
from ash_bench.gates.gate2_tapeout_pnr import SKY130_DONT_USE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precheck', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--router', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=900)
    args = parser.parse_args()
    pre, out = args.precheck.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {'mode': 'tt_route_diagnostic_not_signoff', 'passed': False}
    try:
        text = (pre / 'pnr_fast.tcl').read_text()
        libs = text[:text.index('read_lef')]
        lefs = text[text.index('read_lef'):text.index('read_verilog')]
        constraints = text[text.index('create_clock'):text.index('initialize_floorplan')]
        placement = text[text.index('add_global_connection -net VDD'):text.index('set_routing_layers')]
        cts = libs + f'\nread_db {pre / "macro_placed.odb"}\n' + constraints
        cts += 'set_dont_use {' + ' '.join(SKY130_DONT_USE) + '}\n'
        cts += 'set_wire_rc -signal -layer met2\nset_wire_rc -clock -layer met3\n' + placement
        cts += f'''
estimate_parasitics -placement
clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_8 -buf_list {{sky130_fd_sc_hd__clkbuf_2 sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8}} -sink_clustering_enable
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_timing -hold -allow_setup_violations
detailed_placement
check_placement -verbose
write_db {out/'cts.odb'}
write_def {out/'cts.def'}
exit
'''
        routing = libs + lefs + f'''
read_def {out/'cts.def'}
create_clock -name core_clk -period 12.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_wire_rc -signal -layer met2
set_wire_rc -clock -layer met3
set_routing_layers -signal met1-met5 -clock met3-met5
set_global_routing_layer_adjustment met1-met5 0.2
global_route -congestion_iterations 50 -verbose
write_db {out/'global_route.odb'}
detailed_route -output_drc {out/'drt_drc.rpt'} -verbose 0
write_db {out/'routed.odb'}
write_def {out/'ash_chip_top.def'}
write_verilog -include_pwr_gnd {out/'ash_chip_top.pnl.v'}
puts "ASH_TT_DIAGNOSTIC_ROUTE_DONE"
exit
'''
        for stage, binary, script in [('cts', PNR_ENV_BIN/'openroad', cts), ('route', args.router, routing)]:
            report['stage'] = stage
            (out / f'{stage}.tcl').write_text(script)
            with (out / f'{stage}.log').open('w') as log:
                subprocess.run([str(binary), '-no_init', '-threads', '2', '-exit', str(out/f'{stage}.tcl')],
                               stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, check=True)
        report['passed'] = (out/'routed.odb').is_file() and 'ASH_TT_DIAGNOSTIC_ROUTE_DONE' in (out/'route.log').read_text()
        # Completion does not imply DRC=0, let alone timing/LVS/IR signoff.
        return 0 if report['passed'] else 1
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
        return 1
    finally:
        (out/'result.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
