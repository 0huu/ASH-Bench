"""Serial gate runner. No training score is emitted without full physical signoff."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import traceback
import ash_bench
import pythondata_cpu_picorv32 as pico
from ash_bench.config import make_budget_ladder
from ash_bench.gates.gate2_tapeout_pnr import evaluate_gate2
from ash_bench.gates.gate3_scaling_eval import evaluate_gate3_scaling
from ash_bench.baselines.m1_smoke_chip.plan_and_ref import make_plan


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--task',choices=['t2_cluttered_vision','t3_state_tracking'],default='t2_cluttered_vision')
    p.add_argument('--base-silicon',type=float,help='Explicit base budget in mm^2 ms')
    p.add_argument('--base-energy',type=float,help='Explicit base budget in mJ')
    p.add_argument('--precheck',action='store_true')
    args=p.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    report={'passed':False,'gate3':'not_run','score':None}
    try:
        root=Path(ash_bench.__file__).parent;shell=root/'shell'
        proc=subprocess.run([sys.executable,str(Path(__file__).with_name('run_smoke.py')),'--out',str(out/'functional')])
        report['functional']=json.loads((out/'functional/smoke.json').read_text())
        if proc.returncode: return 1
        files=[shell/'ash_chip_top.v',shell/'sram_macros.v',shell/'ash_coord_prng.v',root/'baselines/m1_smoke_chip/chip_core.v',Path(pico.data_location)/'picorv32.v']
        physical=evaluate_gate2(files,out/'gate2',fast_precheck=args.precheck)
        report['gate2']=asdict(physical)
        if not physical.passed or args.precheck: return 1 if not physical.passed else 0
        if not args.base_silicon or not args.base_energy or min(args.base_silicon,args.base_energy)<=0:
            report['error']='Physical signoff complete; explicit positive calibrated budgets are required for Gate 3'
            return 1
        result=evaluate_gate3_scaling(out/'functional/gate1/obj_dir/Vash_chip_top',out/'functional/gate1/firmware.bin',args.task,make_plan,
            make_budget_ladder(args.base_silicon,args.base_energy),physical.die_area_mm2,physical.signoff_clock_ns,
            physical.static_leakage_mw,physical.dynamic_power_mw,physical.sram_macro_count)
        report['gate3']=asdict(result);report['passed']=result.passed
        report['score']=result.scaling_auc if result.passed else None
        return 0 if result.passed else 1
    except Exception:
        report['error']=traceback.format_exc()
        return 1
    finally:
        text=json.dumps(report,indent=2,default=str)
        (out/'benchmark.json').write_text(text+'\n')
        print(text,flush=True)

if __name__=='__main__':raise SystemExit(main())
