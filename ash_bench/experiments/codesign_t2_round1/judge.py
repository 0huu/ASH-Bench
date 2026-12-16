"""Frozen pilot judge: cycle-budget quality AUC, never physical signoff scoring."""
import argparse
import ast
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import ash_bench
import pythondata_cpu_picorv32 as pico
from ash_bench.config import CORE_ENV_BIN
from ash_bench.gates import gate0_lint_xprop as g0
from ash_bench.gates.gate1_func_prog import build_verilator_simulator, run_sim_phase, _pack_labeled_samples
from ash_bench.tasks import pack_meta_header, apply_learning_control
from ash_bench.tasks.fashion_mnist import generate_t2_episode

BUDGETS = [2_000_000, 8_000_000, 32_000_000]
INFER_CAP = 8_000_000
WEIGHT_BYTES = 256 * 1024


def read_plan(path):
    source = path.read_text(); tree = ast.parse(source)
    forbidden = (ast.Import, ast.ImportFrom, ast.While, ast.With, ast.AsyncWith, ast.ClassDef)
    unsafe = {'open','exec','eval','compile','getattr','setattr','globals','locals','vars','__import__','input'}
    for node in ast.walk(tree):
        if isinstance(node, forbidden):
            raise ValueError('Planner must be pure arithmetic without imports or unbounded loops')
        if isinstance(node, ast.Name) and (node.id in unsafe or node.id.startswith('__')):
            raise ValueError('Unsafe planner name: '+node.id)
        if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
            raise ValueError('Unsafe planner attribute')
    safe = {name: getattr(__import__('builtins'),name) for name in ['int','float','min','max','round','abs','len','range','dict','list','tuple','bool','sum']}
    namespace={'__builtins__':safe}; exec(compile(tree,str(path),'exec'),namespace)
    return namespace['make_plan']


def params_for(fn, budget):
    plan = fn(budget)
    params=tuple(int(plan.get(k,d)) for k,d in [('hidden_dim',64),('num_layers',1),('train_steps',16),('lr_shift',2)])
    if not all(0<=x<2**32 for x in params) or not 0<params[2]<=1_000_000:
        raise ValueError('Invalid runtime plan')
    return params


def initial_weights(seed):
    return np.random.default_rng(np.random.SeedSequence([888,seed])).integers(-8,8,size=WEIGHT_BYTES,dtype=np.int8).tobytes()


def run_case(exe, fw, ep, params, cap, control='normal'):
    w0=initial_weights(ep.seed); weights=w0; train={'cycles':0,'done':True}
    effective=apply_learning_control(ep,control,rng_seed=777)
    record={'control':control,'seed':ep.seed,'budget_cycles':cap,'plan':list(params),'ok':False}
    try:
        if control!='no_train':
            ok,train,weights,_=run_sim_phase(exe,fw,pack_meta_header(0,2,len(ep.train_targets),ep.feature_dim_or_ctx,ep.vocab_or_num_classes,params),w0,_pack_labeled_samples(effective.train_inputs,effective.train_targets),0,max_cycles=cap)
            record['train']=train
            if not ok or int(train.get('cycles',cap+1))>cap or len(weights)!=WEIGHT_BYTES:
                record['error']='training failed, exceeded budget, or invalid persistence length';return record
            if control=='frozen_weights':weights=w0
        record['train']=train
        infer_params=(params[0],params[1],0,params[3])
        n=len(ep.test_targets)
        ok,stats,_,raw=run_sim_phase(exe,fw,pack_meta_header(1,2,n,ep.feature_dim_or_ctx,ep.vocab_or_num_classes,infer_params),weights,ep.test_inputs.tobytes(),1,preds_bytes=n,max_cycles=INFER_CAP)
        record['infer']=stats
        preds=np.frombuffer(raw,dtype=np.uint8)
        if not ok or int(stats.get('cycles',INFER_CAP+1))>INFER_CAP or len(preds)!=n or np.any(preds>=ep.vocab_or_num_classes):
            record['error']='cold inference failed, exceeded cap, or invalid predictions';return record
        record.update(ok=True,accuracy=float(np.mean(preds==ep.test_targets)),predictions_sha256=hashlib.sha256(raw).hexdigest(),weights_changed=(weights!=w0))
    except Exception:
        record['error']=traceback.format_exc()
    return record


def build_and_check(candidate, out, plan):
    root=Path(ash_bench.__file__).parent;shell=root/'shell'
    files=[shell/'ash_chip_top.v',shell/'sram_macros.v',shell/'ash_coord_prng.v',candidate/'chip_core.v',Path(pico.data_location)/'picorv32.v']
    report={'passed':False}; out.mkdir(parents=True,exist_ok=True)
    def save(name,log): (out/name).write_text(log)
    errors=g0.check_rtl_static_rules((candidate/'chip_core.v').read_text());report['static_errors']=errors
    if errors:return report,None,None
    fw=out/'firmware.bin'
    ok,size,log=g0.compile_c99_firmware(candidate/'kernel.c',shell,fw);save('firmware.log',log);report['firmware']={'passed':ok,'bytes':size}
    if not ok:return report,None,None
    ok,log=g0.run_verilator_lint(files);save('lint.log',log);report['lint']=ok
    if not ok:return report,None,None
    ok,latches,loops,log=g0.run_yosys_structural_check(files);save('structural.log',log);report['structural']={'passed':ok,'latches':latches,'loops':loops}
    if not ok:return report,None,None
    raw=fw.read_bytes();raw+=b'\0'*(-len(raw)%4);hx=out/'firmware.hex'
    hx.write_text(''.join(f'{int.from_bytes(raw[i:i+4],"little"):08x}\n' for i in range(0,len(raw),4)))
    ok,cycles,log=g0.run_iverilog_valid_xprop_check(files,shell/'ash_xprop_tb.v',hx);save('xprop.log',log);report['xprop']={'passed':ok,'cycles':cycles}
    if not ok:return report,None,None
    ok,exe,log=build_verilator_simulator(files,shell/'verilator_harness.cpp',out/'obj_dir');save('build.log',log);report['build']=ok
    if not ok:return report,None,None
    checks=[]
    from ash_bench.tasks.base import EpisodeData
    for dim,classes in [(16,8),(64,10),(256,10)]:
        rng=np.random.default_rng(4200+dim)
        ep=EpisodeData('t2_cluttered_vision',0,42,classes,dim,rng.integers(-8,8,(16,dim),dtype=np.int8),rng.integers(0,classes,16,dtype=np.uint8),rng.integers(-8,8,(8,dim),dtype=np.int8),rng.integers(0,classes,8,dtype=np.uint8),1/classes,'accuracy')
        params=params_for(plan,8_000_000);params=(dim,params[1],16,params[3])
        r=run_case(exe,fw,ep,params,8_000_000);r['dim']=dim;r['classes']=classes;checks.append(r)
        if not r['ok'] or not r.get('weights_changed'):
            report['programming_checks']=checks;return report,None,None
    report['programming_checks']=checks;report['passed']=True
    return report,exe,fw


def score_points(runs, seeds):
    points=[]
    for cap in BUDGETS:
        group=[r for r in runs if r['control']=='normal' and r['budget_cycles']==cap]
        valid=len(group)==len(seeds) and all(r['ok'] for r in group)
        acc=sum(r.get('accuracy',0) for r in group)/len(seeds) if valid else None
        q=max(0,(acc-0.1)/0.9) if valid else 0.0
        points.append({'budget_cycles':cap,'valid':valid,'mean_accuracy':acc,'q':q})
    return points,100*(points[0]['q']+2*points[1]['q']+points[2]['q'])/4


def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',required=True);p.add_argument('--dev',action='store_true');p.add_argument('--reuse-build',type=Path)
    a=p.parse_args();a.candidate=a.candidate.resolve();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    os.environ['PATH']=str(CORE_ENV_BIN)+os.pathsep+os.environ.get('PATH','')
    report={'mode':'cycle_budget_codesign_pilot_NOT_physical_score','candidate':a.candidate.name,'seeds':a.seeds,'score':None,'qualified':False,'runs':[]}
    def checkpoint(): (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        report['source_sha256']={name:hashlib.sha256((a.candidate/name).read_bytes()).hexdigest() for name in ['kernel.c','chip_core.v','plan.py']}
        plan=read_plan(a.candidate/'plan.py');report['plans']={str(b):params_for(plan,b) for b in BUDGETS}
        if a.reuse_build:
            prior=json.loads((a.reuse_build/'result.json').read_text())
            if prior['source_sha256']!=report['source_sha256'] or not prior['gates']['passed']:raise ValueError('Cannot reuse changed or failed build')
            report['gates']=prior['gates'];exe=a.reuse_build/'build/obj_dir/Vash_chip_top';fw=a.reuse_build/'build/firmware.bin'
        else:report['gates'],exe,fw=build_and_check(a.candidate,a.out/'build',plan)
        checkpoint()
        if not report['gates']['passed']:return 1
        report['qualified']=True
        for seed in a.seeds:
            ep=generate_t2_episode(seed=seed)
            cases=[(b,'normal') for b in BUDGETS]
            if not a.dev:cases += [(8_000_000,c) for c in ['no_train','frozen_weights','destroyed_signal']]
            for cap,control in cases:
                r=run_case(exe,fw,ep,params_for(plan,cap),cap,control);report['runs'].append(r);checkpoint();print(json.dumps(r),flush=True)
        report['budget_points'],report['score']=score_points(report['runs'],a.seeds)
        return 0
    except Exception:
        report['error']=traceback.format_exc();return 1
    finally:checkpoint();print('JUDGE_RESULT',json.dumps({k:report.get(k) for k in ['candidate','qualified','score','error']}),flush=True)


if __name__=='__main__':raise SystemExit(main())
