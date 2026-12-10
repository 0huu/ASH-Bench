"""Exercise T2/T3 training, cold restart and controls without claiming Gate 2/3 scores."""
import argparse
import json
from pathlib import Path
import numpy as np
from ash_bench.gates.gate1_func_prog import run_sim_phase
from ash_bench.gates.gate3_scaling_eval import _pack_episode_train_bytes, _pack_episode_test_bytes
from ash_bench.tasks import TASK_IDS, generate_episode, apply_learning_control, evaluate_predictions, pack_meta_header


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, nargs='+', default=[16,64,256])
    p.add_argument('--t2-source',choices=['fashion-mnist','synthetic'],default='fashion-mnist')
    p.add_argument('--tasks',nargs='+',choices=['t2_cluttered_vision','t3_state_tracking'],default=['t2_cluttered_vision','t3_state_tracking'])
    p.add_argument('--seed',type=int,default=1001)
    args = p.parse_args()
    exe = args.build / 'obj_dir/Vash_chip_top'
    fw = args.build / 'firmware.bin'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {'mode': 'functional_debug_not_scored', 'gate2_passed': False,
              'assumed_clock_ns': 10.0, 'seed': args.seed, 't2_source': args.t2_source, 'runs': [], 'passed': False}
    try:
        for task in args.tasks:
            if task == 't2_cluttered_vision' and args.t2_source == 'synthetic':
                from ash_bench.tasks.t2_synthetic import generate_t2_synthetic_episode
                ep = generate_t2_synthetic_episode(seed=args.seed)
            else:
                ep = generate_episode(task, seed=args.seed)
            size = ep.vocab_or_num_classes * ep.feature_dim_or_ctx
            w0 = np.random.default_rng(888).integers(-8,8,size=size,dtype=np.int8).tobytes()
            cases = [(n,'normal') for n in args.steps]
            cases += [(64,c) for c in ['no_train','frozen_weights','destroyed_signal']]
            for steps, control in cases:
                effective = apply_learning_control(ep, control, rng_seed=777)
                params = (64,1,steps,2)
                weights = w0
                train_stats = {'cycles':0}
                if control != 'no_train':
                    ok, train_stats, weights, _ = run_sim_phase(
                        exe, fw, pack_meta_header(0,TASK_IDS[task],len(ep.train_targets),
                            ep.feature_dim_or_ctx,ep.vocab_or_num_classes,params),
                        w0, _pack_episode_train_bytes(effective),0,max_cycles=100_000_000)
                    if not ok: raise RuntimeError(f'{task}/{steps}/{control} train: {train_stats}')
                    if control == 'frozen_weights': weights = w0
                test_bytes, count = _pack_episode_test_bytes(ep)
                ok, infer_stats, _, preds = run_sim_phase(
                    exe,fw,pack_meta_header(1,TASK_IDS[task],len(ep.test_targets),
                        ep.feature_dim_or_ctx,ep.vocab_or_num_classes,(64,1,0,2)),
                    weights,test_bytes,1,preds_bytes=count,max_cycles=100_000_000)
                if not ok or len(preds) != count:
                    raise RuntimeError(f'{task}/{steps}/{control} inference: {infer_stats}')
                entry = {'task':task,'steps':steps,'control':control,
                         'accuracy':evaluate_predictions(ep,preds),
                         'train':train_stats,'infer':infer_stats}
                report['runs'].append(entry)
                args.out.write_text(json.dumps(report,indent=2)+'\n')
                print(json.dumps(entry),flush=True)
        report['passed'] = True
    finally:
        args.out.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
