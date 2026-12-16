"""Compare the baseline's real 10-class Fashion-MNIST run to the integer reference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from ash_bench.baselines.m1_smoke_chip.plan_and_ref import reference_single_step_t2
from ash_bench.gates.gate1_func_prog import run_sim_phase
from ash_bench.gates.gate3_scaling_eval import _pack_episode_train_bytes
from ash_bench.tasks import pack_meta_header
from ash_bench.tasks.fashion_mnist import generate_t2_episode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {'passed': False, 'mode': 'baseline_integer_equivalence', 'seed': 1001,
              'classes': 10, 'dim': 256, 'train_steps': 32, 'train_samples': 16, 'test_samples': 16}
    try:
        ep = generate_t2_episode(seed=1001, n_train=16, n_test=16)
        weights = np.random.default_rng(888).integers(-8, 8, size=(10, 256), dtype=np.int8)
        expected = weights.copy()
        for i in range(32):
            expected = reference_single_step_t2(expected, ep.train_inputs[i % 16], int(ep.train_targets[i % 16]), 2)
        exe, fw = args.build/'obj_dir/Vash_chip_top', args.build/'firmware.bin'
        ok, stats, persisted, _ = run_sim_phase(exe, fw, pack_meta_header(0, 2, 16, 256, 10, (64, 1, 32, 2)),
                                               weights.tobytes(), _pack_episode_train_bytes(ep), 0, max_cycles=10_000_000)
        report['train_stats'] = stats
        actual = np.frombuffer(persisted[:2560], dtype=np.int8)
        report['weights_equal'] = bool(ok and actual.size == 2560 and np.array_equal(actual.reshape(10, 256), expected))
        if not report['weights_equal']:
            return 1
        ok, stats, _, raw = run_sim_phase(exe, fw, pack_meta_header(1, 2, 16, 256, 10, (64, 1, 0, 2)),
                                         persisted, ep.test_inputs.tobytes(), 1, preds_bytes=16, max_cycles=3_000_000)
        expected_preds = np.argmax(ep.test_inputs.astype(np.int32) @ expected.astype(np.int32).T, axis=1)
        report['infer_stats'] = stats
        report['predictions_equal'] = bool(ok and np.array_equal(np.frombuffer(raw, dtype=np.uint8), expected_preds))
        report['weights_sha256'] = hashlib.sha256(expected.tobytes()).hexdigest()
        report['passed'] = report['weights_equal'] and report['predictions_equal']
        return 0 if report['passed'] else 1
    finally:
        args.out.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
