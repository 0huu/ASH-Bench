"""A nominal power estimate must never qualify a formal benchmark score."""
from pathlib import Path
from contextlib import redirect_stdout
import importlib.util
import io
import json
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from ash_bench.gates.gate3_scaling_eval import evaluate_gate3_scaling
from ash_bench.gates.gate2_tapeout_pnr import Gate2Result


class EnergyGuardTests(unittest.TestCase):
    def test_unvalidated_energy_stops_before_simulation(self):
        result = evaluate_gate3_scaling(
            Path('/nonexistent/simulator'), Path('/nonexistent/firmware'),
            't2_cluttered_vision', None, {}, 4.0, 12.0, 0.0, 0.0, 3,
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.scaling_auc, 0.0)
        self.assertFalse(result.budget_points)
        self.assertIn('unvalidated', result.errors[0])

    def test_runner_does_not_publish_score_after_energy_rejection(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/run_benchmark.py'
        spec = importlib.util.spec_from_file_location('benchmark_runner_test', script)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out/'functional').mkdir()
            (out/'functional/smoke.json').write_text('{"passed": true}')
            physical = Gate2Result(passed=True, die_area_mm2=4.0, signoff_clock_ns=12.0)
            args = ['run_benchmark.py', '--out', td, '--base-silicon', '10', '--base-energy', '1']
            with patch('sys.argv', args), patch.object(runner.subprocess, 'run', return_value=SimpleNamespace(returncode=0)), \
                 patch.object(runner, 'evaluate_gate2', return_value=physical), redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(), 1)
            report = json.loads((out/'benchmark.json').read_text())
            self.assertFalse(report['passed'])
            self.assertIsNone(report['score'])
            self.assertIn('unvalidated', report['gate3']['errors'][0])
