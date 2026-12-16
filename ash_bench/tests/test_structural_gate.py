"""Run with ash_core Python on Linux; uses real Yosys, not mocked output."""
from pathlib import Path
import tempfile
import unittest
from ash_bench.gates.gate0_lint_xprop import run_yosys_structural_check

class StructuralGateTest(unittest.TestCase):
    def check(self, rtl):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'fixture.v'
            p.write_text(rtl)
            return run_yosys_structural_check([p], top_module='fixture')

    def test_flip_flop_passes(self):
        self.assertTrue(self.check('module fixture(input clk,d,output reg q); always @(posedge clk) q<=d; endmodule')[0])

    def test_latch_rejected(self):
        result = self.check('module fixture(input en,d,output reg q); always @* if(en) q=d; endmodule')
        self.assertFalse(result[0])
        self.assertGreater(result[1], 0)

    def test_comb_loop_rejected(self):
        self.assertFalse(self.check('module fixture(input a,b,output x,y); assign x=y&a; assign y=x|b; endmodule')[0])

    def test_multiple_drivers_rejected(self):
        self.assertFalse(self.check('module fixture(input a,b,output q); assign q=a; assign q=b; endmodule')[0])

if __name__ == '__main__':
    unittest.main()
