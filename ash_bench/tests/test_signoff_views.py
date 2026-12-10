"""Missing corners must never silently use TT for multi-corner signoff."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from ash_bench.gates.gate2_tapeout_pnr import validate_signoff_views, parse_global_route_overflow

class SignoffViewsTest(unittest.TestCase):
    def test_route_overflow_ignores_placement_and_preserves_congestion(self):
        self.assertIsNone(parse_global_route_overflow('[NesterovSolve] Iter: 20 overflow: 0.42'))
        row = 'Total 3614130 159044 4.40% 0 / 0 / 0'
        self.assertEqual(parse_global_route_overflow(row), 0)
        self.assertEqual(parse_global_route_overflow(row + '\nTotal 3614130 159044 4.40% 2 / 3 / 17'), 17)
        self.assertEqual(parse_global_route_overflow('Total overflow: 23'), 23)

    def test_mismatched_sram_pvt_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            views={}
            for corner, voltage, temp in [('tt',1.8,25),('ss',1.6,100),('ff',1.95,-40)]:
                path=root/(corner+'.lib')
                path.write_text(f'nom_voltage : {voltage}; nom_temperature : {temp};')
                views[corner]=path
            fields={k:views['tt'] for k in ('tech_lef','sc_lef','sc_gds','sc_spice','magicrc','netgen_setup','rcx_rules')}
            fields.update({'lib_'+k:v for k,v in views.items()})
            fields.update({'sram_libs_'+k:{'macro':v} for k,v in views.items()})
            fields.update({k:{'macro':views['tt']} for k in ('sram_lefs','sram_gdss','sram_spices')})
            pdk=SimpleNamespace(**fields)
            self.assertEqual(validate_signoff_views(pdk,{'macro'}), [])
            wrong=root/'SS_1p8V_25C.lib';wrong.write_text(views['tt'].read_text())
            pdk.sram_libs_ss['macro']=wrong
            self.assertTrue(any('does not match' in e for e in validate_signoff_views(pdk,{'macro'})))
            pdk.sram_libs_ss['macro']=views['ss']
            (root/'macro.log').write_text('Characterization is disabled (using analytical delay models)')
            self.assertTrue(any('analytical' in e for e in validate_signoff_views(pdk,{'macro'})))

    def test_missing_and_reused_corners_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            view=Path(td)/'tt.lib';view.write_text('fixture')
            fields={k:view for k in ('lib_tt','lib_ss','lib_ff','tech_lef','sc_lef','sc_gds','sc_spice','magicrc','netgen_setup','rcx_rules')}
            fields.update({k:{'macro':view} for k in ('sram_libs_tt','sram_libs_ss','sram_libs_ff','sram_lefs','sram_gdss','sram_spices')})
            pdk=SimpleNamespace(**fields)
            self.assertTrue(any('distinct' in e for e in validate_signoff_views(pdk,{'macro'})))
            pdk.sram_libs_ss={};pdk.sram_libs_ff={}
            errors=validate_signoff_views(pdk,{'macro'})
            self.assertTrue(any('sram_libs_ss' in e for e in errors))
            self.assertTrue(any('sram_libs_ff' in e for e in errors))
            # TT-only diagnostics are allowed, but cannot enable full signoff.
            self.assertEqual(validate_signoff_views(pdk,{'macro'},fast_precheck=True), [])
            pdk.sram_libs_tt={}
            self.assertTrue(validate_signoff_views(pdk,{'macro'},fast_precheck=True))

if __name__=='__main__':unittest.main()
