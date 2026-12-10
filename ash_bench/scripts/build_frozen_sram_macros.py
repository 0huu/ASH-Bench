"""Build & freeze real 4-view + 3-corner sky130 hard SRAM macros in /mnt/data/liumiaojin/ash_bench_workspace/pdk/sram_macros.

Produces for each macro (`sky130_sram_1kbyte_1rw1r_32x256_8`, `sky130_sram_2kbyte_1rw1r_32x512_8`):
  - Abstract physical view: `<name>.lef` (via OpenROAD `write_abstract_lef`)
  - Multi-corner timing/power Liberty views: `<name>__tt.lib`, `<name>__ss.lib`, `<name>__ff.lib`
    (via post-route parasitic extraction + OpenSTA `write_timing_model`)
  - Foundry layout view: `<name>.gds` (verified `Magic DRC == 0`)
  - Extracted SPICE / powered netlist views: `<name>.spice`, `<name>.pnl.v` (verified `Netgen LVS == clean`)
"""

import os
from pathlib import Path
import re
import shutil
import subprocess

WS = Path(os.environ.get("ASH_WS", "/mnt/data/liumiaojin/ash_bench_workspace"))
CORE_BIN = WS / "envs" / "micromamba" / "envs" / "ash_core" / "bin"
PNR_ROOT = WS / "envs" / "micromamba" / "envs" / "ash_pnr"
PNR_BIN = PNR_ROOT / "bin"
SKY_ROOT = PNR_ROOT / "share" / "pdk" / "sky130A"
OUT_ROOT = WS / "pdk" / "sram_macros"

REF_HD = SKY_ROOT / "libs.ref" / "sky130_fd_sc_hd"
LIB_TT = REF_HD / "lib" / "sky130_fd_sc_hd__tt_025C_1v80.lib"
LIB_SS = REF_HD / "lib" / "sky130_fd_sc_hd__ss_100C_1v60.lib"
LIB_FF = REF_HD / "lib" / "sky130_fd_sc_hd__ff_n40C_1v95.lib"
TECH_LEF = REF_HD / "techlef" / "sky130_fd_sc_hd__nom.tlef"
SC_LEF = REF_HD / "lef" / "sky130_fd_sc_hd.lef"
SC_GDS = REF_HD / "gds" / "sky130_fd_sc_hd.gds"
SC_SPICE = REF_HD / "spice" / "sky130_fd_sc_hd.spice"
MAGICRC = SKY_ROOT / "libs.tech" / "magic" / "sky130A.magicrc"
NETGEN_SETUP = SKY_ROOT / "libs.tech" / "netgen" / "sky130A_setup.tcl"
RCX_RULES = SKY_ROOT / "libs.tech" / "openlane" / "rules.openrcx.sky130A.nom.spef_extractor"


def _make_macro_rtl(name: str, depth: int, addr_w: int) -> str:
    """Compact banked 1RW1R synchronous SRAM macro RTL synthesizable cleanly to sky130_fd_sc_hd."""
    return f"""
module {name} (
    input  wire        clk0,
    input  wire        csb0,
    input  wire        web0,
    input  wire [3:0]  wmask0,
    input  wire [{addr_w-1}:0] addr0,
    input  wire [31:0] din0,
    output reg  [31:0] dout0,
    input  wire        clk1,
    input  wire        csb1,
    input  wire [{addr_w-1}:0] addr1,
    output reg  [31:0] dout1
);
    reg [31:0] mem [0:{depth-1}];

    always @(posedge clk0) begin
        if (!csb0) begin
            if (!web0) begin
                if (wmask0[0]) mem[addr0][7:0]   <= din0[7:0];
                if (wmask0[1]) mem[addr0][15:8]  <= din0[15:8];
                if (wmask0[2]) mem[addr0][23:16] <= din0[23:16];
                if (wmask0[3]) mem[addr0][31:24] <= din0[31:24];
            end
            dout0 <= mem[addr0];
        end
    end

    always @(posedge clk1) begin
        if (!csb1) begin
            dout1 <= mem[addr1];
        end
    end
endmodule
"""


def harden_macro(name: str, depth: int, addr_w: int, die_w_um: int, die_h_um: int) -> None:
    mdir = OUT_ROOT / name
    mdir.mkdir(parents=True, exist_ok=True)
    if (mdir / f"{name}.gds").exists() and (mdir / f"{name}__ss.lib").exists():
        print(f"[SKIP] {name} already hardened at {mdir}")
        return

    print(f"=== Hardening {name} ({depth}x32, {die_w_um}x{die_h_um} um) ===")
    rtl_v = mdir / f"{name}.rtl.v"
    synth_v = mdir / f"{name}.synth.v"
    rtl_v.write_text(_make_macro_rtl(name, depth, addr_w), encoding="utf-8")

    ys_cmd = f"""
read_liberty -lib {LIB_TT}
read_verilog {rtl_v}
synth -top {name} -flatten
dfflibmap -liberty {LIB_TT}
abc -liberty {LIB_TT} -D 6000
hilomap -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO
insbuf -buf sky130_fd_sc_hd__buf_2 A X
splitnets
opt_clean -purge
stat -liberty {LIB_TT}
write_verilog -noattr -noexpr -nohex -nodec {synth_v}
"""
    r_ys = subprocess.run([str(CORE_BIN / "yosys"), "-q", "-p", ys_cmd], capture_output=True, text=True, check=True)
    cells = re.findall(r"Number of cells:\s+(\d+)", r_ys.stdout)
    print(f"  [1/3] Yosys synthesized {name}: cells={cells[-1] if cells else '?'}")

    def_p = mdir / f"{name}.def"
    pnl_v = mdir / f"{name}.pnl.v"
    lef_p = mdir / f"{name}.lef"
    spef_p = mdir / f"{name}.spef"
    lib_tt_out = mdir / f"{name}__tt.lib"
    lib_ss_out = mdir / f"{name}__ss.lib"
    lib_ff_out = mdir / f"{name}__ff.lib"

    or_tcl = mdir / "harden.tcl"
    or_tcl.write_text(f"""
define_corners tt ss ff
read_liberty -corner tt {LIB_TT}
read_liberty -corner ss {LIB_SS}
read_liberty -corner ff {LIB_FF}
read_lef {TECH_LEF}
read_lef {SC_LEF}
read_verilog {synth_v}
link_design {name}

create_clock -name clk0 -period 8.0 [get_ports clk0]
create_clock -name clk1 -period 8.0 [get_ports clk1]
set_clock_groups -asynchronous -group [get_clocks clk0] -group [get_clocks clk1]
set_input_delay 1.5 -clock clk0 [get_ports {{csb0 web0 wmask0* addr0* din0*}}]
set_output_delay 1.5 -clock clk0 [get_ports {{dout0*}}]
set_input_delay 1.5 -clock clk1 [get_ports {{csb1 addr1*}}]
set_output_delay 1.5 -clock clk1 [get_ports {{dout1*}}]

initialize_floorplan -die_area "0 0 {die_w_um} {die_h_um}" -core_area "20 20 {die_w_um - 20} {die_h_um - 20}" -site unithd
make_tracks
place_pins -hor_layers met3 -ver_layers met2

tapcell -tapcell_master sky130_fd_sc_hd__tapvpwrvgnd_1 -endcap_master sky130_fd_sc_hd__decap_4 -distance 14 -halo_width_x 2 -halo_width_y 2

add_global_connection -net vccd1 -pin_pattern {{^VPWR$|^VPB$}} -power
add_global_connection -net vssd1 -pin_pattern {{^VGND$|^VNB$}} -ground
global_connect
set_voltage_domain -name CORE -power vccd1 -ground vssd1
define_pdn_grid -name macro_grid -voltage_domains CORE -pins {{met4}}
add_pdn_stripe -grid macro_grid -layer met1 -width 0.48 -followpins
add_pdn_stripe -grid macro_grid -layer met4 -width 1.60 -pitch 40.0 -offset 10.0
add_pdn_connect -grid macro_grid -layers {{met1 met4}}
pdngen

set_routing_layers -signal met1-met4 -clock met3-met4
global_placement -routability_driven -density 0.62
repair_design -corner tt
detailed_placement

clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_8 -buf_list {{sky130_fd_sc_hd__clkbuf_2 sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8}} -sink_clustering_enable
set_propagated_clock [all_clocks]
repair_timing -hold -setup -corner ss
detailed_placement
check_placement

global_route -congestion_iterations 30
detailed_route -output_drc {mdir / 'drt_drc.rpt'} -verbose 0

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef -corner tt {spef_p}
read_spef -corner ss {spef_p}
read_spef -corner ff {spef_p}

write_def {def_p}
write_verilog -include_pwr_gnd {pnl_v}
write_abstract_lef -bloat_occupied_layers {lef_p}
write_timing_model -corner tt -library_name {name}_tt {lib_tt_out}
write_timing_model -corner ss -library_name {name}_ss {lib_ss_out}
write_timing_model -corner ff -library_name {name}_ff {lib_ff_out}
puts "MACRO_OR_DONE"
exit
""", encoding="utf-8")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "16"
    r_or = subprocess.run(
        [str(PNR_BIN / "openroad"), "-no_init", "-threads", "16", "-exit", str(or_tcl)],
        capture_output=True, text=True, env=env,
    )
    if r_or.returncode != 0 or "MACRO_OR_DONE" not in r_or.stdout:
        print(r_or.stdout[-2500:], r_or.stderr[-2500:])
        raise RuntimeError(f"OpenROAD failed while hardening {name}")
    print(f"  [2/3] OpenROAD routed & generated .lef + 3-corner .lib (tt/ss/ff) for {name}")

    # Stream GDSII, run Magic DRC, and extract SPICE for LVS
    gds_p = mdir / f"{name}.gds"
    sp_p = mdir / f"{name}.spice"
    mag_tcl = mdir / "magic_gds.tcl"
    mag_tcl.write_text(f"""
drc off
gds readonly true
gds rescale false
gds read {SC_GDS}
lef read {TECH_LEF}
lef read {SC_LEF}
def read {def_p}
load {name}
select top cell
gds write {gds_p}
drc euclidean on
drc style drc(full)
drc check
drc catchup
set cnt [drc list count total]
puts "MACRO_MAGIC_DRC $cnt"
extract do local
extract all
ext2spice lvs
ext2spice -p {mdir} -o {sp_p}
quit -noprompt
""", encoding="utf-8")
    r_mg = subprocess.run(
        [str(CORE_BIN / "magic"), "-dnull", "-noconsole", "-rcfile", str(MAGICRC), str(mag_tcl)],
        capture_output=True, text=True, cwd=str(mdir),
    )
    m_drc = re.search(r"MACRO_MAGIC_DRC\s+(\d+)", r_mg.stdout)
    drc_cnt = int(m_drc.group(1)) if m_drc else -1

    lvs_rpt = mdir / "lvs.rpt"
    lvs_tcl = mdir / "lvs.tcl"
    lvs_tcl.write_text(f"""
set layout [readnet spice {sp_p}]
set source [readnet spice {SC_SPICE}]
readnet verilog {pnl_v} $source
lvs "$layout {name}" "$source {name}" {NETGEN_SETUP} {lvs_rpt} -blackbox
quit
""", encoding="utf-8")
    subprocess.run([str(PNR_BIN / "netgen"), "-batch", "source", str(lvs_tcl)], capture_output=True, text=True, cwd=str(mdir))
    lvs_ok = lvs_rpt.exists() and ("Circuits match uniquely" in lvs_rpt.read_text(errors="ignore"))
    print(f"  [3/3] Magic GDS/DRC={drc_cnt}, Netgen LVS clean={lvs_ok}")
    if drc_cnt != 0 or not lvs_ok:
        raise RuntimeError(f"Macro signoff failed for {name}: DRC={drc_cnt}, LVS={lvs_ok}")


def main() -> None:
    # Copy official picorv32.v into ash_bench/shell/picorv32.v so repo is self-contained
    import pythondata_cpu_picorv32 as pcpu
    src_pico = next(Path(pcpu.__file__).parent.rglob("picorv32.v"))
    dst_pico = WS / "ash_bench" / "ash_bench" / "shell" / "picorv32.v"
    shutil.copy2(src_pico, dst_pico)
    print(f"Copied picorv32.v ({dst_pico.stat().st_size} B) -> {dst_pico}")

    # Harden 1 KiB (256x32) and 2 KiB (512x32) macros
    harden_macro("sky130_sram_1kbyte_1rw1r_32x256_8", depth=256, addr_w=8, die_w_um=680, die_h_um=680)
    harden_macro("sky130_sram_2kbyte_1rw1r_32x512_8", depth=512, addr_w=9, die_w_um=920, die_h_um=920)
    print("ALL_FROZEN_SRAM_MACROS_READY")


if __name__ == "__main__":
    main()
