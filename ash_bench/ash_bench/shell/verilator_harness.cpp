// High-speed C++17 Verilator Harness for ASH-Bench (Gate 1 & Gate 3)
// Features:
//   - Physical-nanosecond anchored 32-bit Burst DRAM (n_cas, n_row_miss, n_beat, tREFI refresh stalls)
//   - Exact DRAM row-activation, read-beat, and write-beat energy ledger counters
//   - Cold-restart isolation: fresh Vash_chip_top instance per phase, persisting ONLY DRAM[W_BASE:W_END]
//   - Optional multi-window VCD toggle sampling for OpenSTA gate-level dynamic power estimation

#include "Vash_chip_top.h"
#include "verilated.h"
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static constexpr size_t DRAM_WORDS      = 4 * 1024 * 1024; // 16 MiB = 4M x 32-bit words
static constexpr size_t FW_WORD_OFFSET  = 0x3FC000;        // Top 64 KiB reserved for firmware ROM image
static constexpr size_t WGT_WORD_OFFSET = 0x004000;        // 0x2001_0000 byte offset -> word 0x004000
static constexpr size_t WGT_WORD_COUNT  = 0x010000;        // 256 KiB = 64K words
static constexpr size_t PRED_WORD_OFFSET= 0x200000;        // 0x2080_0000 byte offset -> word 0x200000

struct SimConfig {
    std::string fw_bin;
    std::string meta_bin;
    std::string weights_in;
    std::string weights_out;
    std::string data_bin;
    std::string preds_out;
    size_t      preds_bytes = 0;
    int         phase_infer = 0;
    int         n_cas       = 8;
    int         n_row_miss  = 16;
    int         n_beat      = 1;
    int         n_refi      = 780;  // Periodic refresh interval in core cycles (ceil(7800ns / T_clk))
    uint64_t    max_cycles  = 50000000ULL;
    std::string vcd_path;
    uint64_t    vcd_win_len = 2000;
};

static bool load_file_into_words(const std::string& path, std::vector<uint32_t>& dram, size_t word_offset, size_t max_bytes) {
    if (path.empty()) return true;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz < 0 || static_cast<size_t>(sz) > max_bytes) return false;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz), 0);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
    for (size_t b = 0; b < buf.size(); ++b) {
        size_t w = word_offset + (b >> 2);
        size_t shift = (b & 3) * 8;
        if (b % 4 == 0) dram[w] = 0;
        dram[w] |= (static_cast<uint32_t>(buf[b]) << shift);
    }
    return true;
}

static bool save_words_to_file(const std::string& path, const std::vector<uint32_t>& dram, size_t word_offset, size_t num_bytes) {
    if (path.empty() || num_bytes == 0) return true;
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    std::vector<uint8_t> buf(num_bytes, 0);
    for (size_t b = 0; b < num_bytes; ++b) {
        size_t w = word_offset + (b >> 2);
        size_t shift = (b & 3) * 8;
        buf[b] = static_cast<uint8_t>((dram[w] >> shift) & 0xFFu);
    }
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return static_cast<bool>(ofs);
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    SimConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--fw-bin") cfg.fw_bin = next();
        else if (a == "--meta-bin") cfg.meta_bin = next();
        else if (a == "--weights-in") cfg.weights_in = next();
        else if (a == "--weights-out") cfg.weights_out = next();
        else if (a == "--data-bin") cfg.data_bin = next();
        else if (a == "--preds-out") cfg.preds_out = next();
        else if (a == "--preds-bytes") cfg.preds_bytes = std::stoull(next());
        else if (a == "--phase") cfg.phase_infer = std::stoi(next());
        else if (a == "--n-cas") cfg.n_cas = std::max(1, std::stoi(next()));
        else if (a == "--n-row-miss") cfg.n_row_miss = std::max(1, std::stoi(next()));
        else if (a == "--n-beat") cfg.n_beat = std::max(1, std::stoi(next()));
        else if (a == "--n-refi") cfg.n_refi = std::max(64, std::stoi(next()));
        else if (a == "--max-cycles") cfg.max_cycles = std::stoull(next());
        else if (a == "--vcd-out") cfg.vcd_path = next();
        else if (a == "--vcd-win") cfg.vcd_win_len = std::stoull(next());
    }

    std::vector<uint32_t> dram(DRAM_WORDS, 0u);
    if (!load_file_into_words(cfg.fw_bin, dram, FW_WORD_OFFSET, 16 * 1024)) {
        std::cerr << "Failed to load fw_bin\n";
        return 2;
    }
    if (!load_file_into_words(cfg.meta_bin, dram, 0x000000, 64 * 1024)) {
        std::cerr << "Failed to load meta_bin\n";
        return 2;
    }
    if (!load_file_into_words(cfg.weights_in, dram, WGT_WORD_OFFSET, WGT_WORD_COUNT * 4)) {
        std::cerr << "Failed to load weights_in\n";
        return 2;
    }
    if (!load_file_into_words(cfg.data_bin, dram, 0x040000, 7 * 1024 * 1024)) {
        std::cerr << "Failed to load data_bin\n";
        return 2;
    }

    auto* dut = new Vash_chip_top;
#if VM_TRACE
    VerilatedVcdC* tfp = nullptr;
    if (!cfg.vcd_path.empty()) {
        Verilated::traceEverOn(true);
        tfp = new VerilatedVcdC;
        dut->trace(tfp, 99);
        tfp->open(cfg.vcd_path.c_str());
    }
#endif

    // Reset sequence (8 cycles)
    dut->clk = 0;
    dut->rst_n = 0;
    dut->run_enable = 0;
    dut->phase_infer = cfg.phase_infer ? 1 : 0;
    dut->ext_tx_ready = 0;
    dut->ext_rx_valid = 0;
    dut->ext_rx_err = 0;
    dut->ext_rx_last = 0;
    dut->ext_rx_data = 0;

    uint64_t sim_time = 0;
    auto tick_reset = [&]() {
        dut->clk = 0; dut->eval(); sim_time++;
        dut->clk = 1; dut->eval(); sim_time++;
    };
    for (int r = 0; r < 8; ++r) tick_reset();

    dut->rst_n = 1;
    dut->run_enable = 1;

    // Off-chip DRAM controller state machine (1 KiB row = 256 words => row_id = waddr >> 8)
    enum DramState { D_IDLE = 0, D_CMD1, D_WAIT, D_WR_LO, D_WR_HI, D_RD_LO, D_RD_HI, D_BEAT_GAP };
    DramState d_state = D_IDLE;
    bool      d_we = false;
    uint8_t   d_wstrb = 0xF;
    int       d_beats_rem = 0;
    uint32_t  d_waddr = 0;
    uint16_t  d_wlo = 0;
    int       d_timer = 0;
    int32_t   open_row = -1;
    int       refresh_stall = 0;

    uint64_t dram_row_acts   = 0;
    uint64_t dram_read_beats = 0;
    uint64_t dram_write_beats= 0;
    uint64_t total_cycles    = 0;

    while (total_cycles < cfg.max_cycles) {
        // Periodic DRAM refresh backpressure (models tREFI in physical ns)
        if (total_cycles > 0 && (total_cycles % static_cast<uint64_t>(cfg.n_refi) == 0) && d_state == D_IDLE) {
            refresh_stall = cfg.n_row_miss;
            open_row = -1; // Refresh closes active row!
            dram_row_acts++;
        }

        // Combinational DRAM ready/valid outputs prior to posedge clk
        dut->ext_tx_ready = 0;
        dut->ext_rx_valid = 0;
        dut->ext_rx_last  = 0;
        dut->ext_rx_err   = 0;

        if (refresh_stall > 0) {
            // Stalled for refresh
        } else {
            switch (d_state) {
                case D_IDLE:
                    dut->ext_tx_ready = 1;
                    break;
                case D_CMD1:
                    dut->ext_tx_ready = 1;
                    break;
                case D_WR_LO:
                case D_WR_HI:
                    dut->ext_tx_ready = 1;
                    break;
                case D_RD_LO:
                    dut->ext_rx_valid = 1;
                    dut->ext_rx_last  = 0;
                    dut->ext_rx_data  = static_cast<uint16_t>(dram[d_waddr & (DRAM_WORDS - 1)] & 0xFFFFu);
                    break;
                case D_RD_HI:
                    dut->ext_rx_valid = 1;
                    dut->ext_rx_last  = (d_beats_rem == 0) ? 1 : 0;
                    dut->ext_rx_data  = static_cast<uint16_t>((dram[d_waddr & (DRAM_WORDS - 1)] >> 16) & 0xFFFFu);
                    break;
                default:
                    break;
            }
        }

        dut->clk = 0;
        dut->eval();
#if VM_TRACE
        // Sample 3 evenly spaced windows (early, mid, late) without bloating disk
        bool dump_vcd = tfp && (
            (total_cycles >= 64 && total_cycles < 64 + cfg.vcd_win_len) ||
            (total_cycles >= 8192 && total_cycles < 8192 + cfg.vcd_win_len) ||
            (total_cycles >= 32768 && total_cycles < 32768 + cfg.vcd_win_len)
        );
        if (dump_vcd) tfp->dump(sim_time);
#endif
        sim_time++;

        // Capture DUT signals right before posedge clk
        const bool tx_fire = (dut->ext_tx_valid && dut->ext_tx_ready);
        const bool tx_cmd  = dut->ext_tx_cmd;
        const uint16_t tx_d= dut->ext_tx_data;
        const bool rx_fire = (dut->ext_rx_valid && dut->ext_rx_ready);

        dut->clk = 1;
        dut->eval();
#if VM_TRACE
        if (dump_vcd) tfp->dump(sim_time);
#endif
        sim_time++;
        total_cycles++;

        // Advance DRAM state machine on posedge clk
        if (refresh_stall > 0) {
            refresh_stall--;
        } else {
            switch (d_state) {
                case D_IDLE:
                    if (tx_fire && tx_cmd) {
                        d_we        = ((tx_d >> 15) & 1u) != 0;
                        d_beats_rem = (tx_d >> 11) & 0xFu;
                        d_wstrb = (tx_d >> 6) & 0xFu;
                        d_waddr     = (static_cast<uint32_t>(tx_d & 0x3Fu) << 16);
                        d_state     = D_CMD1;
                    }
                    break;
                case D_CMD1:
                    if (tx_fire && tx_cmd) {
                        d_waddr |= static_cast<uint32_t>(tx_d);
                        int32_t target_row = static_cast<int32_t>(d_waddr >> 8);
                        int lat = cfg.n_cas;
                        if (open_row != target_row) {
                            lat += cfg.n_row_miss;
                            open_row = target_row;
                            dram_row_acts++;
                        }
                        d_timer = lat - 1;
                        d_state = (d_timer > 0) ? D_WAIT : (d_we ? D_WR_LO : D_RD_LO);
                    }
                    break;
                case D_WAIT:
                    if (d_timer <= 1) {
                        d_state = d_we ? D_WR_LO : D_RD_LO;
                    } else {
                        d_timer--;
                    }
                    break;
                case D_WR_LO:
                    if (tx_fire) {
                        d_wlo   = tx_d;
                        d_state = D_WR_HI;
                    }
                    break;
                case D_WR_HI:
                    if (tx_fire) {
                        uint32_t full_w = (static_cast<uint32_t>(tx_d) << 16) | d_wlo;
                        size_t idx = d_waddr & (DRAM_WORDS - 1);
                        // Protect read-only firmware & metadata apertures from accidental corruption
                        if (idx >= WGT_WORD_OFFSET && idx < FW_WORD_OFFSET) {
                            // PicoRV32 replicates SB/SH data across lanes: retain disabled bytes.
                            uint32_t mask = 0;
                            for (int lane = 0; lane < 4; ++lane)
                                if (d_wstrb & (1u << lane)) mask |= 0xFFu << (8 * lane);
                            dram[idx] = (dram[idx] & ~mask) | (full_w & mask);
                        }
                        dram_write_beats++;
                        if (d_beats_rem == 0) {
                            d_state = D_IDLE;
                        } else {
                            d_beats_rem--;
                            d_waddr++;
                            int32_t next_row = static_cast<int32_t>(d_waddr >> 8);
                            if (next_row != open_row) {
                                open_row = next_row;
                                dram_row_acts++;
                                d_timer = cfg.n_row_miss;
                                d_state = D_WAIT;
                            } else if (cfg.n_beat > 1) {
                                d_timer = cfg.n_beat - 1;
                                d_state = D_BEAT_GAP;
                            } else {
                                d_state = D_WR_LO;
                            }
                        }
                    }
                    break;
                case D_RD_LO:
                    if (rx_fire) {
                        d_state = D_RD_HI;
                    }
                    break;
                case D_RD_HI:
                    if (rx_fire) {
                        dram_read_beats++;
                        if (d_beats_rem == 0) {
                            d_state = D_IDLE;
                        } else {
                            d_beats_rem--;
                            d_waddr++;
                            int32_t next_row = static_cast<int32_t>(d_waddr >> 8);
                            if (next_row != open_row) {
                                open_row = next_row;
                                dram_row_acts++;
                                d_timer = cfg.n_row_miss;
                                d_state = D_WAIT;
                            } else if (cfg.n_beat > 1) {
                                d_timer = cfg.n_beat - 1;
                                d_state = D_BEAT_GAP;
                            } else {
                                d_state = D_RD_LO;
                            }
                        }
                    }
                    break;
                case D_BEAT_GAP:
                    if (d_timer <= 1) {
                        d_state = d_we ? D_WR_LO : D_RD_LO;
                    } else {
                        d_timer--;
                    }
                    break;
            }
        }

        if (dut->chip_err) break;
        if (dut->chip_done) break;
    }

    const bool ok_done = (dut->chip_done != 0) && (dut->chip_err == 0);
    const bool hit_err = (dut->chip_err != 0);

    if (!cfg.weights_out.empty()) {
        save_words_to_file(cfg.weights_out, dram, WGT_WORD_OFFSET, WGT_WORD_COUNT * 4);
    }
    if (!cfg.preds_out.empty() && cfg.preds_bytes > 0) {
        save_words_to_file(cfg.preds_out, dram, PRED_WORD_OFFSET, cfg.preds_bytes);
    }

#if VM_TRACE
    if (tfp) {
        tfp->close();
        delete tfp;
    }
#endif
    delete dut;

    std::printf(
        "{\"done\":%s,\"err\":%s,\"timeout\":%s,\"cycles\":%llu,"
        "\"dram_row_acts\":%llu,\"dram_read_beats\":%llu,\"dram_write_beats\":%llu}\n",
        ok_done ? "true" : "false",
        hit_err ? "true" : "false",
        (!ok_done && !hit_err) ? "true" : "false",
        static_cast<unsigned long long>(total_cycles),
        static_cast<unsigned long long>(dram_row_acts),
        static_cast<unsigned long long>(dram_read_beats),
        static_cast<unsigned long long>(dram_write_beats)
    );
    return ok_done ? 0 : 1;
}
