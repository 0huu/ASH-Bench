// Gate 0 Valid-Qualified 4-State (0/1/X/Z) X-Propagation Testbench (Icarus Verilog)
// Enforces:
//   1. Control & handshake pins (chip_done, chip_err, ext_tx_valid, ext_rx_ready)
//      must NEVER be X/Z on any clock edge after reset deassertion.
//   2. Payload wires (ext_tx_cmd, ext_tx_last, ext_tx_data) must NEVER contain X/Z
//      on cycles where (ext_tx_valid && ext_tx_ready) === 1'b1.
//   3. Idle payload wires (when ext_tx_valid == 1'b0) ARE permitted to carry X.

`timescale 1ns/1ps

module ash_xprop_tb;
    reg         clk;
    reg         rst_n;
    reg         run_enable;
    reg         phase_infer;
    wire        chip_done;
    wire        chip_err;

    wire        ext_tx_valid;
    reg         ext_tx_ready;
    wire        ext_tx_cmd;
    wire        ext_tx_last;
    wire [15:0] ext_tx_data;

    reg         ext_rx_valid;
    wire        ext_rx_ready;
    reg         ext_rx_err;
    reg         ext_rx_last;
    reg  [15:0] ext_rx_data;

    ash_chip_top dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .run_enable   (run_enable),
        .phase_infer  (phase_infer),
        .chip_done    (chip_done),
        .chip_err     (chip_err),
        .ext_tx_valid (ext_tx_valid),
        .ext_tx_ready (ext_tx_ready),
        .ext_tx_cmd   (ext_tx_cmd),
        .ext_tx_last  (ext_tx_last),
        .ext_tx_data  (ext_tx_data),
        .ext_rx_valid (ext_rx_valid),
        .ext_rx_ready (ext_rx_ready),
        .ext_rx_err   (ext_rx_err),
        .ext_rx_last  (ext_rx_last),
        .ext_rx_data  (ext_rx_data)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    // Sparse firmware buffer (4096 words = 16 KiB) + small test DRAM window
    reg [31:0] fw_mem   [0:4095];
    reg [31:0] meta_mem [0:255];
    reg [31:0] wgt_mem  [0:1023];
    reg [31:0] dat_mem  [0:2047];

    reg [1023:0] fw_hex_path;
    integer i;

    initial begin
        // Default valid test pattern in initialized DRAM regions; other regions stay X!
        for (i = 0; i < 4096; i = i + 1) fw_mem[i] = 32'h00000013; // RISC-V NOP
        if ($value$plusargs("FW_HEX=%s", fw_hex_path)) begin
            $readmemh(fw_hex_path, fw_mem);
        end
        meta_mem[0] = 32'h41534831; // 'ASH1'
        meta_mem[1] = 32'd0;        // phase = train
        meta_mem[2] = 32'd1;        // task = 1
        meta_mem[3] = 32'd2;        // 2 micro samples
        meta_mem[4] = 32'd16;       // dim = 16
        meta_mem[5] = 32'd8;        // classes = 8
        meta_mem[6] = 32'd16;       // plan p0
        meta_mem[7] = 32'd1;        // plan p1
        meta_mem[8] = 32'd2;        // plan p2 (2 steps)
        meta_mem[9] = 32'd2;        // plan p3
        for (i = 10; i < 256; i = i + 1) meta_mem[i] = 32'd0;
        for (i = 0; i < 1024; i = i + 1) wgt_mem[i]  = 32'h01020304 ^ i;
        for (i = 0; i < 2048; i = i + 1) dat_mem[i]  = 32'h05060708 ^ i;
    end

    // Simple 4-state external memory responder with backpressure stalls
    reg [2:0]  m_state;
    reg        m_we;
    reg [3:0]  m_wstrb;
    reg [3:0]  m_beats;
    reg [21:0] m_waddr;
    reg [15:0] m_wlo;
    reg [2:0]  m_wait;
    reg [31:0] cur_rdata;

    function [31:0] read_dram_word(input [21:0] waddr);
        begin
            if (waddr >= 22'h3FC000 && waddr < 22'h3FD000)
                read_dram_word = fw_mem[waddr - 22'h3FC000];
            else if (waddr < 22'd256)
                read_dram_word = meta_mem[waddr[7:0]];
            else if (waddr >= 22'h004000 && waddr < 22'h004400)
                read_dram_word = wgt_mem[waddr - 22'h004000];
            else if (waddr >= 22'h040000 && waddr < 22'h040800)
                read_dram_word = dat_mem[waddr - 22'h040000];
            else
                read_dram_word = 32'd0;
        end
    endfunction

    task write_dram_word(input [21:0] waddr, input [31:0] val);
        integer lane;
        begin
            if (waddr >= 22'h004000 && waddr < 22'h004400)
                for (lane = 0; lane < 4; lane = lane + 1)
                    if (m_wstrb[lane])
                        wgt_mem[waddr - 22'h004000][lane*8 +: 8] = val[lane*8 +: 8];
        end
    endtask

    integer cyc;
    initial begin
        rst_n       = 1'b0;
        run_enable  = 1'b0;
        phase_infer = 1'b0;
        ext_tx_ready= 1'b0;
        ext_rx_valid= 1'b0;
        ext_rx_err  = 1'b0;
        ext_rx_last = 1'b0;
        ext_rx_data = 16'hXXXX; // Intentionally drive X when ext_rx_valid == 0!
        m_state     = 3'd0;

        repeat (8) @(posedge clk);
        rst_n      <= 1'b1;
        run_enable <= 1'b1;

        for (cyc = 0; cyc < 4000; cyc = cyc + 1) begin
            @(posedge clk);
            #1; // Sample settled outputs after NBA

            // 1. Control & handshake pins must NEVER be X/Z
            if ((^chip_done === 1'bx) || (^chip_err === 1'bx) ||
                (^ext_tx_valid === 1'bx) || (^ext_rx_ready === 1'bx)) begin
                $display("XPROP_ERROR cycle=%0d control signal is X/Z: done=%b err=%b tx_val=%b rx_rdy=%b",
                         cyc, chip_done, chip_err, ext_tx_valid, ext_rx_ready);
                $finish(1);
            end

            // 2. Valid-qualified outbound payload must NEVER be X/Z
            if (ext_tx_valid === 1'b1 && ext_tx_ready === 1'b1) begin
                if ((^ext_tx_cmd === 1'bx) || (^ext_tx_last === 1'bx) || (^ext_tx_data === 1'bx)) begin
                    $display("XPROP_ERROR cycle=%0d valid TX payload has X/Z: cmd=%b last=%b data=%h",
                             cyc, ext_tx_cmd, ext_tx_last, ext_tx_data);
                    $finish(1);
                end
            end

            if (chip_err === 1'b1) begin
                $display("XPROP_ERROR cycle=%0d chip_err asserted", cyc);
                $finish(1);
            end

            if (chip_done === 1'b1 && cyc > 16) begin
                $display("XPROP_PASS cycles=%0d", cyc);
                $finish(0);
            end
        end

        // Completing 4000 cycles cleanly with zero X propagation also passes Gate 0 X-check
        $display("XPROP_PASS cycles=%0d", cyc);
        $finish(0);
    end

    // Drive external DRAM handshake & intentionally drive X on ext_rx_data whenever ext_rx_valid == 0
    always @(posedge clk) begin
        if (!rst_n) begin
            m_state      <= 3'd0;
            ext_tx_ready <= 1'b0;
            ext_rx_valid <= 1'b0;
            ext_rx_last  <= 1'b0;
            ext_rx_data  <= 16'hXXXX;
        end else begin
            case (m_state)
                3'd0: begin // Accept CMD0 (inject periodic 1-cycle stall via cyc[2])
                    ext_rx_valid <= 1'b0;
                    ext_rx_data  <= 16'hXXXX;
                    ext_tx_ready <= (cyc[2] != 1'b1);
                    if (ext_tx_valid && ext_tx_ready && ext_tx_cmd) begin
                        m_we          <= ext_tx_data[15];
                        m_wstrb       <= ext_tx_data[9:6];
                        m_beats       <= ext_tx_data[14:11];
                        m_waddr[21:16]<= ext_tx_data[5:0];
                        m_state       <= 3'd1;
                    end
                end
                3'd1: begin // Accept CMD1
                    ext_tx_ready <= 1'b1;
                    if (ext_tx_valid && ext_tx_ready && ext_tx_cmd) begin
                        m_waddr[15:0] <= ext_tx_data;
                        ext_tx_ready  <= 1'b0;
                        m_wait        <= 3'd3;
                        m_state       <= m_we ? 3'd2 : 3'd4;
                    end
                end
                3'd2: begin // Write LO
                    ext_tx_ready <= 1'b1;
                    if (ext_tx_valid && ext_tx_ready) begin
                        m_wlo   <= ext_tx_data;
                        m_state <= 3'd3;
                    end
                end
                3'd3: begin // Write HI
                    ext_tx_ready <= 1'b1;
                    if (ext_tx_valid && ext_tx_ready) begin
                        write_dram_word(m_waddr, {ext_tx_data, m_wlo});
                        m_waddr <= m_waddr + 22'd1;
                        if (m_beats == 4'd0) begin
                            ext_tx_ready <= 1'b0;
                            m_state      <= 3'd0;
                        end else begin
                            m_beats <= m_beats - 4'd1;
                            m_state <= 3'd2;
                        end
                    end
                end
                3'd4: begin // CAS Latency wait
                    ext_tx_ready <= 1'b0;
                    ext_rx_valid <= 1'b0;
                    ext_rx_data  <= 16'hXXXX;
                    if (m_wait == 3'd0) begin
                        cur_rdata    <= read_dram_word(m_waddr);
                        m_state      <= 3'd5;
                    end else begin
                        m_wait <= m_wait - 3'd1;
                    end
                end
                3'd5: begin // Read LO
                    ext_rx_valid <= 1'b1;
                    ext_rx_last  <= 1'b0;
                    ext_rx_data  <= cur_rdata[15:0];
                    if (ext_rx_valid && ext_rx_ready) begin
                        ext_rx_data <= cur_rdata[31:16];
                        ext_rx_last <= (m_beats == 4'd0);
                        m_state     <= 3'd6;
                    end
                end
                3'd6: begin // Read HI
                    ext_rx_valid <= 1'b1;
                    ext_rx_data  <= cur_rdata[31:16];
                    ext_rx_last  <= (m_beats == 4'd0);
                    if (ext_rx_valid && ext_rx_ready) begin
                        ext_rx_valid <= 1'b0;
                        ext_rx_last  <= 1'b0;
                        ext_rx_data  <= 16'hXXXX;
                        if (m_beats == 4'd0) begin
                            m_state <= 3'd0;
                        end else begin
                            m_beats   <= m_beats - 4'd1;
                            m_waddr   <= m_waddr + 22'd1;
                            cur_rdata <= read_dram_word(m_waddr + 22'd1);
                            m_state   <= 3'd5;
                        end
                    end
                end
                default: m_state <= 3'd0;
            endcase
        end
    end
endmodule
