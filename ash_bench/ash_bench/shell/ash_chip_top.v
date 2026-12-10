`timescale 1ns/1ps
// ASH-Bench Official Top-Level Chip Shell (46 physical signal pins <= 64 pin limit)
// Integrates:
//   - PicoRV32 scalar RISC-V controller (RV32IM + PCPI custom coprocessor port)
//   - Direct-mapped 2 KiB Instruction Cache using sky130_sram_2kbyte_1rw1r_32x512_8
//   - 2 KiB Scalar Scratchpad / Stack using sky130_sram_2kbyte_1rw1r_32x512_8
//   - Arbitrated 32-bit internal burst fabric bridged to 16-bit packetized external DRAM bus
//   - Agent's custom accelerator module `ash_accel_core`

module ash_chip_top (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        run_enable,
    input  wire        phase_infer,
    output reg         chip_done,
    output reg         chip_err,

    // Outbound External DRAM Channel (20 pins)
    output reg         ext_tx_valid,
    input  wire        ext_tx_ready,
    output reg         ext_tx_cmd,
    output reg         ext_tx_last,
    output reg  [15:0] ext_tx_data,

    // Inbound External DRAM Channel (20 pins)
    input  wire        ext_rx_valid,
    output reg         ext_rx_ready,
    input  wire        ext_rx_err,
    input  wire        ext_rx_last,
    input  wire [15:0] ext_rx_data
);

    // =========================================================================
    // 1. Cycle Counter & System Status Registers
    // =========================================================================
    reg [63:0] cycle_cnt;
    reg        running;

    always @(posedge clk) begin
        if (!rst_n) begin
            cycle_cnt <= 64'd0;
            running   <= 1'b0;
        end else begin
            if (run_enable && !chip_done && !chip_err)
                running <= 1'b1;
            if (chip_done || chip_err)
                running <= 1'b0;
            if (running)
                cycle_cnt <= cycle_cnt + 64'd1;
        end
    end

    wire cpu_rst_n = rst_n & (run_enable | running) & ~chip_done & ~chip_err;

    // =========================================================================
    // 2. PicoRV32 Scalar Controller Signals
    // =========================================================================
    wire        mem_valid;
    wire        mem_instr;
    reg         mem_ready;
    wire [31:0] mem_addr;
    wire [31:0] mem_wdata;
    wire [3:0]  mem_wstrb;
    reg  [31:0] mem_rdata;
    wire        cpu_trap;

    wire        pcpi_valid;
    wire [31:0] pcpi_insn;
    wire [31:0] pcpi_rs1;
    wire [31:0] pcpi_rs2;
    wire        pcpi_wr;
    wire [31:0] pcpi_rd;
    wire        pcpi_wait;
    wire        pcpi_ready;

    // Explicitly terminated optional CPU and unused SRAM outputs.
    wire unused_la_read, unused_la_write, unused_trace_valid;
    wire [31:0] unused_la_addr, unused_la_wdata, unused_eoi;
    wire [3:0] unused_la_wstrb;
    wire [35:0] unused_trace_data;
    wire [31:0] unused_ic_dout1, unused_scratch_dout1;

    picorv32 #(
        .ENABLE_COUNTERS(0),
        .ENABLE_COUNTERS64(0),
        .ENABLE_REGS_16_31(1),
        .ENABLE_REGS_DUALPORT(1),
        .TWO_STAGE_SHIFT(1),
        .BARREL_SHIFTER(1),
        .COMPRESSED_ISA(0),
        .CATCH_MISALIGN(1),
        .CATCH_ILLINSN(1),
        .ENABLE_PCPI(1),
        .ENABLE_MUL(1),
        .ENABLE_FAST_MUL(1),
        .ENABLE_DIV(1),
        .ENABLE_IRQ(0),
        .STACKADDR(32'h0001_0400)
    ) u_cpu (
        .clk       (clk),
        .resetn    (cpu_rst_n),
        .trap      (cpu_trap),
        .mem_valid (mem_valid),
        .mem_instr (mem_instr),
        .mem_ready (mem_ready),
        .mem_addr  (mem_addr),
        .mem_wdata (mem_wdata),
        .mem_wstrb (mem_wstrb),
        .mem_rdata (mem_rdata),
        .mem_la_read (unused_la_read),
        .mem_la_write (unused_la_write),
        .mem_la_addr (unused_la_addr),
        .mem_la_wdata (unused_la_wdata),
        .mem_la_wstrb (unused_la_wstrb),
        .pcpi_valid(pcpi_valid),
        .pcpi_insn (pcpi_insn),
        .pcpi_rs1  (pcpi_rs1),
        .pcpi_rs2  (pcpi_rs2),
        .pcpi_wr   (pcpi_wr),
        .pcpi_rd   (pcpi_rd),
        .pcpi_wait (pcpi_wait),
        .pcpi_ready(pcpi_ready),
        .irq       (32'd0),
        .eoi (unused_eoi),
        .trace_valid(unused_trace_valid),
        .trace_data(unused_trace_data)
    );

    // =========================================================================
    // 3. Address Decode for PicoRV32 Memory Bus
    // =========================================================================
    wire sel_fw      = mem_valid && (mem_addr[31:16] == 16'h0000); // 0x0000_0000..0x0000_3FFF (16KB FW)
    wire sel_scratch = mem_valid && (mem_addr[31:16] == 16'h0001); // 0x0001_0000..0x0001_07FF (2KB Stack)
    wire sel_dram    = mem_valid && (mem_addr[31:28] == 4'h2);     // 0x2000_0000..0x2FFF_FFFF (16MB DRAM)
    wire sel_accel   = mem_valid && (mem_addr[31:16] == 16'h4000); // 0x4000_0000..0x4000_FFFF (Accel MMIO)
    wire sel_sys     = mem_valid && (mem_addr[31:16] == 16'h4001); // 0x4001_0000..0x4001_00FF (Sys Regs)

    // =========================================================================
    // 4. Direct-Mapped 1 KiB Instruction/ROData Cache (256 x 32-bit OpenRAM)
    // =========================================================================
    // Firmware <= 16 KiB -> 12-bit word address [13:2]: index = [9:2] (8b), tag = [13:10] (4b)
    wire [7:0] ic_idx = mem_addr[9:2];
    wire [3:0] ic_tag = mem_addr[13:10];

    reg [255:0] ic_valid_vec;
    reg [3:0]   ic_tag_arr [0:255];

    reg        ic_fill_we;
    reg [7:0]  ic_fill_idx;
    reg [3:0]  ic_fill_tag;
    reg [31:0] ic_fill_wdata;

    wire [31:0] ic_sram_dout;
    reg         ic_rd_latched;

    sky130_sram_1kbyte_1rw1r_32x256_8 u_icache_sram (
        .clk0   (clk),
        .csb0   (~(sel_fw | ic_fill_we)),
        .web0   (~ic_fill_we),
        .wmask0 (4'b1111),
        .addr0  (ic_fill_we ? ic_fill_idx : ic_idx),
        .din0   (ic_fill_wdata),
        .dout0  (ic_sram_dout),
        .clk1   (clk),
        .csb1   (1'b1),
        .addr1  (8'd0),
        .dout1  (unused_ic_dout1)
    );

    wire ic_hit = ic_valid_vec[ic_idx] ? (ic_tag_arr[ic_idx] == ic_tag) : 1'b0;

    integer k;
    always @(posedge clk) begin
        if (!rst_n) begin
            ic_valid_vec <= 256'd0;
            for (k = 0; k < 256; k = k + 1) begin
                ic_tag_arr[k] <= 4'd0;
            end
        end else if (ic_fill_we) begin
            ic_valid_vec[ic_fill_idx] <= 1'b1;
            ic_tag_arr[ic_fill_idx]   <= ic_fill_tag;
        end
    end

    // =========================================================================
    // 5. 1 KiB Scalar Scratchpad / Stack SRAM (0x0001_0000..0x0001_03FF)
    // =========================================================================
    wire [31:0] scratch_dout;
    reg         scratch_ack;

    sky130_sram_1kbyte_1rw1r_32x256_8 u_scratch_sram (
        .clk0   (clk),
        .csb0   (~(sel_scratch & ~scratch_ack)),
        .web0   (~(|mem_wstrb)),
        .wmask0 (mem_wstrb),
        .addr0  (mem_addr[9:2]),
        .din0   (mem_wdata),
        .dout0  (scratch_dout),
        .clk1   (clk),
        .csb1   (1'b1),
        .addr1  (8'd0),
        .dout1  (unused_scratch_dout1)
    );

    always @(posedge clk) begin
        if (!rst_n) begin
            scratch_ack   <= 1'b0;
            ic_rd_latched <= 1'b0;
        end else begin
            scratch_ack   <= sel_scratch & ~scratch_ack;
            ic_rd_latched <= sel_fw & ic_hit & ~ic_rd_latched & ~ic_fill_we;
        end
    end

    // =========================================================================
    // 6. System Control Registers (0x4001_0000)
    // =========================================================================
    reg [31:0] sys_status_reg;
    reg        sys_ack;
    reg [31:0] sys_rdata;
    reg        bridge_rx_err;

    always @(posedge clk) begin
        if (!rst_n) begin
            chip_done      <= 1'b0;
            chip_err       <= 1'b0;
            sys_status_reg <= 32'd0;
            sys_ack        <= 1'b0;
            sys_rdata      <= 32'd0;
        end else begin
            if ((cpu_trap && running) || bridge_rx_err)
                chip_err <= 1'b1;

            sys_ack <= 1'b0;
            if (sel_sys && !sys_ack) begin
                sys_ack <= 1'b1;
                if (|mem_wstrb) begin
                    if (mem_addr[7:0] == 8'h08 && mem_wdata[0])
                        chip_done <= 1'b1;
                    if (mem_addr[7:0] == 8'h0C)
                        sys_status_reg <= mem_wdata;
                end else begin
                    case (mem_addr[7:0])
                        8'h00: sys_rdata <= {31'd0, phase_infer};
                        8'h0C: sys_rdata <= sys_status_reg;
                        8'h10: sys_rdata <= cycle_cnt[31:0];
                        8'h14: sys_rdata <= cycle_cnt[63:32];
                        default: sys_rdata <= 32'd0;
                    endcase
                end
            end
        end
    end

    // =========================================================================
    // 7. Agent Custom Accelerator Core Instance (`ash_accel_core`)
    // =========================================================================
    wire        acc_mmio_valid = sel_accel;
    wire        acc_mmio_ready;
    wire [31:0] acc_mmio_rdata;

    wire        acc_dma_req_valid;
    wire        acc_dma_req_ready;
    wire        acc_dma_req_we;
    wire [21:0] acc_dma_req_word_addr; // Word address in 16 MiB DRAM (0..4M-1)
    wire [3:0]  acc_dma_req_len_m1;    // Burst length minus 1 (0..15 -> 1..16 words)
    wire        acc_dma_wdata_valid;
    wire        acc_dma_wdata_ready;
    wire [31:0] acc_dma_wdata;
    wire        acc_dma_rdata_valid;
    wire        acc_dma_rdata_ready;
    wire        acc_dma_rdata_last;
    wire [31:0] acc_dma_rdata;

    ash_accel_core u_accel (
        .clk               (clk),
        .rst_n             (rst_n),
        // MMIO Slave Interface (0x4000_0000 + offset)
        .mmio_valid        (acc_mmio_valid),
        .mmio_ready        (acc_mmio_ready),
        .mmio_wstrb        (mem_wstrb),
        .mmio_addr         (mem_addr[15:0]),
        .mmio_wdata        (mem_wdata),
        .mmio_rdata        (acc_mmio_rdata),
        // PicoRV32 PCPI Custom Instruction Interface
        .pcpi_valid        (pcpi_valid),
        .pcpi_insn         (pcpi_insn),
        .pcpi_rs1          (pcpi_rs1),
        .pcpi_rs2          (pcpi_rs2),
        .pcpi_wr           (pcpi_wr),
        .pcpi_rd           (pcpi_rd),
        .pcpi_wait         (pcpi_wait),
        .pcpi_ready        (pcpi_ready),
        // 32-bit Off-Chip DRAM Burst Master Interface
        .dma_req_valid     (acc_dma_req_valid),
        .dma_req_ready     (acc_dma_req_ready),
        .dma_req_we        (acc_dma_req_we),
        .dma_req_word_addr (acc_dma_req_word_addr),
        .dma_req_len_m1    (acc_dma_req_len_m1),
        .dma_wdata_valid   (acc_dma_wdata_valid),
        .dma_wdata_ready   (acc_dma_wdata_ready),
        .dma_wdata         (acc_dma_wdata),
        .dma_rdata_valid   (acc_dma_rdata_valid),
        .dma_rdata_ready   (acc_dma_rdata_ready),
        .dma_rdata_last    (acc_dma_rdata_last),
        .dma_rdata         (acc_dma_rdata)
    );

    // =========================================================================
    // 8. Arbitrated External DRAM Bridge (16-bit Gearbox <-> 3 Clients)
    //    Client 0: Agent Accelerator Burst DMA
    //    Client 1: Instruction Cache Miss Fill (1 word from 0x00FC_0000 + fw_addr in DRAM)
    //    Client 2: PicoRV32 Direct Uncached DRAM Load/Store (0x2000_0000 + offset)
    // =========================================================================
    localparam [2:0]
        B_IDLE     = 3'd0,
        B_CMD0     = 3'd1,
        B_CMD1     = 3'd2,
        B_WR_LO    = 3'd3,
        B_WR_HI    = 3'd4,
        B_RD_LO    = 3'd5,
        B_RD_HI    = 3'd6;

    reg [2:0]  b_state;
    reg [1:0]  b_owner;     // 0=accel, 1=icache, 2=cpu_dram
    // CMD0: {write, len_minus_1[3:0], reserved, byte_enable[3:0], addr[21:16]}.
    reg [3:0]  b_wstrb;
    reg        b_we;
    reg [21:0] b_waddr;
    reg [3:0]  b_beats_rem;
    reg [31:0] b_wbuf;
    reg [15:0] b_rlo;

    reg        cpu_dram_ack;
    reg [31:0] cpu_dram_rdata;

    wire ic_miss_req   = sel_fw && !ic_hit && !ic_fill_we;
    wire cpu_dram_req  = sel_dram && !cpu_dram_ack;
    wire cpu_dram_is_w = |mem_wstrb;

    // Firmware image lives in reserved top 64 KiB of 16 MiB DRAM: word_addr = 0x3FC000 + fw_word
    wire [21:0] ic_dram_waddr  = 22'h3FC000 + {10'd0, mem_addr[13:2]};
    wire [21:0] cpu_dram_waddr = mem_addr[23:2];

    assign acc_dma_req_ready   = (b_state == B_IDLE) && acc_dma_req_valid;
    assign acc_dma_wdata_ready = (b_state == B_WR_LO) && (b_owner == 2'd0) && ext_tx_ready;
    assign acc_dma_rdata_valid = (b_state == B_RD_HI) && (b_owner == 2'd0) && ext_rx_valid;
    assign acc_dma_rdata_last  = (b_beats_rem == 4'd0);
    assign acc_dma_rdata       = {ext_rx_data, b_rlo};

    always @(*) begin
        ext_tx_valid = 1'b0;
        ext_tx_cmd   = 1'b0;
        ext_tx_last  = 1'b0;
        ext_tx_data  = 16'd0;
        ext_rx_ready = 1'b0;

        case (b_state)
            B_CMD0: begin
                ext_tx_valid = 1'b1;
                ext_tx_cmd   = 1'b1;
                ext_tx_last  = 1'b0;
                ext_tx_data  = {b_we, b_beats_rem, 1'b0, b_wstrb, b_waddr[21:16]};
            end
            B_CMD1: begin
                ext_tx_valid = 1'b1;
                ext_tx_cmd   = 1'b1;
                ext_tx_last  = 1'b1;
                ext_tx_data  = b_waddr[15:0];
            end
            B_WR_LO: begin
                if (b_owner == 2'd0) begin
                    ext_tx_valid = acc_dma_wdata_valid;
                    ext_tx_data  = acc_dma_wdata[15:0];
                end else begin
                    ext_tx_valid = 1'b1;
                    ext_tx_data  = b_wbuf[15:0];
                end
            end
            B_WR_HI: begin
                ext_tx_valid = 1'b1;
                ext_tx_last  = (b_beats_rem == 4'd0);
                ext_tx_data  = b_wbuf[31:16];
            end
            B_RD_LO: begin
                ext_rx_ready = 1'b1;
            end
            B_RD_HI: begin
                ext_rx_ready = (b_owner == 2'd0) ? acc_dma_rdata_ready : 1'b1;
            end
            default: ;
        endcase
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            b_state       <= B_IDLE;
            b_owner       <= 2'd0;
            b_we          <= 1'b0;
            b_wstrb       <= 4'b1111;
            b_waddr       <= 22'd0;
            b_beats_rem   <= 4'd0;
            b_wbuf        <= 32'd0;
            b_rlo         <= 16'd0;
            ic_fill_we    <= 1'b0;
            ic_fill_idx   <= 8'd0;
            ic_fill_tag   <= 4'd0;
            ic_fill_wdata <= 32'd0;
            cpu_dram_ack  <= 1'b0;
            cpu_dram_rdata<= 32'd0;
            bridge_rx_err <= 1'b0;
        end else begin
            ic_fill_we   <= 1'b0;
            cpu_dram_ack <= 1'b0;

            case (b_state)
                B_IDLE: begin
                    if (acc_dma_req_valid) begin
                        b_owner     <= 2'd0;
                        b_we        <= acc_dma_req_we;
                        b_wstrb     <= 4'b1111;
                        b_waddr     <= acc_dma_req_word_addr;
                        b_beats_rem <= acc_dma_req_len_m1;
                        b_state     <= B_CMD0;
                    end else if (ic_miss_req) begin
                        b_owner     <= 2'd1;
                        b_we        <= 1'b0;
                        b_wstrb     <= 4'b1111;
                        b_waddr     <= ic_dram_waddr;
                        b_beats_rem <= 4'd0;
                        b_state     <= B_CMD0;
                    end else if (cpu_dram_req) begin
                        b_owner     <= 2'd2;
                        b_we        <= cpu_dram_is_w;
                        b_wstrb     <= mem_wstrb;
                        b_waddr     <= cpu_dram_waddr;
                        b_beats_rem <= 4'd0;
                        b_wbuf      <= mem_wdata;
                        b_state     <= B_CMD0;
                    end
                end
                B_CMD0: begin
                    if (ext_tx_ready) b_state <= B_CMD1;
                end
                B_CMD1: begin
                    if (ext_tx_ready) b_state <= b_we ? B_WR_LO : B_RD_LO;
                end
                B_WR_LO: begin
                    if (b_owner == 2'd0) begin
                        if (acc_dma_wdata_valid && ext_tx_ready) begin
                            b_wbuf  <= acc_dma_wdata;
                            b_state <= B_WR_HI;
                        end
                    end else if (ext_tx_ready) begin
                        b_state <= B_WR_HI;
                    end
                end
                B_WR_HI: begin
                    if (ext_tx_ready) begin
                        if (b_beats_rem == 4'd0) begin
                            if (b_owner == 2'd2) cpu_dram_ack <= 1'b1;
                            b_state <= B_IDLE;
                        end else begin
                            b_beats_rem <= b_beats_rem - 4'd1;
                            b_state     <= B_WR_LO;
                        end
                    end
                end
                B_RD_LO: begin
                    if (ext_rx_valid) begin
                        b_rlo   <= ext_rx_data;
                        b_state <= B_RD_HI;
                        if (ext_rx_err) bridge_rx_err <= 1'b1;
                    end
                end
                B_RD_HI: begin
                    if (ext_rx_valid && ext_rx_ready) begin
                        if (ext_rx_err) bridge_rx_err <= 1'b1;
                        if (b_owner == 2'd1) begin
                            ic_fill_we    <= 1'b1;
                            ic_fill_idx   <= ic_idx;
                            ic_fill_tag   <= ic_tag;
                            ic_fill_wdata <= {ext_rx_data, b_rlo};
                        end else if (b_owner == 2'd2) begin
                            cpu_dram_ack   <= 1'b1;
                            cpu_dram_rdata <= {ext_rx_data, b_rlo};
                        end
                        if (b_beats_rem == 4'd0) begin
                            b_state <= B_IDLE;
                        end else begin
                            b_beats_rem <= b_beats_rem - 4'd1;
                            b_state     <= B_RD_LO;
                        end
                    end
                end
                default: b_state <= B_IDLE;
            endcase
        end
    end

    // =========================================================================
    // 9. PicoRV32 Bus Response Multiplexer
    // =========================================================================
    always @(*) begin
        mem_ready = 1'b0;
        mem_rdata = 32'd0;
        if (sel_fw) begin
            mem_ready = ic_rd_latched;
            mem_rdata = ic_sram_dout;
        end else if (sel_scratch) begin
            mem_ready = scratch_ack;
            mem_rdata = scratch_dout;
        end else if (sel_dram) begin
            mem_ready = cpu_dram_ack;
            mem_rdata = cpu_dram_rdata;
        end else if (sel_accel) begin
            mem_ready = acc_mmio_ready;
            mem_rdata = acc_mmio_rdata;
        end else if (sel_sys) begin
            mem_ready = sys_ack;
            mem_rdata = sys_rdata;
        end
    end

endmodule
