`timescale 1ns/1ps
// M1 Smoke & Baseline Accelerator Core (`ash_accel_core`)
// Integrates:
//   1. 1x sky130_sram_1kbyte_1rw1r_32x256_8 tile buffer (1 KiB = 256 x 32-bit words)
//   2. 32-bit Burst DMA master (transfers 1..16 word bursts between Off-Chip DRAM and Tile SRAM)
//   3. PicoRV32 PCPI custom instruction `ASH_PCPI_OP0`:
//        funct7 == 0: 4-lane signed int8 dot-product (sum_{k=0..3} int8(rs1[8k+:8]) * int8(rs2[8k+:8]))
//        funct7 == 1: Read 32-bit word from Tile SRAM[rs1[7:0]]
//        funct7 == 2: Write rs2[31:0] to Tile SRAM[rs1[7:0]]
//   4. MMIO registers (0x4000_0000):
//        0x00: DMA_DRAM_WORD_ADDR
//        0x04: DMA_SRAM_WORD_ADDR (0..255)
//        0x08: DMA_CTRL  write: {we(bit8), burst_len_m1[3:0]} triggers burst; read: {31'd0, dma_busy}

module ash_accel_core (
    input  wire        clk,
    input  wire        rst_n,

    // MMIO Slave Interface (0x4000_0000 + offset)
    input  wire        mmio_valid,
    output reg         mmio_ready,
    input  wire [3:0]  mmio_wstrb,
    input  wire [15:0] mmio_addr,
    input  wire [31:0] mmio_wdata,
    output reg  [31:0] mmio_rdata,

    // PicoRV32 PCPI Coprocessor Interface
    input  wire        pcpi_valid,
    input  wire [31:0] pcpi_insn,
    input  wire [31:0] pcpi_rs1,
    input  wire [31:0] pcpi_rs2,
    output reg         pcpi_wr,
    output reg  [31:0] pcpi_rd,
    output reg         pcpi_wait,
    output reg         pcpi_ready,

    // 32-bit Off-Chip DRAM Burst Master Interface
    output reg         dma_req_valid,
    input  wire        dma_req_ready,
    output reg         dma_req_we,
    output reg  [21:0] dma_req_word_addr,
    output reg  [3:0]  dma_req_len_m1,
    output reg         dma_wdata_valid,
    input  wire        dma_wdata_ready,
    output wire [31:0] dma_wdata,
    input  wire        dma_rdata_valid,
    output reg         dma_rdata_ready,
    input  wire        dma_rdata_last,
    input  wire [31:0] dma_rdata
);

    // =========================================================================
    // 1. 4-Lane Signed Int8 Dot-Product Datapath (PCPI custom-0, funct7 == 0)
    // =========================================================================
    wire signed [7:0] a0 = pcpi_rs1[7:0];
    wire signed [7:0] a1 = pcpi_rs1[15:8];
    wire signed [7:0] a2 = pcpi_rs1[23:16];
    wire signed [7:0] a3 = pcpi_rs1[31:24];

    wire signed [7:0] b0 = pcpi_rs2[7:0];
    wire signed [7:0] b1 = pcpi_rs2[15:8];
    wire signed [7:0] b2 = pcpi_rs2[23:16];
    wire signed [7:0] b3 = pcpi_rs2[31:24];

    wire signed [15:0] p0 = a0 * b0;
    wire signed [15:0] p1 = a1 * b1;
    wire signed [15:0] p2 = a2 * b2;
    wire signed [15:0] p3 = a3 * b3;

    wire signed [17:0] dot4_sum = ({{2{p0[15]}}, p0} + {{2{p1[15]}}, p1})
                                + ({{2{p2[15]}}, p2} + {{2{p3[15]}}, p3});
    wire [31:0]        dot4_ext = {{14{dot4_sum[17]}}, dot4_sum};

    // Four-lane signed L1 distance used to compare a sample with class means.
    wire signed [8:0] diff0 = {a0[7],a0} - {b0[7],b0};
    wire signed [8:0] diff1 = {a1[7],a1} - {b1[7],b1};
    wire signed [8:0] diff2 = {a2[7],a2} - {b2[7],b2};
    wire signed [8:0] diff3 = {a3[7],a3} - {b3[7],b3};
    wire [8:0] abs0 = diff0[8] ? -diff0 : diff0;
    wire [8:0] abs1 = diff1[8] ? -diff1 : diff1;
    wire [8:0] abs2 = diff2[8] ? -diff2 : diff2;
    wire [8:0] abs3 = diff3[8] ? -diff3 : diff3;
    wire [10:0] l1_sum = {2'b0,abs0} + {2'b0,abs1} + {2'b0,abs2} + {2'b0,abs3};
    wire [31:0] l1_ext = {21'd0, l1_sum};

    wire is_custom0 = pcpi_valid && (pcpi_insn[6:0] == 7'b0001011) && (pcpi_insn[14:12] == 3'b000);
    wire [6:0] funct7 = pcpi_insn[31:25];

    // =========================================================================
    // 2. Tile SRAM Hard Macro (1 KiB = 256 x 32-bit, Dual-Port 1RW + 1R)
    //    Port 0 (1RW): Shared by DMA write/fill and PCPI SRAM write (funct7 == 2)
    //    Port 1 (1R) : Shared by DMA writeback read and PCPI SRAM read (funct7 == 1)
    // =========================================================================
    localparam [2:0]
        D_IDLE    = 3'd0,
        D_REQ     = 3'd1,
        D_RD_STREAM = 3'd2,
        D_WR_PREFETCH = 3'd3,
        D_WR_SEND = 3'd4;

    reg [2:0]  d_state;
    reg [21:0] cfg_dram_addr;
    reg [7:0]  cfg_sram_addr;
    reg [7:0]  dma_sram_ptr;
    reg [3:0]  dma_rem;

    wire dma_busy = (d_state != D_IDLE);

    wire        pcpi_sram_we = is_custom0 && (funct7 == 7'd2) && !dma_busy && !pcpi_ready;
    wire        pcpi_sram_re = is_custom0 && (funct7 == 7'd1) && !dma_busy;

    wire        dma_sram_we  = (d_state == D_RD_STREAM) && dma_rdata_valid;
    wire        sram_p0_en   = dma_sram_we || pcpi_sram_we;
    wire [7:0]  sram_p0_addr = dma_sram_we ? dma_sram_ptr : pcpi_rs1[7:0];
    wire [31:0] sram_p0_din  = dma_sram_we ? dma_rdata    : pcpi_rs2;

    wire        dma_sram_re  = (d_state == D_WR_PREFETCH) ||
                               ((d_state == D_WR_SEND) && dma_wdata_ready && (dma_rem != 4'd0));
    wire        sram_p1_en   = dma_sram_re || pcpi_sram_re;
    wire [7:0]  sram_p1_addr = dma_sram_re ? dma_sram_ptr : pcpi_rs1[7:0];
    wire [31:0] sram_p1_dout;

    wire [31:0] unused_tile_dout0;
    sky130_sram_1kbyte_1rw1r_32x256_8 u_tile_sram (
        .clk0   (clk),
        .csb0   (~sram_p0_en),
        .web0   (~sram_p0_en),
        .wmask0 (4'b1111),
        .addr0  (sram_p0_addr),
        .din0   (sram_p0_din),
        .dout0  (unused_tile_dout0),
        .clk1   (clk),
        .csb1   (~sram_p1_en),
        .addr1  (sram_p1_addr),
        .dout1  (sram_p1_dout)
    );

    assign dma_wdata = sram_p1_dout;

    // =========================================================================
    // 3. PCPI Handshake State (1 cycle for dot4/write, 2 cycles for SRAM read)
    // =========================================================================
    reg pcpi_rd_stage;

    always @(posedge clk) begin
        if (!rst_n) begin
            pcpi_rd_stage <= 1'b0;
            pcpi_ready    <= 1'b0;
            pcpi_wr       <= 1'b0;
            pcpi_rd       <= 32'd0;
        end else begin
            pcpi_ready <= 1'b0;
            pcpi_wr    <= 1'b0;
            if (is_custom0 && !pcpi_ready) begin
                if (funct7 == 7'd0) begin
                    pcpi_ready <= 1'b1;
                    pcpi_wr    <= 1'b1;
                    pcpi_rd    <= dot4_ext;
                end else if (funct7 == 7'd3) begin
                    pcpi_ready <= 1'b1;
                    pcpi_wr    <= 1'b1;
                    pcpi_rd    <= l1_ext;
                end else if (funct7 == 7'd2 && !dma_busy) begin
                    pcpi_ready <= 1'b1;
                    pcpi_wr    <= 1'b1;
                    pcpi_rd    <= 32'd0;
                end else if (funct7 == 7'd1 && !dma_busy) begin
                    if (!pcpi_rd_stage) begin
                        pcpi_rd_stage <= 1'b1;
                    end else begin
                        pcpi_rd_stage <= 1'b0;
                        pcpi_ready    <= 1'b1;
                        pcpi_wr       <= 1'b1;
                        pcpi_rd       <= sram_p1_dout;
                    end
                end
            end else begin
                pcpi_rd_stage <= 1'b0;
            end
        end
    end

    always @(*) begin
        pcpi_wait = is_custom0 && !pcpi_ready;
    end

    // =========================================================================
    // 4. MMIO Control & Burst DMA Engine
    // =========================================================================
    always @(posedge clk) begin
        if (!rst_n) begin
            mmio_ready        <= 1'b0;
            mmio_rdata        <= 32'd0;
            cfg_dram_addr     <= 22'd0;
            cfg_sram_addr     <= 8'd0;
            d_state           <= D_IDLE;
            dma_req_valid     <= 1'b0;
            dma_req_we        <= 1'b0;
            dma_req_word_addr <= 22'd0;
            dma_req_len_m1    <= 4'd0;
            dma_wdata_valid   <= 1'b0;
            dma_rdata_ready   <= 1'b0;
            dma_sram_ptr      <= 8'd0;
            dma_rem           <= 4'd0;
        end else begin
            mmio_ready <= 1'b0;
            if (mmio_valid && !mmio_ready) begin
                mmio_ready <= 1'b1;
                if (|mmio_wstrb) begin
                    case (mmio_addr[7:0])
                        8'h00: cfg_dram_addr <= mmio_wdata[21:0];
                        8'h04: cfg_sram_addr <= mmio_wdata[7:0];
                        8'h08: begin
                            if (d_state == D_IDLE) begin
                                dma_req_valid     <= 1'b1;
                                dma_req_we        <= mmio_wdata[8];
                                dma_req_word_addr <= cfg_dram_addr;
                                dma_req_len_m1    <= mmio_wdata[3:0];
                                dma_sram_ptr      <= cfg_sram_addr;
                                dma_rem           <= mmio_wdata[3:0];
                                d_state           <= D_REQ;
                            end
                        end
                        default: ;
                    endcase
                end else begin
                    case (mmio_addr[7:0])
                        8'h00: mmio_rdata <= {10'd0, cfg_dram_addr};
                        8'h04: mmio_rdata <= {24'd0, cfg_sram_addr};
                        8'h08: mmio_rdata <= {31'd0, dma_busy};
                        default: mmio_rdata <= 32'd0;
                    endcase
                end
            end

            case (d_state)
                // MMIO above owns the IDLE -> REQ transition. Do not overwrite it.
                D_IDLE: ;
                D_REQ: begin
                    if (dma_req_valid && dma_req_ready) begin
                        dma_req_valid <= 1'b0;
                        if (dma_req_we) begin
                            d_state <= D_WR_PREFETCH;
                        end else begin
                            dma_rdata_ready <= 1'b1;
                            d_state         <= D_RD_STREAM;
                        end
                    end
                end
                D_RD_STREAM: begin
                    if (dma_rdata_valid && dma_rdata_ready) begin
                        dma_sram_ptr <= dma_sram_ptr + 8'd1;
                        if (dma_rdata_last || dma_rem == 4'd0) begin
                            dma_rdata_ready <= 1'b0;
                            d_state         <= D_IDLE;
                        end else begin
                            dma_rem <= dma_rem - 4'd1;
                        end
                    end
                end
                D_WR_PREFETCH: begin
                    // Latch word 0 onto sram_p1_dout, advance pointer for word 1
                    dma_sram_ptr    <= dma_sram_ptr + 8'd1;
                    dma_wdata_valid <= 1'b1;
                    d_state         <= D_WR_SEND;
                end
                D_WR_SEND: begin
                    if (dma_wdata_valid && dma_wdata_ready) begin
                        if (dma_rem == 4'd0) begin
                            dma_wdata_valid <= 1'b0;
                            d_state         <= D_IDLE;
                        end else begin
                            dma_rem      <= dma_rem - 4'd1;
                            dma_sram_ptr <= dma_sram_ptr + 8'd1;
                        end
                    end
                end
                default: d_state <= D_IDLE;
            endcase
        end
    end

endmodule
