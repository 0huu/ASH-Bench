`timescale 1ns/1ps
// Pooled image descriptors and a streaming exemplar classifier.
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
    output reg  [31:0] dma_wdata,
    input  wire        dma_rdata_valid,
    output reg         dma_rdata_ready,
    input  wire        dma_rdata_last,
    input  wire [31:0] dma_rdata
);

    localparam [6:0] DMA_OP = 7'd3, FEATURE_OP = 7'd4, SCORE_OP = 7'd5,
                     NEIGHBOR_OP = 7'd6, STORE_OP = 7'd7;
    localparam [2:0] RAW = 3'd0, LOAD_MASK = 3'd1, SAVE_MASK = 3'd2,
                     SCAN = 3'd3, LOAD_QUERY = 3'd4, SAVE_QUERY = 3'd5;

    localparam [3:0] IDLE = 4'd0, BURST = 4'd1, REQUEST = 4'd2,
                     READ = 4'd3, PREFETCH = 4'd4, WRITE = 4'd5,
                     CLEAR = 4'd6, PIXEL_READ = 4'd7, PIXEL_USE = 4'd8,
                     FINISH = 4'd9;
    reg [3:0] state;
    wire custom = pcpi_valid && pcpi_insn[6:0] == 7'h0b && pcpi_insn[14:12] == 3'd0;
    wire [6:0] opcode = pcpi_insn[31:25];
    always @* pcpi_wait = custom && !pcpi_ready;

    // Scan setup. Word count is supplied by firmware, with ten words per exemplar.
    reg [9:0] excluded_record;
    reg [2:0] kernel_dim_shift;
    always @(posedge clk) begin
        if (!rst_n) begin
            mmio_ready <= 1'b0;
            mmio_rdata <= 32'd0;
            excluded_record <= 10'h3ff;
            kernel_dim_shift <= 3'd0;
        end else begin
            mmio_ready <= 1'b0;
            if (mmio_valid && !mmio_ready) begin
                mmio_ready <= 1'b1;
                if ((|mmio_wstrb) && mmio_addr == 16'h0000) begin
                    excluded_record <= mmio_wdata[9:0];
                    kernel_dim_shift <= mmio_wdata[18:16];
                end
                mmio_rdata <= 32'd0;
            end
        end
    end

    reg [2:0] transfer;
    reg [13:0] words_left;
    reg [3:0] burst_left;
    reg [7:0] tile_pointer;
    reg [3:0] record_word;
    reg [9:0] record_index;
    reg [31:0] stored_coeff;
    reg [3:0] stored_class;
    reg [31:0] query [0:7];

    wire read_fire = state == READ && dma_rdata_valid && dma_rdata_ready;
    wire write_fire = state == WRITE && dma_wdata_valid && dma_wdata_ready;
    wire [3:0] burst_size_m1 = words_left > 14'd16 ? 4'd15 : words_left[3:0] - 4'd1;

    // Four row words per 4x4 block. Port 0 reads input while port 1
    // reads its calibration counters. Calibration writes them in the use cycle.
    reg calibrate;
    reg [1:0] rows_per_block_log;
    reg [3:0] patch_index;
    reg [1:0] patch_row;
    reg [5:0] clear_index;
    reg [5:0] dim_last;
    reg [5:0] sum_tl, sum_tr, sum_bl, sum_br;

    reg [5:0] pixel_word;
    always @* begin
        case (rows_per_block_log)
            2'd0: pixel_word = {4'b0, patch_row};
            2'd1: pixel_word = {2'b0, patch_index[1], patch_row, patch_index[0]};
            default: pixel_word = {patch_index[3:2], patch_row, patch_index[1:0]};
        endcase
    end

    function [7:0] update_vote;
        input [7:0] previous;
        input [3:0] raw;
        begin
            update_vote = previous;
            if (raw == 4'h8 && previous != 8'h7f)
                update_vote = previous + 8'd1;
            if (raw == 4'h7 && previous != 8'h80)
                update_vote = previous - 8'd1;
        end
    endfunction

    // Brightness compression retains detail in dim garments and reduces
    // the effect of very bright isolated pixels.
    function [3:0] intensity;
        input [3:0] raw;
        input inverted;
        reg [3:0] gray;
        reg [4:0] emphasized;
        begin
            gray = raw ^ 4'h8 ^ {4{inverted}};
            emphasized = {1'b0, gray} + {2'b0, gray[3:1]};
            intensity = emphasized[4] ? 4'hf : emphasized[3:0];
        end
    endfunction

    wire [31:0] raw_word, votes_word;
    wire [31:0] next_votes = {
        update_vote(votes_word[31:24], raw_word[27:24]),
        update_vote(votes_word[23:16], raw_word[19:16]),
        update_vote(votes_word[15:8],  raw_word[11:8]),
        update_vote(votes_word[7:0],   raw_word[3:0])
    };
    wire [4:0] row_l = {1'b0, intensity(raw_word[3:0], votes_word[7])} +
                       {1'b0, intensity(raw_word[11:8], votes_word[15])};
    wire [4:0] row_r = {1'b0, intensity(raw_word[19:16], votes_word[23])} +
                       {1'b0, intensity(raw_word[27:24], votes_word[31])};
    wire [5:0] end_bl = sum_bl + {1'b0, row_l};
    wire [5:0] end_br = sum_br + {1'b0, row_r};
    wire [7:0] block_sum = {2'b0, sum_tl} + {2'b0, sum_tr} +
                           {2'b0, end_bl} + {2'b0, end_br};

    function [3:0] pool_quadrant;
        input [5:0] quadrant;
        input [7:0] block_total;
        reg [9:0] scaled;
        begin
            // 3/4 quadrant mean + 1/4 mean of the enclosing block.
            scaled = ({4'b0, quadrant} << 3) + ({4'b0, quadrant} << 2) +
                     {2'b0, block_total} + 10'd32;
            pool_quadrant = scaled[9:6];
        end
    endfunction

    wire [15:0] pooled = {
        pool_quadrant(end_br, block_sum), pool_quadrant(end_bl, block_sum),
        pool_quadrant(sum_tr, block_sum), pool_quadrant(sum_tl, block_sum)
    };

    wire calibration_write = state == PIXEL_USE && calibrate;
    wire tile_write = read_fire && (transfer == RAW || transfer == LOAD_MASK);
    wire p0_write = tile_write || state == CLEAR || calibration_write;
    wire [7:0] p0_address = tile_write ? tile_pointer :
                            state == CLEAR ? {2'b01, clear_index} :
                            calibration_write ? {2'b01, pixel_word} : {2'b00, pixel_word};
    wire [31:0] p0_data = tile_write ? dma_rdata :
                          calibration_write ? next_votes : 32'd0;
    wire write_prefetch = transfer == SAVE_MASK &&
                          (state == PREFETCH || (write_fire && burst_left != 4'd0));
    wire [7:0] p1_address = write_prefetch ? tile_pointer : {2'b01, pixel_word};

    sky130_sram_1kbyte_1rw1r_32x256_8 u_tile_sram (
        .clk0(clk), .csb0(!(p0_write || state == PIXEL_READ)),
        .web0(!p0_write), .wmask0(4'hf), .addr0(p0_address), .din0(p0_data),
        .dout0(raw_word),
        .clk1(clk), .csb1(!(write_prefetch || state == PIXEL_READ)),
        .addr1(p1_address), .dout1(votes_word)
    );

    always @* begin
        dma_wdata = 32'd0;
        if (transfer == SAVE_MASK) dma_wdata = votes_word;
        if (transfer == SAVE_QUERY) begin
            if (record_word < 4'd8) dma_wdata = query[record_word[2:0]];
            else if (record_word == 4'd8) dma_wdata = stored_coeff;
            else dma_wdata = {28'b0, stored_class};
        end
    end

    // Streaming distance, RBF scores, and a stable eight-element nearest list.
    reg [13:0] record_distance;
    reg [29:0] record_coeff;
    reg [13:0] nearest_dist [0:7];
    reg [3:0] nearest_class [0:7];
    reg signed [23:0] scores [0:9];
    wire [31:0] qword = query[record_word[2:0]];
    wire [7:0] square [0:7];
    genvar lane;
    generate
        for (lane = 0; lane < 8; lane = lane + 1) begin : g_square
            wire [3:0] a = qword[4*lane +: 4];
            wire [3:0] b = dma_rdata[4*lane +: 4];
            wire [3:0] mag = a > b ? a - b : b - a;
            assign square[lane] = mag * mag;
        end
    endgenerate
    wire [10:0] dist_word =
        {3'b0, square[0]} + {3'b0, square[1]} + {3'b0, square[2]} + {3'b0, square[3]} +
        {3'b0, square[4]} + {3'b0, square[5]} + {3'b0, square[6]} + {3'b0, square[7]};
    wire [15:0] scaled_dist = {2'b0, record_distance} << kernel_dim_shift;
    wire [8:0] base_kernel = 9'd511 - {1'b0, scaled_dist[7:0]};
    wire [8:0] kernel = scaled_dist[15:8] >= 8'd9 ? 9'd0 :
                        base_kernel >> scaled_dist[11:8];

    function signed [23:0] weight_vote;
        input [8:0] value;
        input [2:0] coeff;
        reg signed [23:0] v;
        begin
            v = $signed({15'd0, value});
            case (coeff)
                3'd1: weight_vote = v;
                3'd2: weight_vote = v <<< 1;
                3'd3: weight_vote = v + (v <<< 1);
                3'd4: weight_vote = -(v <<< 2);
                3'd5: weight_vote = -(v + (v <<< 1));
                3'd6: weight_vote = -(v <<< 1);
                3'd7: weight_vote = -v;
                default: weight_vote = 24'sd0;
            endcase
        end
    endfunction

    integer j;
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            pcpi_ready <= 1'b0;
            pcpi_wr <= 1'b0;
            pcpi_rd <= 32'd0;
            transfer <= RAW;
            words_left <= 14'd0;
            burst_left <= 4'd0;
            tile_pointer <= 8'd0;
            record_word <= 4'd0;
            record_index <= 10'd0;
            record_distance <= 14'd0;
            record_coeff <= 30'd0;
            stored_coeff <= 32'd0;
            stored_class <= 4'd0;
            dma_req_valid <= 1'b0;
            dma_req_we <= 1'b0;
            dma_req_word_addr <= 22'd0;
            dma_req_len_m1 <= 4'd0;
            dma_rdata_ready <= 1'b0;
            dma_wdata_valid <= 1'b0;
            calibrate <= 1'b0;
            rows_per_block_log <= 2'd0;
            patch_index <= 4'd0;
            patch_row <= 2'd0;
            clear_index <= 6'd0;
            dim_last <= 6'd0;
            sum_tl <= 6'd0;
            sum_tr <= 6'd0;
            sum_bl <= 6'd0;
            sum_br <= 6'd0;
            for (j = 0; j < 8; j = j + 1) begin
                query[j] <= 32'd0;
                nearest_dist[j] <= 14'h3fff;
                nearest_class[j] <= 4'd0;
            end
            for (j = 0; j < 10; j = j + 1) scores[j] <= 24'sd0;
        end else begin
            pcpi_ready <= 1'b0;
            pcpi_wr <= 1'b0;
            case (state)
                IDLE: if (custom && !pcpi_ready) begin
                    case (opcode)
                        DMA_OP, STORE_OP: begin
                            transfer <= opcode == STORE_OP ? SAVE_QUERY : pcpi_rs2[18:16];
                            words_left <= opcode == STORE_OP ? 14'd10 : pcpi_rs2[13:0];
                            stored_coeff <= {2'd0, pcpi_rs2[29:0]};
                            stored_class <= pcpi_rs1[27:24];
                            tile_pointer <= (opcode == DMA_OP && (pcpi_rs2[18:16] == LOAD_MASK ||
                                             pcpi_rs2[18:16] == SAVE_MASK)) ? 8'd64 : 8'd0;
                            dma_req_word_addr <= pcpi_rs1[21:0];
                            dma_req_we <= opcode == STORE_OP || pcpi_rs2[18:16] == SAVE_MASK;
                            record_word <= 4'd0;
                            record_index <= 10'd0;
                            record_distance <= 14'd0;
                            record_coeff <= 30'd0;
                            if (opcode == DMA_OP && pcpi_rs2[18:16] == SCAN) begin
                                for (j = 0; j < 8; j = j + 1) begin
                                    nearest_dist[j] <= 14'h3fff;
                                    nearest_class[j] <= 4'd0;
                                end
                                for (j = 0; j < 10; j = j + 1) scores[j] <= 24'sd0;
                            end
                            state <= (opcode == DMA_OP && pcpi_rs2[13:0] == 14'd0)
                                   ? FINISH : BURST;
                        end
                        FEATURE_OP: begin
                            calibrate <= pcpi_rs2[0];
                            clear_index <= 6'd0;
                            dim_last <= pcpi_rs1[5:0] - 6'd1;
                            rows_per_block_log <= pcpi_rs1[6] ? 2'd2 :
                                                  pcpi_rs1[4] ? 2'd1 : 2'd0;
                            patch_index <= 4'd0;
                            patch_row <= 2'd0;
                            sum_tl <= 6'd0;
                            sum_tr <= 6'd0;
                            sum_bl <= 6'd0;
                            sum_br <= 6'd0;
                            if (!pcpi_rs2[0]) begin
                                for (j = 0; j < 8; j = j + 1) query[j] <= 32'd0;
                            end
                            state <= pcpi_rs2[1] ? CLEAR : PIXEL_READ;
                        end
                        SCORE_OP: begin
                            pcpi_rd <= pcpi_rs1[3:0] < 4'd10 ?
                                       {{8{scores[pcpi_rs1[3:0]][23]}}, scores[pcpi_rs1[3:0]]} : 32'd0;
                            pcpi_ready <= 1'b1;
                            pcpi_wr <= 1'b1;
                        end
                        NEIGHBOR_OP: begin
                            pcpi_rd <= {14'b0, nearest_class[pcpi_rs1[2:0]],
                                        nearest_dist[pcpi_rs1[2:0]]};
                            pcpi_ready <= 1'b1;
                            pcpi_wr <= 1'b1;
                        end
                        default: state <= FINISH;
                    endcase
                end
                BURST: begin
                    dma_req_valid <= 1'b1;
                    dma_req_len_m1 <= burst_size_m1;
                    burst_left <= burst_size_m1;
                    state <= REQUEST;
                end
                REQUEST: if (dma_req_ready) begin
                    dma_req_valid <= 1'b0;
                    if (dma_req_we) state <= PREFETCH;
                    else begin
                        dma_rdata_ready <= 1'b1;
                        state <= READ;
                    end
                end
                READ: if (read_fire) begin
                    if (transfer == SCAN) begin
                        if (record_word < 4'd8)
                            record_distance <= record_distance + {3'b0, dist_word};
                        else if (record_word == 4'd8)
                            record_coeff <= dma_rdata[29:0];
                        if (record_word == 4'd9) begin
                            record_word <= 4'd0;
                            record_index <= record_index + 10'd1;
                            record_distance <= 14'd0;
                            if (record_index != excluded_record) begin
                                for (j = 0; j < 10; j = j + 1)
                                    scores[j] <= scores[j] + weight_vote(kernel, record_coeff[3*j +: 3]);
                                if (record_distance < nearest_dist[0]) begin
                                    nearest_dist[0] <= record_distance;
                                    nearest_class[0] <= dma_rdata[3:0];
                                end
                                for (j = 1; j < 8; j = j + 1) begin
                                    if (record_distance < nearest_dist[j]) begin
                                        nearest_dist[j] <= record_distance < nearest_dist[j-1] ?
                                                           nearest_dist[j-1] : record_distance;
                                        nearest_class[j] <= record_distance < nearest_dist[j-1] ?
                                                            nearest_class[j-1] : dma_rdata[3:0];
                                    end
                                end
                            end
                        end else record_word <= record_word + 4'd1;
                    end else if (transfer == LOAD_QUERY) begin
                        query[record_word[2:0]] <= dma_rdata;
                        record_word <= record_word + 4'd1;
                    end
                    tile_pointer <= tile_pointer + 8'd1;
                    dma_req_word_addr <= dma_req_word_addr + 22'd1;
                    words_left <= words_left - 14'd1;
                    burst_left <= burst_left - 4'd1;
                    if (dma_rdata_last || burst_left == 4'd0) begin
                        dma_rdata_ready <= 1'b0;
                        state <= words_left == 14'd1 ? FINISH : BURST;
                    end
                end
                PREFETCH: begin
                    tile_pointer <= tile_pointer + 8'd1;
                    dma_wdata_valid <= 1'b1;
                    state <= WRITE;
                end
                WRITE: if (write_fire) begin
                    record_word <= record_word + 4'd1;
                    dma_req_word_addr <= dma_req_word_addr + 22'd1;
                    words_left <= words_left - 14'd1;
                    burst_left <= burst_left - 4'd1;
                    if (burst_left != 4'd0) tile_pointer <= tile_pointer + 8'd1;
                    else begin
                        dma_wdata_valid <= 1'b0;
                        state <= words_left == 14'd1 ? FINISH : BURST;
                    end
                end
                CLEAR: begin
                    clear_index <= clear_index + 6'd1;
                    if (clear_index == dim_last) state <= FINISH;
                end
                PIXEL_READ: state <= PIXEL_USE;
                PIXEL_USE: begin
                    if (!calibrate) begin
                        case (patch_row)
                            2'd0: begin
                                sum_tl <= {1'b0, row_l};
                                sum_tr <= {1'b0, row_r};
                            end
                            2'd1: begin
                                sum_tl <= sum_tl + {1'b0, row_l};
                                sum_tr <= sum_tr + {1'b0, row_r};
                            end
                            2'd2: begin
                                sum_bl <= {1'b0, row_l};
                                sum_br <= {1'b0, row_r};
                            end
                            default: begin
                                if (patch_index[0]) query[patch_index[3:1]][31:16] <= pooled;
                                else query[patch_index[3:1]][15:0] <= pooled;
                            end
                        endcase
                    end
                    patch_row <= patch_row + 2'd1;
                    if (patch_row == 2'd3) begin
                        patch_index <= patch_index + 4'd1;
                        if (pixel_word == dim_last) state <= FINISH;
                        else state <= PIXEL_READ;
                    end else state <= PIXEL_READ;
                end
                FINISH: begin
                    pcpi_ready <= 1'b1;
                    pcpi_wr <= 1'b1;
                    pcpi_rd <= 32'd0;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
