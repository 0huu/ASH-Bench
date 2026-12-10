`timescale 1ns/1ps
// Synthesizable Verilog-2005 Stateless Coordinate PRNG (Multiplier-free ARX)
// 100% bit-exact with ash_hal.h::ash_coord_prng and prng.py::ash_coord_prng_u32

module ash_coord_prng (
    input  wire [31:0] step_idx,
    input  wire [31:0] layer_id,
    input  wire [31:0] elem_idx,
    input  wire [31:0] seed,
    output wire [31:0] rnd_out
);
    wire [31:0] a     = seed + (step_idx ^ 32'h9E3779B9);
    wire [31:0] b     = elem_idx + ({layer_id[15:0], layer_id[31:16]} ^ 32'h7F4A7C15);
    wire [31:0] rot_b = {b[18:0], b[31:19]};
    wire [31:0] x0    = a ^ rot_b;
    wire [31:0] s1    = x0 + 32'h6D2B79F5;
    wire [31:0] x1    = s1 ^ (s1 >> 15);
    wire [31:0] s2    = x1 + (x1 << 7);
    wire [31:0] x2    = s2 ^ (s2 >> 11);
    wire [31:0] s3    = x2 + (x2 << 3) + b;
    assign rnd_out    = s3 ^ (s3 >> 16);
endmodule
