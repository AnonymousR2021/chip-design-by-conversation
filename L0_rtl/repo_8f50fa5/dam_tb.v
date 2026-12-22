`timescale 1ns/1ps
// dam_tb: test top for the second half of step 3 = mem_sys (4 read channels) + three stream readers + K-scale adapter + decode_attn.
//   KV cache stored row by row per token in DRAM (layout see "memory system redesign notes"):
//     K: cfg_kbase + t*nbd + b, one beat = DL INT8 (DL = S*C/2, i.e. beat width S*C*4 = DL*8)
//     K scale: cfg_ksbase + t/SPT, one beat holds 16-bit scales of SPT = S*C/4 tokens, token t at bits [(t%SPT)*16 +: 16]
//     V: cfg_vbase + t*nbd + b
//   Channel 0: driven directly by the test, emulating a GEMM competing for bandwidth; channel 1: K; channel 2: K scale; channel 3: V.
module dam_tb #(
    parameter C = 4, parameter S = 2, parameter HG = 2, parameter LAT = 4, parameter THR = 1, parameter FD = 16
) (
    input clk, input rst,
    input dw_we, input [31:0] dw_addr, input [S*C*4-1:0] dw_data,
    input n_v, input n_src, input [31:0] n_addr, output n_ready, output n_rs_v,
    input [15:0] cfg_nbd, input [15:0] cfg_l, input [4:0] cfg_s1a, input [4:0] cfg_s2q, input [4:0] cfg_s1b,
    input [31:0] cfg_kbase, input [31:0] cfg_ksbase, input [31:0] cfg_vbase,
    input q_we, input [7:0] q_head, input [15:0] q_addr, input [7:0] q_data,
    input sq_we, input [7:0] sq_head, input [15:0] sq_data,
    input m2_we, input [15:0] m2_addr, input [15:0] m2_data,
    input start, output busy, output done,
    output o_valid, output [7:0] o_head, output [15:0] o_beat, output [(S*C/2)*16-1:0] o_data
);
    localparam BW = S * C * 4;
    localparam DL = S * C / 2;
    localparam SPT = BW / 16;                     // tokens per scale beat
    wire [31:0] kv_cnt = cfg_l * cfg_nbd;
    wire [31:0] ks_cnt = (cfg_l + SPT - 1) / SPT;

    wire [3:0] rq_v, rq_src, rq_ready, rs_v;
    wire [127:0] rq_addr;
    wire [4*BW-1:0] rs_d;
    wire r1_v, r1_src, r2_v, r2_src, r3_v, r3_src; wire [31:0] r1_addr, r2_addr, r3_addr;
    assign rq_v = {r3_v, r2_v, r1_v, n_v};
    assign rq_src = {r3_src, r2_src, r1_src, n_src};
    assign rq_addr = {r3_addr, r2_addr, r1_addr, n_addr};
    assign n_ready = rq_ready[0];
    assign n_rs_v = rs_v[0];
    mem_sys #(.BW(BW), .NCH(4), .LAT(LAT), .THR(THR)) msys (
        .clk(clk), .rst(rst),
        .dw_we(dw_we), .dw_addr(dw_addr), .dw_data(dw_data),
        .sw_we(1'b0), .sw_addr(32'd0), .sw_data({BW{1'b0}}),
        .rq_v(rq_v), .rq_src(rq_src), .rq_addr(rq_addr), .rq_ready(rq_ready),
        .rs_v(rs_v), .rs_d(rs_d));

    wire kd_valid, kd_ready, ks_valid, ks_ready, v_valid, v_ready;
    wire [BW-1:0] kd_data, ks_data, v_data;
    ms_rd #(.BW(BW), .PK(1), .FD(FD)) rdk (
        .clk(clk), .rst(rst), .start(start), .cfg_base(cfg_kbase), .cfg_cnt(kv_cnt), .cfg_src(1'b0),
        .rq_v(r1_v), .rq_src(r1_src), .rq_addr(r1_addr), .rq_ready(rq_ready[1]),
        .rs_v(rs_v[1]), .rs_d(rs_d[BW +: BW]),
        .o_valid(kd_valid), .o_ready(kd_ready), .o_data(kd_data));
    ms_rd #(.BW(BW), .PK(1), .FD(FD)) rdks (
        .clk(clk), .rst(rst), .start(start), .cfg_base(cfg_ksbase), .cfg_cnt(ks_cnt), .cfg_src(1'b0),
        .rq_v(r2_v), .rq_src(r2_src), .rq_addr(r2_addr), .rq_ready(rq_ready[2]),
        .rs_v(rs_v[2]), .rs_d(rs_d[2*BW +: BW]),
        .o_valid(ks_valid), .o_ready(ks_ready), .o_data(ks_data));
    ms_rd #(.BW(BW), .PK(1), .FD(FD)) rdv (
        .clk(clk), .rst(rst), .start(start), .cfg_base(cfg_vbase), .cfg_cnt(kv_cnt), .cfg_src(1'b0),
        .rq_v(r3_v), .rq_src(r3_src), .rq_addr(r3_addr), .rq_ready(rq_ready[3]),
        .rs_v(rs_v[3]), .rs_d(rs_d[3*BW +: BW]),
        .o_valid(v_valid), .o_ready(v_ready), .o_data(v_data));

    // ---- K adapter: K data stream + K scale stream -> decode_attn's K port (each token's scale cut as 16 bits out of the scale beat)
    wire k_ready;
    reg [15:0] ab, at; reg [7:0] slot;
    wire k_valid = kd_valid && ks_valid;
    wire kfire = k_valid && k_ready;
    wire tok_end = kfire && (ab == cfg_nbd - 16'd1);
    assign kd_ready = k_ready && ks_valid;
    assign ks_ready = tok_end && (slot == SPT - 1 || at == cfg_l - 16'd1);
    wire [15:0] k_scale = ks_data[slot*16 +: 16];
    always @(posedge clk) begin
        if (rst || start) begin ab <= 0; at <= 0; slot <= 0; end
        else if (kfire) begin
            if (tok_end) begin
                ab <= 0; at <= at + 16'd1;
                slot <= (slot == SPT - 1) ? 8'd0 : slot + 8'd1;
            end else ab <= ab + 16'd1;
        end
    end

    decode_attn #(.DL(DL), .HG(HG)) da (
        .clk(clk), .rst(rst),
        .cfg_nbd(cfg_nbd), .cfg_l(cfg_l), .cfg_s1a(cfg_s1a), .cfg_s2q(cfg_s2q), .cfg_s1b(cfg_s1b),
        .start(start), .busy(busy), .done(done),
        .q_we(q_we), .q_head(q_head), .q_addr(q_addr), .q_data(q_data),
        .sq_we(sq_we), .sq_head(sq_head), .sq_data(sq_data),
        .m2_we(m2_we), .m2_addr(m2_addr), .m2_data(m2_data),
        .k_valid(k_valid), .k_ready(k_ready), .k_data(kd_data), .k_scale(k_scale),
        .v_valid(v_valid), .v_ready(v_ready), .v_data(v_data),
        .o_valid(o_valid), .o_head(o_head), .o_beat(o_beat), .o_data(o_data));
endmodule
