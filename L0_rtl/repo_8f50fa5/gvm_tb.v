`timescale 1ns/1ps
// gvm_tb: test top of step 3 = mem_sys (3 read channels) + two stream readers + gemv_g128.
//   Channel 0: driven directly by the test, emulating a GEMM competing for bandwidth (random requests);
//   Channel 1: weight stream (GEMM layout, cfg_nt * cfg_k/KP beats from cfg_wbase, storage cfg_wsrc);
//   Channel 2: g128 scale stream (DRAM, from cfg_sbase; each scale entry is SPB = 4/S beats joined into C*16 bits).
module gvm_tb #(
    parameter C = 4, parameter S = 2, parameter LAT = 4, parameter THR = 1, parameter SLAT = 1, parameter FD = 16
) (
    input clk, input rst,
    input dw_we, input [31:0] dw_addr, input [S*C*4-1:0] dw_data,
    input sw_we, input [31:0] sw_addr, input [S*C*4-1:0] sw_data,
    input n_v, input n_src, input [31:0] n_addr, output n_ready, output n_rs_v,
    input [15:0] cfg_k, input [3:0] cfg_glog2, input [15:0] cfg_nt,
    input [15:0] cfg_rscale, input [5:0] cfg_shift, input cfg_int8, input cfg_pc, input [4:0] cfg_s1,
    input [31:0] cfg_wbase, input [31:0] cfg_sbase, input cfg_wsrc,
    input x_we, input [15:0] x_waddr, input [7:0] x_wdata,
    input start, output busy, output done,
    output y_valid, output [15:0] y_tile, output [C*16-1:0] y_data
);
    localparam BW = S * C * 4;
    localparam SPB = 4 / S;                       // beats per scale entry (C*16 bits); requires S = 1, 2, 4
    wire [15:0] kp = (cfg_int8 && S > 1) ? (S / 2) : S;
    wire [31:0] w_cnt = cfg_nt * (cfg_k / kp);
    wire [31:0] s_cnt = cfg_pc ? (cfg_nt * SPB) : (cfg_nt * (cfg_k >> cfg_glog2) * SPB);   // per-channel: one entry per block

    wire [2:0] rq_v, rq_src, rq_ready, rs_v;
    wire [95:0] rq_addr;
    wire [3*BW-1:0] rs_d;
    wire r1_v, r1_src, r2_v, r2_src; wire [31:0] r1_addr, r2_addr;
    assign rq_v = {r2_v, r1_v, n_v};
    assign rq_src = {r2_src, r1_src, n_src};
    assign rq_addr = {r2_addr, r1_addr, n_addr};
    assign n_ready = rq_ready[0];
    assign n_rs_v = rs_v[0];
    mem_sys #(.BW(BW), .NCH(3), .LAT(LAT), .THR(THR), .SLAT(SLAT)) msys (
        .clk(clk), .rst(rst),
        .dw_we(dw_we), .dw_addr(dw_addr), .dw_data(dw_data),
        .sw_we(sw_we), .sw_addr(sw_addr), .sw_data(sw_data),
        .rq_v(rq_v), .rq_src(rq_src), .rq_addr(rq_addr), .rq_ready(rq_ready),
        .rs_v(rs_v), .rs_d(rs_d));

    wire w_valid, w_ready, s_valid, s_ready;
    wire [BW-1:0] w_data; wire [C*16-1:0] s_data;
    ms_rd #(.BW(BW), .PK(1), .FD(FD)) rdw (
        .clk(clk), .rst(rst), .start(start), .cfg_base(cfg_wbase), .cfg_cnt(w_cnt), .cfg_src(cfg_wsrc),
        .rq_v(r1_v), .rq_src(r1_src), .rq_addr(r1_addr), .rq_ready(rq_ready[1]),
        .rs_v(rs_v[1]), .rs_d(rs_d[BW +: BW]),
        .o_valid(w_valid), .o_ready(w_ready), .o_data(w_data));
    ms_rd #(.BW(BW), .PK(SPB), .FD(FD)) rds (
        .clk(clk), .rst(rst), .start(start), .cfg_base(cfg_sbase), .cfg_cnt(s_cnt), .cfg_src(1'b0),
        .rq_v(r2_v), .rq_src(r2_src), .rq_addr(r2_addr), .rq_ready(rq_ready[2]),
        .rs_v(rs_v[2]), .rs_d(rs_d[2*BW +: BW]),
        .o_valid(s_valid), .o_ready(s_ready), .o_data(s_data));

    gemv_g128 #(.NL(C), .S(S)) gv (
        .clk(clk), .rst(rst),
        .cfg_k(cfg_k), .cfg_glog2(cfg_glog2), .cfg_nt(cfg_nt), .cfg_rscale(cfg_rscale), .cfg_shift(cfg_shift), .cfg_int8(cfg_int8), .cfg_pc(cfg_pc), .cfg_s1(cfg_s1),
        .start(start), .busy(busy), .done(done),
        .x_we(x_we), .x_waddr(x_waddr), .x_wdata(x_wdata), .xb_we(1'b0), .xb_addr(16'd0), .xb_data({C*8{1'b0}}),
        .w_valid(w_valid), .w_ready(w_ready), .w_data(w_data),
        .s_valid(s_valid), .s_ready(s_ready), .s_data(s_data),
        .y_valid(y_valid), .y_tile(y_tile), .y_data(y_data));
endmodule
