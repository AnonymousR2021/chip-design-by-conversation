`timescale 1ns/1ps
module tb_pj;
    localparam R = 4, C = `CC, S = `SS, SK = S / 2, BW = S * C * 4;
    reg clk = 0, rst = 1; always #5 clk = ~clk;
    reg [15:0] mb, di, do_, ks; reg start = 0;
    reg x_we = 0, ri_we = 0; reg [15:0] wa; reg [C*16-1:0] wd;
    wire bn, bo, dn, dno;
    wire N_gs, O_gs, N_aw, O_aw, N_rs, O_rs, N_rw, O_rw;
    wire [15:0] N_ar, O_ar, N_aa, O_aa, N_rsa, O_rsa, N_rsd, O_rsd, N_ra, O_ra, N_oa, O_oa;
    wire [4:0] N_s2d, O_s2d; wire [S*8-1:0] N_ad, O_ad; wire [C*16-1:0] N_rd, O_rd;
    wire [15:0] N_k, O_k, N_nb, O_nb, N_nk, O_nk; wire [4:0] N_s1, O_s1; wire [31:0] N_wb, O_wb;
    wire [100:0] N_cf = {N_k, N_nb, N_nk, N_s1, N_wb}, O_cf = {O_k, O_nb, O_nk, O_s1, O_wb};
`define PP(P, GB, GD, OR) \
        .clk(clk), .rst(rst), .cfg_mb(mb), .cfg_di(di), .cfg_do(do_), .cfg_ks(ks), .cfg_s2(5'd9), .cfg_s1(5'd3), .cfg_wbase(32'd77), .cfg_wsrc(1'b0), \
        .start(start), .x_we(x_we), .x_waddr(wa), .x_wdata(wd), .ri_we(ri_we), .ri_waddr(wa), .ri_wdata(wd), \
        .d_we(1'b0), .d_waddr(32'd0), .d_wdata({BW{1'b0}}), .s_we(1'b0), .s_waddr(32'd0), .s_wdata({BW{1'b0}}), \
        .m_we(1'b0), .m_waddr(16'd0), .m_wdata({C*16{1'b0}}), .o_raddr(16'd0), .o_rdata(), \
        .gm_start(P``_gs), .gx_busy(GB), .gx_done(GD), .gx_o_rdata(OR), .gm_o_raddr(P``_oa), \
        .gm_aw_we(P``_aw), .gm_aw_row(P``_ar), .gm_aw_addr(P``_aa), .gm_aw_data(P``_ad), \
        .gm_rs_we(P``_rs), .gm_rs_waddr(P``_rsa), .gm_rs_wdata(P``_rsd), .gm_s2_wdata(P``_s2d), \
        .gm_r_we(P``_rw), .gm_r_waddr(P``_ra), .gm_r_wdata(P``_rd), \
        .gm_cfg_ks(P``_k), .gm_cfg_nb(P``_nb), .gm_cfg_nblk(P``_nk), .gm_cfg_shift1(P``_s1), .gm_cfg_wbase(P``_wb)
    pj_top #(.R(R), .C(C), .S(S), .EXT_GEMM(1)) N (`PP(N, gbn, gdn, ordn), .busy(bn), .done(dn));
    pj_top_old #(.R(R), .C(C), .S(S), .EXT_GEMM(1)) O (`PP(O, gbo, gdo, ordo), .busy(bo), .done(dno));
`include "tb_common.svh"
    integer i, m, j, n, sd, M, K, kind;
    initial begin
        if (!$value$plusargs("S=%d", sd)) sd = 1;
        repeat (5) @(posedge clk); rst = 0;
        for (n = 0; n < `NJ; n = n + 1) begin
            mb = 1 + $urandom % 3; M = mb * R;
            do K = C * SK * (1 + $urandom % 24); while (K / SK < R || K > 2048 || M * (K / C) > 4096);
            di = K / C; ks = K / SK; do_ = 1 + $urandom % 12;
            for (i = 0; i < M * di; i = i + 1) begin
                @(negedge clk); x_we = 1; wa = i; kind = (i / di) % 4;
                for (j = 0; j < C; j = j + 1) wd[j*16 +: 16] = kind == 0 ? $urandom % 8000 - 4000 : kind == 1 ? $urandom % 31 - 15 : kind == 2 ? 0 : (($urandom % 2) ? 16'h8000 : 16'h7fff);
            end
            @(negedge clk); x_we = 0;
            for (i = 0; i < M * do_; i = i + 1) begin
                @(negedge clk); ri_we = 1; wa = i; for (j = 0; j < C; j = j + 1) wd[j*16 +: 16] = $urandom;
            end
            @(negedge clk); ri_we = 0;
            nn = 0; no = 0; cyn = 0; cyo = 0; gsN = 0; gsO = 0;
            @(negedge clk); start = 1; @(negedge clk); start = 0; @(negedge clk);
            while (bn || bo) @(negedge clk);
            repeat (3) @(negedge clk);
            check_job(n, M, 1);
        end
        $display("PJEQUIV C=%0d S=%0d seed=%0d jobs=%0d: errors %0d", C, S, sd, `NJ, errs);
        $finish;
    end
endmodule
