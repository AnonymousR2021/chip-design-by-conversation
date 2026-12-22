`timescale 1ns/1ps
module tb_mlp;
    localparam R = 4, C = `CC, S = `SS, BW = S * C * 4;
    reg clk = 0, rst = 1; always #5 clk = ~clk;
    reg [15:0] mb, db, nbf, ksm, ksf, kc; reg [31:0] epsk; reg [4:0] sa, sg, gsh; reg i8; reg start = 0;
    reg x_we = 0, g_we = 0, b_we = 0; reg [15:0] wa; reg [C*16-1:0] wd;
    wire bn, bo, dn, dno;
    wire N_gs, O_gs, N_aw, O_aw, N_rs, O_rs, N_rw, O_rw;
    wire [15:0] N_ar, O_ar, N_aa, O_aa, N_rsa, O_rsa, N_rsd, O_rsd, N_ra, O_ra, N_oa, O_oa;
    wire [4:0] N_s2d, O_s2d; wire [S*8-1:0] N_ad, O_ad; wire [C*16-1:0] N_rd, O_rd;
    wire [15:0] N_k, O_k, N_nb, O_nb, N_nk, O_nk, N_mbs, O_mbs; wire [4:0] N_s1, O_s1; wire [31:0] N_wb, O_wb;
    wire N_o8, O_o8, N_ge, O_ge, N_re, O_re;
    wire [120:0] N_cf = {N_k, N_nb, N_nk, N_s1, N_wb, N_mbs, N_o8, N_ge, N_re}, O_cf = {O_k, O_nb, O_nk, O_s1, O_wb, O_mbs, O_o8, O_ge, O_re};
`define PP(P, GB, GD, OR) \
        .clk(clk), .rst(rst), .cfg_mb(mb), .cfg_db(db), .cfg_nbf(nbf), .cfg_ks_m(ksm), .cfg_ks_f(ksf), .cfg_kc(kc), .cfg_epsk(epsk), \
        .cfg_sa(sa), .cfg_sg(sg), .cfg_nq_s2(5'd11), .cfg_s2h(5'd10), .cfg_gsh(gsh), .cfg_s1g(5'd2), .cfg_s1u(5'd3), .cfg_s1d(5'd4), \
        .cfg_wbase_g(32'd10), .cfg_wbase_u(32'd20), .cfg_wbase_d(32'd30), .cfg_i8(i8), .cfg_wsrc(1'b0), \
        .start(start), .x_we(x_we), .x_waddr(wa), .x_wdata(wd), .g_we(g_we), .g_waddr(wa), .g_wdata(wd), .b_we(b_we), .b_waddr(wa), .b_wdata(wd), \
        .d_we(1'b0), .d_waddr(32'd0), .d_wdata({BW{1'b0}}), .s_we(1'b0), .s_waddr(32'd0), .s_wdata({BW{1'b0}}), \
        .m_we(1'b0), .m_waddr(16'd0), .m_wdata({C*16{1'b0}}), .o_raddr(16'd0), .o_rdata(), \
        .gm_start(P``_gs), .gx_busy(GB), .gx_done(GD), .gx_o_rdata(OR), .gm_o_raddr(P``_oa), \
        .gm_aw_we(P``_aw), .gm_aw_row(P``_ar), .gm_aw_addr(P``_aa), .gm_aw_data(P``_ad), \
        .gm_rs_we(P``_rs), .gm_rs_waddr(P``_rsa), .gm_rs_wdata(P``_rsd), .gm_s2_wdata(P``_s2d), \
        .gm_r_we(P``_rw), .gm_r_waddr(P``_ra), .gm_r_wdata(P``_rd), \
        .gm_cfg_ks(P``_k), .gm_cfg_nb(P``_nb), .gm_cfg_nblk(P``_nk), .gm_cfg_shift1(P``_s1), .gm_cfg_wbase(P``_wb), \
        .gm_cfg_mbase(P``_mbs), .gm_cfg_out8(P``_o8), .gm_cfg_gelu(P``_ge), .gm_cfg_res(P``_re)
    mlp_top #(.R(R), .C(C), .S(S), .EXT_GEMM(1)) N (`PP(N, gbn, gdn, ordn), .busy(bn), .done(dn));
    mlp_top_old #(.R(R), .C(C), .S(S), .EXT_GEMM(1)) O (`PP(O, gbo, gdo, ordo), .busy(bo), .done(dno));
`include "tb_common.svh"
    integer i, m, j, n, sd, M, DM, F, sk, kind;
    initial begin
        if (!$value$plusargs("S=%d", sd)) sd = 1;
        repeat (5) @(posedge clk); rst = 0;
        for (n = 0; n < `NJ; n = n + 1) begin
            mb = 1 + $urandom % 3; M = mb * R; i8 = $urandom % 2; sk = i8 ? S / 2 : S;
            do DM = C * sk * (1 + $urandom % 16); while (DM / sk < R || DM / C > 256 || M * (DM / C) > 4096 || DM > 2048);
            do F = C * sk * (1 + $urandom % 20); while (F / sk < R || F / C > 256 || F > 2048 || (F / C) * M > 1024);
            db = DM / C; nbf = F / C; ksm = DM / sk; ksf = F / sk;
            kc = $urandom % 4096 + 256; epsk = $urandom % 2000; sa = 10 + $urandom % 6; sg = 12 + $urandom % 4; gsh = 4 + $urandom % 10;
            for (i = 0; i < 4096; i = i + 1) for (j = 0; j < C; j = j + 1) omem[i][j*16 +: 16] = $urandom;
            for (i = 0; i < M * db; i = i + 1) begin
                @(negedge clk); x_we = 1; wa = i; kind = (i / db) % 4;
                for (j = 0; j < C; j = j + 1) wd[j*16 +: 16] = kind == 0 ? $urandom % 8000 - 4000 : kind == 1 ? $urandom % 31 - 15 : kind == 2 ? 0 : (($urandom % 2) ? 16'h8000 : 16'h7fff);
            end
            @(negedge clk); x_we = 0;
            for (i = 0; i < db; i = i + 1) begin
                @(negedge clk); g_we = 1; wa = i; for (j = 0; j < C; j = j + 1) wd[j*16 +: 16] = 16384 + $urandom % 8000 - 4000;
                @(negedge clk); g_we = 0; b_we = 1; for (j = 0; j < C; j = j + 1) wd[j*16 +: 16] = ($urandom % 2) ? $urandom % 600 - 300 : 0;
                @(negedge clk); b_we = 0;
            end
            nn = 0; no = 0; cyn = 0; cyo = 0; gsN = 0; gsO = 0;
            @(negedge clk); start = 1; @(negedge clk); start = 0; @(negedge clk);
            while (bn || bo) @(negedge clk);
            repeat (3) @(negedge clk);
            check_job(n, M, 3);
        end
        $display("MLPEQUIV C=%0d S=%0d seed=%0d jobs=%0d: errors %0d", C, S, sd, `NJ, errs);
        $finish;
    end
endmodule
