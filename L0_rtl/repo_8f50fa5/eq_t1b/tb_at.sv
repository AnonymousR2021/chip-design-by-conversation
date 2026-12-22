`timescale 1ns/1ps
// attn_top new (qbuf SRAM) vs old: GEMM external (stand-in + synchronous-read score storage omem), compares all writes sent to the GEMM and the config of every start.
module tb_at;
    localparam R = 4, C = `CC, S = `SS, SK = S / 2, BW = S * C * 4;
    reg clk = 0, rst = 1; always #5 clk = ~clk;
    reg [15:0] mb, nb1, ks2, nb2, nval; reg [4:0] s1a, s1b, s2b; reg start = 0;
    wire bn, bo, dn, dno;
    wire N_gs, O_gs, N_aw, O_aw, N_rs, O_rs;
    wire N_rw = 1'b0, O_rw = 1'b0; wire [15:0] N_ra = 0, O_ra = 0; wire [C*16-1:0] N_rd = 0, O_rd = 0;
    wire [15:0] N_ar, O_ar, N_aa, O_aa, N_rsa, O_rsa, N_rsd, O_rsd, N_oa, O_oa;
    wire [4:0] N_s2d, O_s2d; wire [S*8-1:0] N_ad, O_ad;
    wire [15:0] N_k, O_k, N_nb, O_nb, N_nk, O_nk, N_mbs, O_mbs; wire [4:0] N_s1, O_s1; wire [31:0] N_wb, O_wb;
    wire [120:0] N_cf = {N_k, N_nb, N_nk, N_s1, N_wb, N_mbs}, O_cf = {O_k, O_nb, O_nk, O_s1, O_wb, O_mbs};
`define PP(P, GB, GD, OR) \
        .clk(clk), .rst(rst), .cfg_mb(mb), .cfg_ks1(16'd8), .cfg_nb1(nb1), .cfg_ks2(ks2), .cfg_nb2(nb2), .cfg_nvalid(nval), \
        .cfg_s1a(s1a), .cfg_s1b(s1b), .cfg_s2b(s2b), .cfg_wbase1(32'd10), .cfg_wbase2(32'd20), .cfg_mbase2(16'd3), .cfg_wsrc(1'b0), \
        .start(start), .a_we(1'b0), .a_wsel(16'd0), .a_waddr(16'd0), .a_wdata(8'd0), .d_we(1'b0), .d_waddr(32'd0), .d_wdata({BW{1'b0}}), \
        .s_we(1'b0), .s_waddr(32'd0), .s_wdata({BW{1'b0}}), .rs_we(1'b0), .rs_waddr(16'd0), .rs_wdata(16'd0), .s2_we(1'b0), .s2_waddr(16'd0), .s2_wdata(5'd0), \
        .m_we(1'b0), .m_waddr(16'd0), .m_wdata({C*16{1'b0}}), .o_raddr(16'd0), .o_rdata(), \
        .gm_start(P``_gs), .gx_busy(GB), .gx_done(GD), .gx_o_rdata(OR), .gm_o_raddr(P``_oa), \
        .gm_aw_we(P``_aw), .gm_aw_row(P``_ar), .gm_aw_addr(P``_aa), .gm_aw_data(P``_ad), \
        .gm_rs_we(P``_rs), .gm_rs_waddr(P``_rsa), .gm_rs_wdata(P``_rsd), .gm_s2_wdata(P``_s2d), \
        .gm_cfg_ks(P``_k), .gm_cfg_nb(P``_nb), .gm_cfg_nblk(P``_nk), .gm_cfg_shift1(P``_s1), .gm_cfg_wbase(P``_wb), .gm_cfg_mbase(P``_mbs)
    attn_top #(.R(R), .C(C), .S(S), .EXT_GEMM(1)) N (`PP(N, gbn, gdn, ordn), .busy(bn), .done(dn));
    attn_top_old #(.R(R), .C(C), .S(S), .EXT_GEMM(1)) O (`PP(O, gbo, gdo, ordo), .busy(bo), .done(dno));
`include "tb_common.svh"
    integer i, j, n, sd, M, NK;
    initial begin
        if (!$value$plusargs("S=%d", sd)) sd = 1;
        repeat (5) @(posedge clk); rst = 0;
        for (n = 0; n < `NJ; n = n + 1) begin
            mb = 1 + $urandom % 3; M = mb * R;
            do NK = C * SK * (1 + $urandom % 24); while (NK / SK < R || NK > 1024);
            nb1 = NK / C; ks2 = NK / SK; nb2 = 1 + $urandom % 6;
            nval = ($urandom % 2) ? {1'b1, 15'(NK)} : 16'(1 + $urandom % NK);
            s1a = $urandom % 12; s1b = $urandom % 12; s2b = $urandom % 20;
            for (i = 0; i < 4096; i = i + 1) for (j = 0; j < C; j = j + 1) omem[i][j*16 +: 16] = ($urandom % 3 == 0) ? $urandom : $urandom % 4000 - 2000;
            nn = 0; no = 0; cyn = 0; cyo = 0; gsN = 0; gsO = 0;
            @(negedge clk); start = 1; @(negedge clk); start = 0; @(negedge clk);
            while (bn || bo) @(negedge clk);
            repeat (3) @(negedge clk);
            check_job(n, M, 2);
        end
        $display("ATEQUIV C=%0d S=%0d seed=%0d jobs=%0d: errors %0d", C, S, sd, `NJ, errs);
        $finish;
    end
endmodule
