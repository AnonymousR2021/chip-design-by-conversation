`timescale 1ns/1ps
// mlp_top new vs old, each with an internal gemm_top5 (EXT_GEMM=0, as in test_mlp): compares the entire final output omem and the cycles.
module tb_mlpg;
    localparam R = 4, C = `CC, S = `SS, BW = S * C * 4;
    reg clk = 0, rst = 1; always #5 clk = ~clk;
    reg [15:0] mb, db, nbf, ksm, ksf, kc; reg [31:0] epsk; reg [4:0] sa, sg, gsh; reg i8; reg start = 0;
    reg x_we = 0, g_we = 0, b_we = 0, d_we = 0, m_we = 0; reg [15:0] wa; reg [C*16-1:0] wd; reg [31:0] dwa; reg [BW-1:0] dwd;
    reg [15:0] oa = 0; wire [C*16-1:0] odn, odo;
    wire bn, bo, dn, dno;
`define PP \
        .clk(clk), .rst(rst), .cfg_mb(mb), .cfg_db(db), .cfg_nbf(nbf), .cfg_ks_m(ksm), .cfg_ks_f(ksf), .cfg_kc(kc), .cfg_epsk(epsk), \
        .cfg_sa(sa), .cfg_sg(sg), .cfg_nq_s2(5'd11), .cfg_s2h(5'd10), .cfg_gsh(gsh), .cfg_s1g(5'd9), .cfg_s1u(5'd9), .cfg_s1d(5'd9), \
        .cfg_wbase_g(32'd0), .cfg_wbase_u(32'd1024), .cfg_wbase_d(32'd2048), .cfg_i8(i8), .cfg_wsrc(1'b0), \
        .start(start), .x_we(x_we), .x_waddr(wa), .x_wdata(wd), .g_we(g_we), .g_waddr(wa), .g_wdata(wd), .b_we(b_we), .b_waddr(wa), .b_wdata(wd), \
        .d_we(d_we), .d_waddr(dwa), .d_wdata(dwd), .s_we(1'b0), .s_waddr(32'd0), .s_wdata({BW{1'b0}}), \
        .m_we(m_we), .m_waddr(wa), .m_wdata(wd), .o_raddr(oa), \
        .gx_busy(1'b0), .gx_done(1'b0), .gx_o_rdata({C*16{1'b0}})
    mlp_top #(.R(R), .C(C), .S(S), .EXT_GEMM(0)) N (`PP, .o_rdata(odn), .busy(bn), .done(dn));
    mlp_top_o #(.R(R), .C(C), .S(S), .EXT_GEMM(0)) O (`PP, .o_rdata(odo), .busy(bo), .done(dno));
    integer i, j, n, sd, M, DM, F, sk, kind, errs = 0, cyn, cyo, tn, to;
    always @(posedge clk) begin if (bn) cyn = cyn + 1; if (bo) cyo = cyo + 1; end
    initial begin
        if (!$value$plusargs("S=%d", sd)) sd = 1;
        repeat (5) @(posedge clk); rst = 0;
        for (n = 0; n < `NJ; n = n + 1) begin
            mb = 1 + $urandom % 2; M = mb * R; i8 = $urandom % 2; sk = i8 ? S / 2 : S;
            do DM = C * sk * (1 + $urandom % 6); while (DM / sk < R);
            do F = C * sk * (1 + $urandom % 6); while (F / sk < R);
            db = DM / C; nbf = F / C; ksm = DM / sk; ksf = F / sk;
            kc = $urandom % 4096 + 256; epsk = $urandom % 2000; sa = 10 + $urandom % 6; sg = 12 + $urandom % 4; gsh = 4 + $urandom % 10;
            for (i = 0; i < 3072; i = i + 1) begin @(negedge clk); d_we = 1; dwa = i; for (j = 0; j < BW / 32; j = j + 1) dwd[j*32 +: 32] = $urandom; end
            @(negedge clk); d_we = 0;
            for (i = 0; i < 2 * nbf + db; i = i + 1) begin @(negedge clk); m_we = 1; wa = i; for (j = 0; j < C; j = j + 1) wd[j*16 +: 16] = 64 + $urandom % 236; end
            @(negedge clk); m_we = 0;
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
            cyn = 0; cyo = 0;
            @(negedge clk); start = 1; @(negedge clk); start = 0; @(negedge clk);
            tn = 0;
            while ((bn || bo) && tn < 400000) begin @(negedge clk); tn = tn + 1; end
            if (tn >= 400000) begin errs = errs + 1; $display("job %0d: timeout new busy=%0d state=%0d / old busy=%0d state=%0d", n, bn, N.state, bo, O.state); end
            for (i = 0; i < db * M; i = i + 1) begin
                @(negedge clk); oa = i; @(negedge clk); @(negedge clk);
                if (odn !== odo) begin errs = errs + 1; if (errs < 8) $display("job %0d i8=%0d: output %0d differs %h vs %h", n, i8, i, odn, odo); end
            end
            if (cyn != cyo) begin errs = errs + 1; $display("job %0d: cycles differ new %0d old %0d", n, cyn, cyo); end
            if (n < 4) $display("  job %0d i8=%0d M=%0d DB=%0d NBF=%0d: cycles new %0d / old %0d (more %0d)", n, i8, M, db, nbf, cyn, cyo, cyn - cyo);
        end
        $display("MLPGEQUIV C=%0d S=%0d seed=%0d jobs=%0d: errors %0d", C, S, sd, `NJ, errs);
        $finish;
    end
endmodule
