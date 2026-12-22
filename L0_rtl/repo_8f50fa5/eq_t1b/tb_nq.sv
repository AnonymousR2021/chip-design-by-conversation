`timescale 1ns/1ps
// nq_top new (SRAM buffers) vs old (register arrays) equivalence test: same inputs, compares the order and content of all writes sent to the GEMM (A rows, rscale, shift2).
module tb_nq;
    localparam R = 4, C = `CC, S = `SS, SK = S / 2, BW = S * C * 4;
    reg clk = 0, rst = 1; always #5 clk = ~clk;
    reg [15:0] mb, db, ks; reg [31:0] epsk; reg [15:0] kc; reg [4:0] sa, sg;
    reg start = 0;
    reg x_we = 0, g_we = 0, b_we = 0; reg [15:0] wa; reg [C*16-1:0] wd;
    wire bn, dn, bo, do_;
    // GEMM stand-in: busy GL cycles after start, then done
    reg gbn = 0, gdn = 0, gbo = 0, gdo = 0; integer gcn = 0, gco = 0;
    wire gsn, gso, awn, awo, rsn, rso, s2n, s2o;
    wire [15:0] arn, aro, aan, aao, rsan, rsao, rsdn, rsdo, s2an, s2ao; wire [4:0] s2dn, s2do;
    wire [S*8-1:0] adn, ado;
`define PORTS(GS, GB, GD, AW, AR, AA, AD, RS, RSA, RSD, S2, S2A, S2D) \
        .clk(clk), .rst(rst), .cfg_mb(mb), .cfg_db(db), .cfg_ks(ks), .cfg_nbo(16'd1), .cfg_kc(kc), .cfg_epsk(epsk), .cfg_sa(sa), .cfg_sg(sg), \
        .cfg_nq_s2(5'd11), .cfg_s1(5'd3), .cfg_wbase(32'd0), .cfg_wsrc(1'b0), .cfg_out8(1'b0), .cfg_mbase(16'd0), .start(start), \
        .x_we(x_we), .x_waddr(wa), .x_wdata(wd), .g_we(g_we), .g_waddr(wa), .g_wdata(wd), .b_we(b_we), .b_waddr(wa), .b_wdata(wd), \
        .d_we(1'b0), .d_waddr(32'd0), .d_wdata({BW{1'b0}}), .s_we(1'b0), .s_waddr(32'd0), .s_wdata({BW{1'b0}}), \
        .m_we(1'b0), .m_waddr(16'd0), .m_wdata({C*16{1'b0}}), .o_raddr(16'd0), .o_rdata(), \
        .gm_start(GS), .gx_busy(GB), .gx_done(GD), .gx_o_rdata({C*16{1'b0}}), \
        .gm_aw_we(AW), .gm_aw_row(AR), .gm_aw_addr(AA), .gm_aw_data(AD), \
        .gm_rs_we(RS), .gm_rs_waddr(RSA), .gm_rs_wdata(RSD), .gm_s2_we(S2), .gm_s2_waddr(S2A), .gm_s2_wdata(S2D)
    nq_top #(.R(R), .C(C), .S(S), .EXT_GEMM(1)) N (`PORTS(gsn, gbn, gdn, awn, arn, aan, adn, rsn, rsan, rsdn, s2n, s2an, s2dn), .busy(bn), .done(dn));
    nq_top_old #(.R(R), .C(C), .S(S), .EXT_GEMM(1)) O (`PORTS(gso, gbo, gdo, awo, aro, aao, ado, rso, rsao, rsdo, s2o, s2ao, s2do), .busy(bo), .done(do_));

    localparam QN = 40000;
    reg [64+S*8-1:0] qn_ [0:QN-1]; reg [64+S*8-1:0] qo_ [0:QN-1];
    integer nn = 0, no = 0, cyn, cyo, errs = 0, gsN = 0, gsO = 0;
    always @(posedge clk) if (!rst) begin
        gdn <= 0; gdo <= 0;
        if (gsn) begin gbn <= 1; gcn <= 9; gsN = gsN + 1; end else if (gbn) begin if (gcn == 0) begin gbn <= 0; gdn <= 1; end else gcn <= gcn - 1; end
        if (gso) begin gbo <= 1; gco <= 9; gsO = gsO + 1; end else if (gbo) begin if (gco == 0) begin gbo <= 0; gdo <= 1; end else gco <= gco - 1; end
        // A writes must happen before the GEMM starts (writing A after the start is an error)
        if (awn && gbn) begin errs = errs + 1; $display("new: A write happened after the GEMM started"); end
        if (awn) begin qn_[nn] = {2'd1, 14'd0, arn, aan, 16'd0, adn}; nn = nn + 1; end
        if (rsn) begin qn_[nn] = {2'd2, 14'd0, rsan, rsdn, 11'd0, s2dn, {S*8{1'b0}}}; nn = nn + 1; end
        if (s2n && s2an !== rsan) begin errs = errs + 1; $display("new: s2 address differs"); end
        if (awo) begin qo_[no] = {2'd1, 14'd0, aro, aao, 16'd0, ado}; no = no + 1; end
        if (rso) begin qo_[no] = {2'd2, 14'd0, rsao, rsdo, 11'd0, s2do, {S*8{1'b0}}}; no = no + 1; end
        if (bn) cyn = cyn + 1;
        if (bo) cyo = cyo + 1;
    end
    integer i, m, j, n, sd, M, DM, kind, tot_n = 0, tot_o = 0;
    reg [15:0] v;
    initial begin
        if (!$value$plusargs("S=%d", sd)) sd = 1;
        repeat (5) @(posedge clk); rst = 0;
        for (n = 0; n < `NJ; n = n + 1) begin
            mb = 1 + $urandom % 3; M = mb * R;
            do DM = C * SK * (1 + $urandom % 24); while (DM / SK < R || DM / C > 256 || DM > 2048);
            db = DM / C; ks = DM / SK; kc = $urandom % 4096 + 256; epsk = $urandom % 2000; sa = 10 + $urandom % 6; sg = 12 + $urandom % 4;
            for (m = 0; m < M; m = m + 1) begin
                kind = $urandom % 4;
                for (i = 0; i < db; i = i + 1) begin
                    @(negedge clk); x_we = 1; wa = m * db + i;
                    for (j = 0; j < C; j = j + 1) begin
                        case (kind) 0: v = $urandom % 8000 - 4000; 1: v = $urandom % 31 - 15; 2: v = 0;
                            default: v = ($urandom % 2) ? 16'h8000 : 16'h7fff; endcase
                        wd[j*16 +: 16] = v;
                    end
                end
            end
            @(negedge clk); x_we = 0;
            for (i = 0; i < db; i = i + 1) begin
                @(negedge clk); g_we = 1; wa = i; for (j = 0; j < C; j = j + 1) wd[j*16 +: 16] = 16384 + $urandom % 8000 - 4000;
                @(negedge clk); g_we = 0; b_we = 1; for (j = 0; j < C; j = j + 1) wd[j*16 +: 16] = ($urandom % 2) ? $urandom % 600 - 300 : 0;
                @(negedge clk); b_we = 0;
            end
            nn = 0; no = 0; cyn = 0; cyo = 0; gsN = 0; gsO = 0;
            @(negedge clk); start = 1; @(negedge clk); start = 0;
            @(negedge clk);
            while (bn || bo) @(negedge clk);
            repeat (3) @(negedge clk);
            if (nn != no || gsN != 1 || gsO != 1) begin errs = errs + 1; $display("job %0d: write counts %0d vs %0d, start %0d/%0d", n, nn, no, gsN, gsO); end
            else for (i = 0; i < nn; i = i + 1) if (qn_[i] !== qo_[i]) begin errs = errs + 1; if (errs < 10) $display("job %0d: write %0d differs %h vs %h", n, i, qn_[i], qo_[i]); end
            tot_n = tot_n + cyn; tot_o = tot_o + cyo;
            if (n < 3) $display("  job %0d: M=%0d DB=%0d, cycles new %0d / old %0d (more %0d = %0d x M + %0d)", n, M, db, cyn, cyo, cyn - cyo, (cyn - cyo) / M, (cyn - cyo) % M);
        end
        $display("NQEQUIV C=%0d S=%0d seed=%0d jobs=%0d: errors %0d, total cycles new %0d old %0d", C, S, sd, `NJ, errs, tot_n, tot_o);
        $finish;
    end
endmodule
