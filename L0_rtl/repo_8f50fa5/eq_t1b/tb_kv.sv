`timescale 1ns/1ps
// kv_prep new (SRAM) vs old: same inputs, the order and content of all writes compared per port (A storage / weight source / mult / rscale+shift2 / KV export).
module tb_kv;
    localparam R = 4, C = `CC, S = `SS, SK = S / 2, BW = S * C * 4;
    reg clk = 0, rst = 1; always #5 clk = ~clk;
    reg [15:0] mtok, ntok, db, ks1, ks2, nb2, nkc; reg [4:0] s2q, nsa, nsgq, nsgk; reg wsrc, qkn, kvx; reg [31:0] wb2, nepsq, nepsk;
    reg start = 0; reg pm_we = 0; reg [2:0] pm_sel; reg [15:0] pm_wa; reg [C*16-1:0] pm_wd;
    wire dn, do_;
`define KP(P) \
        .clk(clk), .rst(rst), .cfg_mtok(mtok), .cfg_ntok(ntok), .cfg_db(db), .cfg_ks1(ks1), .cfg_ks2(ks2), .cfg_nb2(nb2), .cfg_s2q(s2q), \
        .cfg_wsrc(wsrc), .cfg_wbase2(wb2), .cfg_qkn(qkn), .cfg_nkc(nkc), .cfg_nsa(nsa), .cfg_nepsq(nepsq), .cfg_nsgq(nsgq), .cfg_nepsk(nepsk), .cfg_nsgk(nsgk), \
        .start(start), .pm_we(pm_we), .pm_sel(pm_sel), .pm_waddr(pm_wa), .pm_wdata(pm_wd), \
        .a_we(P``a), .a_wsel(P``as), .a_waddr(P``aa), .a_wdata(P``ad), .s_we(P``s), .s_waddr(P``sa), .s_wdata(P``sd), \
        .d_we(P``d), .d_waddr(P``da), .d_wdata(P``dd), .m_we(P``m), .m_waddr(P``ma), .m_wdata(P``md), \
        .rs_we(P``r), .rs_waddr(P``ra), .rs_wdata(P``rd), .s2_we(P``2), .s2_waddr(P``2a), .s2_wdata(P``2d), \
        .cfg_kvx(kvx), .cfg_kxk(32'h1000), .cfg_kxs(32'h2000), .cfg_kxv(32'h3000), .kx_we(P``x), .kx_addr(P``xa), .kx_data(P``xd)
`define KW(P) wire P``a, P``s, P``d, P``m, P``r, P``2, P``x; wire [15:0] P``as, P``aa, P``ma, P``ra, P``rd, P``2a; wire [7:0] P``ad; \
        wire [31:0] P``sa, P``da, P``xa; wire [BW-1:0] P``sd, P``dd, P``xd; wire [C*16-1:0] P``md; wire [4:0] P``2d;
    `KW(N_) `KW(O_)
    kv_prep #(.R(R), .C(C), .S(S)) N (`KP(N_), .done(dn));
    kv_prep_old #(.R(R), .C(C), .S(S)) O (`KP(O_), .done(do_));
    localparam QN = 40000, NQ = 5;
    reg [255:0] qn_ [0:NQ-1][0:QN-1]; reg [255:0] qo_ [0:NQ-1][0:QN-1];
    integer cn [0:NQ-1]; integer co [0:NQ-1];
    integer k, errs = 0, cyn, cyo, run = 0;
    task automatic pushn(input integer q, input [255:0] v); begin qn_[q][cn[q]] = v; cn[q] = cn[q] + 1; end endtask
    task automatic pusho(input integer q, input [255:0] v); begin qo_[q][co[q]] = v; co[q] = co[q] + 1; end endtask
    always @(posedge clk) if (!rst) begin
        if (N_a) pushn(0, {N_as, N_aa, N_ad}); if (O_a) pusho(0, {O_as, O_aa, O_ad});
        if (N_s || N_d) pushn(1, {N_s, N_d, N_s ? N_sa : N_da, N_s ? N_sd : N_dd}); if (O_s || O_d) pusho(1, {O_s, O_d, O_s ? O_sa : O_da, O_s ? O_sd : O_dd});
        if (N_m) pushn(2, {N_ma, N_md}); if (O_m) pusho(2, {O_ma, O_md});
        if (N_r) pushn(3, {N_ra, N_rd, N_2, N_2a, N_2d}); if (O_r) pusho(3, {O_ra, O_rd, O_2, O_2a, O_2d});
        if (N_x) pushn(4, {N_xa, N_xd}); if (O_x) pusho(4, {O_xa, O_xd});
        if (run && !dn) cyn = cyn + 1;
        if (run && !do_) cyo = cyo + 1;
    end
    integer i, j, n, sd, D, sel, depth;
    initial begin
        if (!$value$plusargs("S=%d", sd)) sd = 1;
        repeat (5) @(posedge clk); rst = 0;
        for (n = 0; n < `NJ; n = n + 1) begin
            qkn = $urandom % 2; kvx = (S == 2) ? $urandom % 2 : 0; wsrc = $urandom % 2;
            do db = 2 * (1 + $urandom % 12); while (db % SK != 0 || db * C > 512 || db > 64);
            D = db * C; mtok = R * (1 + $urandom % 3); ntok = C * SK * (1 + $urandom % 3);
            ks1 = D / SK; ks2 = ntok / SK; nb2 = db; s2q = $urandom % 20; wb2 = 32'd500;
            nkc = $urandom % 2048 + 256; nsa = 10 + $urandom % 5; nsgq = 12 + $urandom % 3; nsgk = 12 + $urandom % 3; nepsq = $urandom % 500; nepsk = $urandom % 500;
            for (sel = 0; sel < 7; sel = sel + 1) begin
                depth = (sel <= 2) ? ((sel == 0 ? mtok : ntok) * db) : (sel <= 4) ? (((mtok > ntok) ? mtok : ntok) * db / 2) : db;
                for (i = 0; i < depth; i = i + 1) begin
                    @(negedge clk); pm_we = 1; pm_sel = sel; pm_wa = i;
                    for (j = 0; j < C; j = j + 1)
                        pm_wd[j*16 +: 16] = (sel == 2) ? {{8{1'b0}}, 8'($urandom)} : (sel >= 5) ? 16384 + $urandom % 8000 - 4000 :
                                            (sel >= 3) ? $urandom : (($urandom % 4 == 0) ? $urandom % 31 - 15 : $urandom % 16000 - 8000);
                    if (sel == 2) for (j = 0; j < C; j = j + 1) pm_wd[j*16 +: 16] = {{8{pm_wd[j*16+7]}}, pm_wd[j*16 +: 8]};
                end
            end
            @(negedge clk); pm_we = 0;
            for (k = 0; k < NQ; k = k + 1) begin cn[k] = 0; co[k] = 0; end
            cyn = 0; cyo = 0;
            @(negedge clk); start = 1; run = 1; @(negedge clk); start = 0;
            i = 0; while ((!dn || !do_) && i < 300000) begin @(negedge clk); i = i + 1; end
            run = 0;
            if (i >= 300000) begin errs = errs + 1; $display("job %0d: timeout new state %0d / old state %0d", n, N.state, O.state); end
            for (k = 0; k < NQ; k = k + 1) begin
                if (cn[k] != co[k]) begin errs = errs + 1; $display("job %0d port %0d: write counts %0d vs %0d", n, k, cn[k], co[k]); end
                else for (i = 0; i < cn[k]; i = i + 1) if (qn_[k][i] !== qo_[k][i]) begin errs = errs + 1; if (errs < 10) $display("job %0d port %0d record %0d differs", n, k, i); end
            end
            if (n < 6) $display("  job %0d qkn=%0d kvx=%0d DB=%0d M=%0d N=%0d: cycles new %0d / old %0d (more %0d), writes A %0d W %0d M %0d RS %0d KX %0d",
                n, qkn, kvx, db, mtok, ntok, cyn, cyo, cyn - cyo, cn[0], cn[1], cn[2], cn[3], cn[4]);
        end
        $display("KVEQUIV C=%0d S=%0d seed=%0d jobs=%0d: errors %0d", C, S, sd, `NJ, errs);
        $finish;
    end
endmodule
