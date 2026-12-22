// shared: GEMM stand-in (busy 9 cycles after start, then done), records every write sent to the GEMM and the config of every start, compared new vs old one by one.
    localparam RW = 400, QN = 60000;
    reg [RW-1:0] qn_ [0:QN-1]; reg [RW-1:0] qo_ [0:QN-1];
    integer nn = 0, no = 0, cyn = 0, cyo = 0, errs = 0, gsN = 0, gsO = 0;
    reg gbn = 0, gdn = 0, gbo = 0, gdo = 0; integer gcn = 0, gco = 0;
    reg [C*16-1:0] omem [0:4095]; reg [C*16-1:0] ordn, ordo;
    always @(posedge clk) begin ordn <= omem[N_oa[11:0]]; ordo <= omem[O_oa[11:0]]; end
`define REC(W, Q, CNT, AW, AR, AA, AD, RS, RSA, RSD, S2D, RW_, RA, RD, GS, CF, GB) \
        if (AW) begin Q[CNT] = {4'd1, AR, AA, AD}; CNT = CNT + 1; end \
        if (RS) begin Q[CNT] = {4'd2, RSA, RSD, S2D}; CNT = CNT + 1; end \
        if (RW_) begin Q[CNT] = {4'd3, RA, RD}; CNT = CNT + 1; end \
        if (GS) begin Q[CNT] = {4'd4, CF}; CNT = CNT + 1; end \
        if (AW && GB) begin errs = errs + 1; $display("%s: A write happened after the GEMM started", W); end
    always @(posedge clk) if (!rst) begin
        gdn <= 0; gdo <= 0;
        if (N_gs) begin gbn <= 1; gcn <= 9; gsN = gsN + 1; end else if (gbn) begin if (gcn == 0) begin gbn <= 0; gdn <= 1; end else gcn <= gcn - 1; end
        if (O_gs) begin gbo <= 1; gco <= 9; gsO = gsO + 1; end else if (gbo) begin if (gco == 0) begin gbo <= 0; gdo <= 1; end else gco <= gco - 1; end
        `REC("new", qn_, nn, N_aw, N_ar, N_aa, N_ad, N_rs, N_rsa, N_rsd, N_s2d, N_rw, N_ra, N_rd, N_gs, N_cf, gbn)
        `REC("old", qo_, no, O_aw, O_ar, O_aa, O_ad, O_rs, O_rsa, O_rsd, O_s2d, O_rw, O_ra, O_rd, O_gs, O_cf, gbo)
        if (bn) cyn = cyn + 1;
        if (bo) cyo = cyo + 1;
    end
    task automatic check_job(input integer n, input integer M, input integer ngs);
        integer i;
        if (nn != no || gsN != ngs || gsO != ngs) begin errs = errs + 1; $display("job %0d: record counts %0d vs %0d, start %0d/%0d", n, nn, no, gsN, gsO); end
        else for (i = 0; i < nn; i = i + 1) if (qn_[i] !== qo_[i]) begin errs = errs + 1; if (errs < 10) $display("job %0d: record %0d differs (type %0d)", n, i, qn_[i][RW-1 -: 4]); end
        if (n < 4) $display("  job %0d: M=%0d, cycles new %0d / old %0d (more %0d)", n, M, cyn, cyo, cyn - cyo);
    endtask
