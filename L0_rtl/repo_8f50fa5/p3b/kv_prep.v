`timescale 1ns/1ps
`include "sram_1r1w.v"
// kv_prep: pre-processing bridge of the attention engine (RoPE -> per-token quantization -> write Q / K / V in the layout the attention engine requires).
//   Input (loaded by the host, behavioral model): qmem / kmem / vmem[t*DB + b] = beat b of token t's projection result (C INT16 per beat, head dim D = DB*C;
//     V is INT8 sign-extended -- V uses static per-channel scaling, the fused output of the V GEMM gives INT8 directly, so it is not quantized again);
//     csmem / snmem[t*DBH + b] = RoPE cos / sin (Q1.15), DBH = DB/2, half-split style: on (x[i], x[i + D/2]).
//   Q rows: RoPE -> rowquant -> INT8; scale written to that row's rscale in the attention engine, cfg_s2q to that row's shift2, bytes written to A storage
//         (bank s*R+i, address mb*KS1+kk = q[(s/2)*KS1+kk], narrow port 1 byte/cycle).
//   K rows: RoPE -> rowquant -> INT8; scales collected C at a time then written to the mult table (entry nb, column = key); INT8 collected C rows at a time then split into high/low nibbles,
//         written to the weight source in the K^T layout (address nb*KS1+kk, content K[nb*C+j][p*KS1+kk]).
//   V rows: collected SK rows at a time (SK = S/2), then written to the weight source in the V layout (address wbase2 + nb2*KS2 + g, content V[g*SK+p][nb2*C+j]).
//   QK-norm (cfg_qkn=1, Qwen3 / Gemma3): Q / K rows first go through RMSNorm (rmsnorm unit, b=0), gain tables gq / gk (pm_sel 5 / 6),
//     Q uses cfg_nepsq / cfg_nsgq, K uses cfg_nepsk / cfg_nsgk, sharing cfg_nkc / cfg_nsa; results go into nbuf and RoPE reads from nbuf instead.
//     With cfg_qkn=0 it is cycle-identical to the original. Each row takes 2*DB + about 15 extra cycles.
//   Requirements: DB even, KS1 = D/SK, KS2 = N/SK, N a multiple of C and SK; the K^T weight source starts at address 0.
// T1b: all buffers are SRAM macros (sram_1r1w, synchronous read: address this cycle, data next cycle). Results bit-identical to the original, slightly more cycles:
//   - valid / last into rmsnorm / rope / rowquant one cycle later, aligned with the SRAM data; each output port (A write / weight-source write / KV export) one cycle later.
//   - RoPE needs two values per cycle (x[b], x[b + D/2]): with QK-norm nbuf is split into two SRAMs (front / back halves), full speed; without QK-norm both values are
//     in the same qmem / kmem, read over two cycles (RoPE section at half speed, DB/2 extra cycles per row).
//   - rbuf (rope writes two per cycle) is also split into front / back halves.
//   - K^T transpose: K_KST used to copy a whole qrow into kbuf in one cycle; now during K-row quantization rowquant's C bytes per cycle are written straight into kbuf,
//     kbuf is split into C*SK blocks by (column j = t%C, slice p), one word of C bytes per block; K_KEB reads one word per block per cycle. Extra requirement DB % SK == 0.
//   - vbuf split into SK blocks (one word of C bytes per block). One extra final cycle K_FIN, so done is given only after the last weight write has landed.
// P3: batch streaming. nbt tokens per batch (nbt = min(NTB, buffer capacity / words per token, remaining tokens)); each section is done for the whole batch before the next section:
//   [QK-norm first pass] -> [QK-norm second pass (waits by index until ready)] -> [RoPE] -> [quantization first pass] -> [quantization second pass (waits by index until ready)].
//   rmsnorm / rowquant use batch mode (QD=2): each row's result stored in a table by in-batch index, the pipelined divider accepts one row per cycle; each section's fixed wait is paid once per batch.
//   nbuf / rbuf store the whole batch at (in-batch index * words per token + beat index). Quantization outputs are routed directly by the output-side counters (which token / which beat):
//   Q: wide-word write to A storage + that row's rscale / shift2; K: write kbuf (K^T transpose) + K scale; every C tokens a separate small state machine does KEM / KEB
//   (meanwhile the second pass of the next group pauses issuing, so kbuf is not overwritten); the K rows of the KV export (kvx) come straight from the quantization output, the issue side leaves one empty cycle before the K-scale beat.
//   Each port's write order and content are exactly the same as the per-token version; only the timing differs. The V section is unchanged.
module kv_prep #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter XDEPTH = 4096, parameter DBMAX = 64, parameter DMAX = 512, parameter RNLUT = "rsqrt_lut.hex",
    parameter NTB = 16                     // P3: max tokens per batch (= number of rmsnorm / rowquant result table entries)
) (
    input clk, input rst,
    input [15:0] cfg_mtok, input [15:0] cfg_ntok, input [15:0] cfg_db, input [15:0] cfg_ks1, input [15:0] cfg_ks2,
    input [15:0] cfg_nb2, input [4:0] cfg_s2q, input cfg_wsrc, input [31:0] cfg_wbase2,
    input cfg_qkn, input [15:0] cfg_nkc, input [4:0] cfg_nsa,
    input [15:0] cfg_rh,   // P2: when a head occupies a single beat (cfg_db = 1, head dim D <= C), the RoPE pairing distance = D/2 (lane j pairs with lane j+D/2 within the beat); unused for head dim >= 2C
    input [31:0] cfg_nepsq, input [4:0] cfg_nsgq, input [31:0] cfg_nepsk, input [4:0] cfg_nsgk,
    input start, output reg done,
    input pm_we, input [2:0] pm_sel, input [15:0] pm_waddr, input [C*16-1:0] pm_wdata,
    output a_we, output [15:0] a_wsel, output [15:0] a_waddr, output [7:0] a_wdata,
    output qa_we, output [15:0] qa_row, output [15:0] qa_addr, output [C*8-1:0] qa_data,   // P1: Q-row wide-word write to A storage (C bytes per cycle)
    output s_we, output [31:0] s_waddr, output [S*C*4-1:0] s_wdata,
    output d_we, output [31:0] d_waddr, output [S*C*4-1:0] d_wdata,
    output m_we, output [15:0] m_waddr, output [C*16-1:0] m_wdata,
    output rs_we, output [15:0] rs_waddr, output [15:0] rs_wdata,
    output s2_we, output [15:0] s2_waddr, output [4:0] s2_wdata,
    // KV export (for decode, cfg_kvx = 1 and S = 2): each token's K row (INT8 after RoPE + quantization) / K scale / V row written to DRAM in the decode KV-cache layout:
    //   K: cfg_kxk + t*DB + b (C INT8 per beat), K scale: 16-bit slot t%SPT of cfg_kxs + t/SPT (full-beat write, slots after this section filled with 0), V: cfg_kxv + t*DB + b.
    //   kx_* is a separate DRAM write port (absolute addresses, no area offset). Not exported when unconnected (z) or 0.
    input cfg_kvx, input [31:0] cfg_kxk, input [31:0] cfg_kxs, input [31:0] cfg_kxv,
    output kx_we, output [31:0] kx_addr, output [S*C*4-1:0] kx_data
);
    localparam SK = S / 2;
    localparam K_IDLE = 0, K_BI = 1, K_N1 = 2, K_N2 = 3, K_N2W = 4, K_RS = 5, K_RW = 6, K_P1 = 7, K_P2 = 8, K_P2W = 9,
               K_VLD = 12, K_VEB = 13, K_FIN = 20, K_W0 = 21;
    localparam SPT = (S * C * 4 >= 16) ? (S * C * 4 / 16) : 1;     // tokens per K-scale beat
    localparam HB = DBMAX / 2;                                       // depth of each half of nbuf / rbuf (whole batch)
    localparam KBD = (DMAX / (SK * C)) > 0 ? DMAX / (SK * C) : 1;    // words per kbuf block
    localparam LT = $clog2(NTB);
    wire kvx = (cfg_kvx === 1'b1) && (S == 2);
    reg [4:0] state;
    reg [1:0] phase;                       // 0 = Q, 1 = K, 2 = V
    reg [15:0] t, b, ob, ws, wk, nb2c, nn, nbase, ntot;
    reg [15:0] xsc [0:SPT-1];
    reg [15:0] scbuf [0:C-1];
    reg rh;                                // RoPE at half speed without QK-norm: 0 = read front half x[b], 1 = read back half x[b + D/2]
    wire [15:0] dbh = cfg_db >> 1;
    wire db1 = (cfg_db == 16'd1);
    wire [15:0] dbe = db1 ? 16'd1 : dbh;  // words per token in each half of nbuf / rbuf (and in the cos/sin tables)
    reg [31:0] tdb, tdh;                   // t*DB / t*dbe (maintained by accumulation)
    wire [31:0] tb = tdb + b;
    // P3: batches
    reg [15:0] bt0; reg [31:0] btdb, btdh; // first token of this batch and its t*DB / t*dbe
    reg [LT:0] nbt, j;                     // tokens in this batch, in-batch index of the issue side
    reg [15:0] sb;                         // = j * dbe: start word of this token in nbuf / rbuf
    reg [LT:0] pb;                         // tokens per batch allowed by the buffer capacity
    // P3b: three register stages (dbe -> compare each -> take max); config does not change while busy; after start wait 3 cycles (K_W0) before the first batch
    reg [15:0] dbe_r; reg [NTB:2] pcmp;
    integer pi;
    always @(posedge clk) begin
        dbe_r <= dbe;
        for (pi = 2; pi <= NTB; pi = pi + 1) pcmp[pi] <= (pi * dbe_r <= HB);
        pb <= 1;
        for (pi = 2; pi <= NTB; pi = pi + 1) if (pcmp[pi]) pb <= pi[LT:0];
    end
    reg [1:0] w0;
    reg [15:0] tlast;
    always @(posedge clk) tlast <= (phase == 2'd0) ? cfg_mtok - 1 : cfg_ntok - 1;
    wire [15:0] ntot_ph = (phase == 2'd0) ? cfg_mtok : cfg_ntok;
    wire bclr = (state == K_BI);

    // issue conditions
    wire [NTB-1:0] rn_vr, rq_vr;
    reg bub;                               // kvx: one empty cycle before the K-scale beat
    reg [15:0] kdone;                      // K groups with KEB done
    wire kok = (phase != 2'd1) || ((t / C) <= kdone);
    wire n1_iss = (state == K_N1);
    wire n2_iss = (state == K_N2) && rn_vr[j[LT-1:0]];
    wire st_rs = (state == K_RS);
    wire p1_iss = (state == K_P1);
    wire p2_iss = (state == K_P2) && rq_vr[j[LT-1:0]] && !bub && kok;

    // ---------------- input storage (written by the host / copy engine via pm_*) ----------------
    wire qk_re = n1_iss || n2_iss || (st_rs && !cfg_qkn);
    wire [31:0] qk_ra = (st_rs && rh) ? tb + dbh : tb;
    wire [C*16-1:0] qm_rd, km_rd, vm_rd, cs_rd, sn_rd, gq_rd, gk_rd;
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_qm (.clk(clk), .re(qk_re && phase == 2'd0), .ra(qk_ra[15:0]), .rd(qm_rd),
        .we(pm_we && pm_sel == 3'd0), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_km (.clk(clk), .re(qk_re && phase == 2'd1), .ra(qk_ra[15:0]), .rd(km_rd),
        .we(pm_we && pm_sel == 3'd1), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    wire [31:0] vra = tdb + b;
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_vm (.clk(clk), .re(state == K_VLD), .ra(vra[15:0]), .rd(vm_rd),
        .we(pm_we && pm_sel == 3'd2), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    wire rs_issue = st_rs && (cfg_qkn || rh || db1);            // this cycle issues the last read of a pair -> rope valid next cycle
    wire [31:0] cb = tdh + b;
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_cs (.clk(clk), .re(rs_issue), .ra(cb[15:0]), .rd(cs_rd),
        .we(pm_we && pm_sel == 3'd3), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_sn (.clk(clk), .re(rs_issue), .ra(cb[15:0]), .rd(sn_rd),
        .we(pm_we && pm_sel == 3'd4), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    sram_1r1w #(.W(C*16), .D(DBMAX), .MW(C*16)) u_gq (.clk(clk), .re(n2_iss && phase == 2'd0), .ra(b), .rd(gq_rd),
        .we(pm_we && pm_sel == 3'd5), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    sram_1r1w #(.W(C*16), .D(DBMAX), .MW(C*16)) u_gk (.clk(clk), .re(n2_iss && phase == 2'd1), .ra(b), .rd(gk_rd),
        .we(pm_we && pm_sel == 3'd6), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    wire [C*16-1:0] qk_rd = (phase == 2'd0) ? qm_rd : km_rd;

    // registers for aligning reads and data (in-batch index carried along)
    reg n1_q, n2_q, p1_q, p2_q, rs_q, last_q; reg [LT-1:0] j_q;
    always @(posedge clk) begin
        n1_q <= !rst && n1_iss; n2_q <= !rst && n2_iss; rs_q <= !rst && rs_issue;
        p1_q <= !rst && p1_iss; p2_q <= !rst && p2_iss;
        last_q <= (b == cfg_db - 1); j_q <= j[LT-1:0];
    end
    reg n1_q2, n2_q2, p1_q2, p2_q2, rs_q2, last_q2; reg [LT-1:0] j_q2;
    reg [C*16-1:0] qk_rd_r, g_rd_r, xa_r, xb_r, cs_r, sn_r, r_rd_r;
    reg [31:0] neps_r; reg [4:0] nsg_r;
    always @(posedge clk) begin
        n1_q2 <= !rst && n1_q; n2_q2 <= !rst && n2_q; rs_q2 <= !rst && rs_q;
        p1_q2 <= !rst && p1_q; p2_q2 <= !rst && p2_q; last_q2 <= last_q; j_q2 <= j_q;
        neps_r <= (phase == 2'd0) ? cfg_nepsq : cfg_nepsk; nsg_r <= (phase == 2'd0) ? cfg_nsgq : cfg_nsgk;
    end

    // ---------------- QK-norm (cfg_qkn=1): per-head RMSNorm (batch mode), results written to nbuf (front / back halves as two blocks, dbe words per token) ----------------
    wire rn_yv; wire [C*16-1:0] rn_y;
    rmsnorm #(.L(C), .LUTFILE(RNLUT), .GATE(1), .PIPE(1), .QD(2), .NT(NTB)) qkn (.clk(clk), .rst(rst),
        .cfg_kc(cfg_nkc), .cfg_epsk(neps_r), .cfg_sa(cfg_nsa),
        .cfg_sg(nsg_r), .cfg_ln(1'b0), .cfg_kinv(32'd0), .cfg_ks(6'd0),
        .p1_valid(n1_q2), .p1_last(last_q2), .x1(qk_rd_r), .ready(), .rp(), .h(),
        .p2_valid(n2_q2), .x2(qk_rd_r), .g2(g_rd_r), .b2({C*16{1'b0}}), .y_valid(rn_yv), .y(rn_y),
        .bclr(bclr), .p2_tag(j_q2), .vrdy(rn_vr));
    wire n_hi = (nn >= dbh);
    wire [15:0] n_wa = nbase + (n_hi ? nn - dbh : nn);
    wire [C*16-1:0] nA_rd, nB_rd;
    wire [15:0] n_ra = sb + b;
    sram_1r1w #(.W(C*16), .D(HB), .MW(C*16)) u_nA (.clk(clk), .re(st_rs && cfg_qkn), .ra(n_ra), .rd(nA_rd),
        .we(rn_yv && !n_hi), .wa(n_wa), .wd(rn_y), .wm(1'b1));
    sram_1r1w #(.W(C*16), .D(HB), .MW(C*16)) u_nB (.clk(clk), .re(st_rs && cfg_qkn), .ra(n_ra), .rd(nB_rd),
        .we(rn_yv && n_hi), .wa(n_wa), .wd(rn_y), .wm(1'b1));

    // ---------------- RoPE ----------------
    reg [C*16-1:0] pa_h;                     // front half x[b] read first at half speed
    wire [C*16-1:0] x1w = cfg_qkn ? nB_rd : qk_rd;   // P2: one beat in in-beat mode (with QK-norm nbuf is written entirely in the back half)
    reg [15:0] rsh; reg [C-1:0] mlo, mhi;            // shift amount = (D/2)*16; lane masks: front half [0, D/2), back half [D/2, D)
    integer gl;
    always @(posedge clk) begin
        rsh <= cfg_rh << 4;
        for (gl = 0; gl < C; gl = gl + 1) begin mlo[gl] <= (gl < cfg_rh); mhi[gl] <= (gl >= cfg_rh) && (gl < 2 * cfg_rh); end
    end
    always @(posedge clk) if (st_rs && !cfg_qkn && rh) pa_h <= qk_rd;
    always @(posedge clk) begin
        if (n1_q || n2_q) qk_rd_r <= qk_rd;
        if (n2_q) g_rd_r <= (phase == 2'd0) ? gq_rd : gk_rd;
        if (rs_q) begin
            if (db1) begin xa_r <= x1w; xb_r <= x1w >> rsh; end      // P2: in-beat pairing: the other half of lane j = lane j+D/2
            else begin xa_r <= cfg_qkn ? nA_rd : pa_h; xb_r <= cfg_qkn ? nB_rd : qk_rd; end
            cs_r <= cs_rd; sn_r <= sn_rd;
        end
    end
    wire rp_v; wire [C*16-1:0] rp_ya, rp_yb;
    rope #(.L(C), .GATE(1)) rp (.clk(clk), .rst(rst), .valid_in(rs_q2), .xa(xa_r), .xb(xb_r),
                      .cs(cs_r), .sn(sn_r), .valid_out(rp_v), .ya(rp_ya), .yb(rp_yb));
    // rbuf: one block for the front half (beat index < DB/2), one for the back half; rope writes one into each block per cycle (address ob = pair ob within the batch)
    wire r_hi = (b >= dbh);
    wire [15:0] r_ra = sb + (r_hi ? b - dbh : b);
    wire p_rd = p1_iss || p2_iss;
    reg r_hi_q; always @(posedge clk) r_hi_q <= r_hi;
    wire [C*16-1:0] rA_rd, rB_rd;
    sram_1r1w #(.W(C*16), .D(HB), .MW(C*16)) u_rA (.clk(clk), .re(p_rd && !r_hi), .ra(r_ra), .rd(rA_rd),
        .we(rp_v), .wa(ob), .wd(rp_ya), .wm(1'b1));
    wire [C*16-1:0] yb_up = rp_yb << rsh;
    wire [C*16-1:0] y1w;
    genvar gy;
    for (gy = 0; gy < C; gy = gy + 1) begin : Y1
        assign y1w[gy*16 +: 16] = mlo[gy] ? rp_ya[gy*16 +: 16] : mhi[gy] ? yb_up[gy*16 +: 16] : 16'd0;
    end
    sram_1r1w #(.W(C*16), .D(HB), .MW(C*16)) u_rB (.clk(clk), .re(p_rd && r_hi), .ra(r_ra), .rd(rB_rd),
        .we(rp_v), .wa(ob), .wd(db1 ? y1w : rp_yb), .wm(1'b1));
    wire [C*16-1:0] r_rd = r_hi_q ? rB_rd : rA_rd;
    always @(posedge clk) if (p1_q || p2_q) r_rd_r <= r_rd;

    // ---------------- rowquant (batch mode) ----------------
    wire rq_qv; wire [C*8-1:0] rq_q; wire [15:0] rq_sc;
    reg [LT-1:0] oj;                       // output side: in-batch index of the current output token
    rowquant #(.L(C), .GATE(1), .PIPE(1), .QD(2), .NT(NTB)) rq (.clk(clk), .rst(rst),
        .p1_valid(p1_q2), .p1_last(last_q2), .x1(r_rd_r), .ready(), .scale(), .inv(),
        .p2_valid(p2_q2), .x2(r_rd_r), .p2_last(1'b0), .nrow(),
        .p1_tag(j_q2), .p2_tag(j_q2), .bclr(bclr), .vrdy(rq_vr), .rd_tag(oj), .rd_scale(rq_sc),
        .q_valid(rq_qv), .q(rq_q));

    // ---------------- output side: routed by (which token, which beat) ----------------
    reg [15:0] otk, obt, orow, otqb; reg [31:0] otdb;
    wire olast = rq_qv && (obt == cfg_db - 1);
    wire [15:0] otc = otk % C;
    wire [15:0] oslot = otk % SPT;
    // Q: wide-word write to A storage (row = token % R, word = (token / R) * DB + beat index) + that row's rscale / shift2
    reg qa_we_r; reg [15:0] qa_row_r, qa_addr_r; reg [C*8-1:0] qa_data_r;
    reg rs_we_r; reg [15:0] rs_wa_r, rs_wd_r;
    always @(posedge clk) begin
        qa_we_r <= !rst && rq_qv && (phase == 2'd0); qa_row_r <= orow; qa_addr_r <= otqb + obt;
        if (rq_qv) qa_data_r <= rq_q;
        rs_we_r <= !rst && olast && (phase == 2'd0); rs_wa_r <= otk; rs_wd_r <= rq_sc;
    end
    assign qa_we = qa_we_r; assign qa_row = qa_row_r; assign qa_addr = qa_addr_r; assign qa_data = qa_data_r;
    assign a_we = 1'b0; assign a_wsel = 16'd0; assign a_waddr = 16'd0; assign a_wdata = 8'd0;
    assign rs_we = rs_we_r; assign rs_waddr = rs_wa_r; assign rs_wdata = rs_wd_r;
    assign s2_we = rs_we_r; assign s2_waddr = rs_wa_r; assign s2_wdata = cfg_s2q;

    // K: kbuf block (j, p) holds slice p of token j (= t%C) (linear K-dim order: slice p holds element k*SK + p), one word of C bytes
    reg [1:0] kst; reg [15:0] kg;          // KEM / KEB small state machine: 0 idle, 1 write mult (KEM), 2 write K^T (KEB); kg = group index
    wire [15:0] kwa = obt / SK;
    wire [C-1:0] kseg = {{(C - C / SK){1'b0}}, {(C / SK){1'b1}}} << ((obt % SK) * (C / SK));
    reg [15:0] koff_r;
    always @(posedge clk) koff_r <= wk % C;
    wire [15:0] k_ra = wk / C;
    wire keb = (kst == 2'd2);
    wire [S*C*4-1:0] kbeat, vbeat;
    wire [SK*C*8-1:0] vb_rd;
    genvar gp, gh, gj, gm2;
    generate
        for (gp = 0; gp < SK; gp = gp + 1) begin : KP
            for (gj = 0; gj < C; gj = gj + 1) begin : KJ
                wire [C*8-1:0] kb_rd;
                wire [C*8-1:0] kcw;
                for (gm2 = 0; gm2 < C; gm2 = gm2 + 1) begin : KC
                    assign kcw[gm2*8 +: 8] = rq_q[(SK * (gm2 % (C / SK)) + gp) * 8 +: 8];
                end
                sram_1r1w #(.W(C*8), .D(KBD), .MW(8)) u_kb (.clk(clk), .re(keb), .ra(k_ra), .rd(kb_rd),
                    .we(rq_qv && phase == 2'd1 && otc == gj), .wa(kwa), .wd(kcw), .wm(kseg));
                wire [7:0] kw = kb_rd[koff_r * 8 +: 8];
                wire [7:0] vw = vb_rd[(gp*C + gj)*8 +: 8];
                for (gh = 0; gh < 2; gh = gh + 1) begin : KH
                    assign kbeat[((gp*2 + gh)*C + gj)*4 +: 4] = (gh == 0) ? kw[7:4] : kw[3:0];
                    assign vbeat[((gp*2 + gh)*C + gj)*4 +: 4] = (gh == 0) ? vw[7:4] : vw[3:0];
                end
            end
        end
    endgenerate
    wire [C*16-1:0] mpack;
    generate for (gj = 0; gj < C; gj = gj + 1) begin : MP assign mpack[gj*16 +: 16] = scbuf[gj]; end endgenerate

    // vbuf: SK blocks, block p holds V row p (t%SK), one word of C bytes (word b); K_VLD reads vmem and writes the next cycle, K_VEB reads word nb2c of each block
    reg vld_q; reg [15:0] vbk_q, vwa_q;
    always @(posedge clk) begin vld_q <= !rst && (state == K_VLD); vbk_q <= t % SK; vwa_q <= b; end
    wire [C*8-1:0] vpack;
    generate for (gj = 0; gj < C; gj = gj + 1) begin : VP assign vpack[gj*8 +: 8] = vm_rd[gj*16 +: 8]; end endgenerate
    generate
        for (gp = 0; gp < SK; gp = gp + 1) begin : VB
            sram_1r1w #(.W(C*8), .D(DMAX / C), .MW(C*8)) u_vb (.clk(clk), .re(state == K_VEB), .ra(nb2c), .rd(vb_rd[gp*C*8 +: C*8]),
                .we(vld_q && vbk_q == gp), .wa(vwa_q), .wd(vpack), .wm(1'b1));
        end
    endgenerate

    // P2: when a head has only one beat, the last V row written to vbuf (one cycle late) collides with K_VEB's first read of the same word in the same cycle: nothing issued this cycle, read again next cycle
    wire veb_hold = (cfg_db == 16'd1) && vld_q;
    wire veb = (state == K_VEB) && !veb_hold;
    wire [31:0] k_addr = kg * cfg_ks1 + wk;
    wire [31:0] v_addr = cfg_wbase2 + nb2c * cfg_ks2 + (t / SK);
    reg keb_r, veb_r; reg [31:0] k_addr_r, v_addr_r;
    always @(posedge clk) begin keb_r <= !rst && keb; veb_r <= !rst && veb; k_addr_r <= k_addr; v_addr_r <= v_addr; end
    assign s_we = cfg_wsrc & (keb_r | veb_r);
    assign d_we = ~cfg_wsrc & (keb_r | veb_r);
    assign s_waddr = keb_r ? k_addr_r : v_addr_r;
    assign d_waddr = s_waddr;
    assign s_wdata = keb_r ? kbeat : vbeat;
    assign d_wdata = s_wdata;
    assign m_we = (kst == 2'd1);
    assign m_waddr = kg;
    assign m_wdata = mpack;

    // ---------------- KV export port (one cycle late): K rows straight from the quantization output, the K-scale beat in the empty cycle after them, V rows from the vmem read ----------------
    reg xs_p; reg [15:0] xs_slot; reg [31:0] xs_addr;
    wire [SPT*16-1:0] kxs;
    wire [C*8-1:0] kxv;
    genvar gx;
    generate
        for (gx = 0; gx < C; gx = gx + 1) begin : KX
            assign kxv[gx*8 +: 8] = vm_rd[gx*16 +: 8];
        end
        for (gx = 0; gx < SPT; gx = gx + 1) begin : KXS
            assign kxs[gx*16 +: 16] = (gx <= xs_slot) ? xsc[gx] : 16'd0;
        end
    endgenerate
    wire kxk_now = kvx && rq_qv && (phase == 2'd1);
    reg kx_we_r; reg [31:0] kx_addr_r; reg [1:0] kx_sel_r; reg [SPT*16-1:0] kxs_r; reg [C*8-1:0] kxq_r;
    always @(posedge clk) begin
        kx_we_r <= !rst && kvx && (kxk_now || xs_p || state == K_VLD);
        kx_addr_r <= kxk_now ? (cfg_kxk + otdb + obt) : xs_p ? xs_addr : (cfg_kxv + tdb + b);
        kx_sel_r <= kxk_now ? 2'd0 : xs_p ? 2'd1 : 2'd2;
        kxs_r <= kxs;
        if (kxk_now) kxq_r <= rq_q;
    end
    wire [S*C*4 + C*8 + SPT*16 - 1:0] kxk_w = kxq_r, kxv_w = kxv, kxs_w = kxs_r;
    assign kx_we = kx_we_r;
    assign kx_addr = kx_addr_r;
    assign kx_data = (kx_sel_r == 2'd0) ? kxk_w[S*C*4-1:0] : (kx_sel_r == 2'd1) ? kxs_w[S*C*4-1:0] : kxv_w[S*C*4-1:0];

    // ---------------- output-side counters / KEM-KEB small state machine / K scale ----------------
    reg ph_rst;                            // clears the output-side counters on a section change (no outputs in flight then)
    always @(posedge clk) begin
        if (rst || ph_rst) begin otk <= 0; obt <= 0; orow <= 0; otqb <= 0; otdb <= 0; end
        else if (rq_qv) begin
            if (obt == cfg_db - 1) begin
                obt <= 0; otk <= otk + 1; otdb <= otdb + cfg_db;
                if (orow == R - 1) begin orow <= 0; otqb <= otqb + cfg_db; end else orow <= orow + 1;
            end else obt <= obt + 1;
        end
        if (rst || bclr) oj <= 0;
        else if (olast) oj <= oj + 1'b1;
        // end of a K row: record the scale; C reached -> KEM / KEB; kvx: section full (or last token) -> issue the K scale next cycle
        xs_p <= 1'b0;
        if (olast && phase == 2'd1) begin
            scbuf[otc] <= rq_sc;
            xsc[oslot] <= rq_sc;
            if (kvx && (oslot == SPT - 1 || otk == tlast)) begin xs_p <= 1'b1; xs_slot <= oslot; xs_addr <= cfg_kxs + otk / SPT; end
        end
        if (rst) begin kst <= 0; kg <= 0; kdone <= 0; wk <= 0; end
        else if (state == K_IDLE) kdone <= 0;
        else case (kst)
            2'd0: if (olast && phase == 2'd1 && otc == C - 1) begin kst <= 2'd1; kg <= otk / C; end
            2'd1: begin kst <= 2'd2; wk <= 0; end
            2'd2: if (wk == cfg_ks1 - 1) begin wk <= 0; kst <= 2'd0; kdone <= kdone + 1; end else wk <= wk + 1;
            default: kst <= 2'd0;
        endcase
    end

    // ---------------- main state machine (issue side) ----------------
    always @(posedge clk) begin
        ph_rst <= 1'b0;
        if (rst) begin
            state <= K_IDLE; phase <= 0; t <= 0; tdb <= 0; tdh <= 0; b <= 0; ob <= 0; nb2c <= 0; nn <= 0; nbase <= 0; ntot <= 0; done <= 0;
            rh <= 0; bt0 <= 0; btdb <= 0; btdh <= 0; nbt <= 0; j <= 0; sb <= 0; bub <= 0; ph_rst <= 1'b1;
        end else begin
            bub <= 1'b0;
            if (rp_v) ob <= ob + 1;
            if (rn_yv) begin
                if (nn == cfg_db - 1) begin nn <= 0; nbase <= nbase + dbe; ntot <= ntot + 1; end else nn <= nn + 1;
            end
            case (state)
                K_IDLE: if (start) begin
                    done <= 0; phase <= 0; t <= 0; tdb <= 0; tdh <= 0; b <= 0; bt0 <= 0; btdb <= 0; btdh <= 0; ph_rst <= 1'b1; w0 <= 0; state <= K_W0;
                end
                K_W0: begin w0 <= w0 + 1'b1; if (w0 == 2'd2) state <= K_BI; end   // wait for the three register stages of pb to update
                K_BI: begin                                            // new batch: set batch size, clear the table (bclr), all counters back to the batch start
                    nbt <= (ntot_ph - bt0 < {{(15-LT){1'b0}}, pb}) ? (ntot_ph - bt0) : pb;
                    t <= bt0; tdb <= btdb; tdh <= btdh; j <= 0; sb <= 0; b <= 0; rh <= 0;
                    ob <= 0; nn <= 0; nbase <= 0; ntot <= 0;
                    state <= cfg_qkn ? K_N1 : K_RS;
                end
                K_N1, K_N2, K_P1, K_P2: if (state == K_N1 || state == K_P1 || (state == K_N2 && n2_iss) || (state == K_P2 && p2_iss)) begin
                    if (b == cfg_db - 1) begin
                        b <= 0;
                        if (state == K_P2 && phase == 2'd1 && kvx && ((t % SPT) == SPT - 1 || t == tlast)) bub <= 1'b1;
                        if (j == nbt - 1) begin
                            if (state == K_N2 || state == K_P2) begin            // waiting for output (second pass): counter advances to the batch end
                                t <= t + 1; tdb <= tdb + cfg_db; tdh <= tdh + dbe; j <= j + 1'b1; sb <= sb + dbe;
                                state <= (state == K_N2) ? K_N2W : K_P2W;
                            end else begin                                       // first pass fully issued: back to the batch start for the second pass
                                t <= bt0; tdb <= btdb; tdh <= btdh; j <= 0; sb <= 0;
                                state <= (state == K_N1) ? K_N2 : K_P2;
                            end
                        end else begin t <= t + 1; tdb <= tdb + cfg_db; tdh <= tdh + dbe; j <= j + 1'b1; sb <= sb + dbe; end
                    end else b <= b + 1;
                end
                K_N2W: if (ntot == {{(15-LT){1'b0}}, nbt}) begin
                    t <= bt0; tdb <= btdb; tdh <= btdh; j <= 0; sb <= 0; b <= 0; rh <= 0; state <= K_RS;
                end
                K_RS: begin
                    if (cfg_qkn || rh || db1) begin
                        rh <= 0;
                        if (b == dbe - 1) begin
                            b <= 0; t <= t + 1; tdb <= tdb + cfg_db; tdh <= tdh + dbe; j <= j + 1'b1; sb <= sb + dbe;
                            if (j == nbt - 1) state <= K_RW;
                        end else b <= b + 1;
                    end else rh <= 1;
                end
                K_RW: if (ob == sb) begin t <= bt0; tdb <= btdb; tdh <= btdh; j <= 0; sb <= 0; b <= 0; state <= K_P1; end
                K_P2W: if (otk == t && !xs_p) begin                     // all outputs of this batch landed
                    bt0 <= t; btdb <= tdb; btdh <= tdh;
                    if (t != ntot_ph) state <= K_BI;
                    else if (phase == 2'd0) begin
                        phase <= 1; bt0 <= 0; btdb <= 0; btdh <= 0; ph_rst <= 1'b1; state <= K_BI;
                    end else if (kst == 2'd0) begin                          // K section: KEB of the last group also done
                        phase <= 2; t <= 0; tdb <= 0; tdh <= 0; b <= 0; ph_rst <= 1'b1; state <= K_VLD;
                    end
                end
                K_VLD: begin
                    if (b == cfg_db - 1) begin
                        b <= 0;
                        if ((t % SK) == SK - 1) begin nb2c <= 0; state <= K_VEB; end
                        else begin t <= t + 1; tdb <= tdb + cfg_db; tdh <= tdh + dbe; end
                    end else b <= b + 1;
                end
                K_VEB: if (!veb_hold) begin
                    if (nb2c == cfg_nb2 - 1) begin
                        nb2c <= 0;
                        if (t == cfg_ntok - 1) state <= K_FIN;
                        else begin t <= t + 1; tdb <= tdb + cfg_db; tdh <= tdh + dbe; state <= K_VLD; end
                    end else nb2c <= nb2c + 1;
                end
                K_FIN: begin done <= 1; state <= K_IDLE; end
                default: state <= K_IDLE;
            endcase
        end
    end
endmodule
