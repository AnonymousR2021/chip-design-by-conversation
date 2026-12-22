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
module kv_prep #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter XDEPTH = 4096, parameter DBMAX = 64, parameter DMAX = 512, parameter RNLUT = "rsqrt_lut.hex"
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
    //   kx_* is a separate DRAM write port (absolute addresses, no area offset). Not exported when unconnected (z) or 0, cycle-identical to before.
    input cfg_kvx, input [31:0] cfg_kxk, input [31:0] cfg_kxs, input [31:0] cfg_kxv,
    output kx_we, output [31:0] kx_addr, output [S*C*4-1:0] kx_data
);
    localparam SK = S / 2;
    localparam K_IDLE = 0, K_RS = 1, K_RW = 2, K_P1 = 3, K_P1W = 4, K_P2 = 5, K_P2W = 6, K_QRS = 7, K_QWA = 8,
               K_KST = 9, K_KEM = 10, K_KEB = 11, K_VLD = 12, K_VEB = 13,
               K_N1 = 14, K_N1W = 15, K_N2 = 16, K_N2W = 17, K_XK = 18, K_XS = 19, K_FIN = 20;
    localparam SPT = (S * C * 4 >= 16) ? (S * C * 4 / 16) : 1;     // tokens per K-scale beat
    localparam HB = DBMAX / 2;                                       // depth of each half of nbuf / rbuf
    localparam QW = DMAX / C;                                        // words per qrow / vbuf block
    localparam KBD = (DMAX / (SK * C)) > 0 ? DMAX / (SK * C) : 1;    // words per kbuf block
    wire kvx = (cfg_kvx === 1'b1) && (S == 2);
    reg [4:0] state;
    wire [4:0] rs0 = cfg_qkn ? K_N1 : K_RS;   // start state of a Q / K row
    reg [1:0] phase;                       // 0 = Q, 1 = K, 2 = V
    reg [15:0] t, b, ob, qn, ws, wk, nb2c, nn, xb;
    reg [15:0] xsc [0:SPT-1];
    reg [15:0] scbuf [0:C-1];
    reg rh;                                // RoPE at half speed without QK-norm: 0 = read front half x[b], 1 = read back half x[b + D/2]
    wire [15:0] dbh = cfg_db >> 1;
    // P2: in-beat RoPE. When head dim D <= C a head has only one beat (the extra lanes are filled with 0 by the host in the zero-padded layout): read once, shift this beat down D/2 lanes to get the paired half,
    //   after rope shift the back half up into place and join into one word (lanes from D on cleared), written to word 0 of rbuf. Head dim >= 2C (even number of beats) uses the original cross-beat pairing.
    wire db1 = (cfg_db == 16'd1);
    wire [15:0] dbe = db1 ? 16'd1 : dbh;  // beats per token in the RoPE phase (also words per token in the cos/sin tables)
    wire [15:0] wpp = cfg_db / SK;         // words per kbuf slice (= KS1 / C)
    reg [31:0] tdb, tdh;                   // T1e-2: t*DB / t*(DB/2) as accumulating registers (updated together with t), removing the multipliers from the addresses
    wire [31:0] tb = tdb + b;

    // ---------------- input storage (written by the host / copy engine via pm_*) ----------------
    wire st_n1 = (state == K_N1), st_n2 = (state == K_N2), st_rs = (state == K_RS);
    wire qk_re = st_n1 || st_n2 || (st_rs && !cfg_qkn);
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
    sram_1r1w #(.W(C*16), .D(DBMAX), .MW(C*16)) u_gq (.clk(clk), .re(st_n2 && phase == 2'd0), .ra(b), .rd(gq_rd),
        .we(pm_we && pm_sel == 3'd5), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    sram_1r1w #(.W(C*16), .D(DBMAX), .MW(C*16)) u_gk (.clk(clk), .re(st_n2 && phase == 2'd1), .ra(b), .rd(gk_rd),
        .we(pm_we && pm_sel == 3'd6), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    wire [C*16-1:0] qk_rd = (phase == 2'd0) ? qm_rd : km_rd;

    // registers for aligning reads and data
    reg n1_q, n2_q, p1_q, p2_q, rs_q, last_q;
    always @(posedge clk) begin
        n1_q <= !rst && st_n1; n2_q <= !rst && st_n2; rs_q <= !rst && rs_issue;
        p1_q <= !rst && (state == K_P1); p2_q <= !rst && (state == K_P2);
        last_q <= (b == cfg_db - 1);
    end
    // T1e-2: SRAM reads registered once more (updated only on valid cycles) before rmsnorm / rope / rowquant, valid / last one more cycle later;
    //   QK-norm eps / gain shift selected by phase and registered (phase has a large fanout; previously in the same cycle as a 48-bit add)
    reg n1_q2, n2_q2, p1_q2, p2_q2, rs_q2, last_q2;
    reg [C*16-1:0] qk_rd_r, g_rd_r, xa_r, xb_r, cs_r, sn_r, r_rd_r;
    reg [31:0] neps_r; reg [4:0] nsg_r;
    always @(posedge clk) begin
        n1_q2 <= !rst && n1_q; n2_q2 <= !rst && n2_q; rs_q2 <= !rst && rs_q;
        p1_q2 <= !rst && p1_q; p2_q2 <= !rst && p2_q; last_q2 <= last_q;
        neps_r <= (phase == 2'd0) ? cfg_nepsq : cfg_nepsk; nsg_r <= (phase == 2'd0) ? cfg_nsgq : cfg_nsgk;
    end

    // ---------------- QK-norm (cfg_qkn=1): per-head RMSNorm, results written to nbuf (front / back halves as two blocks) ----------------
    wire rn_ready; wire [31:0] rn_rp; wire [4:0] rn_h; wire rn_yv; wire [C*16-1:0] rn_y;
    // T1d-2: rmsnorm / rope / rowquant all use GATE=1 (data registers updated only on valid cycles, results and cycles unchanged)
    rmsnorm #(.L(C), .LUTFILE(RNLUT), .GATE(1), .PIPE(1)) qkn (.clk(clk), .rst(rst),
        .cfg_kc(cfg_nkc), .cfg_epsk(neps_r), .cfg_sa(cfg_nsa),
        .cfg_sg(nsg_r), .cfg_ln(1'b0), .cfg_kinv(32'd0), .cfg_ks(6'd0),
        .p1_valid(n1_q2), .p1_last(last_q2), .x1(qk_rd_r), .ready(rn_ready), .rp(rn_rp), .h(rn_h),
        .p2_valid(n2_q2), .x2(qk_rd_r), .g2(g_rd_r), .b2({C*16{1'b0}}), .y_valid(rn_yv), .y(rn_y));
    wire n_hi = (nn >= dbh);
    wire [15:0] n_wa = n_hi ? nn - dbh : nn;
    wire [C*16-1:0] nA_rd, nB_rd;
    sram_1r1w #(.W(C*16), .D(HB), .MW(C*16)) u_nA (.clk(clk), .re(st_rs && cfg_qkn), .ra(b), .rd(nA_rd),
        .we(rn_yv && !n_hi), .wa(n_wa), .wd(rn_y), .wm(1'b1));
    sram_1r1w #(.W(C*16), .D(HB), .MW(C*16)) u_nB (.clk(clk), .re(st_rs && cfg_qkn), .ra(b), .rd(nB_rd),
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
    // rbuf: one block for the front half (index < DB/2), one for the back half; rope writes one into each block per cycle
    wire r_hi = (b >= dbh);
    wire [15:0] r_ra = r_hi ? b - dbh : b;
    wire p_rd = (state == K_P1) || (state == K_P2);
    reg r_hi_q; always @(posedge clk) r_hi_q <= r_hi;
    wire [C*16-1:0] rA_rd, rB_rd;
    sram_1r1w #(.W(C*16), .D(HB), .MW(C*16)) u_rA (.clk(clk), .re(p_rd && !r_hi), .ra(r_ra), .rd(rA_rd),
        .we(rp_v), .wa(ob), .wd(rp_ya), .wm(1'b1));
    // P2: in-beat mode joins ya (front half) and yb shifted back up into place (back half) into one word, lanes from D on cleared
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

    // ---------------- rowquant ----------------
    wire rq_ready; wire [15:0] rq_scale; wire [22:0] rq_inv; wire rq_qv; wire [C*8-1:0] rq_q;
    rowquant #(.L(C), .GATE(1), .PIPE(1)) rq (.clk(clk), .rst(rst),
        .p1_valid(p1_q2), .p1_last(last_q2), .x1(r_rd_r), .ready(rq_ready), .scale(rq_scale), .inv(rq_inv),
        .p2_valid(p2_q2), .x2(r_rd_r), .q_valid(rq_qv), .q(rq_q));
    // qrow: one row of quantized results, one word of C bytes (word qn). Read port: Q rows written to A storage (K_QWA, one byte per cycle) / KV export of K rows (K_XK, one word per cycle)
    wire [31:0] qa_idx = (ws >> 1) * cfg_ks1 + wk;
    wire [31:0] qa_w = qa_idx / C;
    wire [15:0] q_ra = (state == K_XK) ? xb : qa_w[15:0];
    wire [C*8-1:0] qr_rd;
    sram_1r1w #(.W(C*8), .D(QW), .MW(C*8)) u_qr (.clk(clk), .re(state == K_XK), .ra(q_ra), .rd(qr_rd),
        .we(rq_qv), .wa(qn), .wd(rq_q), .wm(1'b1));

    // ---------------- output ports ----------------
    wire [15:0] tmb = t / R;               // row block of the Q row
    reg [15:0] tqb;                        // P1: = (t / R) * cfg_db, maintained by accumulation
    wire [15:0] rowi = t % R;
    assign rs_we = (state == K_QRS);
    assign rs_waddr = t;
    assign rs_wdata = rq_scale;
    assign s2_we = (state == K_QRS);
    assign s2_waddr = t;
    assign s2_wdata = cfg_s2q;
    // P1: quantized results of Q rows (phase 0) written C bytes per cycle directly to A storage: row = t % R, word address = (t / R) * DB + beat index (tqb maintained by accumulation)
    reg qa_we_r; reg [15:0] qa_row_r, qa_addr_r; reg [C*8-1:0] qa_data_r;
    always @(posedge clk) begin
        qa_we_r <= !rst && rq_qv && (phase == 2'd0); qa_row_r <= rowi; qa_addr_r <= tqb + qn;
        if (rq_qv) qa_data_r <= rq_q;
    end
    assign qa_we = qa_we_r; assign qa_row = qa_row_r; assign qa_addr = qa_addr_r; assign qa_data = qa_data_r;
    assign a_we = 1'b0; assign a_wsel = 16'd0; assign a_waddr = 16'd0; assign a_wdata = 8'd0;

    // kbuf: block (j, p) holds slice p of K row j (= t%C) (bytes p*KS1 .. p*KS1+KS1-1), one word of C bytes; written directly during K-row quantization
    reg [15:0] kq_p, kq_w;                 // which slice / which word within the slice the current K-row quantization output goes to (unused since P1)
    reg [15:0] kbt;                        // P1: beat index of the K-row quantization output
    wire [15:0] kwa = kbt / SK;
    wire [C-1:0] kseg = {{(C - C / SK){1'b0}}, {(C / SK){1'b1}}} << ((kbt % SK) * (C / SK));
    reg [15:0] koff_r;
    always @(posedge clk) koff_r <= wk % C;
    wire [15:0] k_ra = wk / C;
    wire [15:0] tmc = t % C;
    wire [S*C*4-1:0] kbeat, vbeat;
    wire [SK*C*8-1:0] vb_rd;              // reads of the vbuf blocks, block p at [p*C*8 +: C*8]
    genvar gp, gh, gj, gm2;
    generate
        for (gp = 0; gp < SK; gp = gp + 1) begin : KP
            for (gj = 0; gj < C; gj = gj + 1) begin : KJ
                wire [C*8-1:0] kb_rd;
                // P1: K stored in linear K-dim order (slice gp holds element k*SK + gp), matching the order of Q rows in the wide-word A storage.
                //   Of the C elements per cycle, the C/SK belonging to this slice fall contiguously into segment (kbt%SK) of word kbt/SK: packed, replicated SK times + byte-masked write.
                wire [C*8-1:0] kcw;
                for (gm2 = 0; gm2 < C; gm2 = gm2 + 1) begin : KC
                    assign kcw[gm2*8 +: 8] = rq_q[(SK * (gm2 % (C / SK)) + gp) * 8 +: 8];
                end
                sram_1r1w #(.W(C*8), .D(KBD), .MW(8)) u_kb (.clk(clk), .re(state == K_KEB), .ra(k_ra), .rd(kb_rd),
                    .we(rq_qv && phase == 2'd1 && tmc == gj), .wa(kwa), .wd(kcw), .wm(kseg));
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
            sram_1r1w #(.W(C*8), .D(QW), .MW(C*8)) u_vb (.clk(clk), .re(state == K_VEB), .ra(nb2c), .rd(vb_rd[gp*C*8 +: C*8]),
                .we(vld_q && vbk_q == gp), .wa(vwa_q), .wd(vpack), .wm(1'b1));
        end
    endgenerate

    // P2: when a head has only one beat, the last V row written to vbuf (one cycle late) collides with K_VEB's first read of the same word in the same cycle (read before write -> old value): nothing issued this cycle, read again next cycle
    wire veb_hold = db1 && vld_q;
    wire keb = (state == K_KEB), veb = (state == K_VEB) && !veb_hold;
    wire [31:0] k_addr = (t / C) * cfg_ks1 + wk;
    wire [31:0] v_addr = cfg_wbase2 + nb2c * cfg_ks2 + (t / SK);
    reg keb_r, veb_r; reg [31:0] k_addr_r, v_addr_r;
    always @(posedge clk) begin keb_r <= !rst && keb; veb_r <= !rst && veb; k_addr_r <= k_addr; v_addr_r <= v_addr; end
    assign s_we = cfg_wsrc & (keb_r | veb_r);
    assign d_we = ~cfg_wsrc & (keb_r | veb_r);
    assign s_waddr = keb_r ? k_addr_r : v_addr_r;
    assign d_waddr = s_waddr;
    assign s_wdata = keb_r ? kbeat : vbeat;
    assign d_wdata = s_wdata;
    assign m_we = (state == K_KEM);
    assign m_waddr = t / C;
    assign m_wdata = mpack;

    // ---------------- KV export port (one cycle later overall: K-row data from the qrow read, V rows from the vmem read) ----------------
    wire [15:0] tslot = t % SPT;
    wire [SPT*16-1:0] kxs;
    wire [C*8-1:0] kxv;
    genvar gx;
    generate
        for (gx = 0; gx < C; gx = gx + 1) begin : KX
            assign kxv[gx*8 +: 8] = vm_rd[gx*16 +: 8];
        end
        for (gx = 0; gx < SPT; gx = gx + 1) begin : KXS
            assign kxs[gx*16 +: 16] = (gx == tslot) ? rq_scale : (gx < tslot) ? xsc[gx] : 16'd0;
        end
    endgenerate
    reg kx_we_r; reg [31:0] kx_addr_r; reg [1:0] kx_sel_r; reg [SPT*16-1:0] kxs_r;
    always @(posedge clk) begin
        kx_we_r <= !rst && kvx && (state == K_XK || state == K_XS || state == K_VLD);
        kx_addr_r <= (state == K_XK) ? (cfg_kxk + tdb + xb) : (state == K_XS) ? (cfg_kxs + t / SPT) : (cfg_kxv + tdb + b);
        kx_sel_r <= (state == K_XK) ? 2'd0 : (state == K_XS) ? 2'd1 : 2'd2;
        kxs_r <= kxs;
    end
    wire [S*C*4 + C*8 + SPT*16 - 1:0] kxk_w = qr_rd, kxv_w = kxv, kxs_w = kxs_r;
    assign kx_we = kx_we_r;
    assign kx_addr = kx_addr_r;
    assign kx_data = (kx_sel_r == 2'd0) ? kxk_w[S*C*4-1:0] : (kx_sel_r == 2'd1) ? kxs_w[S*C*4-1:0] : kxv_w[S*C*4-1:0];
    // T1e-4: tlast preselected and registered. T1e-3 synthesis slowest path (878 MHz): phase register (fanout 300+, drives the Q/K data selects) -> select tlast -> t == tlast compare -> phase/state.
    //   After a phase change, the first t == tlast compare is always several states later, and config does not change while busy, so the tlast_r updated one cycle later is always correct when used.
    reg [15:0] tlast;
    always @(posedge clk) tlast <= (phase == 2'd0) ? cfg_mtok - 1 : cfg_ntok - 1;
    always @(posedge clk) begin
        if (rst) begin
            state <= K_IDLE; phase <= 0; t <= 0; tdb <= 0; tqb <= 0; tdh <= 0; b <= 0; ob <= 0; qn <= 0; ws <= 0; wk <= 0; nb2c <= 0; nn <= 0; xb <= 0; done <= 0;
            rh <= 0; kq_p <= 0; kq_w <= 0; kbt <= 0;
        end else begin
            if (rp_v) ob <= ob + 1;
            if (rq_qv) begin
                kbt <= kbt + 1;
                qn <= qn + 1;
                if (kq_w == wpp - 1) begin kq_w <= 0; kq_p <= kq_p + 1; end else kq_w <= kq_w + 1;
            end
            if (rn_yv) nn <= nn + 1;
            case (state)
                K_IDLE: if (start) begin done <= 0; phase <= 0; t <= 0; tdb <= 0; tqb <= 0; tdh <= 0; b <= 0; ob <= 0; rh <= 0; state <= rs0; end
                K_N1: begin
                    if (b == cfg_db - 1) begin b <= 0; state <= K_N1W; end else b <= b + 1;
                end
                K_N1W: if (rn_ready && !n1_q && !n1_q2) begin b <= 0; nn <= 0; state <= K_N2; end
                K_N2: begin
                    if (b == cfg_db - 1) begin b <= 0; state <= K_N2W; end else b <= b + 1;
                end
                K_N2W: if (nn == cfg_db) begin b <= 0; ob <= 0; state <= K_RS; end
                K_RS: begin
                    if (cfg_qkn || rh || db1) begin
                        rh <= 0;
                        if (b == dbe - 1) begin b <= 0; state <= K_RW; end else b <= b + 1;
                    end else rh <= 1;
                end
                K_RW: if (ob == dbe) begin b <= 0; state <= K_P1; end
                K_P1: begin
                    if (b == cfg_db - 1) begin b <= 0; state <= K_P1W; end else b <= b + 1;
                end
                K_P1W: if (rq_ready && !p1_q && !p1_q2) begin b <= 0; qn <= 0; kq_p <= 0; kq_w <= 0; kbt <= 0; state <= K_P2; end
                K_P2: begin
                    if (b == cfg_db - 1) begin b <= 0; state <= K_P2W; end else b <= b + 1;
                end
                K_P2W: if (qn == cfg_db) begin
                    if (phase == 2'd0) state <= K_QRS; else state <= kvx ? K_XK : K_KST;
                    ws <= 0; wk <= 0; xb <= 0;
                end
                K_QRS: begin                                           // P1: the Q row was already written wide into A during the second pass; this cycle only writes the scale
                    ob <= 0; b <= 0;
                    if (t == tlast) begin phase <= 1; t <= 0; tdb <= 0; tqb <= 0; tdh <= 0; state <= rs0; end
                    else begin t <= t + 1; tdb <= tdb + cfg_db; if (rowi == R - 1) tqb <= tqb + cfg_db; tdh <= tdh + dbe; state <= rs0; end
                end
                K_KST: begin
                    scbuf[t % C] <= rq_scale;
                    if ((t % C) == C - 1) state <= K_KEM;
                    else begin t <= t + 1; tdb <= tdb + cfg_db; if (rowi == R - 1) tqb <= tqb + cfg_db; tdh <= tdh + dbe; ob <= 0; b <= 0; state <= rs0; end
                end
                K_KEM: begin state <= K_KEB; wk <= 0; end
                K_XK: begin                                            // export the K row (DB beats)
                    if (xb == cfg_db - 1) begin
                        xb <= 0;
                        xsc[tslot] <= rq_scale;
                        state <= (tslot == SPT - 1 || t == tlast) ? K_XS : K_KST;
                    end else xb <= xb + 1;
                end
                K_XS: state <= K_KST;                                  // export the K-scale beat
                K_KEB: begin
                    if (wk == cfg_ks1 - 1) begin
                        wk <= 0; ob <= 0; b <= 0;
                        if (t == tlast) begin phase <= 2; t <= 0; tdb <= 0; tqb <= 0; tdh <= 0; state <= K_VLD; end
                        else begin t <= t + 1; tdb <= tdb + cfg_db; if (rowi == R - 1) tqb <= tqb + cfg_db; tdh <= tdh + dbe; state <= rs0; end
                    end else wk <= wk + 1;
                end
                K_VLD: begin
                    if (b == cfg_db - 1) begin
                        b <= 0;
                        if ((t % SK) == SK - 1) begin nb2c <= 0; state <= K_VEB; end
                        else begin t <= t + 1; tdb <= tdb + cfg_db; if (rowi == R - 1) tqb <= tqb + cfg_db; tdh <= tdh + dbe; end
                    end else b <= b + 1;
                end
                K_VEB: if (!veb_hold) begin
                    if (nb2c == cfg_nb2 - 1) begin
                        nb2c <= 0;
                        if (t == cfg_ntok - 1) state <= K_FIN;
                        else begin t <= t + 1; tdb <= tdb + cfg_db; if (rowi == R - 1) tqb <= tqb + cfg_db; tdh <= tdh + dbe; state <= K_VLD; end
                    end else nb2c <= nb2c + 1;
                end
                K_FIN: begin done <= 1; state <= K_IDLE; end           // the last weight-source write (one cycle late) lands in this cycle
                default: state <= K_IDLE;
            endcase
        end
    end
endmodule
