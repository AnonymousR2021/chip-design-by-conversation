`timescale 1ns/1ps
`include "sram_1r1w.v"
// mlp_top: Gemma-style MLP sublayer (incl. residual), a single gemm_top5 reused 3 times:
//   x (INT16 residual rows, M = MB*R rows, width Dm) --RMSNorm--> y --rowquant--> Y8 (INT8, scale)            [per row: same as nq_top]
//   gate = GELU(Y8 x Wg)  (INT8, GELU table looked up in the output fusion)     up = Y8 x Wu  (INT16)                  [GEMM 1, 2; shared A / rscale / shift2]
//   h = sat16(round(gate * up / 2^gsh))  (geglu_mul)  --rowquant--> H8 (INT8, scale2), written back to A storage   [per row]
//   out = sat16( sat16(round(round(H8 x Wd * mult >> s1) * scale2 >> s2h)) + x )                      [GEMM 3, with INT16 residual]
// cfg_i8 = 1: INT8 weights (pass2, K slice count SK = S/2, adjacent arrays paired); = 0: INT4 weights (K slice count SK = S).
// The K mapping is uniformly k = kk*SK + p (p = slice index): A storage / weights both use this layout.
// Weight source layout (address wbase + nb*KS + kk, KS = K/SK):
//   INT8: array 2p high nibble (signed), 2p+1 low nibble (unsigned) -- W[kk*SK+p][nb*C+j], order (p, hl, j);
//   INT4: nibble j of array s = W[kk*S+s][nb*C+j].
// mult table (loaded by the host): entries 0..NBF-1 = gate columns, NBF..2NBF-1 = up columns, 2NBF.. = down columns.
module mlp_top #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4,
    parameter AMAXD = 1024, parameter WMAXD = 256, parameter MAXNB = 64, parameter MAXBR = 1024,
    parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter SLAT = 1,
    parameter XDEPTH = 4096, parameter DBMAX = 256, parameter NMAX = 2048, parameter GDEPTH = 1024,
    parameter RNLUT = "rsqrt_lut.hex",
    parameter EXT_GEMM = 0,
    parameter VW = 1          // R3b: vector width (VW words = VW*C elements per cycle), used only for the second-pass quantization of the fused H; must equal the GEMM's VW
) (
    input clk, input rst,
    input [15:0] cfg_mb, input [15:0] cfg_db, input [15:0] cfg_nbf, input [15:0] cfg_ks_m, input [15:0] cfg_ks_f,
    input [15:0] cfg_kc, input [31:0] cfg_epsk, input [4:0] cfg_sa, input [4:0] cfg_sg,
    input [4:0] cfg_nq_s2, input [4:0] cfg_s2h, input [4:0] cfg_gsh,
    input [4:0] cfg_s1g, input [4:0] cfg_s1u, input [4:0] cfg_s1d,
    input [31:0] cfg_wbase_g, input [31:0] cfg_wbase_u, input [31:0] cfg_wbase_d,
    input cfg_i8, input cfg_wsrc,
    input cfg_ng,   // R1: 1 = non-gated MLP (ViT / SigLIP: Linear -> GELU -> Linear): only GEMM 1 (cfg_wbase_g, GELU in the output fusion, optional bias),
                    //   skips GEMM 2 (up) and the multiply (the other geglu input fixed at 2^gsh, so the output is exactly the GELU value); cycle-identical to before when unconnected (z) or 0
    // R3: MLP blocked along F (the whole layer's intermediate results do not fit on chip at full size). cfg_fbn = column blocks per block (multiple of C along F); not blocked when 0 / unconnected / >= cfg_nbf (cycle-identical to before).
    //   Per block: gate GEMM (this block) -> copy -> up GEMM (this block) -> GeGLU + per-row per-block quantization -> down GEMM (K = this block, cfg_ks_fb steps); partial sums accumulate in the GEMM's accumulation buffer,
    //   the last block adds the residual. Requires cfg_nbf a multiple of cfg_fbn. Layout: gate / up weights unchanged (block c starts at column block c*fbn); down arranged by block: wbase_d + c * (db * ks_fb) + nb * ks_fb + kk;
    //   A storage: Y8 from word 0, this block's H8 from word mb*db (GEMM A start step = mb * ks_m); this block's H row scales written to rscale / shift2 from row M on (GEMM read offset M).
    input [15:0] cfg_fbn, input [15:0] cfg_ks_fb,
    // R3b: vector mode cfg_vm (0 / unconnected = cycle-identical to before). bit1 = fused H: GeGLU done directly on the up GEMM's output stream (h written back to gbuf in place),
    //   max|h| accumulated per row at the same time; after the GEMM the pipelined divider computes inv one row per cycle, the second pass reads VW words per cycle, quantizes and writes A wide (requires fbe and the H8 base to be multiples of VW, rows >= 2).
    //   bit0 = no copy: the gate GEMM's output is written straight into gbuf at the same time as omem (removes the G1C copy),
    //   the residual copy is merged into the first RMSNorm pass (writes the GEMM's rmem in the same cycle x is read, removes RC). Same results, DB + F/C fewer cycles per row.
    input [15:0] cfg_vm,
    input gx_ow_we, input [19:0] gx_ow_wa, input [C*16-1:0] gx_ow_wd,   // R3b: output write stream of the shared GEMM (used when EXT_GEMM=1)
    // O1c (cfg_vm bit5): x written directly by the output stream of the upstream (output projection) GEMM (sy_*), accumulating the RMSNorm sum of squares per row at the same time; N1 changed to inject the sum of squares in 1 cycle per row
    input sy_we, input [15:0] sy_wa, input [C*16-1:0] sy_wd, input [15:0] sy_row, input [15:0] sy_nb, input sy_first,
    output [1:0] gm_cfg_acc, output [15:0] gm_cfg_abase, output [15:0] gm_cfg_rsoff,
    input start, output reg busy, output reg done,
    input x_we, input [15:0] x_waddr, input [C*16-1:0] x_wdata,
    input g_we, input [15:0] g_waddr, input [C*16-1:0] g_wdata,
    input b_we, input [15:0] b_waddr, input [C*16-1:0] b_wdata,
    input d_we, input [31:0] d_waddr, input [S*C*4-1:0] d_wdata,
    input s_we, input [31:0] s_waddr, input [S*C*4-1:0] s_wdata,
    input m_we, input [15:0] m_waddr, input [C*16-1:0] m_wdata,
    input [15:0] o_raddr, output [C*16-1:0] o_rdata,
    output [16-1:0] gm_cfg_ks,
    output [16-1:0] gm_cfg_mb,
    output [16-1:0] gm_cfg_nb,
    output [16-1:0] gm_cfg_nblk,
    output [5-1:0] gm_cfg_shift1,
    output gm_cfg_out8,
    output gm_cfg_int8,
    output gm_cfg_wsrc,
    output [32-1:0] gm_cfg_wbase,
    output [16-1:0] gm_cfg_mbase,
    output gm_cfg_rsrow,
    output gm_aw_we,
    output [16-1:0] gm_aw_row,
    output [16-1:0] gm_aw_addr,
    output [C*8-1:0] gm_aw_data,
    output gm_aw_wide, output [VW*C*8-1:0] gm_aw_wdw,   // R3b: wide A write
    output gm_cfg_gelu,
    output gm_cfg_res,
    output gm_start,
    output gm_a_we,
    output [16-1:0] gm_a_wsel,
    output [16-1:0] gm_a_waddr,
    output [8-1:0] gm_a_wdata,
    output gm_d_we,
    output [32-1:0] gm_d_waddr,
    output [S*C*4-1:0] gm_d_wdata,
    output gm_r_we,
    output [16-1:0] gm_r_waddr,
    output [C*16-1:0] gm_r_wdata,
    output gm_rs_we,
    output [16-1:0] gm_rs_waddr,
    output [16-1:0] gm_rs_wdata,
    output gm_s2_we,
    output [16-1:0] gm_s2_waddr,
    output [5-1:0] gm_s2_wdata,
    output gm_s_we,
    output [32-1:0] gm_s_waddr,
    output [S*C*4-1:0] gm_s_wdata,
    output gm_m_we,
    output [16-1:0] gm_m_waddr,
    output [C*16-1:0] gm_m_wdata,
    output [16-1:0] gm_o_raddr,
    input gx_busy,
    input gx_done,
    input [C*16-1:0] gx_o_rdata
);
    localparam L = C;
    localparam SKI = S / 2;
    // ---- R3: blocking
    reg [15:0] fbn_u, ksfb_u;
    always @* begin fbn_u = (^cfg_fbn === 1'bx) ? 16'd0 : cfg_fbn; ksfb_u = (^cfg_ks_fb === 1'bx) ? 16'd0 : cfg_ks_fb; end
    wire ch_on = (fbn_u != 16'd0) && (fbn_u < cfg_nbf);
    wire [15:0] fbe = ch_on ? fbn_u : cfg_nbf;           // column blocks per block (all of them when not blocked)
    reg [15:0] fc;                                        // current block index
    reg [31:0] wofs_gu, wofs_d, wstep_gu, wstep_d; reg [15:0] mofs, mdb, mr, mks;
    always @(posedge clk) begin
        wstep_gu <= fbe * cfg_ks_m; wstep_d <= cfg_db * ksfb_u;
        mdb <= cfg_mb * cfg_db; mr <= cfg_mb * R; mks <= cfg_mb * cfg_ks_m;
    end
    wire lastc = (mofs + fbe >= cfg_nbf);
    reg [15:0] vm_u; always @* vm_u = (^cfg_vm === 1'bx) ? 16'd0 : cfg_vm;
    wire nocp = vm_u[0];
    wire syc = vm_u[5];
    wire syw = syc && (sy_we === 1'b1);
    wire ys_busy; wire n1_hold = syc && ys_busy;
    wire ow_we; wire [19:0] ow_wa; wire [C*16-1:0] ow_wd;   // GEMM output write stream (= omem's write port)                  // this block is the last block (no division used)

    // T1b: all 6 buffers are SRAM macros (synchronous read: address this cycle, data next cycle).
    //   xmem has one read port, time-shared by the residual copy (RC) and the two RMSNorm passes (N1/N2); the valid / last / write address sent out are one cycle later to align.
    //   gbuf reads and the GEMM output (omem) synchronous read issue addresses in the same cycle, data arrive in the same cycle, no extra cycles.
    //   qbuf changed to C bytes per word; reads take SK bytes within the word (requires C % S == 0; INT4 needs S bytes per cycle).

    localparam ST_IDLE = 0, ST_RC = 1, ST_N1 = 2, ST_N1W = 3, ST_N2 = 4, ST_N2W = 5, ST_Q2 = 6, ST_Q2W = 7,
               ST_WS = 8, ST_WR = 9, ST_G1S = 10, ST_G1W = 11, ST_G1C = 12, ST_G2S = 13, ST_G2W = 14,
               ST_H1 = 15, ST_H1W = 16, ST_H2 = 17, ST_H2W = 18, ST_G3S = 19, ST_G3W = 20;
    localparam ST_NX = 5, ST_HX = 6, ST_FD = 7, ST_H1S = 16;
    localparam ST_ZD = 21, ST_ZQ = 22, ST_ZW = 23;              // R3b fused H: divide / second pass / wait for writes   // added in P3 (reuse the numbers of the former N2W / Q2 / Q2W / H1W, those states are no longer used)
    reg [4:0]  state;
    reg        hp;                                    // 0: first section (RMSNorm rows), 1: GeGLU rows
    reg [1:0]  gk;                                    // GEMM index: 0 gate, 1 up, 2 down
    reg [15:0] cmb, ci, b, ycnt, qn, kk, rcn, rcm, rcr, ge, hb;
    reg        ydone;
    // P3: inter-row pipelining (as in nq): the front end (state) produces one row's normalization (x phase: N1/N2) or GeGLU (h phase: H1) result into one slot of ybuf (2 slots),
    //   the back end (qst), for each completed row: wait for the rowquant queue head -> read the ybuf slot and quantize -> wide-word write to A -> write rscale. At most 2 rows in flight.
    localparam Q_IDLE = 0, Q_Q2 = 1, Q_Q2W = 2, Q_WS = 3;
    reg [1:0]  qst, infl; reg infl_up;
    reg        yslot, ysw, qs;
    reg [15:0] qcmb, qci, qb, nleft, rs_sc;

    wire [15:0] nbeats = hp ? fbe : cfg_db;
    wire [15:0] ks_cur = hp ? cfg_ks_f : cfg_ks_m;
    wire [31:0] sk_cur = cfg_i8 ? SKI : S;
    wire [31:0] row32 = cmb * R + ci;
    wire [31:0] qrow32 = qcmb * R + qci;
    // F1b: the row bases row32 * cfg_db and RC's (rcm*R+rcr) * cfg_db changed into registers accumulated along with the counters (previously two levels of multiplication before the read address)
    reg [31:0] xrb; reg [15:0] rcb;
    wire [31:0] xaddr = xrb + b;
    wire n1_v = (state == ST_N1) && !n1_hold;   // O1c: N1 waits while the read-modify-write of the streamed sum of squares is unfinished (otherwise read-port conflict)
    wire n2_v = (state == ST_N2);
    wire rc_v = (state == ST_RC);
    reg n1_q, n2_q, last_q;
    always @(posedge clk) begin
        n1_q <= !rst && n1_v; n2_q <= !rst && n2_v; last_q <= (b == cfg_db - 1);
    end
    wire [15:0] rc_ra = rcb + rcn;
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if ((n1_v || n2_v) && xrb != row32 * cfg_db) $display("XRB_ERROR row=%0d xrb=%0d", row32, xrb);
        if (rc_v && rcb != (rcm * R + rcr) * cfg_db) $display("RCB_ERROR rcb=%0d", rcb);
    end
`endif
    wire [C*16-1:0] xrd, grd, brd, yrd;
    // T1e-2: SRAM read data registered once (updated only on valid cycles, gating-friendly) before rmsnorm / rowquant; valid / last follow one cycle later.
    //   (T1e-1 synthesis: slowest path = SRAM read (~0.37 ns) straight into the first arithmetic stage)
    reg n1_q2, n2_q2, last_q2; reg [C*16-1:0] xrd_r, grd_r, brd_r;
    always @(posedge clk) begin
        n1_q2 <= !rst && n1_q; n2_q2 <= !rst && n2_q; last_q2 <= last_q;
        if (n1_q || n2_q) xrd_r <= xrd;
        if (n2_q) begin grd_r <= grd; brd_r <= brd; end
    end
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_x (.clk(clk), .re(n1_v || n2_v || rc_v), .ra(rc_v ? rc_ra : xaddr[15:0]), .rd(xrd),
        .we(x_we || syw), .wa(syw ? sy_wa : x_waddr), .wd(syw ? sy_wd : x_wdata), .wm(1'b1));
    sram_1r1w #(.W(C*16), .D(DBMAX), .MW(C*16)) u_g (.clk(clk), .re(n2_v), .ra({8'd0, b[7:0]}), .rd(grd),
        .we(g_we && !g_waddr[15]), .wa(g_waddr), .wd(g_wdata), .wm(1'b1));
    // N1a: per-channel shift table (per-channel power-of-2 residual scale): g write port address bit 15 = 1, bit 14 = 0 writes beat g_waddr[7:0] (each lane takes the low 3 bits of g_wdata);
    //   bit 15 = 1, bit 14 = 1 writes the switch chsh_en = g_wdata[0] (reset 0 = off, exactly as before). Read in the same cycle as x, shared by both passes.
    wire [C*3-1:0] urd, uwd;
    genvar gu;
    for (gu = 0; gu < C; gu = gu + 1) begin : UWD
        assign uwd[gu*3 +: 3] = g_wdata[gu*16 +: 3];
    end
    sram_1r1w #(.W(C*3), .D(DBMAX), .MW(C*3)) u_u (.clk(clk), .re(n1_v || n2_v || syw), .ra(syw ? {8'd0, sy_nb[7:0]} : {8'd0, b[7:0]}), .rd(urd),
        .we(g_we && g_waddr[15] && !g_waddr[14]), .wa({8'd0, g_waddr[7:0]}), .wd(uwd), .wm(1'b1));
    reg chsh_en; reg [C*3-1:0] urd_r;
    always @(posedge clk) begin
        if (rst) chsh_en <= 1'b0;
        else if (g_we && g_waddr[15] && g_waddr[14]) chsh_en <= g_wdata[0];
        if (n1_q || n2_q) urd_r <= urd;
    end
    sram_1r1w #(.W(C*16), .D(DBMAX), .MW(C*16)) u_b (.clk(clk), .re(n2_v), .ra({8'd0, b[7:0]}), .rd(brd),
        .we(b_we), .wa(b_waddr), .wd(b_wdata), .wm(1'b1));

    wire rq_ready; wire [15:0] rq_scale; wire [22:0] rq_inv;
    wire rq_qv; wire [C*8-1:0] rq_q;

    // ---------------- GEMM ----------------
    wire g_done, g_busy;
    wire g_start = ((state == ST_G1S) || (state == ST_G2S) || (state == ST_G3S)) && !aw_we;   // start after the last A write (G1S / G3S: both front and back ends finished writing)
    wire [15:0] g_ks  = (gk == 2'd2) ? (ch_on ? ksfb_u : cfg_ks_f) : cfg_ks_m;
    wire [15:0] g_nb  = (gk == 2'd2) ? cfg_db : fbe;
    // R2: block counts precomputed and registered (config does not change while busy); at run time only selected (R1 synthesis slowest path: cfg_mb x column blocks -> gm_cfg_nblk)
    reg [15:0] nblk_f, nblk_d;
    always @(posedge clk) begin nblk_f <= cfg_mb * fbe; nblk_d <= cfg_mb * cfg_db; end
    wire [15:0] g_nblk = (gk == 2'd2) ? nblk_d : nblk_f;
    wire [4:0]  g_s1  = (gk == 2'd0) ? cfg_s1g : (gk == 2'd1) ? cfg_s1u : cfg_s1d;
    wire [31:0] g_wb  = (gk == 2'd0) ? (cfg_wbase_g + wofs_gu) : (gk == 2'd1) ? (cfg_wbase_u + wofs_gu) : (cfg_wbase_d + wofs_d);
    wire [15:0] g_mbs = (gk == 2'd0) ? mofs : (gk == 2'd1) ? (cfg_nbf + mofs) : ((cfg_nbf << 1) + ((ch_on && fc != 16'd0) ? cfg_db : 16'd0));   // R3: from block 2 on use the second copy of the down mult (bias 0)
    wire c_rs_we = (qst == Q_WS);
    // P1: rowquant's second pass outputs C INT8 per cycle, written straight into the GEMM's A storage (wide word, word address = row-block base + beat index); qbuf and the S-byte write loop removed.
    reg aw_we; reg [15:0] aw_addr, aw_row, rbase; reg [C*8-1:0] aw_data;
    reg aw_wide, aw_hp; reg [VW*C*8-1:0] aw_wdw;
    wire zq_v4; wire [15:0] zq_a4, zq_r4; wire [VW*C*8-1:0] zq_q;   // output of the R3b fused-H second pass (see below)
    always @(posedge clk) begin
        aw_we <= !rst && (rq_qv || zq_v4); aw_addr <= zq_v4 ? zq_a4 : (rbase + qn); aw_row <= zq_v4 ? zq_r4 : qci;
        aw_wide <= zq_v4 && (VW > 1); aw_hp <= zq_v4 ? 1'b1 : hp;
        if (rq_qv) aw_data <= rq_q;
        else if (zq_v4) aw_data <= zq_q[C*8-1:0];
        if (zq_v4) aw_wdw <= zq_q;
    end
    genvar gs;
    // residual copy (xmem -> the GEMM's rmem, layout (nb*MB+mb)*R + r)
    reg r_we; reg [15:0] r_waddr;
    always @(posedge clk) begin
        r_we <= !rst && (rc_v || (nocp && n2_v));      // O1c: residual copy moved to N2 (only 1 cycle left in N1 when fused)
        r_waddr <= (nocp && n2_v) ? ((b * cfg_mb + cmb) * R + ci) : ((rcn * cfg_mb + rcm) * R + rcr);
    end
    wire [C*16-1:0] r_wdata = xrd;
    // GEMM output read port: copy the gate result / take gate,up for GeGLU / host read
    // T1e-3: multiplications removed from addresses/counters (T1e-2 slowest path: cfg_mb -> multiply -> ge compare -> state machine, 742 MHz).
    //   mbr1 / nbf1 = config values precomputed and registered (config does not change while busy); hbm = hb*cfg_mb*R maintained by accumulation; ge's end test changed to a two-level counter.
    reg [15:0] mbr, mbr1, nbf1, hbm, gr, gbn;
    always @(posedge clk) begin mbr <= cfg_mb * R; mbr1 <= cfg_mb * R - 1; nbf1 <= fbe - 1; end
    wire [15:0] h_e = hbm + cmb * R + ci;
    wire [15:0] g_oraddr = (state == ST_G1C) ? ge : (state == ST_H1) ? h_e : o_raddr;
    wire [C*16-1:0] g_odata;
    assign o_rdata = g_odata;
    wire [4:0] s2_val = hp ? cfg_s2h : cfg_nq_s2;

    // ---- GEMM bus: EXT_GEMM=0 internal instance, =1 provided by the external shared GEMM core ----
    assign gm_cfg_ks = g_ks;
    assign gm_cfg_acc = (gk == 2'd2 && ch_on) ? ((fc == 16'd0) ? 2'd1 : lastc ? 2'd3 : 2'd2) : 2'd0;
    assign gm_cfg_abase = (gk == 2'd2 && ch_on) ? mks : 16'd0;
    assign gm_cfg_rsoff = (gk == 2'd2 && ch_on) ? mr : 16'd0;
    assign gm_cfg_mb = cfg_mb;
    assign gm_cfg_nb = g_nb;
    assign gm_cfg_nblk = g_nblk;
    assign gm_cfg_shift1 = g_s1;
    assign gm_cfg_out8 = gk == 2'd0;
    assign gm_cfg_int8 = cfg_i8;
    assign gm_cfg_wsrc = cfg_wsrc;
    assign gm_cfg_wbase = g_wb;
    assign gm_cfg_mbase = g_mbs;
    assign gm_cfg_rsrow = 1'b1;
    assign gm_aw_we = aw_we;
    assign gm_aw_row = aw_row;
    assign gm_aw_addr = aw_addr;
    assign gm_aw_data = aw_data;
    assign gm_aw_wide = aw_wide; assign gm_aw_wdw = aw_wdw;
    assign gm_cfg_gelu = gk == 2'd0;
    assign gm_cfg_res = gk == 2'd2;
    assign gm_start = g_start;
    assign gm_a_we = 1'b0;
    assign gm_a_wsel = 16'd0;
    assign gm_a_waddr = 16'd0;
    assign gm_a_wdata = 8'd0;
    assign gm_d_we = d_we;
    assign gm_d_waddr = d_waddr;
    assign gm_d_wdata = d_wdata;
    assign gm_r_we = r_we;
    assign gm_r_waddr = r_waddr;
    assign gm_r_wdata = r_wdata;
    wire zd_we; wire [15:0] zd_row, zd_sc;          // R3b fused H: division results written as row scales (see below)
    assign gm_rs_we = c_rs_we | zd_we;
    assign gm_rs_waddr = zd_we ? (zd_row + (ch_on ? mr : 16'd0)) : (qrow32[15:0] + ((hp && ch_on) ? mr : 16'd0));
    assign gm_rs_wdata = zd_we ? zd_sc : rs_sc;
    assign gm_s2_we = c_rs_we | zd_we;
    assign gm_s2_waddr = gm_rs_waddr;
    assign gm_s2_wdata = zd_we ? cfg_s2h : s2_val;
    assign gm_s_we = s_we;
    assign gm_s_waddr = s_waddr;
    assign gm_s_wdata = s_wdata;
    assign gm_m_we = m_we;
    assign gm_m_waddr = m_waddr;
    assign gm_m_wdata = m_wdata;
    assign gm_o_raddr = g_oraddr;
    generate if (EXT_GEMM == 0) begin : G_INT
        gemm_top5 #(.R(R), .C(C), .S(S), .VW(VW), .LAT(LAT), .THR(THR), .NBUF(NBUF), .AMAXD(AMAXD), .WMAXD(WMAXD),
                .MAXNB(MAXNB), .MAXBR(MAXBR), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH), .SLAT(SLAT)) g (
            .clk(clk), .rst(rst),
            .cfg_ks(gm_cfg_ks),
            .cfg_mb(gm_cfg_mb),
            .cfg_nb(gm_cfg_nb),
            .cfg_nblk(gm_cfg_nblk),
            .cfg_shift1(gm_cfg_shift1),
            .cfg_out8(gm_cfg_out8),
            .cfg_int8(gm_cfg_int8),
            .cfg_wsrc(gm_cfg_wsrc),
            .cfg_wbase(gm_cfg_wbase),
            .cfg_mbase(gm_cfg_mbase),
            .cfg_rsrow(gm_cfg_rsrow),
            .aw_we(gm_aw_we),
            .aw_row(gm_aw_row),
            .aw_addr(gm_aw_addr),
            .aw_data(gm_aw_data), .aw_wide(gm_aw_wide), .aw_wdw(gm_aw_wdw),
            .cfg_gelu(gm_cfg_gelu),
            .cfg_res(gm_cfg_res),
            .start(gm_start),
            .cfg_acc(gm_cfg_acc), .cfg_abase(gm_cfg_abase), .cfg_rsoff(gm_cfg_rsoff),
            .a_we(gm_a_we),
            .a_wsel(gm_a_wsel),
            .a_waddr(gm_a_waddr),
            .a_wdata(gm_a_wdata),
            .d_we(gm_d_we),
            .d_waddr(gm_d_waddr),
            .d_wdata(gm_d_wdata),
            .r_we(gm_r_we),
            .r_waddr(gm_r_waddr),
            .r_wdata(gm_r_wdata),
            .rs_we(gm_rs_we),
            .rs_waddr(gm_rs_waddr),
            .rs_wdata(gm_rs_wdata),
            .s2_we(gm_s2_we),
            .s2_waddr(gm_s2_waddr),
            .s2_wdata(gm_s2_wdata),
            .s_we(gm_s_we),
            .s_waddr(gm_s_waddr),
            .s_wdata(gm_s_wdata),
            .m_we(gm_m_we),
            .m_waddr(gm_m_waddr),
            .m_wdata(gm_m_wdata),
            .o_raddr(gm_o_raddr),
            .busy(g_busy),
            .done(g_done),
            .stall_cnt(),
            .o_rdata(g_odata),
            .ow_we(ow_we), .ow_wa(ow_wa), .ow_wd(ow_wd)
        );
    end else begin : G_EXT
        assign g_busy = gx_busy;
        assign g_done = gx_done;
        assign g_odata = gx_o_rdata;
        assign ow_we = gx_ow_we; assign ow_wa = gx_ow_wa; assign ow_wd = gx_ow_wd;
    end endgenerate

    // ---------------- RMSNorm / GeGLU -> row stream -> rowquant ----------------
    wire rn_ready; wire [31:0] rn_rp; wire [4:0] rn_h;
    wire rn_yv; wire [C*16-1:0] rn_y;
    // ---------------- O1c: RMSNorm sum of squares on the stream (same formula as rmsnorm's first pass: sum(x^2 << 2u), 64-bit), per-row accumulation read-modify-write ----------------
    reg y0_v, y0_f, y1_v, y1_f, y2_v, y2_f, y3_v, y3_f, y4_v, y4_f; reg [15:0] y0_r, y1_r, y2_r, y3_r, y4_r;
    reg [C*16-1:0] y0_x; reg [C*32-1:0] y1_sq; reg [C*3-1:0] y1_u; reg [C*46-1:0] y2_s; reg [63:0] y3_t, y4_t;
    reg [63:0] y_sum; integer yi;
    always @* begin y_sum = 64'd0; for (yi = 0; yi < C; yi = yi + 1) y_sum = y_sum + {18'd0, y2_s[yi*46 +: 46]}; end
    wire [63:0] ss_rd; reg [63:0] ss_q;
    wire ss_rre = syc && n1_v;
    assign ys_busy = syw || y0_v || y1_v || y2_v || y3_v || y4_v;                          // the N1 cycle reads this row's sum of squares
    wire [63:0] ss_new = y4_f ? y4_t : (ss_rd + y4_t);
    sram_1r1w #(.W(64), .D(MAXBR), .MW(64)) u_ss (.clk(clk), .re(y3_v || ss_rre), .ra(ss_rre ? row32[15:0] : y3_r), .rd(ss_rd),
        .we(y4_v), .wa(y4_r), .wd(ss_new), .wm(1'b1));
    always @(posedge clk) begin
        y0_v <= !rst && syw; y0_f <= sy_first; y0_r <= sy_row; if (syw) y0_x <= sy_wd;            // u table read in the same cycle, arrives next cycle
        y1_v <= !rst && y0_v; y1_f <= y0_f; y1_r <= y0_r;
        if (y0_v) begin
            for (yi = 0; yi < C; yi = yi + 1) y1_sq[yi*32 +: 32] <= $signed(y0_x[yi*16 +: 16]) * $signed(y0_x[yi*16 +: 16]);
            y1_u <= chsh_en ? urd : {(C*3){1'b0}};
        end
        y2_v <= !rst && y1_v; y2_f <= y1_f; y2_r <= y1_r;
        if (y1_v) for (yi = 0; yi < C; yi = yi + 1) y2_s[yi*46 +: 46] <= {14'd0, y1_sq[yi*32 +: 32]} << {y1_u[yi*3 +: 3], 1'b0};
        y3_v <= !rst && y2_v; y3_f <= y2_f; y3_r <= y2_r; if (y2_v) y3_t <= y_sum;
        y4_v <= !rst && y3_v; y4_f <= y3_f; y4_r <= y3_r; y4_t <= y3_t;
        if (n1_q) ss_q <= ss_rd;
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (y3_v && y4_v && y3_r == y4_r) $display("SYC_RMW_ERROR row=%0d", y3_r);
`endif
    rmsnorm #(.L(L), .LUTFILE(RNLUT), .GATE(1), .PIPE(1), .CHSH(1)) rn (   // T1d-2: GATE=1 (results and cycles unchanged)
        .clk(clk), .rst(rst), .cfg_ln(1'b0), .cfg_kinv(32'd0), .cfg_ks(6'd0), .cfg_kc(cfg_kc), .cfg_epsk(cfg_epsk), .cfg_sa(cfg_sa), .cfg_sg(cfg_sg),
        .p1_valid(n1_q2 && !syc), .p1_last(last_q2), .x1(xrd_r), .ready(rn_ready), .rp(rn_rp), .h(rn_h),
        .ssx_v(n1_q2 && syc), .ssx(ss_q),
        .p2_valid(n2_q2), .x2(xrd_r), .g2(grd_r), .b2(brd_r), .y_valid(rn_yv), .y(rn_y),
        .cfg_chsh(chsh_en), .u1(urd_r), .u2(urd_r)
    );
    // omem synchronous read: g_odata one cycle after the address; the paired write address / valid / row-block coordinates delayed one cycle to match
    reg h1_q, g1c_q; reg [15:0] h_e_q, ge_q, hb_q, cmb_q, ci_q;
    always @(posedge clk) begin
        if (rst) begin h1_q <= 0; g1c_q <= 0; h_e_q <= 0; ge_q <= 0; hb_q <= 0; cmb_q <= 0; ci_q <= 0; end
        else begin h1_q <= (state == ST_H1); g1c_q <= (state == ST_G1C); h_e_q <= h_e; ge_q <= ge; hb_q <= hb; cmb_q <= cmb; ci_q <= ci; end
    end
    wire gg_yv; wire [C*16-1:0] gg_y;
    wire [C*16-1:0] gq_lane;                        // N1a: gate (activation table output) 16 bits; with the original 8-bit table the values are within INT8 range, results unchanged
    wire [C*16-1:0] gbrd;
    // ---------------- R3b-1b: fused H (cfg_vm bit1) ----------------
    localparam LVW = (VW > 1) ? $clog2(VW) : 1;
    // conditions for fused H (otherwise the original H path is used automatically, same results): column blocks per block and the H8 base are multiples of VW, rows >= 2
    wire fz_ok = (VW == 1) || ((fbe[LVW-1:0] == 0) && (!ch_on || mdb[LVW-1:0] == 0));
    wire fz = vm_u[1] && fz_ok && (cfg_mb * R >= 2);
    // coordinates of the GEMM output stream: output order = column block nb outer, row ro = mb*R + r inner (address = nb*mbr + ro). gbuf fused layout: bank nb % VW, address (nb / VW)*mbr + ro
    reg [15:0] os_ro, os_nb, os_ibb;
    wire os_on = ow_we && (state == ST_G1W || state == ST_G2W);
    wire [LVW-1:0] os_bk = (VW == 1) ? {LVW{1'b0}} : os_nb[LVW-1:0];
    wire [15:0] os_ib = os_ibb + os_ro;
    always @(posedge clk) begin
        if (rst || g_start) begin os_ro <= 0; os_nb <= 0; os_ibb <= 0; end
        else if (os_on) begin
            if (os_ro == mbr1) begin
                os_ro <= 0; os_nb <= os_nb + 16'd1;
                if (VW == 1 || os_bk == VW - 1) os_ibb <= os_ibb + mbr;
            end else os_ro <= os_ro + 16'd1;
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (fz && os_on && ow_wa != os_nb * mbr + os_ro) $display("FZ_ORDER_ERROR wa=%0d nb=%0d ro=%0d", ow_wa, os_nb, os_ro);
`endif
    // gbuf writes the gate for the test to see (linear address, same as omem)
    wire gb_we = (fz || nocp) ? (ow_we && state == ST_G1W) : g1c_q;
    wire [9:0] gb_wa = (fz || nocp) ? ow_wa[9:0] : ge_q[9:0];
    wire [C*16-1:0] gb_wd = (fz || nocp) ? ow_wd : g_odata;
    // fused: the up output stream reads gate (same address), data arrives 1 cycle later; registered once more before GeGLU
    wire zu_re = fz && !ng && os_on && state == ST_G2W;
    reg zu_v1, zu_v2, zu_f1, zu_f2; reg [LVW-1:0] zu_b1, zu_b2; reg [15:0] zu_i1, zu_i2, zu_r1, zu_r2;
    reg [C*16-1:0] zu_u1, zu_u2, zu_g2;
    // second-pass read (all banks same address)
    wire zq_iss; wire [15:0] zq_ra;
    wire [15:0] gb_ra = zq_iss ? zq_ra : zu_re ? os_ib : (h_e >> ((VW == 1) ? 0 : LVW));
    wire gb_re = zq_iss || zu_re || (state == ST_H1);
    reg [LVW-1:0] gb_sel; always @(posedge clk) if (gb_re) gb_sel <= (VW == 1) ? {LVW{1'b0}} : zu_re ? os_bk : h_e[LVW-1:0];
    wire [VW*C*16-1:0] gbr;
    // h write-back (fused): GeGLU output and pipeline coordinates
    wire hw_v; wire [LVW-1:0] hw_b; wire [15:0] hw_i;
    genvar gv;
    for (gv = 0; gv < VW; gv = gv + 1) begin : GB
        wire wfz = fz && ((gb_we && os_bk == gv) || (hw_v && hw_b == gv));
        wire wol = !fz && gb_we && (VW == 1 || gb_wa[LVW-1:0] == gv);
        sram_1r1w #(.W(C*16), .D((GDEPTH + VW - 1) / VW), .MW(C*16)) u_gb (.clk(clk), .re(gb_re), .ra(gb_ra), .rd(gbr[gv*C*16 +: C*16]),
            .we(wfz || wol), .wa(fz ? (gb_we ? os_ib : hw_i) : ({6'd0, gb_wa} >> ((VW == 1) ? 0 : LVW))), .wd((fz && !gb_we) ? gg_y : gb_wd), .wm(1'b1));
    end
    assign gbrd = gbr[gb_sel*C*16 +: C*16];
    generate
        for (gs = 0; gs < C; gs = gs + 1) begin : GQ
            assign gq_lane[gs*16 +: 16] = gbrd[gs*16 +: 16];
        end
    endgenerate
    always @(posedge clk) begin
        zu_v1 <= !rst && zu_re; zu_v2 <= !rst && zu_v1;
        zu_b1 <= os_bk; zu_i1 <= os_ib; zu_r1 <= os_ro; zu_f1 <= (os_nb == 16'd0); zu_u1 <= ow_wd;
        zu_b2 <= zu_b1; zu_i2 <= zu_i1; zu_r2 <= zu_r1; zu_f2 <= zu_f1; zu_u2 <= zu_u1; zu_g2 <= gbrd;
    end
    geglu_mul #(.L(C), .GW(16)) gg (.clk(clk), .rst(rst), .valid_in(fz ? zu_v2 : h1_q), .sh(cfg_gsh),
                           .gq(fz ? zu_g2 : gq_lane), .u(fz ? zu_u2 : g_odata), .valid_out(gg_yv), .y(gg_y));
    // GeGLU 2 cycles: coordinates follow
    reg zg_v1, zg_f1, zg_f2; reg [LVW-1:0] zg_b1, zg_b2; reg [15:0] zg_i1, zg_i2, zg_r1, zg_r2;
    always @(posedge clk) begin
        zg_v1 <= !rst && fz && zu_v2;
        zg_b1 <= zu_b2; zg_i1 <= zu_i2; zg_r1 <= zu_r2; zg_f1 <= zu_f2;
        zg_b2 <= zg_b1; zg_i2 <= zg_i1; zg_r2 <= zg_r1; zg_f2 <= zg_f1;
    end
    assign hw_v = fz && gg_yv && !ng; assign hw_b = zg_b2; assign hw_i = zg_i2;
    // row max |h| (read-modify-write; a row repeats only every mbr cycles, requires mbr >= 2). Non-gated: h = gate, look at the gate output stream directly
    wire        hm_v = fz && (ng ? (os_on && state == ST_G1W) : hw_v);
    wire [15:0] hm_r = ng ? os_ro : zg_r2;
    wire        hm_f = ng ? (os_nb == 16'd0) : zg_f2;
    wire [C*16-1:0] hm_x = ng ? ow_wd : gg_y;
    function [15:0] abs16f(input [15:0] v); abs16f = v[15] ? (~v + 16'd1) : v; endfunction
    // timing fix: cycle 1 stores each lane's |h|, cycle 2 a comparison tree (log2 C levels) finds this word's max, then the read-modify-write
    localparam CP = (C <= 1) ? 1 : (1 << $clog2(C));
    reg hm_va, hm_fa, hm_vb, hm_fb; reg [15:0] hm_ra, hm_rb; reg [CP*16-1:0] hm_ab; reg [15:0] hm_mb;
    reg [CP*16-1:0] hm_t; integer hl_, hk_;
    always @* begin
        hm_t = hm_ab;
        for (hl_ = CP / 2; hl_ >= 1; hl_ = hl_ / 2)
            for (hk_ = 0; hk_ < hl_; hk_ = hk_ + 1)
                hm_t[hk_*16 +: 16] = (hm_t[(2*hk_+1)*16 +: 16] > hm_t[(2*hk_)*16 +: 16]) ? hm_t[(2*hk_+1)*16 +: 16] : hm_t[(2*hk_)*16 +: 16];
    end
    integer hi_;
    always @(posedge clk) begin
        hm_va <= !rst && hm_v; hm_fa <= hm_f; hm_ra <= hm_r;
        if (hm_v) for (hi_ = 0; hi_ < CP; hi_ = hi_ + 1) hm_ab[hi_*16 +: 16] <= (hi_ < C) ? abs16f(hm_x[hi_*16 +: 16]) : 16'd0;
        hm_vb <= !rst && hm_va; hm_fb <= hm_fa; hm_rb <= hm_ra;
        if (hm_va) hm_mb <= hm_t[15:0];
    end
    reg hm_v1, hm_f1; reg [15:0] hm_r1, hm_m1;
    always @(posedge clk) begin hm_v1 <= !rst && hm_vb; hm_f1 <= hm_fb; hm_r1 <= hm_rb; hm_m1 <= hm_mb; end
    wire [15:0] rmx_rd; wire zd_re; wire [15:0] zd_ra;
    wire [15:0] rmx_new = (hm_f1 || hm_m1 > rmx_rd) ? hm_m1 : rmx_rd;
    sram_1r1w #(.W(16), .D(MAXBR), .MW(16)) u_rmx (.clk(clk), .re(hm_vb || zd_re), .ra(zd_re ? zd_ra : hm_rb), .rd(rmx_rd),
        .we(hm_v1), .wa(hm_r1), .wd(rmx_new), .wm(1'b1));
`ifndef SYNTHESIS
    always @(posedge clk) if (hm_vb && hm_v1 && hm_rb == hm_r1) $display("FZ_RMW_ERROR row=%0d", hm_rb);
`endif
    // R1/R2: non-gated h = the GELU value itself: bypasses the multiplier, 2 cycles late like geglu_mul (R2: selector moved from the multiplier input to its output, timing fix)
    reg [C*16-1:0] ngq1, ngq2;
    always @(posedge clk) begin if (h1_q) ngq1 <= gq_lane; ngq2 <= ngq1; end
    wire [C*16-1:0] ng_y;
    for (gs = 0; gs < C; gs = gs + 1) begin : NGY
        assign ng_y[gs*16 +: 16] = ngq2[gs*16 +: 16];
    end
    wire ys_v = hp ? gg_yv : rn_yv;
    wire ng = (cfg_ng === 1'b1);
    wire [C*16-1:0] ys = hp ? (ng ? ng_y : gg_y) : rn_y;
    wire q2_v = (qst == Q_Q2);
    reg q2_q, q2last_q; always @(posedge clk) begin q2_q <= !rst && q2_v; q2last_q <= (qb == nbeats - 1); end
    localparam LDB = $clog2(DBMAX);
    wire [15:0] y_ra = {qs, qb[LDB-1:0]}, y_wa = {ysw, ycnt[LDB-1:0]};   // ybuf 2 slots, slot index one bit above the beat index
    sram_1r1w #(.W(C*16), .D(2 * DBMAX), .MW(C*16)) u_y (.clk(clk), .re(q2_v), .ra(y_ra), .rd(yrd),
        .we(ys_v), .wa(y_wa), .wd(ys), .wm(1'b1));
    reg q2_q2; reg [C*16-1:0] yrd_r;                         // T1e-2: ybuf read registered once before rowquant's second pass
    reg q2last_q2;
    always @(posedge clk) begin q2_q2 <= !rst && q2_q; q2last_q2 <= q2last_q; if (q2_q) yrd_r <= yrd; end
    rowquant #(.L(L), .GATE(1), .PIPE(1), .QD(1)) rq (
        .clk(clk), .rst(rst),
        .p1_valid(ys_v), .p1_last(ycnt == nbeats - 1), .x1(ys), .ready(rq_ready), .scale(rq_scale), .inv(rq_inv),
        .p2_valid(q2_q2), .x2(yrd_r), .p2_last(q2last_q2), .nrow(), .q_valid(rq_qv), .q(rq_q)
    );


    // ---------------- R3b-1b: division (one row per cycle) and second pass (VW words per cycle) of the fused H ----------------
    reg [15:0] zd_cnt, zq_ro, zq_j, zq_jb, zq_rr, zq_ab, zq_ja, nbw1; reg [3:0] zd_dr; reg zd_v1; reg [15:0] zd_r1;
    reg zq_run, zq_fin, zq_seen; reg [1:0] zq_wt;
    always @(posedge clk) nbw1 <= (fbe >> ((VW == 1) ? 0 : LVW)) - 16'd1;
    assign zd_re = (state == ST_ZD) && (zd_dr == 4'd0) && (zd_cnt != mbr);
    assign zd_ra = zd_cnt;
    wire [15:0] zd_m = (rmx_rd == 16'd0) ? 16'd1 : rmx_rd;
    wire dv_o; wire [22:0] dv_inv; wire [15:0] dv_m, dv_t;
    rdiv_pipe #(.TW(16)) u_div (.clk(clk), .rst(rst), .v_in(zd_v1), .m(zd_m), .tag(zd_r1),
        .v_out(dv_o), .inv(dv_inv), .m_out(dv_m), .tag_out(dv_t));
    assign zd_we = dv_o; assign zd_row = dv_t; assign zd_sc = dv_m;
    wire [22:0] inv_rd;
    sram_1r1w #(.W(23), .D(MAXBR), .MW(23)) u_inv (.clk(clk), .re(zq_run), .ra(zq_ro), .rd(inv_rd),
        .we(dv_o), .wa(dv_t), .wd(dv_inv), .wm(1'b1));
    assign zq_iss = zq_run; assign zq_ra = zq_jb + zq_ro;
    reg zq_v1, zq_v1b, zq_v1c, zq_v2, zq_v3; reg [15:0] zq_a1, zq_a1b, zq_a1c, zq_a2, zq_a3, zq_r1, zq_r1b, zq_r1c, zq_r2, zq_r3;
    reg [VW*C*16-1:0] zq_x;   // R3b-1c: SRAM read registered once before the multiply; F1: one copy of inv per word (less fanout), multiply split into two partial products, one more cycle
    always @(posedge clk) begin
        zd_v1 <= !rst && zd_re; zd_r1 <= zd_cnt;
        zq_v1 <= !rst && zq_run; zq_v1b <= !rst && zq_v1; zq_v1c <= !rst && zq_v1b; zq_v2 <= !rst && zq_v1c; zq_v3 <= !rst && zq_v2;
        zq_a1 <= zq_ab + zq_ja; zq_r1 <= zq_rr; zq_a1b <= zq_a1; zq_r1b <= zq_r1; zq_a1c <= zq_a1b; zq_r1c <= zq_r1b; zq_a2 <= zq_a1c; zq_r2 <= zq_r1c; zq_a3 <= zq_a2; zq_r3 <= zq_r2;
        if (rst || state != ST_ZD) begin
            zd_cnt <= 0; zd_dr <= 4'd12; zq_run <= 0; zq_fin <= 0; zq_seen <= 0; zq_wt <= 0;
            zq_ro <= 0; zq_j <= 0; zq_jb <= 0; zq_rr <= 0; zq_ja <= 0; zq_ab <= ch_on ? mdb : 16'd0;
        end else begin
            if (zd_dr != 4'd0) zd_dr <= zd_dr - 4'd1;
            if (zd_re) zd_cnt <= zd_cnt + 16'd1;
            if (dv_o && !zq_seen) begin zq_seen <= 1'b1; zq_wt <= 2'd2; end
            else if (zq_wt != 2'd0) zq_wt <= zq_wt - 2'd1;
            if (zq_wt == 2'd1) zq_run <= 1'b1;
            if (zq_run) begin
                if (zq_j == nbw1) begin
                    zq_j <= 0; zq_jb <= 0; zq_ja <= 0;
                    if (zq_ro == mbr1) begin zq_run <= 1'b0; zq_fin <= 1'b1; end
                    zq_ro <= zq_ro + 16'd1;
                    if (zq_rr == R - 1) begin zq_rr <= 0; zq_ab <= zq_ab + fbe; end else zq_rr <= zq_rr + 16'd1;
                end else begin zq_j <= zq_j + 16'd1; zq_jb <= zq_jb + mbr; zq_ja <= zq_ja + VW; end
            end
        end
    end
    // second-pass quantization (same as rowquant's second pass: q = clamp(round(x * inv / 2^16), +-127)), VW*C lanes
    reg [VW*C*8-1:0] zq_qr;
    // F1b: valid bit and inv one copy per ZGL lanes (keep prevents merging): previously one zq_v1/zq_v1b drove the enables of VW*C*dozens of flip-flops and inv drove C multipliers -> slow for wide C
    localparam ZGL = 4, NZG = (VW * C + ZGL - 1) / ZGL;
    (* keep *) reg [NZG-1:0] zp_v1, zp_v1b, zp_v1c, zp_v2; (* keep *) reg [NZG*23-1:0] zp_inv;
    genvar gzg;
    for (gzg = 0; gzg < NZG; gzg = gzg + 1) begin : ZGR
        always @(posedge clk) begin
            zp_v1[gzg] <= !rst && zq_run; zp_v1b[gzg] <= !rst && zp_v1[gzg]; zp_v1c[gzg] <= !rst && zp_v1b[gzg]; zp_v2[gzg] <= !rst && zp_v1c[gzg];
            if (zp_v1[gzg]) zp_inv[gzg*23 +: 23] <= inv_rd;
        end
    end
    genvar gz;
    for (gz = 0; gz < VW * C; gz = gz + 1) begin : ZQ
        reg signed [39:0] pr; reg signed [28:0] pl; reg signed [27:0] ph;
        localparam integer ZG = gz / ZGL;
        always @(posedge clk) if (zp_v1[ZG]) zq_x[gz*16 +: 16] <= gbr[gz*16 +: 16];
        wire signed [15:0] xs = zq_x[gz*16 +: 16];
        wire [22:0] iv = zp_inv[ZG*23 +: 23];
        wire signed [39:0] rr = (pr + 40'sd32768) >>> 16;
        always @(posedge clk) begin
            if (zp_v1b[ZG]) begin pl <= xs * $signed({1'b0, iv[11:0]}); ph <= xs * $signed({1'b0, iv[22:12]}); end   // x*inv = x*ih*2^12 + x*il
            if (zp_v1c[ZG]) pr <= ($signed(ph) <<< 12) + $signed(pl);
            if (zp_v2[ZG]) zq_qr[gz*8 +: 8] <= (rr > 40'sd127) ? 8'sd127 : (rr < -40'sd127) ? -8'sd127 : rr[7:0];
        end
    end
    assign zq_v4 = zq_v3; assign zq_a4 = zq_a3; assign zq_r4 = zq_r3; assign zq_q = zq_qr;
`ifndef SYNTHESIS
    always @(posedge clk) if (zq_v3 && VW > 1 && zq_a3[LVW-1:0] != 0) $display("FZ_ALIGN_ERROR addr=%0d", zq_a3);
`endif

    always @(posedge clk) begin
        if (rst) begin
            state <= ST_IDLE; busy <= 0; done <= 0; cmb <= 0; ci <= 0; xrb <= 0; b <= 0; ycnt <= 0; qn <= 0; kk <= 0; rbase <= 0; ydone <= 0;
            qst <= Q_IDLE; infl <= 0; infl_up <= 0; yslot <= 0; ysw <= 0; qs <= 0; qcmb <= 0; qci <= 0; qb <= 0; nleft <= 0; rs_sc <= 0;
            hp <= 0; gk <= 0; rcn <= 0; rcm <= 0; rcr <= 0; rcb <= 0; ge <= 0; hb <= 0; hbm <= 0; gr <= 0; gbn <= 0;
            fc <= 0; wofs_gu <= 0; wofs_d <= 0; mofs <= 0;
        end else begin
            if (ys_v) begin
                ycnt <= ycnt + 1;
                if (ycnt == nbeats - 1) ydone <= 1;
            end
            if (rq_qv) qn <= qn + 1;
            infl_up <= 1'b0;
            infl <= infl + (infl_up ? 2'd1 : 2'd0) - ((q2_q2 && q2last_q2) ? 2'd1 : 2'd0);
            case (qst)
                Q_IDLE: if (busy && nleft != 16'd0 && rq_ready) begin qb <= 0; qn <= 0; rs_sc <= rq_scale; qst <= Q_Q2; end
                Q_Q2: begin
                    if (qb == nbeats - 1) begin qb <= 0; qst <= Q_Q2W; end
                    else qb <= qb + 1;
                end
                Q_Q2W: if (qn == nbeats) qst <= Q_WS;
                Q_WS: begin
                    qs <= ~qs; nleft <= nleft - 1;
                    if (qci == R - 1) begin
                        qci <= 0;
                        if (qcmb == cfg_mb - 1) begin qcmb <= 0; rbase <= (hp && ch_on) ? mdb : 16'd0; end
                        else begin qcmb <= qcmb + 1; rbase <= rbase + nbeats; end
                    end else qci <= qci + 1;
                    qst <= Q_IDLE;
                end
                default: qst <= Q_IDLE;
            endcase
            case (state)
                ST_IDLE: if (start) begin
                    busy <= 1; done <= 0; hp <= 0; gk <= 0; rcn <= 0; rcm <= 0; rcr <= 0; rcb <= 0;
                    fc <= 0; wofs_gu <= 0; wofs_d <= 0; mofs <= 0;
                    if (nocp) begin   // R3b: skip RC (residual written during N1), go straight to N1 (same initialization as at the end of RC)
                        cmb <= 0; ci <= 0; xrb <= 0; b <= 0; yslot <= 0; qcmb <= 0; qci <= 0; qs <= 0; rbase <= 0; nleft <= cfg_mb * R; state <= ST_N1;
                    end else state <= ST_RC;
                end
                ST_RC: begin
                    if (rcr == R - 1) begin
                        rcr <= 0;
                        if (rcm == cfg_mb - 1) begin
                            rcm <= 0; rcb <= 0;
                            if (rcn == cfg_db - 1) begin rcn <= 0; cmb <= 0; ci <= 0; xrb <= 0; b <= 0; yslot <= 0; qcmb <= 0; qci <= 0; qs <= 0; rbase <= 0; nleft <= cfg_mb * R; state <= ST_N1; end
                            else rcn <= rcn + 1;
                        end else begin rcm <= rcm + 1; rcb <= rcb + cfg_db; end
                    end else begin rcr <= rcr + 1; rcb <= rcb + cfg_db; end
                end
                ST_N1: begin
                    if (n1_hold) ;
                    else if (b == cfg_db - 1 || syc) begin b <= 0; state <= ST_N1W; end
                    else b <= b + 1;
                end
                ST_N1W: if (rn_ready && !n1_q && !n1_q2 && infl != 2'd2) begin b <= 0; ycnt <= 0; ydone <= 0; ysw <= yslot; infl_up <= 1'b1; state <= ST_N2; end
                ST_N2: begin
                    if (b == cfg_db - 1) begin b <= 0; state <= ST_NX; end
                    else b <= b + 1;
                end
                ST_NX, ST_HX: if (state == ST_NX || ydone) begin   // next row on the front end (in the h phase, wait until this row's GeGLU output is all in ybuf)
                    b <= 0; hb <= 0; hbm <= 0; yslot <= ~yslot;
                    if (ci == R - 1) begin
                        ci <= 0;
                        if (cmb == cfg_mb - 1) begin cmb <= 0; xrb <= 0; state <= ST_FD; end
                        else begin cmb <= cmb + 1; xrb <= xrb + cfg_db; state <= hp ? ST_H1S : ST_N1; end
                    end else begin ci <= ci + 1; xrb <= xrb + cfg_db; state <= hp ? ST_H1S : ST_N1; end
                end
                ST_FD: if (nleft == 16'd0) begin       // front end done: wait for the back end to write all rows of this phase
                    if (hp) begin gk <= 2; state <= ST_G3S; end
                    else begin gk <= 0; state <= ST_G1S; end
                end
                ST_G1S: if (!aw_we) state <= ST_G1W;
                ST_G1W: if (g_done) begin
                    ge <= 0; gr <= 0; gbn <= 0;
                    if (fz) begin if (ng) state <= ST_ZD; else begin gk <= 1; state <= ST_G2S; end end   // R3b fused H
                    else if (!nocp) state <= ST_G1C;
                    else if (ng) begin                       // R3b: gate already in gbuf, go straight to the h phase / up GEMM (as at the end of G1C)
                        hp <= 1; cmb <= 0; ci <= 0; xrb <= 0; hb <= 0; hbm <= 0; ycnt <= 0; ydone <= 0; yslot <= 0;
                        qcmb <= 0; qci <= 0; qs <= 0; rbase <= ch_on ? mdb : 16'd0; nleft <= cfg_mb * R; state <= ST_H1S;
                    end else begin gk <= 1; state <= ST_G2S; end
                end
                ST_G1C: begin
                    if (gr == mbr1 && gbn == nbf1) begin
                        ge <= 0;
                        if (ng) begin                           // R1: non-gated: skip the up GEMM, go straight to the h phase (as when ST_G2W completes)
                            hp <= 1; cmb <= 0; ci <= 0; xrb <= 0; hb <= 0; hbm <= 0; ycnt <= 0; ydone <= 0; yslot <= 0;
                            qcmb <= 0; qci <= 0; qs <= 0; rbase <= ch_on ? mdb : 16'd0; nleft <= cfg_mb * R; state <= ST_H1S;
                        end else begin gk <= 1; state <= ST_G2S; end
                    end
                    else begin
                        ge <= ge + 1;
                        if (gr == mbr1) begin gr <= 0; gbn <= gbn + 1; end else gr <= gr + 1;
                    end
                end
                ST_G2S: state <= ST_G2W;
                ST_G2W: if (g_done && fz) state <= ST_ZD;
                else if (g_done) begin
                    hp <= 1; cmb <= 0; ci <= 0; xrb <= 0; hb <= 0; hbm <= 0; ycnt <= 0; ydone <= 0; yslot <= 0;
                    qcmb <= 0; qci <= 0; qs <= 0; rbase <= ch_on ? mdb : 16'd0; nleft <= cfg_mb * R; state <= ST_H1S;
                end
                ST_H1S: if (infl != 2'd2) begin ycnt <= 0; ydone <= 0; ysw <= yslot; infl_up <= 1'b1; state <= ST_H1; end
                ST_H1: begin
                    if (hb == fbe - 1) begin hb <= 0; hbm <= 0; state <= ST_HX; end
                    else begin hb <= hb + 1; hbm <= hbm + mbr; end
                end
                ST_ZD: if (zq_fin && !zq_v1 && !zq_v1b && !zq_v1c && !zq_v2 && !zq_v3 && !aw_we) begin gk <= 2; state <= ST_G3S; end
                ST_G3S: if (!aw_we) state <= ST_G3W;
                ST_G3W: if (g_done) begin
                    if (ch_on && !lastc) begin                 // R3: next block (Y8 / its row scales still in place in A / rscale)
                        fc <= fc + 16'd1; wofs_gu <= wofs_gu + wstep_gu; wofs_d <= wofs_d + wstep_d; mofs <= mofs + fbe;
                        hp <= 0; gk <= 0; state <= ST_G1S;
                    end else begin busy <= 0; done <= 1; state <= ST_IDLE; end
                end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
