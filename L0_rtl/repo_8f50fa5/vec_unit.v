`timescale 1ns/1ps
`include "sram_1r1w.v"
// vec_unit: the decode engine's vector unit + vector scratch vmem. Design notes: Docs "decode integration design notes".
//   vmem: VD beats, L INT16 per beat (INT8 values sign-extended in 16-bit slots). Synchronous read (data the cycle after the address).
//         SRAM macros split into two banks by address parity (area V1c, previously two full copies); logically two read ports + one write port (the schedule ensures the two read ports never hit the same bank). External port (GEMV results / host)
//         writes vm_*, reads vx_* (synchronous read, shared with read port A, used only while this unit is idle). RoPE processes one beat every two cycles (the two results written in two cycles).
//   pmem two copies (gain / bias read at the same time), cs / sn one copy each, all SRAM macros; lut / sfile are small and still registers.
//   pmem: parameters (RMSNorm gains / biases), PD beats; cs/sn: RoPE tables, address = t * (seg/2) + b (same as kv_prep); lut: 256-entry INT8 activation table.
//   sfile: per-segment scales produced by QUANT (16 bits), read externally via sc_raddr / sc_rdata (combinational read).
// Each start executes one sub-operation (cfg_op); data are all in vmem, length cfg_len beats, split into cfg_len / cfg_seg segments (one segment = one head when processing per head):
//   0 RMSNORM : dst = rmsnorm(src) per segment, gain pmem[pg + b], bias pmem[pb + b] (b = beat within the segment), parameters kc / epsk / sa / sg  -- = al_ref.rn_ref
//   1 QUANT   : dst = rowquant(src) per segment (INT8 sign-extended), segment s's scale written to sfile[sbase + s]                         -- = al_ref.rq_ref
//   2 ROPE    : rotation of (x[i], x[i + D/2]) within the segment, position cfg_t                                                         -- = al_ref.rope_row
//   3 ACT_MUL : dst = sat16(rsr(lut[sat8(src) + 128] * src2, gsh))   (SwiGLU: src = gate, src2 = up)             -- = H of al_ref.build_mlp
//   4 ADD     : dst = sat16(src + src2)   (residual)
//   5 SAT8    : dst = sat8(src)           (GEMV's INT16 result -> INT8, e.g. V)
// Two-pass operations (RMSNORM / QUANT) read each segment twice, the others once; each cycle processes one whole beat (L elements).
module vec_unit #(
    parameter L = 4, parameter VD = 4096, parameter PD = 1024, parameter TD = 4096, parameter SD = 256,
    parameter RNLUT = "rsqrt_lut.hex"
) (
    input clk, input rst,
    input start, output reg busy, output reg done,
    input [2:0] cfg_op, input [15:0] cfg_src, input [15:0] cfg_src2, input [15:0] cfg_dst,
    input [15:0] cfg_len, input [15:0] cfg_seg,
    input [15:0] cfg_pg, input [15:0] cfg_pb, input [15:0] cfg_kc, input [31:0] cfg_epsk, input [4:0] cfg_sa, input [4:0] cfg_sg,
    input [15:0] cfg_sbase, input [15:0] cfg_t, input [4:0] cfg_gsh,
    input vm_we, input [15:0] vm_waddr, input [L*16-1:0] vm_wdata,
    input [15:0] vx_raddr, output [L*16-1:0] vx_rdata,
    input pm_we, input [15:0] pm_waddr, input [L*16-1:0] pm_wdata,
    input cs_we, input [15:0] cs_waddr, input [L*16-1:0] cs_wdata,
    input sn_we, input [15:0] sn_waddr, input [L*16-1:0] sn_wdata,
    input lut_we, input [7:0] lut_waddr, input [15:0] lut_wdata,   // N1b-2: 16-bit table entries (8-bit mode uses only the low 8 bits)
    input [15:0] sc_raddr, output [15:0] sc_rdata,
    input vx_hold,                                  // 1 = the external read port does not read this cycle (saves SRAM read energy); unconnected (high-Z / X) treated as 0
    // N1b-2 (same numerics as prefill's N1a): unconnected (high-Z / X) treated as 0 = original behavior
    input cfg_chsh,          // 1 = RMSNORM uses per-channel shift u (u table: pm write port address bit 15 = 1, low 3 bits per lane; read address cfg_pu + beat within the segment)
    input [15:0] cfg_pu,
    input cfg_lut16          // 1 = ACT_MUL's activation table uses 16-bit entries (0 = low 8 bits signed, the original table)
);
    // ---------------- storage ----------------
    reg [15:0] lut [0:255];
    reg chs_e, l16_e;
    always @* begin chs_e = (cfg_chsh === 1'b1); l16_e = (cfg_lut16 === 1'b1); end
    reg [15:0] sfile [0:SD-1];
    assign sc_rdata = sfile[sc_raddr];
    always @(posedge clk) begin
        if (lut_we) lut[lut_waddr] <= lut_wdata;
    end

    localparam OP_RMS = 0, OP_Q = 1, OP_ROPE = 2, OP_ACT = 3, OP_ADD = 4, OP_SAT8 = 5;
    localparam S_IDLE = 0, S_P1 = 1, S_P1X = 2, S_P1W = 3, S_P2 = 4, S_P2W = 5, S_RP = 6, S_RPW = 7,
               S_EW = 8, S_EWW = 9, S_NX = 10, S_FIN = 11, S_P1X2 = 12;
    reg [3:0] state;
    reg [15:0] b, s, segoff, ocnt;
    // Synthesis step 4: the combinational divider for the segment count = cfg_len / cfg_seg removed (formerly the slowest path); replaced by testing "one more segment would exceed the length", same result
    wire seg_last = ({2'b0, segoff} + {1'b0, cfg_seg, 1'b0}) > {2'b0, cfg_len};
    wire [15:0] hseg = cfg_seg >> 1;

    // ---------------- read ports (synchronous read, control signals delayed one cycle along with the data) ----------------
    wire is_rms = (cfg_op == OP_RMS);
    wire iss_p1 = (state == S_P1);
    wire iss_p2 = (state == S_P2);
    // Area V1c: vmem no longer stored twice, split into two banks by address parity (bank = lowest address bit, row = address >> 1), one read port per bank.
    //   Logically still read ports A / B, but the two read ports may not hit the same bank in the same cycle, so:
    //   RoPE already takes two cycles per beat: cycle 0 reads A (x[i]), cycle 1 reads B (x[i + d/2]) and the cos / sin tables -- never conflicting;
    //   ACT / ADD read two sources: when the two source bases differ in parity a pair is read every cycle (full speed); when equal, one beat every two cycles (A first then B, half speed, same results).
    reg rph;                                         // RoPE: 0 = read A, 1 = read B (the write port writes only one beat per cycle, so it is two cycles per beat anyway)
    wire iss_rpA = (state == S_RP) && !rph;
    wire iss_rp = (state == S_RP) && rph;            // a pair fully read (the B cycle)
    wire need2 = (cfg_op == OP_ACT) || (cfg_op == OP_ADD);
    wire ew2 = need2 && (cfg_src[0] == cfg_src2[0]); // both sources in the same bank: half speed
    reg eph;                                         // at half speed: 0 = read A, 1 = read B
    wire iss_ewA = (state == S_EW) && (!ew2 || !eph);
    wire iss_ewB = (state == S_EW) && need2 && (!ew2 || eph);
    wire iss_ew = (state == S_EW) && (!ew2 || eph);  // one beat's data fully read
    wire [15:0] raA = cfg_src + segoff + b;
    wire [15:0] raB = (state == S_RP) ? (cfg_src + segoff + b + hseg) : (cfg_src2 + b);
    // Timing V1b: the RoPE table base cfg_t * (seg/2) computed and stored in the start cycle (parameters constant during the operation); only one addition left in the read address
    reg [15:0] tbase;
    always @(posedge clk) if (state == S_IDLE && start) tbase <= cfg_t * hseg;
    wire [15:0] tidx = tbase + b;
    // Storage step 3: SRAM reads registered once before the arithmetic units (SRAM access time gets its own cycle); control signals delayed one more cycle as well
    wire [L*16-1:0] rdA_s, rdB_s, pg_s, pb_s, cs_s, sn_s;     // SRAM read data
    // Timing V1b2: one copy of the read register per user (rmsnorm / rowquant / rope / element-wise), each updated only during its own operation;
    //   previously one rdA fed all multipliers at once, each bit with a fanout in the hundreds; the buffer tree alone took over 0.5 ns
    reg  [L*16-1:0] rdA_n, rdA_q, rdA_r, rdA_e, rdB_r, rdB_e;
    reg  [L*16-1:0] pg_rd, pb_rd, cs_rd, sn_rd;
    wire [L*3-1:0] pu_s; reg [L*3-1:0] pu_rd;   // N1b-2: per-channel shift u (same cycle as rdA_n)
    reg d1_p1, d1_last, d1_p2, d1_rp, d1_ew, d1_rpA, d1_ewA, d1_ewB;
    reg d_p1, d_last, d_p2, d_rp, d_ew;
    // Power step V1a: read registers updated only in the cycle their read data is valid (previously written every cycle; same results, clock-gating friendly)
    always @(posedge clk) begin
        if ((d1_p1 || d1_p2) && is_rms) begin rdA_n <= rdA_s; pu_rd <= pu_s; end
        if ((d1_p1 || d1_p2) && !is_rms) rdA_q <= rdA_s;
        if (d1_rpA) rdA_r <= rdA_s;
        if (d1_rp) rdB_r <= rdB_s;
        if (d1_ewA) rdA_e <= rdA_s;
        if (d1_ewB) rdB_e <= rdB_s;
        if (d1_p2) begin pg_rd <= pg_s; pb_rd <= pb_s; end
        if (d1_rp) begin cs_rd <= cs_s; sn_rd <= sn_s; end
        if (rst) begin d1_p1 <= 0; d1_last <= 0; d1_p2 <= 0; d1_rp <= 0; d1_ew <= 0; d_p1 <= 0; d_last <= 0; d_p2 <= 0; d_rp <= 0; d_ew <= 0;
                       d1_rpA <= 0; d1_ewA <= 0; d1_ewB <= 0; end
        else begin
            d1_p1 <= iss_p1; d1_last <= iss_p1 && (b == cfg_seg - 16'd1);
            d1_p2 <= iss_p2; d1_rp <= iss_rp; d1_ew <= iss_ew;
            d1_rpA <= iss_rpA; d1_ewA <= iss_ewA; d1_ewB <= iss_ewB;
            d_p1 <= d1_p1; d_last <= d1_last; d_p2 <= d1_p2; d_rp <= d1_rp; d_ew <= d1_ew;
        end
    end

    // ---------------- arithmetic units ----------------
    wire rn_ready; wire [31:0] rn_rp; wire [4:0] rn_h; wire rn_yv; wire [L*16-1:0] rn_y;
    rmsnorm #(.L(L), .LUTFILE(RNLUT), .GATE(1), .PIPE(1), .CHSH(1)) rn (.clk(clk), .rst(rst),
        .cfg_kc(cfg_kc), .cfg_epsk(cfg_epsk), .cfg_sa(cfg_sa), .cfg_sg(cfg_sg), .cfg_ln(1'b0), .cfg_kinv(32'd0), .cfg_ks(6'd0),
        .p1_valid(d_p1 && is_rms), .p1_last(d_last), .x1(rdA_n), .ready(rn_ready), .rp(rn_rp), .h(rn_h),
        .p2_valid(d_p2 && is_rms), .x2(rdA_n), .g2(pg_rd), .b2(pb_rd), .y_valid(rn_yv), .y(rn_y),
        .bclr(1'b0), .p2_tag(4'd0), .vrdy(), .cfg_chsh(chs_e), .u1(pu_rd), .u2(pu_rd));
    wire rq_ready; wire [15:0] rq_scale; wire [22:0] rq_inv; wire rq_qv; wire [L*8-1:0] rq_q;
    rowquant #(.L(L), .GATE(1), .PIPE(1)) rq (.clk(clk), .rst(rst),
        .p1_valid(d_p1 && !is_rms), .p1_last(d_last), .x1(rdA_q), .ready(rq_ready), .scale(rq_scale), .inv(rq_inv),
        .p2_valid(d_p2 && !is_rms), .x2(rdA_q), .q_valid(rq_qv), .q(rq_q));
    wire rp_v; wire [L*16-1:0] rp_ya, rp_yb;
    rope #(.L(L), .GATE(1)) rp (.clk(clk), .rst(rst), .valid_in(d_rp), .xa(rdA_r), .xb(rdB_r), .cs(cs_rd), .sn(sn_rd),
        .valid_out(rp_v), .ya(rp_ya), .yb(rp_yb));
    wire p1_ready = is_rms ? rn_ready : rq_ready;

    // Element-wise operations (ACT_MUL / ADD / SAT8), split into a 3-stage pipeline in synthesis step 2:
    //   E0 saturate to INT8 (table address registered once, activation table used as a synchronous-read ROM) | E1 activation table lookup | E2 multiply (ACT) / add (ADD) | E3 rounding shift + saturate -> ew_y.
    //   ew_v is 4 cycles after the read.
    reg e0_v, e1_v, e2_v, ew_v;
    always @(posedge clk) begin
        if (rst) begin e0_v <= 1'b0; e1_v <= 1'b0; e2_v <= 1'b0; ew_v <= 1'b0; end
        else begin e0_v <= d_ew; e1_v <= e0_v; e2_v <= e1_v; ew_v <= e2_v; end
    end
    wire [L*16-1:0] ew_y;
    genvar ge;
    generate for (ge = 0; ge < L; ge = ge + 1) begin : EW
        wire signed [15:0] ea = rdA_e[ge*16 +: 16];
        wire signed [15:0] eb = rdB_e[ge*16 +: 16];
        wire signed [7:0] e8 = (ea > 127) ? 8'sd127 : (ea < -128) ? -8'sd128 : ea[7:0];
        reg signed [7:0] s0;
        reg signed [15:0] a0, b0;
        always @(posedge clk) if (d_ew) begin s0 <= e8; a0 <= ea; b0 <= eb; end
        reg signed [15:0] g1; reg signed [7:0] s1;
        reg signed [15:0] a1, b1;
        always @(posedge clk) if (e0_v) begin g1 <= l16_e ? lut[s0 + 9'sd128] : {{8{lut[s0 + 9'sd128][7]}}, lut[s0 + 9'sd128][7:0]}; s1 <= s0; a1 <= a0; b1 <= b0; end
        reg signed [31:0] p2;
        reg signed [16:0] m2s;
        reg signed [7:0] s2;
        always @(posedge clk) if (e1_v) begin p2 <= g1 * b1; m2s <= a1 + b1; s2 <= s1; end
        wire signed [32:0] pp = {p2, 1'b0};
        (* keep *) reg [4:0] gsh_l; (* keep *) reg [2:0] op_l;           // timing V1b3: one copy per lane, stored at start
        (* keep *) always @(posedge clk) if (state == S_IDLE && start) begin gsh_l <= cfg_gsh; op_l <= cfg_op; end
        wire signed [32:0] ps = pp >>> gsh_l;
        wire signed [32:0] pr2 = (ps + 1) >>> 1;
        reg [15:0] y3;
        always @(posedge clk) if (e2_v) begin
            case (op_l)
                OP_ACT: y3 <= (pr2 > 32767) ? 16'h7fff : (pr2 < -32768) ? 16'h8000 : pr2[15:0];
                OP_ADD: y3 <= (m2s > 32767) ? 16'h7fff : (m2s < -32768) ? 16'h8000 : m2s[15:0];
                default: y3 <= {{8{s2[7]}}, s2};          // SAT8
            endcase
        end
        assign ew_y[ge*16 +: 16] = y3;
    end endgenerate

    // ---------------- write port ----------------
    wire [L*16-1:0] q16;
    genvar gq8;
    generate for (gq8 = 0; gq8 < L; gq8 = gq8 + 1) begin : QX
        assign q16[gq8*16 +: 16] = {{8{rq_q[gq8*8 + 7]}}, rq_q[gq8*8 +: 8]};
    end endgenerate
    wire w1 = rn_yv || rq_qv || rp_v || ew_v;
    wire [L*16-1:0] w1d = rn_yv ? rn_y : rq_qv ? q16 : rp_v ? rp_ya : ew_y;
    wire [15:0] w1a = cfg_dst + segoff + ocnt;
    // second half of RoPE: written one cycle later (staggered from the first half)
    reg rp2_v; reg [15:0] rp2_a; reg [L*16-1:0] rp2_d;
    always @(posedge clk) begin
        rp2_v <= rst ? 1'b0 : rp_v;
        if (rp_v) begin rp2_a <= w1a + hseg; rp2_d <= rp_yb; end
    end
    wire wv_we = vm_we || w1 || rp2_v;
    wire [15:0] wv_a = vm_we ? vm_waddr : w1 ? w1a : rp2_a;
    wire [L*16-1:0] wv_d = vm_we ? vm_wdata : w1 ? w1d : rp2_d;
    // Timing V1b3: the write port is registered once before writing the SRAM (the select + long wires across the large SRAM macro are no longer squeezed into one cycle with the SRAM setup time). Writes land one cycle later:
    //   this unit's reads always come many cycles after the write to the same address (deep pipeline), and there are at least 2 cycles from operation end to done, so the values read are unchanged.
    reg wq_we; reg [15:0] wq_a; reg [L*16-1:0] wq_d;
    always @(posedge clk) begin
        wq_we <= rst ? 1'b0 : wv_we;
        if (wv_we) begin wq_a <= wv_a; wq_d <= wv_d; end
    end
    wire act = (state != S_IDLE);
    // Power step V1a: the SRAM reads only in cycles whose read data is really used (previously re was always 1, reading every cycle)
    reg vxh;
    always @* begin vxh = 1'b0; if (vx_hold) vxh = 1'b1; end
    wire reA = act ? (iss_p1 || iss_p2 || iss_rpA || iss_ewA) : !vxh;
    wire reB = iss_rp || iss_ewB;
    wire reP = iss_p2 && is_rms;
    wire reT = iss_rp;
    wire [15:0] raA_m = act ? raA : vx_raddr;           // read port A: to this unit while operating, to the outside when idle
    // two banks: bank k's read port serves the logical read port whose "lowest address bit = k" (the schedule ensures A and B never hit the same bank in one cycle)
    wire aA = raA_m[0], aB = raB[0];
    wire re0 = (reA && !aA) || (reB && !aB);
    wire re1 = (reA && aA) || (reB && aB);
    wire [15:0] ra0 = (reA && !aA) ? (raA_m >> 1) : (raB >> 1);
    wire [15:0] ra1 = (reA && aA) ? (raA_m >> 1) : (raB >> 1);
    wire [L*16-1:0] rd0, rd1;
    sram_1r1w #(.W(L*16), .D(VD / 2), .MW(L*16)) u_vm0 (.clk(clk), .re(re0), .ra(ra0), .rd(rd0),
        .we(wq_we && !wq_a[0]), .wa(wq_a >> 1), .wd(wq_d), .wm(1'b1));
    sram_1r1w #(.W(L*16), .D(VD / 2), .MW(L*16)) u_vm1 (.clk(clk), .re(re1), .ra(ra1), .rd(rd1),
        .we(wq_we && wq_a[0]), .wa(wq_a >> 1), .wd(wq_d), .wm(1'b1));
    reg selA, selB;                                    // which bank the last A / B read hit (the read data arrives the next cycle)
    always @(posedge clk) begin
        if (reA) selA <= aA;
        if (reB) selB <= aB;
    end
    assign rdA_s = selA ? rd1 : rd0;
    assign rdB_s = selB ? rd1 : rd0;
    assign vx_rdata = rdA_s;
    wire [L*3-1:0] pu_wd;
    genvar gu;
    generate for (gu = 0; gu < L; gu = gu + 1) begin : PUW
        assign pu_wd[gu*3 +: 3] = pm_wdata[gu*16 +: 3];
    end endgenerate
    sram_1r1w #(.W(L*3), .D(PD), .MW(L*3)) u_pu (.clk(clk), .re((iss_p1 || iss_p2) && is_rms && chs_e), .ra(cfg_pu + b), .rd(pu_s),
        .we(pm_we && pm_waddr[15]), .wa({1'b0, pm_waddr[14:0]}), .wd(pu_wd), .wm(1'b1));
    sram_1r1w #(.W(L*16), .D(PD), .MW(L*16)) u_pmG (.clk(clk), .re(reP), .ra(cfg_pg + b), .rd(pg_s),
        .we(pm_we && !pm_waddr[15]), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    sram_1r1w #(.W(L*16), .D(PD), .MW(L*16)) u_pmB (.clk(clk), .re(reP), .ra(cfg_pb + b), .rd(pb_s),
        .we(pm_we && !pm_waddr[15]), .wa(pm_waddr), .wd(pm_wdata), .wm(1'b1));
    sram_1r1w #(.W(L*16), .D(TD), .MW(L*16)) u_cs (.clk(clk), .re(reT), .ra(tidx), .rd(cs_s),
        .we(cs_we), .wa(cs_waddr), .wd(cs_wdata), .wm(1'b1));
    sram_1r1w #(.W(L*16), .D(TD), .MW(L*16)) u_sn (.clk(clk), .re(reT), .ra(tidx), .rd(sn_s),
        .we(sn_we), .wa(sn_waddr), .wd(sn_wdata), .wm(1'b1));

    // ---------------- control ----------------
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 0; done <= 0; b <= 0; s <= 0; segoff <= 0; ocnt <= 0; rph <= 0; eph <= 0;
        end else begin
            done <= 0;
            if (w1) ocnt <= ocnt + 16'd1;
            case (state)
                S_IDLE: if (start) begin
                    busy <= 1; b <= 0; s <= 0; segoff <= 0; ocnt <= 0; rph <= 0; eph <= 0;
                    state <= (cfg_op == OP_RMS || cfg_op == OP_Q) ? S_P1 : (cfg_op == OP_ROPE) ? S_RP : S_EW;
                end
                // ---- two-pass operations
                S_P1: if (b == cfg_seg - 16'd1) begin b <= 0; state <= S_P1X; end else b <= b + 16'd1;
                S_P1X: state <= S_P1X2;                     // the last beat's data enters the arithmetic units only two cycles later (SRAM + read register), so wait two more cycles before checking ready
                S_P1X2: state <= S_P1W;
                S_P1W: if (p1_ready) begin
                    if (cfg_op == OP_Q) sfile[cfg_sbase + s] <= rq_scale;
                    b <= 0; ocnt <= 0; state <= S_P2;
                end
                S_P2: if (b == cfg_seg - 16'd1) begin b <= 0; state <= S_P2W; end else b <= b + 16'd1;
                S_P2W: if (ocnt == cfg_seg) state <= S_NX;
                // ---- RoPE: seg/2 beats per segment, one beat written per two cycles
                S_RP: begin
                    rph <= ~rph;
                    if (rph) begin
                        if (b == hseg - 16'd1) begin b <= 0; state <= S_RPW; end else b <= b + 16'd1;
                    end
                end
                S_RPW: if (ocnt == hseg) state <= S_NX;
                // ---- element-wise: the whole length as one segment
                S_EW: begin
                    if (ew2) eph <= ~eph;
                    if (!ew2 || eph) begin
                        if (b == cfg_len - 16'd1) begin b <= 0; state <= S_EWW; end else b <= b + 16'd1;
                    end
                end
                S_EWW: if (ocnt == cfg_len) state <= S_FIN;
                S_NX: begin
                    ocnt <= 0; b <= 0;
                    if (seg_last) state <= S_FIN;
                    else begin
                        s <= s + 16'd1; segoff <= segoff + cfg_seg;
                        state <= (cfg_op == OP_ROPE) ? S_RP : S_P1;
                    end
                end
                S_FIN: begin busy <= 0; done <= 1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
