`timescale 1ns/1ps
// Per-row max + dynamic quantization (per-token activation quantization).
//   Input one INT16 vector row (residual stream), output INT8 activations and the row's scale (= that row's max|x|, at least 1).
//   scale is directly the next GEMM's rscale (one 16-bit multiplier per row in the output fusion); the 1/127 factor and the weight scale go into shift2 / mult.
//   Two passes (this module does not store the whole row; the second pass is reread from SRAM by the outside):
//     first pass: L elements per cycle (p1_valid=1), p1_last=1 on the last cycle -> m = max(|x|, 1), then a 23-cycle division inv = floor(127*2^16 / m);
//             afterwards ready=1 (scale, inv valid), cleared only when the next row's p1_last arrives.
//     second pass: after ready=1, L elements per cycle (p2_valid=1) -> q_valid=1 2 cycles later, q = clamp(round(x * inv / 2^16), -127, 127), 8 bits per element.
//   Only one row at a time (the next row's p1_last may not come during the first pass's division; the next row's first pass may start during the second pass, but ready is cleared at its p1_last).
module rowquant #(parameter L = 4,
    parameter GATE = 0,  // 1 = second-pass data registers updated only on valid cycles (same results, clock-gating friendly)
    parameter PIPE = 0,  // 1 = first-pass max split into 3 stages (|x| | comparison tree | running max), 2 extra cycles of latency; 0 = unchanged
    parameter NT = 16,   // P3: number of result-table entries with QD=2 (power of 2)
    parameter QD = 0     // P3: 2 = batch mode: each row carries an index (p1_tag / p2_tag), results stored by index in a table (NT entries, one valid bit vrdy each),
                         //   division changed into a 23-stage pipeline (one row per cycle, results exactly equal to bitwise restoring division); the second pass looks up by p2_tag,
                         //   inputs registered once first (q_valid 1 cycle later than QD=0/1). bclr = start of a new batch (clears all valid bits).
                         //   1 = results queued (2 slots): the (scale, inv) of a finished first pass is enqueued, the second pass uses the queue head, dequeued in its p2_last cycle.
                         //   So the next row's first pass can overlap the previous row's second pass (inter-row pipelining). ready = queue non-empty;
                         //   nrow = rows past p1_last but not yet dequeued (incl. those waiting for division); upstream may start the next row's first pass only when nrow < 2.
                         //   0 = unchanged (single result, ready cleared at the next row's p1_last)
) (
    input clk, input rst,
    input p1_valid, input p1_last, input [L*16-1:0] x1,
    output ready, output [15:0] scale, output [22:0] inv,
    input p2_valid, input [L*16-1:0] x2,
    input p2_last,                  // P3: only used with QD=1 (last cycle of the second pass -> dequeue)
    input [$clog2(NT)-1:0] p1_tag, input [$clog2(NT)-1:0] p2_tag, input bclr,   // P3: only used with QD=2
    output [NT-1:0] vrdy,           // P3: QD=2: result k ready
    input [$clog2(NT)-1:0] rd_tag, output [15:0] rd_scale,                     // P3: QD=2: read scale by index
    output [1:0] nrow,              // P3: meaningful only with QD=1
    input px_v, input [15:0] px_m,  // O1b: QD=1 only: a row's max|x| given directly (replaces the first pass; mutually exclusive with p1_last, unconnected = 0)
    output reg q_valid, output reg [L*8-1:0] q
);
    localparam [22:0] NUM = 23'd8323072;       // 127 << 16

    function [15:0] abs16(input [15:0] v);
        abs16 = v[15] ? (~v + 16'd1) : v;       // -32768 -> 32768 (unsigned 16-bit)
    endfunction

    // ---------------- first pass: this cycle's max / running max ----------------
    reg [15:0] bmax;
    integer i;
    always @* begin
        bmax = 16'd0;
        for (i = 0; i < L; i = i + 1)
            if (abs16(x1[i*16 +: 16]) > bmax) bmax = abs16(x1[i*16 +: 16]);
    end
    // PIPE=1: stage 1 registers each lane's |x|; stage 2 a pairwise comparison tree (log2 L levels) finds this cycle's max and registers it. Results same as a serial comparison
    // F1b: for L >= 16 stage 1 also does 1 level of pairwise comparison (2 levels for L >= 64), and stage 2's tree has correspondingly fewer levels (the tree is the slowest path for wide L). The max is order-independent, results and cycles unchanged
    localparam PL = (L >= 64) ? 2 : (L >= 16) ? 1 : 0, LG = (L + (1 << PL) - 1) >> PL;
    reg [LG*16-1:0] ab_q, ab_n; reg ab_v, ab_l;
    reg [15:0] bm_q; reg bm_v, bm_l;
    reg [15:0] tmax;
    integer ti, tw;
    reg [15:0] tv [0:L-1];
    always @* begin
        for (ti = 0; ti < L; ti = ti + 1) tv[ti] = abs16(x1[ti*16 +: 16]);
        for (tw = 1; tw < (1 << PL); tw = tw * 2)
            for (ti = 0; ti + tw < L; ti = ti + 2 * tw)
                tv[ti] = (tv[ti + tw] > tv[ti]) ? tv[ti + tw] : tv[ti];
        for (ti = 0; ti < LG; ti = ti + 1) ab_n[ti*16 +: 16] = tv[ti << PL];
    end
    integer tj, tx;
    reg [15:0] tu [0:LG-1];
    always @* begin
        for (tj = 0; tj < LG; tj = tj + 1) tu[tj] = ab_q[tj*16 +: 16];
        for (tx = 1; tx < LG; tx = tx * 2)
            for (tj = 0; tj + tx < LG; tj = tj + 2 * tx)
                tu[tj] = (tu[tj + tx] > tu[tj]) ? tu[tj + tx] : tu[tj];
        tmax = tu[0];
    end
    integer ai;
    always @(posedge clk) begin
        if (rst) begin ab_v <= 0; ab_l <= 0; bm_v <= 0; bm_l <= 0; end
        else begin ab_v <= p1_valid; ab_l <= p1_valid & p1_last; bm_v <= ab_v; bm_l <= ab_l; end
        if (p1_valid) ab_q <= ab_n;
        if (ab_v) bm_q <= tmax;
    end
    wire        m_v = PIPE ? bm_v : p1_valid;
    wire        m_l = PIPE ? bm_l : (p1_valid & p1_last);
    wire [15:0] m_b = PIPE ? bm_q : bmax;
    reg [15:0] mx;
    wire [15:0] mnew = (m_b > mx) ? m_b : mx;

    // ---------------- division (restoring division, 1 bit per cycle) ----------------
    reg        st;
    reg [15:0] mreg;
    reg [23:0] rem;
    reg [22:0] quo;
    reg [4:0]  cnt;
    wire       nbit   = (NUM >> cnt);
    wire [23:0] rem_sh = {rem[22:0], nbit};
    wire       ge     = (rem_sh >= {8'd0, mreg});
    wire [23:0] rem_nx = ge ? (rem_sh - {8'd0, mreg}) : rem_sh;

    reg ready_r; reg [15:0] scale_r; reg [22:0] inv_r;
    // P3 (QD=1): result queue (2 slots) + division wait register (stores the next row's p1_last if the division is not done yet)
    reg [15:0] qsc [0:1]; reg [22:0] qiv [0:1]; reg qh, qt; reg [1:0] qn_, nr; reg pend; reg [15:0] pm;
    wire pop = (QD != 0) && p2_valid && p2_last;
    assign nrow = nr;
    wire [15:0] mnz = (mnew == 16'd0) ? 16'd1 : mnew;
    generate if (QD == 0) begin : G_ORIG
        always @(posedge clk) begin                      // unchanged (cycle-identical to before)
            if (rst) begin
                mx <= 0; st <= 0; ready_r <= 0; scale_r <= 0; inv_r <= 0;
                mreg <= 1; rem <= 0; quo <= 0; cnt <= 0;
            end else begin
                if (p1_valid & p1_last) ready_r <= 0;
                if (m_v) begin
                    if (m_l) begin
                        mx <= 0;
                        mreg <= mnz;
                        st <= 1; rem <= 0; quo <= 0; cnt <= 5'd22;
                    end else mx <= mnew;
                end
                if (st) begin
                    rem <= rem_nx;
                    quo[cnt] <= ge;
                    if (cnt == 0) begin
                        st <= 0; ready_r <= 1;
                        scale_r <= mreg;
                        inv_r <= {quo[22:1], ge};
                    end
                    cnt <= cnt - 5'd1;
                end
            end
        end
    end else if (QD == 1) begin : G_QUEUE
        wire fin = st && (cnt == 5'd0);
        wire pxv = (px_v === 1'b1);
        wire newrow = (m_v && m_l) || pxv;
        wire [15:0] mnz_u = pxv ? ((px_m == 16'd0) ? 16'd1 : px_m) : mnz;
        // which row the next division starts with: the waiting row first, otherwise the newly arrived row (division idle or finishing this cycle)
        wire start_p = fin && pend;
        wire start_n = !start_p && newrow && (!st || fin);
        always @(posedge clk) begin
            if (rst) begin
                mx <= 0; st <= 0; mreg <= 1; rem <= 0; quo <= 0; cnt <= 0;
                qh <= 0; qt <= 0; qn_ <= 0; nr <= 0; pend <= 0; pm <= 0;
            end else begin
                if (m_v) mx <= (m_v && m_l) ? 16'd0 : mnew;
                if (st) begin rem <= rem_nx; quo[cnt] <= ge; cnt <= cnt - 5'd1; end
                if (fin) begin qsc[qt] <= mreg; qiv[qt] <= {quo[22:1], ge}; qt <= ~qt; end
                // wait register: consume / store
                if (start_p) pend <= newrow;
                else if (newrow && !start_n) pend <= 1'b1;
                if (newrow && !start_n) pm <= mnz_u;
                // start a division (placed last, overrides rem / quo / cnt above)
                if (start_p || start_n) begin
                    mreg <= start_p ? pm : mnz_u; rem <= 0; quo <= 0; cnt <= 5'd22; st <= 1'b1;
                end else if (fin) st <= 1'b0;
                qn_ <= qn_ + (fin ? 2'd1 : 2'd0) - (pop ? 2'd1 : 2'd0);
                nr <= nr + (newrow ? 2'd1 : 2'd0) - (pop ? 2'd1 : 2'd0);
                if (pop) qh <= ~qh;
            end
        end
    end endgenerate

    // ---------------- QD=2: pipelined division + result table ----------------
    localparam LT = (NT > 1) ? $clog2(NT) : 1;
    reg [15:0] tsc [0:NT-1]; reg [22:0] tiv [0:NT-1]; reg [NT-1:0] tvb;
    assign vrdy = tvb;
    assign rd_scale = tsc[rd_tag];
    reg [LT-1:0] tag_l;                                  // index of this row (latched on the last first-pass cycle, travels with the max pipeline)
    generate if (QD == 2) begin : G_BATCH
        reg [LT-1:0] tg1, tg2;
        always @(posedge clk) begin
            if (p1_valid && p1_last) tg1 <= p1_tag;     // with PIPE the max reaches m_l 2 cycles later: the index is registered along
            tg2 <= tg1;
        end
        wire [LT-1:0] tg_m = PIPE ? tg2 : p1_tag;
        // 23-stage restoring division: stage k performs the original iteration cnt = 22-k
        reg [23:0] dr [0:23]; reg [15:0] dm [0:23]; reg [22:0] dq [0:23]; reg [LT-1:0] dt [0:23]; reg [23:0] dv;
        integer k;
        always @(posedge clk) begin
            if (rst) begin dv <= 0; mx <= 0; tvb <= 0; end
            else begin
                if (m_v) mx <= m_l ? 16'd0 : mnew;
                dv[1] <= m_v && m_l;
                for (k = 1; k < 23; k = k + 1) dv[k + 1] <= dv[k];
                if (bclr) tvb <= 0;
                if (dv[23]) tvb[dt[23]] <= 1'b1;
            end
            if (m_v && m_l) begin dm[1] <= mnz; dt[1] <= tg_m; end
            // stage 1's remainder / quotient come from stage 0 (rem = 0)
        end
        genvar gk;
        for (gk = 0; gk < 23; gk = gk + 1) begin : DS
            wire [23:0] rin = (gk == 0) ? 24'd0 : dr[gk];
            wire [15:0] min_ = (gk == 0) ? mnz : dm[gk];
            wire [22:0] qin = (gk == 0) ? 23'd0 : dq[gk];
            wire        nb  = (NUM >> (22 - gk)) & 1;
            wire [23:0] rs  = {rin[22:0], nb};
            wire        g   = (rs >= {8'd0, min_});
            always @(posedge clk) begin
                if (gk > 0) begin dm[gk + 1] <= dm[gk]; dt[gk + 1] <= dt[gk]; end
                dr[gk + 1] <= g ? (rs - {8'd0, min_}) : rs;
                dq[gk + 1] <= qin | ({22'd0, g} << (22 - gk));
            end
        end
        always @(posedge clk) if (dv[23]) begin tsc[dt[23]] <= dm[23]; tiv[dt[23]] <= dq[23]; end
    end endgenerate
    // QD=2 second pass: inputs registered once, inv fetched by index at the same time
    reg p2v_b; reg [L*16-1:0] x2_b; reg [22:0] inv_b;
    always @(posedge clk) begin
        p2v_b <= !rst && p2_valid;
        if (p2_valid) begin x2_b <= x2; inv_b <= tiv[p2_tag]; end
    end
    wire        p2v_u = (QD == 2) ? p2v_b : p2_valid;
    wire [L*16-1:0] x2_u = (QD == 2) ? x2_b : x2;
    // QD=1: queue head output (combinational)
    wire [15:0] scale_q = qsc[qh];
    // P3b: registered copy of the queue-head inv (equal to qiv[qh] every cycle): the multiplier takes it straight from a flip-flop, no longer through the queue-head select
    reg [22:0] inv_hq;
    wire qh_nx = (QD == 1 && pop) ? ~qh : qh;
    always @(posedge clk)
        if (QD == 1) inv_hq <= (st && cnt == 5'd0 && qt == qh_nx) ? {quo[22:1], ge} : qiv[qh_nx];
    wire [22:0] inv_q = (QD == 1) ? inv_hq : qiv[qh];
    wire        ready_q = (qn_ != 2'd0);
    assign ready = (QD != 0) ? ready_q : ready_r;
    assign scale = (QD != 0) ? scale_q : scale_r;
    assign inv = (QD != 0) ? inv_q : inv_r;

    // ---------------- second pass: quantization (2-stage pipeline) ----------------
    reg v1;
    genvar g;
    generate
        for (g = 0; g < L; g = g + 1) begin : LN
            reg signed [39:0] pr;
            wire signed [15:0] xs = x2_u[g*16 +: 16];
            wire signed [39:0] rr = (pr + 40'sd32768) >>> 16;
            always @(posedge clk) begin
                if (!GATE || p2v_u) pr <= xs * $signed({1'b0, (QD == 2) ? inv_b : (QD != 0) ? inv_q : inv_r});
                if (!GATE || v1) q[g*8 +: 8] <= (rr > 40'sd127) ? 8'sd127 : (rr < -40'sd127) ? -8'sd127 : rr[7:0];
            end
        end
    endgenerate
    always @(posedge clk) begin
        if (rst) begin v1 <= 0; q_valid <= 0; end
        else begin v1 <= p2v_u; q_valid <= v1; end
    end
endmodule
