`timescale 1ns/1ps
`include "sram_1r1w.v"
// gemv_g128: matrix-vector unit for token-by-token LLM decoding (M = 1), INT8 activations x INT4 / INT8 weights, weights scaled in groups along K.
//   y[n] = sat16( rshift_round( (sum_g S[g][n] * sum_{k in g} x[k] * W[k][n]) * rscale, shift ) )
// The weight stream uses the GEMM (gemm_top5) weight layout directly; weights are stored only once (see "memory system redesign notes"):
//   one beat = S*NL*4 bits = NL columns x KP k's; the beats of column block t are contiguous in kk (address wbase + t*KS + kk, KS = K/KP).
//   cfg_int8 = 0 (INT4): KP = S, slice s (bits (s*NL+j)*4 +: 4) = W[kk*S + s][t*NL + j], signed 4-bit.
//   cfg_int8 = 1 (INT8, requires S >= 2): KP = S/2, slice 2p = high 4 bits of W[kk*KP+p][..] (signed), slice 2p+1 = low 4 bits (unsigned).
//   With S = 1, cfg_int8 = 0 the interface is exactly the original "1 k per cycle" one.
//   Group size G = 2^cfg_glog2, requires G >= 2*KP (a beat does not cross groups, and the last beats of groups are at least one cycle apart); cfg_k is an integer multiple of G, cfg_k <= XD.
// Per-channel mode cfg_pc = 1 (bit-identical to the fused GEMM output, for prefill / decode consistency): one group per output block (the whole K, K need not be a power of 2,
//   requires cfg_k >= 2*KP), the scale stream has one beat per block = each column's mult (i.e. the GEMM's mult table), output
//   y = sat16( rsr( sat24( rsr(acc * mult, cfg_s1) ) * rscale, shift ) )   -- same as al_ref.g_ref.
//   The GEMM's INT8 output / residual add = this INT16 result saturated again to INT8 / saturated after adding the residual, done outside by the user, same result.
// Scale stream s: one beat per group, beat g = S[g][t*NL + j], 16-bit unsigned each. Both streams use valid/ready handshakes and may stall at any time.
// Output: one y_valid cycle per block (no backpressure), y_tile = block index, y_data = NL INT16.
// x (INT8) is first written into xbuf via x_we / xb_we (SRAM macro: XD/NL rows x NL bytes, one row read per cycle, KP of them used; requires NL an integer multiple of S).
module gemv_g128 #(
    parameter NL = 8,          // output channels in parallel (= GEMM's C)
    parameter S = 1,           // slices per weight beat (= GEMM's S)
    parameter XD = 4096,       // x buffer depth (max K)
    parameter PSW = 32,        // in-group partial-sum width (INT8 weights: 16384*K, per-channel mode K <= 131072)
    parameter ACCW = 60        // in-block accumulation width
) (
    input clk, input rst,
    input [15:0] cfg_k, input [3:0] cfg_glog2, input [15:0] cfg_nt,
    input [15:0] cfg_rscale, input [5:0] cfg_shift, input cfg_int8, input cfg_pc, input [4:0] cfg_s1,
    input start, output reg busy, output reg done,
    input x_we, input [15:0] x_waddr, input [7:0] x_wdata,
    input xb_we, input [15:0] xb_addr, input [NL*8-1:0] xb_data,    // full-beat x write: xbuf[xb_addr*NL + i] = byte i (used by the decode engine)
    input w_valid, output w_ready, input [S*NL*4-1:0] w_data,
    input s_valid, output s_ready, input [NL*16-1:0] s_data,
    output reg y_valid, output reg [15:0] y_tile, output [NL*16-1:0] y_data
);
    // ---------------- x buffer ----------------
    // the enables of the two write ports cleaned up first: unconnected (high-Z / X) ports treated as 0 (same behavior as the former "if (x_we)"; old tests connect only x_we)
    reg xw1, xwb;
    always @* begin xw1 = 1'b0; xwb = 1'b0; if (x_we) xw1 = 1'b1; if (xb_we) xwb = 1'b1; end
    wire [NL*8-1:0] xrow;                             // the row read (NL x's): always the row of the current k_in (read one cycle ahead)
    wire [NL-1:0] x1hot = 1 << (x_waddr % NL);
    wire x_re;
    wire [15:0] x_ra;
    sram_1r1w #(.W(NL*8), .D(XD/NL), .MW(8)) u_xbuf (.clk(clk),
        .re(x_re), .ra(x_ra), .rd(xrow),
        .we(xwb || xw1), .wa(xwb ? xb_addr : (x_waddr / NL)),
        .wd(xwb ? xb_data : {NL{x_wdata}}), .wm(xwb ? {NL{1'b1}} : x1hot));

    // ---------------- receive stage ----------------
    wire i8 = cfg_int8 && (S > 1);
    wire [15:0] kp = i8 ? (S / 2) : S;                // k's per beat
    reg [15:0] k_in, t_in;
    wire [15:0] k_end = k_in + kp - 16'd1;
    wire [15:0] gmask = (16'd1 << cfg_glog2) - 16'd1;
    reg hold_valid;                                   // a group's partial sum is ready, waiting for its scale
    wire s_fire = hold_valid && s_valid;
    assign s_ready = hold_valid;
    wire w_fire = w_valid && w_ready;

    wire t_last  = (k_end == cfg_k - 16'd1);          // last beat of the block
    wire g_first = cfg_pc ? (k_in == 16'd0) : ((k_in & gmask) == 16'd0);
    wire g_last  = cfg_pc ? t_last : ((k_end & gmask) == gmask);
    wire t_first = cfg_pc ? 1'b1 : ((k_in >> cfg_glog2) == 16'd0);    // first group of the block
    // while the previous group's partial sum has not been taken by the scale stream, the last beat of the next group may not enter.
    // Timing V1b5: products are registered once (stage P) before accumulation (stage 1); after a group's last beat enters it takes two cycles to reach hold, so a group's last beat also waits for the previous
    //   "last beat" to pass these two stages (only occasionally one extra stall when a group has just two beats, G = 2*KP). Other beats follow the original rules.
    wire last_inflight;
    assign w_ready = busy && (t_in < cfg_nt) && (!hold_valid || s_valid) && !(g_last && last_inflight);

    reg v1;
    reg [S*NL*4-1:0] w_q;
    reg [S*8-1:0] x_q;                                // x corresponding to slice s
    // Prefetch (storage step 3): every cycle reads the row of "the next cycle's k_in", so in the w_fire cycle xrow is already the row of k_in,
    //   exactly the same timing as the original register array (SRAM access time no longer in the same cycle as the multiply-add)
    assign x_re = 1'b1;
    wire [15:0] k_nx = (start && !busy) ? 16'd0 : w_fire ? (t_last ? 16'd0 : (k_in + kp)) : k_in;
    assign x_ra = k_nx / NL;
    reg gfirst_q, glast_q, tfirst_q, tlast_q;
    reg [15:0] tile_q;
    integer sx;
    always @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0; k_in <= 16'd0; t_in <= 16'd0;
        end else begin
            v1 <= w_fire;
            if (start && !busy) begin
                k_in <= 16'd0; t_in <= 16'd0;
            end else if (w_fire) begin
                w_q <= w_data;
                for (sx = 0; sx < S; sx = sx + 1)
                    x_q[sx*8 +: 8] <= xrow[((k_in % NL) + (i8 ? sx / 2 : sx)) * 8 +: 8];
                gfirst_q <= g_first; glast_q <= g_last; tfirst_q <= t_first; tlast_q <= t_last; tile_q <= t_in;
                if (t_last) begin k_in <= 16'd0; t_in <= t_in + 16'd1; end
                else k_in <= k_in + kp;
            end
        end
    end

    // ---------------- stage P: products registered once (control information delayed along) ----------------
    reg v2, gfirst2, glast2, tfirst2, tlast2;
    reg [15:0] tile2;
    always @(posedge clk) begin
        v2 <= rst ? 1'b0 : v1;
        if (v1) begin gfirst2 <= gfirst_q; glast2 <= glast_q; tfirst2 <= tfirst_q; tlast2 <= tlast_q; tile2 <= tile_q; end
    end
    assign last_inflight = (v1 && glast_q) || (v2 && glast2);

    // ---------------- group / block control ----------------
    reg hold_tfirst, hold_tlast;
    reg [15:0] hold_tile;
    // Output pipeline (synthesis step 2): A group sum x group scale (multiply) | B in-block accumulation | C per-channel first stage (shift round saturate) -> fin
    //                         | D fin x rscale (multiply) | E shift | F round saturate -> y.  One register per stage, same throughput, 5 extra cycles of latency per block.
    reg a_v, a_tfirst, a_tlast, b_v, c_v, fin_valid, d_v, e_v;
    reg [15:0] a_tile, b_tile, c_tile, fin_tile, d_tile, e_tile;
    always @(posedge clk) begin
        if (rst) begin
            hold_valid <= 1'b0; a_v <= 1'b0; b_v <= 1'b0; c_v <= 1'b0; fin_valid <= 1'b0; d_v <= 1'b0; e_v <= 1'b0;
        end else begin
            if (v2 && glast2) begin
                hold_valid <= 1'b1; hold_tfirst <= tfirst2; hold_tlast <= tlast2; hold_tile <= tile2;
            end else if (s_fire) begin
                hold_valid <= 1'b0;
            end
            a_v <= s_fire;
            if (s_fire) begin a_tfirst <= hold_tfirst; a_tlast <= hold_tlast; a_tile <= hold_tile; end
            b_v <= a_v && a_tlast;
            if (a_v && a_tlast) b_tile <= a_tile;
            c_v <= b_v;
            if (b_v) c_tile <= b_tile;
            fin_valid <= c_v;
            if (c_v) fin_tile <= c_tile;
            d_v <= fin_valid;
            if (fin_valid) d_tile <= fin_tile;
            e_v <= d_v;
            if (d_v) e_tile <= d_tile;
        end
    end

    // ---------------- datapath of each output channel ----------------
    genvar j;
    generate
        for (j = 0; j < NL; j = j + 1) begin : lane
            // Timing V1b3/V1b4: the config used by this lane is stored once per lane at start (config may not change while busy anyway), so one config input does not drive the multipliers and shifters of 8 lanes
            //   (fanout buffer tree 0.3-0.6 ns). keep: prevents synthesis from merging the 8 copies into 1
            (* keep *) reg [15:0] rsc_l; (* keep *) reg [5:0] sh_l; (* keep *) reg [4:0] s1_l; (* keep *) reg pc_l; (* keep *) reg i8_l;
            (* keep *) always @(posedge clk) if (start && !busy) begin
                rsc_l <= cfg_rscale; sh_l <= cfg_shift; s1_l <= cfg_s1; pc_l <= cfg_pc; i8_l <= cfg_int8 && (S > 1);
            end
            // stage 1: sum of KP x*w within one beat, in-group accumulation
            reg signed [PSW-1:0] prod;
            reg signed [8:0] wv;
            reg signed [7:0] xv;
            reg [3:0] nib;
            integer s;
            always @* begin
                prod = 0;
                for (s = 0; s < S; s = s + 1) begin
                    nib = w_q[(s*NL + j)*4 +: 4];
                    xv = x_q[s*8 +: 8];
                    if (!i8_l) wv = {{5{nib[3]}}, nib};                       // INT4: signed
                    else if ((s % 2) == 0) wv = {nib[3], nib, 4'd0};         // INT8 high 4 bits: signed x 16
                    else wv = {5'd0, nib};                                   // INT8 low 4 bits: unsigned
                    prod = prod + xv * wv;
                end
            end
            reg signed [PSW-1:0] prod_q;                                  // stage P
            always @(posedge clk) if (v1) prod_q <= prod;
            reg signed [PSW-1:0] psum, hold;
            wire signed [PSW-1:0] ps_new = gfirst2 ? prod_q : (psum + prod_q);
            always @(posedge clk) begin
                if (v2) begin
                    psum <= ps_new;
                    if (glast2) hold <= ps_new;
                end
            end
            // stage 2: group sum x group scale, in-block accumulation
            wire signed [16:0] sj = {1'b0, s_data[16*j+15:16*j]};
            reg signed [PSW+16:0] term;                                   // stage A
            always @(posedge clk) if (s_fire) term <= hold * sj;
            reg signed [ACCW-1:0] acc, accf, fin;
            // note: both branches of the ternary must be signed, otherwise the whole addition becomes unsigned and term would be zero-extended
            wire signed [ACCW-1:0] acc_base = a_tfirst ? $signed({ACCW{1'b0}}) : acc;
            wire signed [ACCW-1:0] acc_new = acc_base + term;               // stage B
            always @(posedge clk) if (a_v) begin acc <= acc_new; if (a_tlast) accf <= acc_new; end
            // first stage of per-channel mode: sat24(rsr(acc * mult, s1)), same as outfuse / al_ref.first (stage C)
            wire signed [ACCW:0] f2 = {accf, 1'b0};
            reg  signed [ACCW:0] fsh;                                     // synthesis step 5: stage C split into C1 shift | C2 round saturate
            reg  signed [ACCW-1:0] accf2;
            always @(posedge clk) if (b_v) begin fsh <= f2 >>> s1_l; accf2 <= accf; end
            wire signed [ACCW:0] fr = (fsh + 1) >>> 1;
            wire signed [ACCW-1:0] f_max = 8388607, f_min = -8388608;     // signed constants of the same width, so the ternary does not become unsigned
            wire signed [ACCW-1:0] fr_t = fr[ACCW-1:0];
            wire signed [ACCW-1:0] pc_first = (fr > f_max) ? f_max : (fr < f_min) ? f_min : fr_t;
            always @(posedge clk) if (c_v) fin <= pc_l ? pc_first : accf2;
            // stage 3: x rscale, rounding shift (same as outfuse's rshift_round), saturate to INT16
            wire signed [16:0] rs = {1'b0, rsc_l};
            reg signed [ACCW+16:0] yp;                                    // stage D
            always @(posedge clk) if (fin_valid) yp <= fin * rs;
            wire signed [ACCW+17:0] y2 = {yp, 1'b0};                       // stage E: shift (synthesis step 4: split from round-saturate into two stages)
            reg  signed [ACCW+17:0] ysh;
            always @(posedge clk) if (d_v) ysh <= y2 >>> sh_l;
            wire signed [ACCW+17:0] yr = (ysh + 1) >>> 1;                  // stage F: round + saturate
            wire [15:0] ysat = (yr > 32767) ? 16'h7fff : (yr < -32768) ? 16'h8000 : yr[15:0];
            reg [15:0] y;
            always @(posedge clk) if (e_v) y <= ysat;
            assign y_data[16*j+15:16*j] = y;
        end
    endgenerate

    // ---------------- output and completion ----------------
    always @(posedge clk) begin
        if (rst) begin
            y_valid <= 1'b0; busy <= 1'b0; done <= 1'b0; y_tile <= 16'd0;
        end else begin
            y_valid <= e_v;
            done <= 1'b0;
            if (e_v) y_tile <= e_tile;
            if (start && !busy) busy <= 1'b1;
            else if (y_valid && (y_tile == cfg_nt - 16'd1)) begin busy <= 1'b0; done <= 1'b1; end
        end
    end
endmodule
