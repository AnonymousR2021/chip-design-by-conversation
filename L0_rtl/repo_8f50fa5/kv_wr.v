`timescale 1ns/1ps
// kv_wr: KV writer. Each start writes one token's K row, V row and K scale into the row-wise KV cache in DRAM (layout see "memory system redesign notes"):
//   K: cfg_kbase + t*nbd + b,  V: cfg_vbase + t*nbd + b  (t = cfg_t, nbd beats per row, received in order from the k_* / v_* streams)
//   K scale: 16-bit slot (t%SPT) of beat cfg_ksbase + t/SPT (SPT = BW/16). A scale beat is shared by several tokens, so
//     "read-modify-write" is used: the original beat is read via the read channel (rq_*/rs_*), only this token's 16 bits are replaced and written back (other tokens' scales unchanged).
//   So tokens can be written in any order, and areas of different layers / KV heads do not affect each other.
//   cfg_* and cfg_ks are latched in the start cycle. The write port w_* is the DRAM write port; selection against the host write port is done outside (the host may not write while this module writes).
module kv_wr #(parameter BW = 32) (
    input clk, input rst,
    input start, output reg busy, output reg done,
    input [31:0] cfg_kbase, input [31:0] cfg_vbase, input [31:0] cfg_ksbase,
    input [15:0] cfg_nbd, input [15:0] cfg_t, input [15:0] cfg_ks,
    input k_valid, output k_ready, input [BW-1:0] k_data,
    input v_valid, output v_ready, input [BW-1:0] v_data,
    output rq_v, output rq_src, output [31:0] rq_addr, input rq_ready,
    input rs_v, input [BW-1:0] rs_d,
    output w_we, output [31:0] w_addr, output [BW-1:0] w_data
);
    localparam SPT = BW / 16;
    localparam S_IDLE = 0, S_K = 1, S_V = 2, S_RQ = 3, S_RW = 4, S_WS = 5;
    reg [2:0] state;
    reg [31:0] r_kb, r_vb, r_ksa;
    reg [15:0] r_nbd, r_ks, b;
    reg [7:0] slot;
    reg [BW-1:0] old;

    assign k_ready = (state == S_K);
    assign v_ready = (state == S_V);
    wire kf = k_valid && k_ready;
    wire vf = v_valid && v_ready;
    assign rq_v = (state == S_RQ);
    assign rq_src = 1'b0;
    assign rq_addr = r_ksa;

    // scale beat: replace 16-bit slot number slot in the original value
    reg [BW-1:0] merged;
    integer i;
    always @* begin
        merged = old;
        for (i = 0; i < SPT; i = i + 1)
            if (i == slot) merged[i*16 +: 16] = r_ks;
    end
    assign w_we = kf || vf || (state == S_WS);
    assign w_addr = kf ? (r_kb + b) : vf ? (r_vb + b) : r_ksa;
    assign w_data = kf ? k_data : vf ? v_data : merged;

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; b <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    busy <= 1'b1; b <= 0;
                    r_kb <= cfg_kbase + cfg_t * cfg_nbd;
                    r_vb <= cfg_vbase + cfg_t * cfg_nbd;
                    r_ksa <= cfg_ksbase + cfg_t / SPT;
                    slot <= cfg_t % SPT;
                    r_nbd <= cfg_nbd; r_ks <= cfg_ks;
                    state <= S_K;
                end
                S_K: if (kf) begin
                    if (b == r_nbd - 16'd1) begin b <= 0; state <= S_V; end else b <= b + 16'd1;
                end
                S_V: if (vf) begin
                    if (b == r_nbd - 16'd1) begin
                        b <= 0; state <= S_RQ;
                    end else b <= b + 16'd1;
                end
                S_RQ: if (rq_ready) state <= S_RW;
                S_RW: if (rs_v) begin old <= rs_d; state <= S_WS; end
                S_WS: begin busy <= 1'b0; done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
