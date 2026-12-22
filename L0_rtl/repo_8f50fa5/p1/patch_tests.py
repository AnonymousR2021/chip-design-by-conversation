# P1: test scripts / generator sources changed accordingly (A storage now wide words): the original text is checked first everywhere, stops on mismatch.
import sys
def patch(path, pairs):
    s = open(path).read()
    for a, b in pairs:
        if s.count(a) != 1: sys.exit(f"{path}: the original text to change was not found (or not unique): {a[:60]!r}")
        s = s.replace(a, b)
    open(path, "w").write(s); print(f"changed {path}")

# layer_seq.v (from which mk_loop.py generates layer_loop.v): A write-data wires from the four stages to the shared GEMM changed from S bytes to C bytes
patch("layer_seq.v", [(f"    wire [S*8-1:0] {p}_gm_aw_data;", f"    wire [C*8-1:0] {p}_gm_aw_data;") for p in ("nq", "at", "pj", "ml")]
      + [("    wire [S*8-1:0] gem_aw_data = ", "    wire [C*8-1:0] gem_aw_data = ")])
# layer_core.v (used by the single-layer tests run_lc / run_lc_silu): same A write-data wire widths
patch("layer_core.v", [(f"    wire [S*8-1:0] {p}_gm_aw_data;", f"    wire [C*8-1:0] {p}_gm_aw_data;") for p in ("nq", "at", "pj", "ml")]
      + [("    wire [S*8-1:0] gem_aw_data = ", "    wire [C*8-1:0] gem_aw_data = ")])
# mk_ext.py: port width table (consistent for future regeneration)
patch("mk_ext.py", [('"aw_data": "S*8"', '"aw_data": "C*8"')])

# test_mlp.py: internal probe follows the wide-word A writes (row aw_row, word address aw_addr = row block * beats + beat index, one word of C elements); check criteria unchanged (compared element by element with the reference quantized results)
patch("test_mlp.py", [
("""            if int(dut.aw_we.value):
                assert prev_key is not None, "the cycle before the A write is not in ST_WR"
                v = int(dut.aw_data.value)
                bs = [((v >> (8 * i)) & 255) for i in range(S)]
                bs = [b - 256 if b >= 128 else b for b in bs]
                aw_got[prev_key] = bs
            prev_key = (int(dut.hp.value), int(dut.cmb.value), int(dut.ci.value), int(dut.kk.value)) if st == 9 else None
""", """            if int(dut.aw_we.value):   # P1: wide-word A write
                v = int(dut.aw_data.value)
                bs = [((v >> (8 * i)) & 255) for i in range(C)]
                bs = [b - 256 if b >= 128 else b for b in bs]
                aw_got[(int(dut.hp.value), int(dut.aw_addr.value), int(dut.aw_row.value))] = bs
"""),
("""    for (hp_, cm_, ci_, kk_), got in aw_got.items():
        m_ = cm_ * R + ci_
        q = Q2[m_] if hp_ else Q8[m_]
        want = [q[kk_ * SKE + (g // 2 if I8 else g)] for g in range(S)]
        if got != want:
            nb_a += 1
            if nb_a <= 3:
                dut._log.error(f"[intermediate] A write hp={hp_} cmb={cm_} ci={ci_} kk={kk_} got {got} want {want}")
""", """    for (hp_, w_, ci_), got in aw_got.items():
        cm_, bt_ = divmod(w_, NBF if hp_ else DB)
        m_ = cm_ * R + ci_
        q = Q2[m_] if hp_ else Q8[m_]
        want = [q[bt_ * C + j] for j in range(C)]
        if got != want:
            nb_a += 1
            if nb_a <= 3:
                dut._log.error(f"[intermediate] A write hp={hp_} word={w_} row={ci_} got {got} want {want}")
""")])

# test_qkn.py: Q rows now use the wide-word port qa_* (word address = (t/R)*DB + beat index); K^T's K dim changed to linear order (slice gp holds element wk*SK + gp)
patch("test_qkn.py", [
("""            if int(dut.a_we.value):
                A[(int(dut.a_wsel.value), int(dut.a_waddr.value))] = int(dut.a_wdata.value)
""", """            assert not int(dut.a_we.value), "P1: Q rows should use the wide-word port qa_*"
            if int(dut.qa_we.value):
                v = int(dut.qa_data.value)
                for j in range(C):
                    A[(int(dut.qa_row.value), int(dut.qa_addr.value) * C + j)] = (v >> (8 * j)) & 0xFF
"""),
("""            for ws in range(S):
                for wk in range(ks1):
                    key = (ws * R + t % R, (t // R) * ks1 + wk)
                    want = q8[(ws >> 1) * ks1 + wk] & 0xFF
                    assert A.get(key) == want, f"{tag} Q{t} ws={ws} wk={wk}: got {A.get(key)} want {want}"
""", """            for e in range(D):
                key = (t % R, (t // R) * D + e)
                want = q8[e] & 0xFF
                assert A.get(key) == want, f"{tag} Q{t} element {e}: got {A.get(key)} want {want}"
"""),
("                        want = K8[nb * C + gj][gp * ks1 + wk] & 0xFF\n",
 "                        want = K8[nb * C + gj][wk * SK + gp] & 0xFF   # P1: linear K-dim order\n")])
