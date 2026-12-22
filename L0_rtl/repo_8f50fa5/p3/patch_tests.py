# P3: the probe catching rscale in the tests changed to the cycle in which the back end writes rscale (after inter-row pipelining / batching there is no per-row ST_WS state). Only these lines are changed, the rest untouched.
import sys
P = [
 ("test_nq.py", """            if int(dut.state.value) == 7:
                seen.append(int(dut.rq_scale.value))""", """            if int(dut.c_rs_we.value):          # P3: with inter-row pipelining rscale is written by the back end in Q_WS, scale taken from rs_sc
                seen.append(int(dut.rs_sc.value))"""),
 ("test_mlp.py", """            if int(dut.state.value) == ST_WS:
                seen.append(int(dut.rq_scale.value))""", """            if int(dut.c_rs_we.value):         # P3: with inter-row pipelining rscale is written by the back end, scale taken from rs_sc
                seen.append(int(dut.rs_sc.value))"""),
 ("test_lc.py", """            if int(dut.ml.state.value) == ST_WS_ML:
                seen.append(int(dut.ml.rq_scale.value))""", """            if int(dut.ml.c_rs_we.value):      # P3: with inter-row pipelining rscale is written by the back end, scale taken from rs_sc
                seen.append(int(dut.ml.rs_sc.value))"""),
 ("test_ls.py", """            if int(dut.ml.state.value) == ST_WS_ML:
                seen.append(int(dut.ml.rq_scale.value))""", """            if int(dut.ml.c_rs_we.value):      # P3: with inter-row pipelining rscale is written by the back end, scale taken from rs_sc
                seen.append(int(dut.ml.rs_sc.value))"""),
]
src = {}
for f, a, b in P:
    s = src.get(f) or open(f).read()
    if s.count(a) != 1:
        print(f"{f}: lines to change not found (occurs {s.count(a)} times)"); sys.exit(1)
    src[f] = s.replace(a, b)
for f, s in src.items():
    open(f, "w").write(s); print(f"changed {f}")
