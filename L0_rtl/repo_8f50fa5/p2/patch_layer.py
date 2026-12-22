# P2: add cfg_skipv to the nq instances in layer_seq.v / layer_core.v (the K / V projections reuse the A computed for Q); the original text is checked first
import sys
for f in ("layer_seq.v", "layer_core.v"):
    s = open(f).read()
    a = "        .cfg_out8(jb == 2'd2), .cfg_mbase(M_NQ_BASE),\n"
    if s.count(a) != 1: sys.exit(f"{f}: cfg_out8 line of the nq instance not found")
    s = s.replace(a, "        .cfg_out8(jb == 2'd2), .cfg_mbase(M_NQ_BASE), .cfg_skipv(jb != 2'd0),   // P2: the K / V projections reuse the A computed for Q\n")
    open(f, "w").write(s); print(f"changed {f}")
