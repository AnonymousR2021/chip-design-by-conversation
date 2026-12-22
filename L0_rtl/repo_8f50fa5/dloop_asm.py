"""Decode program assembler for layer_loop (decode step 4). Instruction format same as lseq_asm.word: [63:56] op, [55:48] arg8, [47:32] arg16, [31:0] val32.
Decode instructions (see patch_dec4.py): 13 DARG, 14 DCMD, 15 DARGP (per-layer parameter, taken from ptab[val + cfg_poff]), 16 DARGT (dtok + val), 17 DTOK.
dec_core parameter numbers same as dec_core.v / test_dc.py.
qwen3_layer(): command sequence of one Qwen3 decode layer (RMSNorm, GQA, QK-norm, RoPE, SwiGLU), same as test_dc / dec_ref.decode_layer;
  per-layer quantities (weight / mult addresses, shifts, KV area, gain table position) all come from the parameter table, so all layers share the same program (LOOP NL)."""
from lseq_asm import word
from lloop_regs import IDX

SETREG, HALT, ADDREG, LOOP, ENDLOOP = 1, 7, 8, 9, 10
DARG, DCMD, DARGP, DARGT, DTOK = 13, 14, 15, 16, 17
OP_VEC, OP_GEMV, OP_KVW, OP_DATTN = 1, 2, 3, 4
V_RMS, V_Q, V_ROPE, V_ACT, V_ADD, V_SAT8 = range(6)
# dec_core parameter numbers
A_SRC, A_SRC2, A_DST, A_LEN, A_SEG, A_PG, A_PB, A_KC, A_EPSK, A_SA, A_SG, A_SBASE, A_T, A_GSH, A_VOP = range(15)
A_K, A_NT, A_WBASE, A_MBASE, A_WSRC, A_INT8, A_S1, A_S2, A_SIDX = range(15, 24)
A_KBASE, A_KSBASE, A_VBASE, A_NBD, A_S1A, A_S2Q, A_S1B, A_M2 = range(24, 32)
PROJ = ("Q", "K", "V", "O", "G", "U", "D")


def ptab_names(HKV):
    """Entry order of the per-layer parameter block (ptab)"""
    n = []
    for p in PROJ:
        n += ["WB_" + p, "MB_" + p, "WS_" + p, "I8_" + p, "S1_" + p]
    n += ["S1a", "S2Q", "S1b", "PG1", "PB1", "PG2", "PB2", "PGQ", "PGK"]
    for j in range(HKV):
        n += [f"KB{j}", f"KSB{j}", f"VB{j}", f"M2{j}"]
    return n


class Prog:
    """Instruction list + parameter value tracking: constant parameters equal to the last written value are not written again (dec_core's parameter registers persist between commands)"""

    def __init__(self):
        self.p = []
        self.known = {}
        self.ncmd = 0

    def emit(self, w):
        self.p.append(w)

    def forget(self):
        self.known = {}

    def arg(self, idx, v):
        if isinstance(v, tuple):                     # ("P", ptab offset) or ("T", value added to dtok)
            k, val = v
            self.emit(word(DARGP if k == "P" else DARGT, 0, idx, val))
            self.known.pop(idx, None)
        elif self.known.get(idx) != v:
            self.emit(word(DARG, 0, idx, int(v) & 0xFFFFFFFF))
            self.known[idx] = v

    def cmd(self, op, args):
        for idx, v in args.items():
            self.arg(idx, v)
        self.emit(word(DCMD, op))
        self.ncmd += 1


def qwen3_layer(pg, g, P):
    """g: geometry and constants (vmem areas, sfile indices, K / block count / s2 of each projection, normalization parameters); P(name) -> ("P", offset)"""
    C, NBD, H, HKV, HG = g["C"], g["NBD"], g["H"], g["HKV"], g["HG"]
    NB, NQ, NK, NF = g["DM"] // C, H * g["D"] // C, HKV * g["D"] // C, g["F"] // C
    v = g["vm"]
    SF_X, SF_Q, SF_K, SF_O, SF_2, SF_3 = g["sf"]

    def vec(op, src, dst, ln, seg=None, src2=0, **kw):
        a = {A_VOP: op, A_SRC: src, A_SRC2: src2, A_DST: dst, A_LEN: ln, A_SEG: seg or ln}
        m = dict(pg=A_PG, pb=A_PB, kc=A_KC, epsk=A_EPSK, sa=A_SA, sg=A_SG, sbase=A_SBASE, t=A_T, gsh=A_GSH)
        for k, val in kw.items():
            a[m[k]] = val
        pg.cmd(OP_VEC, a)

    def gemv(p, src, dst, sidx):
        k, n, s2 = g["proj"][p]
        pg.cmd(OP_GEMV, {A_SRC: src, A_DST: dst, A_K: k, A_NT: n // C, A_WBASE: P("WB_" + p), A_MBASE: P("MB_" + p),
                         A_WSRC: P("WS_" + p), A_INT8: P("I8_" + p), A_S1: P("S1_" + p), A_S2: s2, A_SIDX: sidx})
    n1, nq = g["norm"], g["qkn"]
    vec(V_RMS, v["X"], v["XN"], NB, pg=P("PG1"), pb=P("PB1"), **n1)
    vec(V_Q, v["XN"], v["X8"], NB, sbase=SF_X)
    gemv("Q", v["X8"], v["Q"], SF_X)
    gemv("K", v["X8"], v["K"], SF_X)
    gemv("V", v["X8"], v["V"], SF_X)
    vec(V_SAT8, v["V"], v["V"], NK)
    if nq:
        vec(V_RMS, v["Q"], v["Q"], NQ, NBD, pg=P("PGQ"), pb=g["PZ"], kc=nq["kc"], epsk=nq["epsq"], sa=nq["sa"], sg=nq["sgq"])
        vec(V_RMS, v["K"], v["K"], NK, NBD, pg=P("PGK"), pb=g["PZ"], kc=nq["kc"], epsk=nq["epsk"], sa=nq["sa"], sg=nq["sgk"])
    vec(V_ROPE, v["Q"], v["Q"], NQ, NBD, t=("T", 0))
    vec(V_ROPE, v["K"], v["K"], NK, NBD, t=("T", 0))
    vec(V_Q, v["Q"], v["Q8"], NQ, NBD, sbase=SF_Q)
    vec(V_Q, v["K"], v["K8"], NK, NBD, sbase=SF_K)
    for j in range(HKV):
        pg.cmd(OP_KVW, {A_SRC: v["K8"] + j * NBD, A_SRC2: v["V"] + j * NBD, A_T: ("T", 0), A_SIDX: SF_K + j,
                        A_KBASE: P(f"KB{j}"), A_KSBASE: P(f"KSB{j}"), A_VBASE: P(f"VB{j}"), A_NBD: NBD})
    for j in range(HKV):
        pg.cmd(OP_DATTN, {A_SRC: v["Q8"] + j * HG * NBD, A_DST: v["O"] + j * HG * NBD, A_LEN: ("T", 1), A_SIDX: SF_Q + j * HG,
                          A_M2: P(f"M2{j}"), A_KBASE: P(f"KB{j}"), A_KSBASE: P(f"KSB{j}"), A_VBASE: P(f"VB{j}"), A_NBD: NBD,
                          A_S1A: P("S1a"), A_S2Q: P("S2Q"), A_S1B: P("S1b")})
    vec(V_Q, v["O"], v["O8"], NQ, sbase=SF_O)
    gemv("O", v["O8"], v["OP"], SF_O)
    vec(V_ADD, v["OP"], v["X1"], NB, src2=v["X"])
    vec(V_RMS, v["X1"], v["XN2"], NB, pg=P("PG2"), pb=P("PB2"), **n1)
    vec(V_Q, v["XN2"], v["H8"], NB, sbase=SF_2)
    gemv("G", v["H8"], v["G"], SF_2)
    gemv("U", v["H8"], v["U"], SF_2)
    vec(V_ACT, v["G"], v["HH"], NF, src2=v["U"], gsh=g["GSH"])
    vec(V_Q, v["HH"], v["A8"], NF, sbase=SF_3)
    gemv("D", v["A8"], v["DN"], SF_3)
    vec(V_ADD, v["DN"], v["X"], NB, src2=v["X1"])        # layer output written straight back to x, as input of the next layer / next token


def assemble_dec(g, NL, PS, t0, pbase=0):
    """Program for one token: DTOK t; cfg_poff = pbase; LOOP NL { one layer; cfg_poff += PS }; HALT. The host changes instruction 0 (DTOK) for every token."""
    names = ptab_names(g["HKV"])
    off = {n: i for i, n in enumerate(names)}
    assert PS >= len(names)
    pg = Prog()
    pg.emit(word(DTOK, 0, 0, t0))
    pg.emit(word(SETREG, 0, IDX["cfg_poff"], pbase))
    pg.emit(word(LOOP, 0, 0, NL))
    pg.forget()
    qwen3_layer(pg, g, lambda n: ("P", off[n]))
    pg.emit(word(ADDREG, 0, IDX["cfg_poff"], PS))
    pg.emit(word(ENDLOOP))
    pg.emit(word(HALT))
    assert len(pg.p) <= 1024, len(pg.p)
    return pg.p, pg.ncmd, off


def dtok_word(t):
    return word(DTOK, 0, 0, t)


def assemble_prefill_kvx(cfg0, var_off, par, NL, strides, kx_off):
    """Prefill program (lloop_asm.assemble_loop) plus KV export: A[32] = 1 (enable) before the loop; at the start of each layer this layer's
    K / K-scale / V export addresses are taken from the parameter table (kx_off = (K offset, K-scale offset, V offset), relative to each layer's parameter block); A[32] = 0 before HALT."""
    from lloop_asm import assemble_loop
    p = assemble_loop(cfg0, var_off, par, NL, strides)
    i = next(k for k, w in enumerate(p) if (w >> 56) == LOOP)
    ins = [word(DARGP, 0, A_KBASE, kx_off[0]), word(DARGP, 0, A_KSBASE, kx_off[1]), word(DARGP, 0, A_VBASE, kx_off[2])]
    p = p[:i] + [word(DARG, 0, 32, 1)] + p[i:i + 1] + ins + p[i + 1:]
    assert (p[-1] >> 56) == HALT
    p = p[:-1] + [word(DARG, 0, 32, 0), p[-1]]
    assert len(p) <= 1024
    return p
