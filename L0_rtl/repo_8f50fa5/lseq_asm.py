"""Assembler for layer_seq: encodes one layer's config + flow into 64-bit instruction words. Instruction: [63:56] op, [55:48] arg8, [47:32] arg16, [31:0] val32.
0 NOP | 1 SETREG(idx=arg16, val32) | 2 RUN_NQ(jb=arg8) | 3 COPY(kind=arg8, hh=arg16) | 4 RUN_ATTN | 5 RUN_PJ | 6 RUN_MLP | 7 HALT"""
from lseq_regs import IDX, W

NOP, SETREG, RUN_NQ, COPY, RUN_ATTN, RUN_PJ, RUN_MLP, HALT = range(8)


def word(op, a8=0, a16=0, v32=0):
    return (op << 56) | ((a8 & 0xFF) << 48) | ((a16 & 0xFFFF) << 32) | (v32 & 0xFFFFFFFF)


def assemble(cfg, H):
    """cfg: {register name: value}, must cover all config registers; H: number of attention heads (the per-head loop is unrolled in the program)."""
    missing = set(IDX) - set(cfg)
    extra = set(cfg) - set(IDX)
    assert not missing and not extra, (sorted(missing), sorted(extra))
    prog = []
    for name, val in cfg.items():
        prog.append(word(SETREG, 0, IDX[name], int(val) & ((1 << W[name]) - 1)))
    for jb in range(3):                                  # Q, K, V: three norm+quant+projection rounds, each followed by copying the result to staging / KV
        prog += [word(RUN_NQ, jb), word(COPY, jb, 0)]
    for hh in range(H):                                  # per-head attention: staged Q -> attn, compute, attn output -> pj input
        prog += [word(COPY, 3, hh), word(RUN_ATTN), word(COPY, 4, hh)]
    prog += [word(RUN_PJ), word(COPY, 5, H - 1), word(RUN_MLP), word(HALT)]
    return prog
