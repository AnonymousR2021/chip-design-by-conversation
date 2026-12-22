"""Assembler for layer_loop: multiple layers + hardware loops. Instruction format same as lseq_asm, new:
8 ADDREG(idx=arg16, val32) | 9 LOOP(count=val32) | 10 ENDLOOP | 11 LDREG(idx=arg16, val32=ptab offset) | 12 LDPAR(dst=arg8, count=arg16, val32={dst_off, src_off})"""
from lseq_asm import word
from lloop_regs import IDX, W

NOP, SETREG, RUN_NQ, COPY, RUN_ATTN, RUN_PJ, RUN_MLP, HALT, ADDREG, LOOP, ENDLOOP, LDREG, LDPAR = range(13)
CUR = 0xFFFF   # COPY's hh = innermost loop index


OPT0 = {"cfg_fbn": 0, "cfg_ks_fb": 0, "cfg_vm": 0}   # R3: optional registers; not written if not given (reset value 0 = not blocked), program and cycles exactly as before


def assemble_loop(cfg0, var_off, par, NL, strides):
    missing, extra = set(IDX) - set(cfg0) - set(OPT0), set(cfg0) - set(IDX)
    assert not missing and not extra, (sorted(missing), sorted(extra))
    p = [word(SETREG, 0, IDX[n], int(v) & ((1 << W[n]) - 1)) for n, v in cfg0.items()]
    p.append(word(LOOP, 0, 0, NL))
    for n, off in var_off.items():
        p.append(word(LDREG, 0, IDX[n], off))
    for dst, src, cnt, doff in par:
        assert cnt >= 1
        p.append(word(LDPAR, dst, cnt, (doff << 16) | src))
    for jb in range(3):
        p += [word(RUN_NQ, jb), word(COPY, jb, 0)]
    p.append(word(LOOP, 0, 0, cfg0["cfg_h"]))
    vm = int(cfg0.get('cfg_vm', 0))
    p += [word(COPY, 3, CUR), word(RUN_ATTN)] + ([] if vm & 16 else [word(COPY, 4, CUR)])   # O1b: streamed directly into pj, no copy
    p.append(word(ENDLOOP))
    p += [word(RUN_PJ)] + ([] if vm & 32 else [word(COPY, 5, 0)]) + [word(RUN_MLP), word(COPY, 6, 0)]   # O1c: streamed directly into mlp, no copy
    for n, st in strides.items():
        p.append(word(ADDREG, 0, IDX[n], st))
    p += [word(ENDLOOP), word(HALT)]
    assert len(p) <= 1024
    return p
