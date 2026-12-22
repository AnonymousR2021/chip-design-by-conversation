"""gemv_g128 reads GEMM-layout weights + scales from mem_sys, compared bit by bit with the integer reference. Two modes mixed randomly:
  g128 mode: y = sat16(rsr(sum_g S[g]*partial_g * rscale, shift));
  per-channel mode (pc): y = g_ref(acc, mult, rscale, s1, shift), same as the fused GEMM output / al_ref (any K, not necessarily a power of 2).
GM_NCFG configs run back to back in one simulation (INT4 / INT8 weights, group size, K, block count, weights in DRAM or SRAM at random),
channel 0 issues random read requests with probability GM_NOISE, emulating a GEMM competing for bandwidth.
Environment variables: GM_C GM_S GM_LAT GM_THR (must match the compile parameters), GM_SEED, GM_NCFG, GM_NOISE"""
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

C = int(os.environ.get("GM_C", "4"))
S = int(os.environ.get("GM_S", "2"))
LAT = int(os.environ.get("GM_LAT", "4"))
THR = int(os.environ.get("GM_THR", "1"))
SEED = int(os.environ.get("GM_SEED", "1"))
NCFG = int(os.environ.get("GM_NCFG", "8"))
NOISE = float(os.environ.get("GM_NOISE", "0.0"))
BW = S * C * 4
SPB = 4 // S
WB0, SB0 = 64, 2048          # weight / scale area start addresses


def rsr(p, s):
    return (((2 * p) >> s) + 1) >> 1


def sat16(v):
    return max(-32768, min(32767, v))


def pk(vals, w):
    r = 0
    for i, v in enumerate(vals):
        r |= (int(v) & ((1 << w) - 1)) << (w * i)
    return r


def s16(v, j):
    b = (v >> (16 * j)) & 0xFFFF
    return b - 65536 if b >= 32768 else b


def wimg(W, K, N, i8):
    """GEMM weight layout (same as test_lc.wimg): column block nb, beat kk"""
    kp = S // 2 if i8 else S
    out = []
    for nb in range(N // C):
        for kk in range(K // kp):
            nibs = []
            if i8:
                for p in range(kp):
                    for hl in range(2):
                        for j in range(C):
                            w = W[kk * kp + p][nb * C + j]
                            nibs.append((w >> 4) if hl == 0 else (w & 15))
            else:
                for s in range(S):
                    for j in range(C):
                        nibs.append(W[kk * S + s][nb * C + j])
            out.append(pk(nibs, 4))
    return out


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def make_pc(rng, i8, kp):
    """Per-channel mode: one group per block, scale = each column's mult; reference = al_ref.g_ref"""
    K = kp * rng.randint(2, max(2, 512 // kp))
    NT = rng.randint(1, 3)
    N = NT * C
    wlo, whi = (-128, 127) if i8 else (-8, 7)
    x = [rng.choice([-127, 127, 0]) if rng.random() < 0.1 else rng.randint(-127, 127) for _ in range(K)]
    W = [[rng.randint(wlo, whi) for _ in range(N)] for _ in range(K)]
    cm = [rng.randint(64, 300) if rng.random() < 0.9 else rng.randint(1, 65535) for _ in range(N)]
    rs = rng.choice([1, 32767]) if rng.random() < 0.2 else rng.randint(1, 32767)
    A = [sum(x[k] * W[k][n] for k in range(K)) for n in range(N)]
    s1 = clamp(max(abs(a * m) for a, m in zip(A, cm)).bit_length() - 22 + rng.randint(-2, 1), 0, 31)   # occasionally too small, tests sat24
    first = [clamp(rsr(a * m, s1), -(1 << 23), (1 << 23) - 1) for a, m in zip(A, cm)]
    sh = min(63, max(0, max(abs(f * rs) for f in first).bit_length() - 15 + rng.randint(-2, 1)))
    want = [sat16(rsr(f * rs, sh)) for f in first]
    return dict(pc=1, s1=s1, i8=i8, kp=kp, glog2=1, G=K, ng=1, K=K, NT=NT, N=N, x=x, W=W, Sc=[cm], rs=rs, sh=sh,
                want=want, wsrc=rng.randrange(2))


def make_cfg(rng, idx):
    i8 = (S >= 2) and (rng.random() < 0.5)
    kp = S // 2 if i8 else S
    if idx >= 2 and rng.random() < 0.5:
        return make_pc(rng, i8, kp)
    lo = (2 * kp).bit_length() - 1                       # G >= 2*KP
    glog2 = rng.choice([g for g in (lo, lo + 1, lo + 2, 7) if g >= lo])
    G = 1 << glog2
    ng = rng.randint(1, max(1, min(6, 512 // G)))
    K = G * ng
    NT = rng.randint(1, 3)
    N = NT * C
    wlo, whi = (-128, 127) if i8 else (-8, 7)
    x = [rng.choice([-128, 127, 0]) if rng.random() < 0.1 else rng.randint(-128, 127) for _ in range(K)]
    W = [[rng.randint(wlo, whi) for _ in range(N)] for _ in range(K)]
    if idx == 1:                                         # extreme: all at maximum magnitude, tests bit widths
        x = [-128] * K
        W = [[wlo] * N for _ in range(K)]
    Sc = [[rng.choice([0, 1, 65535]) if rng.random() < 0.1 else rng.randint(0, 65535) for _ in range(N)] for _ in range(ng)]
    rs = rng.choice([1, 65535]) if rng.random() < 0.2 else rng.randint(1, 65535)
    A = [sum(Sc[g][n] * sum(x[k] * W[k][n] for k in range(g * G, (g + 1) * G)) for g in range(ng)) for n in range(N)]
    m = max(abs(a * rs) for a in A)
    sh = min(63, max(0, m.bit_length() - 15 + rng.randint(-2, 1)))
    want = [sat16(rsr(a * rs, sh)) for a in A]
    wsrc = rng.randrange(2)
    return dict(pc=0, s1=0, i8=i8, kp=kp, glog2=glog2, G=G, ng=ng, K=K, NT=NT, N=N, x=x, W=W, Sc=Sc, rs=rs, sh=sh, want=want, wsrc=wsrc)


@cocotb.test()
async def gvm(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = random.Random(SEED)
    for sig in (dut.dw_we, dut.dw_addr, dut.dw_data, dut.sw_we, dut.sw_addr, dut.sw_data, dut.n_v, dut.n_src, dut.n_addr,
                dut.cfg_k, dut.cfg_glog2, dut.cfg_nt, dut.cfg_rscale, dut.cfg_shift, dut.cfg_int8, dut.cfg_pc, dut.cfg_s1,
                dut.cfg_wbase, dut.cfg_sbase, dut.cfg_wsrc, dut.x_we, dut.x_waddr, dut.x_wdata, dut.start):
        sig.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    noise = {"on": False, "n": 0}

    async def noise_drv():
        """Channel 0: random read requests (storage switched only when no requests are outstanding, as mem_sys requires)"""
        pend, src = 0, 0
        while True:
            await FallingEdge(dut.clk)
            pend -= int(dut.n_rs_v.value)
            if pend == 0 and rng.random() < 0.05:
                src ^= 1
            v = 1 if (noise["on"] and rng.random() < NOISE) else 0
            dut.n_v.value = v; dut.n_src.value = src; dut.n_addr.value = rng.randrange(4096)
            await Timer(1, "ns")
            if v and int(dut.n_ready.value):
                pend += 1
                noise["n"] += 1
    cocotb.start_soon(noise_drv())

    tot_bad = tot_out = tot_cyc = tot_beats = n_pc = 0
    for ci in range(NCFG):
        c = make_cfg(rng, ci)
        K, NT, kp = c["K"], c["NT"], c["kp"]
        # ---- loading: x, weights (GEMM layout), scales (SPB beats per entry)
        for k in range(K):
            dut.x_we.value = 1; dut.x_waddr.value = k; dut.x_wdata.value = c["x"][k] & 0xFF
            await FallingEdge(dut.clk)
        dut.x_we.value = 0
        we, wa, wd = (dut.sw_we, dut.sw_addr, dut.sw_data) if c["wsrc"] else (dut.dw_we, dut.dw_addr, dut.dw_data)
        wb = wimg(c["W"], K, c["N"], c["i8"])
        for i, b in enumerate(wb):
            we.value = 1; wa.value = WB0 + i; wd.value = b
            await FallingEdge(dut.clk)
        we.value = 0
        sb = []
        for t in range(NT):
            for g in range(c["ng"]):
                e = pk([c["Sc"][g][t * C + j] for j in range(C)], 16)
                sb += [(e >> (i * BW)) & ((1 << BW) - 1) for i in range(SPB)]
        for i, b in enumerate(sb):
            dut.dw_we.value = 1; dut.dw_addr.value = SB0 + i; dut.dw_data.value = b
            await FallingEdge(dut.clk)
        dut.dw_we.value = 0
        # ---- start
        dut.cfg_k.value = K; dut.cfg_glog2.value = c["glog2"]; dut.cfg_nt.value = NT
        dut.cfg_rscale.value = c["rs"]; dut.cfg_shift.value = c["sh"]; dut.cfg_int8.value = int(c["i8"])
        dut.cfg_pc.value = c["pc"]; dut.cfg_s1.value = c["s1"]
        dut.cfg_wbase.value = WB0; dut.cfg_sbase.value = SB0; dut.cfg_wsrc.value = c["wsrc"]
        await FallingEdge(dut.clk)
        noise["on"] = True
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0
        got, cyc = {}, 0
        limit = 40 * (len(wb) + len(sb) + 50) * THR
        while True:
            await FallingEdge(dut.clk)
            cyc += 1
            if int(dut.y_valid.value):
                t = int(dut.y_tile.value)
                assert t not in got, f"cfg{ci}: block {t} output twice"
                v = int(dut.y_data.value)
                got[t] = [s16(v, j) for j in range(C)]
            if int(dut.done.value):
                break
            assert cyc < limit, f"cfg{ci}: timeout (K={K} G={c['G']} NT={NT} i8={c['i8']}), blocks received {sorted(got)}"
        noise["on"] = False
        assert sorted(got) == list(range(NT)), f"cfg{ci}: wrong block indices {sorted(got)}"
        bad = 0
        for t in range(NT):
            want = c["want"][t * C:(t + 1) * C]
            if got[t] != want:
                bad += 1
                if bad <= 3:
                    dut._log.error(f"cfg{ci} block {t}: got {got[t]} want {want}")
        dut._log.info(f"cfg{ci}: {'per-channel' if c['pc'] else 'g128'} {'INT8' if c['i8'] else 'INT4'} K={K} G={c['G']} NT={NT} weights in {'SRAM' if c['wsrc'] else 'DRAM'} "
                      f"cycles {cyc} (weight beats {len(wb)}, scale beats {len(sb)}) wrong blocks {bad}")
        n_pc += c["pc"]
        tot_bad += bad; tot_out += c["N"]; tot_cyc += cyc; tot_beats += len(wb)
        for _ in range(LAT + 4):
            await FallingEdge(dut.clk)
    assert tot_bad == 0, f"{tot_bad} blocks not identical"
    dut._log.info(f"GVM C={C} S={S} LAT={LAT} THR={THR} NOISE={NOISE}: {NCFG} groups all bit-identical (of which per-channel {n_pc}, outputs {tot_out}), "
                  f"weight beats {tot_beats} / total cycles {tot_cyc}, channel 0 grabbed {noise['n']} times")
