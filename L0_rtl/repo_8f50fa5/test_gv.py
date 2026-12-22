"""gemv_g128 test: random configs (group size, K, block count, scales, shifts), random stalls on the weight / scale streams, compared bit by bit with the integer reference.
GV_NCFG configs run back to back in one simulation, also checking that the unit can be restarted repeatedly.
Environment variables: GV_NL (must match the compile parameter), GV_SEED, GV_NCFG, GV_IDLE (idle probability per cycle, default 0.3)"""
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

NL = int(os.environ.get("GV_NL", "8"))
SEED = int(os.environ.get("GV_SEED", "1"))
NCFG = int(os.environ.get("GV_NCFG", "12"))
IDLE = float(os.environ.get("GV_IDLE", "0.3"))
XD = 4096


def rsr(p, s):
    return (((2 * p) >> s) + 1) >> 1


def sat16(v):
    return max(-32768, min(32767, v))


def accs(x, W, S, G, K, N):
    out = []
    for n in range(N):
        a = 0
        for g in range(K // G):
            a += S[g][n] * sum(x[k] * W[k][n] for k in range(g * G, (g + 1) * G))
        out.append(a)
    return out


def pk(vals, w):
    r = 0
    for i, v in enumerate(vals):
        r |= (int(v) & ((1 << w) - 1)) << (w * i)
    return r


def s16(v, j):
    b = (v >> (16 * j)) & 0xFFFF
    return b - 65536 if b >= 32768 else b


def make_cfg(rng, idx):
    glog2 = rng.choice([1, 2, 3, 4, 5, 7]) if idx else 1
    G = 1 << glog2
    ng = rng.randint(1, max(1, min(6, 512 // G)))
    K = G * ng
    NT = rng.randint(1, 3)
    N = NT * NL
    mode = rng.random()
    x = [rng.choice([-128, 127, 0]) if rng.random() < 0.1 else rng.randint(-128, 127) for _ in range(K)]
    W = [[rng.randint(-8, 7) for _ in range(N)] for _ in range(K)]
    if mode < 0.15:   # extreme: all at maximum magnitude, tests bit widths
        x = [-128] * K
        W = [[-8] * N for _ in range(K)]
    S = [[rng.choice([0, 1, 65535]) if rng.random() < 0.1 else rng.randint(0, 65535) for _ in range(N)] for _ in range(ng)]
    rs = rng.choice([1, 65535]) if rng.random() < 0.2 else rng.randint(1, 65535)
    A = accs(x, W, S, G, K, N)
    m = max(abs(a * rs) for a in A)
    base = max(0, m.bit_length() - 15)
    sh = min(63, max(0, base + rng.randint(-2, 1)))   # occasionally too small, tests saturation
    want = [sat16(rsr(a * rs, sh)) for a in A]
    return dict(glog2=glog2, G=G, K=K, NT=NT, N=N, x=x, W=W, S=S, rs=rs, sh=sh, want=want)


async def drive(dut, rng, vname, rname, dname, beats):
    """Data driven on the falling edge, ready read 1 ns later: whether this cycle's rising edge handshakes."""
    i = 0
    while i < len(beats):
        await FallingEdge(dut.clk)
        if rng.random() < IDLE:
            getattr(dut, vname).value = 0
            continue
        getattr(dut, vname).value = 1
        getattr(dut, dname).value = beats[i]
        await Timer(1, "ns")
        if int(getattr(dut, rname).value):
            i += 1
    await FallingEdge(dut.clk)
    getattr(dut, vname).value = 0


@cocotb.test()
async def gv(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = random.Random(SEED)
    for sig in (dut.start, dut.x_we, dut.x_waddr, dut.x_wdata, dut.w_valid, dut.w_data, dut.s_valid, dut.s_data,
                dut.cfg_k, dut.cfg_glog2, dut.cfg_nt, dut.cfg_rscale, dut.cfg_shift, dut.cfg_int8, dut.cfg_pc, dut.cfg_s1):
        sig.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    tot_bad = tot_out = tot_sat = 0
    for ci in range(NCFG):
        c = make_cfg(rng, ci)
        K, G, NT = c["K"], c["G"], c["NT"]
        for k in range(K):
            dut.x_we.value = 1; dut.x_waddr.value = k; dut.x_wdata.value = c["x"][k] & 0xFF
            await FallingEdge(dut.clk)
        dut.x_we.value = 0
        dut.cfg_k.value = K; dut.cfg_glog2.value = c["glog2"]; dut.cfg_nt.value = NT
        dut.cfg_rscale.value = c["rs"]; dut.cfg_shift.value = c["sh"]
        wb = [pk([c["W"][k][t * NL + j] for j in range(NL)], 4) for t in range(NT) for k in range(K)]
        sb = [pk([c["S"][g][t * NL + j] for j in range(NL)], 16) for t in range(NT) for g in range(K // G)]
        await FallingEdge(dut.clk)
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0
        cocotb.start_soon(drive(dut, rng, "w_valid", "w_ready", "w_data", wb))
        cocotb.start_soon(drive(dut, rng, "s_valid", "s_ready", "s_data", sb))
        got = {}
        cyc = 0
        limit = 20 * (K * NT + 50)
        while True:
            await FallingEdge(dut.clk)
            cyc += 1
            if int(dut.y_valid.value):
                t = int(dut.y_tile.value)
                v = int(dut.y_data.value)
                assert t not in got, f"cfg{ci}: block {t} output twice"
                got[t] = [s16(v, j) for j in range(NL)]
            if int(dut.done.value):
                break
            assert cyc < limit, f"cfg{ci}: timeout (K={K} G={G} NT={NT}), blocks received {sorted(got)}"
        assert sorted(got) == list(range(NT)), f"cfg{ci}: wrong block indices {sorted(got)}"
        bad = 0
        for t in range(NT):
            want = c["want"][t * NL:(t + 1) * NL]
            if got[t] != want:
                bad += 1
                if bad <= 3:
                    dut._log.error(f"cfg{ci} block {t}: got {got[t]} want {want}")
        nsat = sum(1 for v in c["want"] if v in (32767, -32768))
        dut._log.info(f"cfg{ci}: K={K} G={G} NT={NT} rscale={c['rs']} shift={c['sh']} cycles {cyc} "
                      f"(weight beats {K*NT}) outputs {c['N']}, saturated {nsat}, wrong blocks {bad}")
        tot_bad += bad; tot_out += c["N"]; tot_sat += nsat
        for _ in range(3):
            await FallingEdge(dut.clk)
    assert tot_bad == 0, f"{tot_bad} blocks not identical"
    dut._log.info(f"GV NL={NL} SEED={SEED}: {NCFG} configs all bit-identical (outputs {tot_out}, saturated {tot_sat})")
