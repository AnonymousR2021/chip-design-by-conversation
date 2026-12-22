"""Step 4 test: the KV writer kv_wr writes each token's K / V / K scale into the KV cache (token order randomly shuffled, scales via read-modify-write),
the KV area is prefilled with random garbage; afterwards decode_attn reads the same KV cache back and computes attention, compared bit by bit with the integer reference (closed loop).
Reference and random configs copied from test_da.make_cfg (al_ref's g_ref / sm_ref). Channel 0 issues random read requests with probability DM_NOISE to compete for bandwidth.
Environment variables: DM_C DM_S DM_HG DM_LAT DM_THR (must match the compile parameters), DM_SEED, DM_NCFG, DM_NOISE."""
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

from al_ref import g_ref, sm_ref, first, clamp, bl

C = int(os.environ.get("DM_C", "4"))
S = int(os.environ.get("DM_S", "2"))
HG = int(os.environ.get("DM_HG", "2"))
LAT = int(os.environ.get("DM_LAT", "4"))
THR = int(os.environ.get("DM_THR", "1"))
SEED = int(os.environ.get("DM_SEED", "1"))
NCFG = int(os.environ.get("DM_NCFG", "8"))
NOISE = float(os.environ.get("DM_NOISE", "0.0"))
DL = S * C // 2
BW = S * C * 4
SPT = BW // 16
KB0, VB0, KSB0 = 64, 1024, 2048
DMAX, LMAX = 256, 1024


# ---- pk / s16 / make_cfg below copied from test_da.py (same random configs and reference)
def pk(vals, w):
    r = 0
    for i, v in enumerate(vals):
        r |= (int(v) & ((1 << w) - 1)) << (w * i)
    return r


def s16(v, j):
    b = (v >> (16 * j)) & 0xFFFF
    return b - 65536 if b >= 32768 else b


def make_cfg(rng, idx):
    NBD = rng.choice([1, 2, 3, 4])
    D = NBD * DL
    if idx == 0:
        L = 1
    else:
        L = rng.choice([rng.randint(2, 12), rng.randint(13, 60), rng.randint(13, 60), 200])
    q = [[rng.randint(-127, 127) for _ in range(D)] for _ in range(HG)]
    sq = [rng.randint(1, 32767) for _ in range(HG)]
    K = [[rng.randint(-127, 127) for _ in range(D)] for _ in range(L)]
    sk = [rng.choice([1, 32767]) if rng.random() < 0.1 else rng.randint(1, 32767) for _ in range(L)]
    V = [[rng.randint(-128, 127) for _ in range(D)] for _ in range(L)]
    m2 = [rng.randint(64, 300) if rng.random() < 0.9 else rng.randint(1, 65535) for _ in range(D)]
    acc1 = [[sum(q[h][d] * K[t][d] for d in range(D)) for t in range(L)] for h in range(HG)]
    mx1 = max(abs(a) for r in acc1 for a in r)
    s1a = clamp(bl(mx1 * max(sk)) - 14 + rng.randint(-1, 1), 0, 31)
    mxm = max(abs(first(acc1[h][t], sk[t], s1a)) * sq[h] for h in range(HG) for t in range(L))
    s2q = clamp(bl(mxm) - 11 + rng.randint(-1, 1), 0, 31)
    out, acc2s = [], []
    for h in range(HG):
        x = [g_ref(acc1[h][t], sk[t], sq[h], s1a, s2q) for t in range(L)]
        p, zm, ze = sm_ref(x)
        acc2 = [sum(p[t] * V[t][d] for t in range(L)) for d in range(D)]
        acc2s.append((acc2, zm, ze))
    mx2 = max(abs(a) for a2, _, _ in acc2s for a in a2)
    s1b = clamp(bl(mx2 * max(m2)) - 15 + rng.randint(-1, 1), 0, 31)
    for acc2, zm, ze in acc2s:
        out.append([g_ref(acc2[d], m2[d], zm, s1b, min(31, ze)) for d in range(D)])
    return dict(NBD=NBD, D=D, L=L, q=q, sq=sq, K=K, sk=sk, V=V, m2=m2, s1a=s1a, s2q=s2q, s1b=s1b, out=out)


@cocotb.test()
async def dam(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = random.Random(SEED)
    for sig in (dut.w_start, dut.w_t, dut.w_ks, dut.wk_valid, dut.wk_data, dut.wv_valid, dut.wv_data, dut.dw_we, dut.dw_addr, dut.dw_data, dut.n_v, dut.n_src, dut.n_addr,
                dut.cfg_nbd, dut.cfg_l, dut.cfg_s1a, dut.cfg_s2q, dut.cfg_s1b, dut.cfg_kbase, dut.cfg_ksbase, dut.cfg_vbase,
                dut.q_we, dut.q_head, dut.q_addr, dut.q_data, dut.sq_we, dut.sq_head, dut.sq_data,
                dut.m2_we, dut.m2_addr, dut.m2_data, dut.start):
        sig.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    noise = {"on": False, "n": 0}

    async def noise_drv():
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

    async def dwrite(a, v):
        dut.dw_we.value = 1; dut.dw_addr.value = a; dut.dw_data.value = v
        await FallingEdge(dut.clk)

    tot_bad = tot_out = tot_cyc = tot_beats = 0
    for ci in range(NCFG):
        c = make_cfg(rng, ci)
        NBD, D, L = c["NBD"], c["D"], c["L"]
        for h in range(HG):
            for d in range(D):
                dut.q_we.value = 1; dut.q_head.value = h; dut.q_addr.value = d; dut.q_data.value = c["q"][h][d] & 0xFF
                await FallingEdge(dut.clk)
            dut.q_we.value = 0
            dut.sq_we.value = 1; dut.sq_head.value = h; dut.sq_data.value = c["sq"][h]
            await FallingEdge(dut.clk)
            dut.sq_we.value = 0
        for d in range(D):
            dut.m2_we.value = 1; dut.m2_addr.value = d; dut.m2_data.value = c["m2"][d]
            await FallingEdge(dut.clk)
        dut.m2_we.value = 0
        # ---- prefill the KV area with random garbage (host writes), proving the writer only changes what it should
        for i in range(L * NBD):
            await dwrite(KB0 + i, rng.getrandbits(BW))
            await dwrite(VB0 + i, rng.getrandbits(BW))
        for i in range((L + SPT - 1) // SPT):
            await dwrite(KSB0 + i, rng.getrandbits(BW))
        dut.dw_we.value = 0
        dut.cfg_nbd.value = NBD
        dut.cfg_kbase.value = KB0; dut.cfg_ksbase.value = KSB0; dut.cfg_vbase.value = VB0
        # ---- kv_wr writes token by token (order randomly shuffled), random stalls on the K / V streams, channel 0 competing for bandwidth at the same time
        noise["on"] = True
        order = list(range(L))
        rng.shuffle(order)
        wcyc = 0
        for t in order:
            dut.w_t.value = t; dut.w_ks.value = c["sk"][t]
            dut.w_start.value = 1
            await FallingEdge(dut.clk)
            dut.w_start.value = 0
            for vn, rn, dn, rows in (("wk_valid", "wk_ready", "wk_data", c["K"]), ("wv_valid", "wv_ready", "wv_data", c["V"])):
                b = 0
                while b < NBD:
                    if rng.random() < 0.3:
                        getattr(dut, vn).value = 0
                    else:
                        getattr(dut, vn).value = 1
                        getattr(dut, dn).value = pk(rows[t][b * DL:(b + 1) * DL], 8)
                        await Timer(1, "ns")
                        if int(getattr(dut, rn).value):
                            b += 1
                    await FallingEdge(dut.clk)
                    wcyc += 1
                getattr(dut, vn).value = 0
            n = 0
            while not int(dut.w_done.value):
                await FallingEdge(dut.clk)
                wcyc += 1; n += 1
                assert n < 200 * THR, f"cfg{ci}: kv_wr timeout writing token {t}"
        noise["on"] = False
        dut.cfg_nbd.value = NBD; dut.cfg_l.value = L
        dut.cfg_s1a.value = c["s1a"]; dut.cfg_s2q.value = c["s2q"]; dut.cfg_s1b.value = c["s1b"]
        dut.cfg_kbase.value = KB0; dut.cfg_ksbase.value = KSB0; dut.cfg_vbase.value = VB0
        await FallingEdge(dut.clk)
        noise["on"] = True
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0
        got, cyc = [], 0
        limit = 40 * (2 * L * NBD + 60 * HG + 100) * THR
        while True:
            await FallingEdge(dut.clk)
            cyc += 1
            if int(dut.o_valid.value):
                got.append((int(dut.o_head.value), int(dut.o_beat.value), [s16(int(dut.o_data.value), j) for j in range(DL)]))
            if int(dut.done.value):
                break
            assert cyc < limit, f"cfg{ci}: timeout (L={L} NBD={NBD}), {len(got)} beats received"
        noise["on"] = False
        want = [(h, b, c["out"][h][b * DL:(b + 1) * DL]) for h in range(HG) for b in range(NBD)]
        bad = 0
        if len(got) != len(want):
            dut._log.error(f"cfg{ci}: output beats {len(got)} != {len(want)}")
            bad = max(1, len(want))
        else:
            for g, w in zip(got, want):
                if g != w:
                    bad += 1
                    if bad <= 3:
                        dut._log.error(f"cfg{ci} head {w[0]} beat {w[1]}: got {g} want {w}")
        dut._log.info(f"cfg{ci}: L={L} D={D} HG={HG} write {wcyc} cycles, attention {cyc} cycles (K+V beats {2 * L * NBD}) wrong beats {bad}")
        tot_bad += bad; tot_out += HG * D; tot_cyc += cyc; tot_beats += 2 * L * NBD
        for _ in range(LAT + 4):
            await FallingEdge(dut.clk)
    assert tot_bad == 0, f"{tot_bad} beats not identical"
    dut._log.info(f"KVW C={C} S={S} DL={DL} HG={HG} LAT={LAT} THR={THR} NOISE={NOISE}: {NCFG} groups all bit-identical (outputs {tot_out}), "
                  f"K+V beats {tot_beats} / total cycles {tot_cyc}, channel 0 grabbed {noise['n']} times")
