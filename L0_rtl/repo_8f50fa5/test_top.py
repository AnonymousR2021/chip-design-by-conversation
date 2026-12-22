"""Whole-chip T1c test (npu_board = npu_top + AXI DRAM model): the same multi-layer multi-token decode as test_ld, but done entirely through the chip's standard interfaces --
the host only writes registers over APB (loads weights / parameters / program, starts, reads results), DRAM is off chip (AXI4). Results must be bit-identical to the reference.
Original notes of test_ld follow.
Decode step 4 test: the decode engine inside layer_loop (dec_core sharing mem_sys with the GEMM), driven by layer_loop's instruction stream.
One program = NL-layer decode of one token (LOOP NL, per-layer parameters from the parameter table ptab); each layer's output is written back to x as the next layer's input;
NTOK consecutive tokens, each token's input = the previous token's last-layer output (data never leaves the chip; the host only changes the token position in instruction 0).
The KV cache starts with T0 random history tokens; afterwards the chip itself appends each token of each layer. Reference = dec_ref.decode_layer chained layer by layer.
For each token, final x / o and hh of the last layer are compared; cycles per token, decode-engine busy cycles (the rest is fetch and parameter-write overhead) and weight-read share are printed.
Environment variables: LD_C LD_HG LD_LAT LD_THR (must match the compile parameters), LD_SEED, LD_DM LD_H LD_D LD_F LD_QKN, LD_T0, LD_NTOK, LD_NL, LD_WSRC"""
import copy
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

from dec_ref import decode_layer
from gen_rope import rope_cs
from dc_model import pk, s16, wimg, make_layer, rand_x, proj_s2
from dloop_asm import assemble_dec, ptab_names, dtok_word, PROJ

C = int(os.environ.get("LD_C", "4"))
HG = int(os.environ.get("LD_HG", "2"))
LAT = int(os.environ.get("LD_LAT", "4"))
THR = int(os.environ.get("LD_THR", "1"))
SEED = int(os.environ.get("LD_SEED", "1"))
DM = int(os.environ.get("LD_DM", "32"))
H = int(os.environ.get("LD_H", "4"))
D = int(os.environ.get("LD_D", "8"))
F = int(os.environ.get("LD_F", "48"))
QKN = int(os.environ.get("LD_QKN", "1"))
T0 = int(os.environ.get("LD_T0", "5"))
NTOK = int(os.environ.get("LD_NTOK", "3"))
NL = int(os.environ.get("LD_NL", "2"))
WSRC = int(os.environ.get("LD_WSRC", "-1"))
S = 2
BW = S * C * 4
SPB = 4 // S
SPT = BW // 16
HKV = H // HG
NBD = D // C
TMAX = T0 + NTOK
assert H % HG == 0 and D % (2 * C) == 0 and DM % C == 0 and F % C == 0
H_DRAM, H_SRAM, H_PTAB, H_VM, H_PM, H_CS, H_SN, H_LUT = 3, 4, 16, 17, 18, 19, 20, 21


@cocotb.test()
async def ld(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = random.Random(SEED)
    # ---------------- model and reference ----------------
    lut = [rng.randint(-128, 127) for _ in range(256)]
    Ls, I8s = [], []
    for _ in range(NL):
        L, I8 = make_layer(rng, DM, H, HKV, D, F, QKN, lut)
        Ls.append(L); I8s.append(I8)
    caches = []
    for _ in range(NL):
        c = dict(K8=[[] for _ in range(HKV)], SK=[[] for _ in range(HKV)], V8=[[] for _ in range(HKV)])
        for j in range(HKV):
            for _ in range(T0):
                c["K8"][j].append([rng.randint(-127, 127) for _ in range(D)])
                c["V8"][j].append([rng.randint(-128, 127) for _ in range(D)])
                c["SK"][j].append(rng.choice([1, 32767]) if rng.random() < 0.1 else rng.randint(1, 32767))
        caches.append(c)
    hist = copy.deepcopy(caches)
    x = rand_x(rng, DM, 0)
    x_in = list(x)
    ref = []
    for k in range(NTOK):
        for l in range(NL):
            x, tr = decode_layer(Ls[l], caches[l], x, T0 + k, cal=(k == 0))     # shifts chosen layer by layer on the first token
        ref.append((list(x), tr))

    # ---------------- APB host ----------------
    for sig in (dut.psel, dut.penable, dut.pwrite, dut.paddr, dut.pwdata):
        sig.value = 0
    dut.rst_n.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    napb = [0]

    async def apb_w(a, v):
        dut.psel.value = 1; dut.penable.value = 0; dut.pwrite.value = 1; dut.paddr.value = a; dut.pwdata.value = v & 0xFFFFFFFF
        await FallingEdge(dut.clk)
        dut.penable.value = 1
        await FallingEdge(dut.clk)
        dut.psel.value = 0; dut.penable.value = 0; dut.pwrite.value = 0
        napb[0] += 1

    async def apb_r(a):
        dut.psel.value = 1; dut.penable.value = 0; dut.pwrite.value = 0; dut.paddr.value = a
        await FallingEdge(dut.clk)
        dut.penable.value = 1
        await FallingEdge(dut.clk)
        v = int(dut.prdata.value)          # read data of the access phase (combinational output, stable before the clock edge)
        dut.psel.value = 0; dut.penable.value = 0
        napb[0] += 1
        return v

    hd = [0] * 8                                # current values of the chip's H_DATA registers (only changed words are written)

    async def hw(sel, items):
        await apb_w(0x20, sel)
        for a, v in items:
            await apb_w(0x24, a)
            for i in range(8):
                w = (v >> (32 * i)) & 0xFFFFFFFF
                if hd[i] != w:
                    await apb_w(0x40 + 4 * i, w); hd[i] = w
            await apb_w(0x28, 1)

    # ---------------- storage layout ----------------
    ptr = {"d": 64, "s": 64}

    def alloc(m, n):
        a = ptr[m]
        ptr[m] += n + 8
        return a
    NB, NQ, NK, NF = DM // C, H * D // C, HKV * D // C, F // C
    vptr = [0]

    def valloc(n, par=None):
        # Area V1c: vmem split into two banks by address parity; the two sources of element-wise operations (residual add, SwiGLU) must be at addresses of different parity for full speed
        a = vptr[0]
        if par is not None and a % 2 != par:
            a += 1
        vptr[0] = a + n + 2
        return a
    vm = {}
    for nm, n in (("X", NB), ("XN", NB), ("X8", NB), ("Q", NQ), ("K", NK), ("V", NK), ("Q8", NQ), ("K8", NK), ("O", NQ), ("O8", NQ),
                  ("OP", NB), ("X1", NB), ("XN2", NB), ("H8", NB), ("G", NF), ("U", NF), ("HH", NF), ("A8", NF), ("DN", NB)):
        vm[nm] = valloc(n, {"X": 0, "OP": 1, "X1": 0, "DN": 1, "G": 0, "U": 1}.get(nm))
    VM2 = valloc(NL * HKV * NBD)
    assert vptr[0] < 4096
    PMS = 4 * NB + 2 * NBD
    PZ = NL * PMS
    assert PZ + NBD <= 1024
    names = ptab_names(HKV)
    PS = len(names)
    assert NL * PS <= 1024
    ptab = []
    wbeats = dram_beats = 0
    for l, L in enumerate(Ls):
        e = {}
        for p in PROJ:
            k, n = {"Q": (DM, H * D), "K": (DM, HKV * D), "V": (DM, HKV * D), "O": (H * D, DM), "G": (DM, F), "U": (DM, F), "D": (F, DM)}[p]
            img = wimg(L["W" + p], k, n, I8s[l][p], C)
            ws = rng.randrange(2) if WSRC < 0 else WSRC
            wb = alloc("s" if ws else "d", len(img))
            mi = []
            for t in range(n // C):
                ev = pk(L["MUL" + p][t * C:(t + 1) * C], 16)
                mi += [(ev >> (i * BW)) & ((1 << BW) - 1) for i in range(SPB)]
            mb = alloc("d", len(mi))
            await hw(H_SRAM if ws else H_DRAM, [(wb + i, b) for i, b in enumerate(img)])
            await hw(H_DRAM, [(mb + i, b) for i, b in enumerate(mi)])
            e.update({"WB_" + p: wb, "MB_" + p: mb, "WS_" + p: ws, "I8_" + p: int(I8s[l][p]), "S1_" + p: L["S1" + p]})
            wbeats += len(img)
            dram_beats += len(mi) + (0 if ws else len(img))
        e.update(S1a=L["S1a"], S2Q=L["S2Q"], S1b=L["S1b"])
        pb = l * PMS
        e.update(PG1=pb, PB1=pb + NB, PG2=pb + 2 * NB, PB2=pb + 3 * NB, PGQ=pb + 4 * NB, PGK=pb + 4 * NB + NBD)
        pm = []
        for base, vals in ((pb, L["G1"]), (pb + NB, L["B1"]), (pb + 2 * NB, L["G2"]), (pb + 3 * NB, L["B2"]),
                           (pb + 4 * NB, L["GQN"]), (pb + 4 * NB + NBD, L["GKN"])):
            pm += [(base + b, pk(vals[b * C:(b + 1) * C], 16)) for b in range(len(vals) // C)]
        await hw(H_PM, pm)
        for j in range(HKV):
            kb = alloc("d", TMAX * NBD); vb = alloc("d", TMAX * NBD); ksb = alloc("d", (TMAX + SPT - 1) // SPT)
            m2 = VM2 + (l * HKV + j) * NBD
            e.update({f"KB{j}": kb, f"KSB{j}": ksb, f"VB{j}": vb, f"M2{j}": m2})
            hc = hist[l]
            items = [(kb + tt * NBD + b, pk(hc["K8"][j][tt][b * C:(b + 1) * C], 8)) for tt in range(T0) for b in range(NBD)]
            items += [(vb + tt * NBD + b, pk(hc["V8"][j][tt][b * C:(b + 1) * C], 8)) for tt in range(T0) for b in range(NBD)]
            for q in range((T0 + SPT - 1) // SPT):
                items.append((ksb + q, pk([hc["SK"][j][tt] for tt in range(q * SPT, min(T0, (q + 1) * SPT))], 16)))
            await hw(H_DRAM, items)
            await hw(H_VM, [(m2 + b, pk(L["M2"][j][b * C:(b + 1) * C], 16)) for b in range(NBD)])
        ptab += [(l * PS + i, e[n]) for i, n in enumerate(names)]
    assert ptr["d"] < 262144 and ptr["s"] < 65536, "not enough storage"
    await hw(H_PTAB, ptab)
    await hw(H_PM, [(PZ + b, 0) for b in range(NBD)])
    await hw(H_LUT, [(i, lut[i] & 0xFF) for i in range(256)])
    hs = NBD // 2
    cs = []
    for t in range(T0, TMAX):
        for b in range(hs):
            v = [rope_cs(t, b * C + j, D) for j in range(C)]
            cs.append((t * hs + b, pk([c for c, _ in v], 16), pk([s_ for _, s_ in v], 16)))
    await hw(H_CS, [(a, c) for a, c, _ in cs])
    await hw(H_SN, [(a, s_) for a, _, s_ in cs])
    await hw(H_VM, [(vm["X"] + b, pk(x_in[b * C:(b + 1) * C], 16)) for b in range(NB)])
    # ---------------- program ----------------
    L0 = Ls[0]
    g = dict(C=C, NBD=NBD, H=H, HKV=HKV, HG=HG, DM=DM, D=D, F=F, vm=vm, PZ=PZ, GSH=L0["GSH"],
             sf=(0, 1, 1 + H, 1 + H + HKV, 2 + H + HKV, 3 + H + HKV),
             proj={p: (k, n, proj_s2(L0, p)) for p, k, n in (("Q", DM, H * D), ("K", DM, HKV * D), ("V", DM, HKV * D), ("O", H * D, DM),
                                                               ("G", DM, F), ("U", DM, F), ("D", F, DM))},
             norm=dict(kc=L0["kc"], epsk=L0["epsk"], sa=L0["sa"], sg=L0["sg"]),
             qkn=dict(kc=L0["kcd"], epsq=L0["epsq"], epsk=L0["epsk2"], sa=L0["nsa"], sgq=L0["nsgq"], sgk=L0["nsgk"]) if QKN else None)
    prog, ncmd, _ = assemble_dec(g, NL, PS, T0)
    async def pw(i, w):
        await apb_w(0x10, i); await apb_w(0x14, w & 0xFFFFFFFF); await apb_w(0x18, w >> 32)
    for i, w in enumerate(prog):
        await pw(i, w)
    dut._log.info(f"[program] {len(prog)} instructions ({ncmd} decode commands per layer), {NL} layers; weight beats per token {wbeats}, DRAM beats (weights+mult) {dram_beats}")

    async def rd_vmem(base, n):
        out = []
        nw = (C * 16 + 31) // 32
        for b in range(n):
            await apb_w(0x64, base + b)
            v = 0
            for i in range(nw):
                v |= (await apb_r(0xC0 + 4 * i)) << (32 * i)
            out += [s16(v, j) for j in range(C)]
        return out

    tot_bad = 0
    tok = []
    for k in range(NTOK):
        t = T0 + k
        await pw(0, dtok_word(t))
        await apb_w(0x00, 1 | 2)                 # start + interrupt enable
        n = 0
        while not int(dut.irq.value):            # wait for the completion interrupt
            await FallingEdge(dut.clk)
            n += 1
            assert n < 100 * (dram_beats + wbeats + 5000) * THR, f"token {k}: timeout"
        st = await apb_r(0x04)
        assert st & 4 == 0, "AXI write buffer overflow"
        cyc = await apb_r(0x08); busy = await apb_r(0x0C)
        await apb_w(0x00, 4)                     # clear the done flag (interrupt deasserted)
        tok.append((cyc, busy))
        x_ref, tr = ref[k]
        checks = [("x", await rd_vmem(vm["X"], NB), x_ref), ("o", await rd_vmem(vm["O"], NQ), tr["o"]),
                  ("hh", await rd_vmem(vm["HH"], NF), tr["hh"])]
        bad = []
        for nm, got, want in checks:
            nb_ = sum(1 for a, b in zip(got, want) if a != b) + abs(len(got) - len(want))
            if nb_:
                i0 = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), 0)
                bad.append(f"{nm} wrong {nb_} (first #{i0}: got {got[i0]} want {want[i0]})")
        if bad:
            dut._log.error(f"token {k} (t={t}): " + "; ".join(bad))
        else:
            dut._log.info(f"token {k} (t={t}): x after {NL} layers / last-layer o, hh all identical; {cyc} cycles, decode engine busy {busy}")
        tot_bad += len(bad)
    assert tot_bad == 0, f"{tot_bad} mismatches"
    cyc, busy = tok[-1]
    dut._log.info(f"[APB] {napb[0]} accesses in total")
    dut._log.info(f"TOP C={C} HG={HG} LAT={LAT} THR={THR} DM={DM} H={H} HKV={HKV} D={D} F={F} QKN={QKN} T0={T0} NL={NL}: "
                  f"{NTOK} tokens all bit-identical; cycles per token {[c for c, _ in tok]}; last token: decode engine busy {busy} "
                  f"(fetch/parameter-write overhead {cyc - busy}, {(cyc - busy) / cyc:.0%}), DRAM reads (weights+mult) {dram_beats} beats = {dram_beats * THR / cyc:.0%}")
