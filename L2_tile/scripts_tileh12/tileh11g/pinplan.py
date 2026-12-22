#!/usr/bin/env python3
# pinplan.py: evaluate tile pin arrangements (distances only, not part of the flow, tens of seconds). Python 3.9 + numpy.
#   Usage: python3 pinplan.py <gemm_top5.lef> [MX MY]       (default MX 50, MY 70 = tilev10f)
#   Same model as cp10.tcl: channel center lines form a ring (x = hard-block left edge / 2 and (hard-block right edge + width) / 2, same for y); distance between two points = the shorter way around the ring;
#     ports / pins are first projected to the nearest edge of the ring. Chain registers go where "the max distance to all related points (+ hard-block input bias)" is minimal.
#   Three chains (bit order / which hard-block pins they connect to, per tbv8/npu_tile.v):
#     downstream dn: u_dq (left port) -> [u_dm] (-> u_dm2) -> dn_out (right port, same y). REP 1: distance / 2; REP 2: distance / 3.
#     local:    u_dql (left port dn_in) -> (u_dlm) -> u_dl (cloned per hard-block edge, one per edge) -> hard-block input pins (+ bias).
#     upstream up: up_in (right port) and hard-block output pins -> uq -> u_um (-> u_um2) -> up_out (left port, same y).
#   Prints for each arrangement: longest / median "register to register" segment of each chain (um), longest segment to hard-block inputs, and the number of bits > 600 / > 700 um.
#   Calibration: arrangement A (the current uniform fill) + REP 1 should be close to the tilev10f log: u_dm 832, uq 1062, u_dl 1080 (582 to hard-block input), bias 500.
import re, sys, math
import numpy as np

lef = sys.argv[1]
MX = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
MYS = sys.argv[3] if len(sys.argv) > 3 else '70'          # "70" = 70 at top and bottom; "90/50" = bottom 90 / top 50
MYB, MYT = (float(v) for v in MYS.split('/')) if '/' in MYS else (float(MYS), float(MYS))
MY = MYB
SX, SY, E = 0.054, 0.27, 4.0
NDN, NUP = 1292, 535

# ---------- hard-block pins (LEF, relative to the hard-block bottom-left corner)
t = open(lef).read()
BW_, BH_ = map(float, re.search(r'SIZE\s+([\d.]+)\s+BY\s+([\d.]+)', t).groups())
PIN = {}
for m in re.finditer(r'PIN\s+(\S+)(.*?)END\s+\1\s', t, re.S):
    nm, body = m.group(1), m.group(2)
    u = re.search(r'USE\s+(\w+)', body)
    if u and u.group(1) in ('POWER', 'GROUND'):
        continue
    r = re.search(r'RECT\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)', body)
    if r:
        x1, y1, x2, y2 = map(float, r.groups())
        PIN[nm] = ((x1 + x2) / 2, (y1 + y2) / 2)

# ---------- tile geometry (same as tile_pins.py)
W = math.ceil((BW_ + 2 * MX) / SY) * SY; H = math.ceil((BH_ + MYB + MYT) / SY) * SY
x0 = round(round(MX / SX) * SX, 3); y0 = round(round(MYB / SY) * SY, 3)
mx0, my0, mx1, my1 = x0, y0, x0 + BW_, y0 + BH_
XL, XR, YB, YT = mx0 / 2, (mx1 + W) / 2, my0 / 2, (my1 + H) / 2
RW, RH = XR - XL, YT - YB; RP = 2 * (RW + RH)

def ring_s(x, y):
    x = min(max(x, XL), XR); y = min(max(y, YB), YT)
    dB, dT, dL, dR = y - YB, YT - y, x - XL, XR - x
    m = min(dB, dT, dL, dR)
    if m == dB: return x - XL
    if m == dR: return RW + y - YB
    if m == dT: return RW + RH + XR - x
    return 2 * RW + RH + YT - y

def rd(a, b):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % RP
    return np.minimum(d, RP - d)

def hb_s(nm):
    px, py = PIN[nm]
    return ring_s(x0 + px, y0 + py)

def hb_edge(nm):
    px, py = PIN[nm]
    return min((px, 'L'), (BW_ - px, 'R'), (py, 'B'), (BH_ - py, 'T'))[1]

STEP = 5.0
S = np.arange(0, RP, STEP)                  # candidate points on the ring
RDM = rd(S[:, None], S[None, :])            # pairwise distances of candidate points

# ---------- bit -> hard-block pins
# downstream fields (MSB first): rst we blk8 sel4 addr32 aux16 wide data512 st oraddr16 oblk8 cfg158 mask16 owb4 cr rv rd512
DNF = [('rst', 1), ('we', 1), ('blk', 8), ('sel', 4), ('addr', 32), ('aux', 16), ('wide', 1), ('data', 512), ('st', 1),
       ('oraddr', 16), ('oblk', 8), ('cfg', 158), ('mask', 16), ('owb', 4), ('cr', 1), ('rv', 1), ('rd', 512)]
CFGF = [('cfg_ks', 16), ('cfg_mb', 16), ('cfg_nb', 16), ('cfg_nblk', 16), ('cfg_shift1', 5), ('cfg_out8', 1), ('cfg_int8', 1),
        ('cfg_wsrc', 1), ('cfg_wbase', 32), ('cfg_mbase', 16), ('cfg_rsrow', 1), ('cfg_gelu', 1), ('cfg_res', 1), ('cfg_acc', 2),
        ('cfg_rsoff', 16), ('cfg_abase', 16), ('cfg_p14', 1)]
def pn(bus, j, w):
    return f'{bus}[{j}]' if w > 1 else bus
def local_pins(f, j):
    if f == 'rst': return ['rst']
    if f == 'addr':
        L = [f'd_waddr[{j}]', f's_waddr[{j}]']
        if j < 16: L += [f'{b}[{j}]' for b in ('aw_addr', 'a_waddr', 'r_waddr', 'rs_waddr', 's2_waddr', 'm_waddr')]
        return L
    if f == 'aux': return [f'aw_row[{j}]', f'a_wsel[{j}]']
    if f == 'wide': return ['aw_wide']
    if f == 'data':
        L = [f'd_wdata[{j}]', f's_wdata[{j}]']
        if j < 256: L += [f'r_wdata[{j}]', f'm_wdata[{j}]']
        if j < 128: L += [f'aw_data[{j}]', f'aw_wdw[{j}]']
        if j < 16: L += [f'rs_wdata[{j}]']
        if j < 8: L += [f'a_wdata[{j}]']
        if j < 5: L += [f's2_wdata[{j}]']
        return L
    if f == 'oraddr': return [f'o_raddr[{j}]']
    if f == 'cfg':
        k = 158 - 1 - j                     # j: counted from the LSB within the field; convert to counting from the MSB
        for nm, w in CFGF:
            if k < w: return [pn(nm, w - 1 - k, w)]
            k -= w
    if f == 'rv': return ['ms_rv']
    if f == 'rd': return [f'ms_rd[{j}]']
    return []                               # we / blk / sel / st / mask / owb / cr: decode / select / credits, not into u_dl
DNBITS = []                                 # index = bit number (LSB = 0)
for f, w in reversed(DNF):
    for j in range(w):
        DNBITS.append((f, j, [p for p in local_pins(f, j) if p in PIN]))
assert len(DNBITS) == NDN
# upstream fields (MSB first): ro256 owe owa20 owd256 busy done
UPF = [('o_rdata', 256), ('ow_we', 1), ('ow_wa', 20), ('ow_wd', 256), ('busy', 1), ('done', 1)]
UPBITS = []
for f, w in reversed(UPF):
    for j in range(w):
        UPBITS.append(pn(f, j, w))
assert len(UPBITS) == NUP and all(p in PIN for p in UPBITS)

# ---------- cost of each bit
def pin_vec(ss, bias):                       # for each candidate point on the ring: max distance to this pin group + bias
    return rd(S[:, None], np.array(ss)[None, :]).max(axis=1) + bias

ARCS = None                                  # when not None, each cost function appends the arcs (a, b) it walks
def arc(a, b):
    if ARCS is not None: ARCS.append((float(a), float(b)))
def local_cost(y, pins, rep, bias):
    # returns (longest register-to-register segment, longest segment to hard-block inputs, cost incl. bias); None for bits without pins
    if not pins: return None
    sq = ring_s(XL, y)
    G = {}
    for p in pins: G.setdefault(hb_edge(p), []).append(hb_s(p))
    dq = rd(S, sq)
    if rep <= 1:
        regseg = 0.0; pinseg = 0.0; cost = 0.0
        for ss in G.values():                # one u_dl copy per edge (cloned), each takes its own middle
            v = np.maximum(dq, pin_vec(ss, bias)); c = int(np.argmin(v))
            regseg = max(regseg, dq[c]); pinseg = max(pinseg, float(rd(S[c], np.array(ss)).max())); cost = max(cost, v[c])
            arc(sq, S[c]); [arc(S[c], q) for q in ss]
        return regseg, pinseg, cost
    # rep 2: u_dql -> u_dlm (m) -> one u_dl per edge (c_g) -> pins
    per = []                                 # per edge: for each m, min_c max(rd(m, c), pin_vec(c))  (m x c matrix)
    for ss in G.values():
        pv = pin_vec(ss, bias)
        M = np.maximum(RDM, pv[None, :])
        per.append((ss, M.min(axis=1), M.argmin(axis=1)))
    tot = dq.copy()
    for ss, v, _ in per: tot = np.maximum(tot, v)
    m = int(np.argmin(tot))
    regseg = dq[m]; pinseg = 0.0; arc(sq, S[m])
    for ss, v, am in per:
        c = am[m]; regseg = max(regseg, RDM[m, c]); pinseg = max(pinseg, float(rd(S[c], np.array(ss)).max()))
        arc(S[m], S[c]); [arc(S[c], q) for q in ss]
    return regseg, pinseg, tot[m]

def up_cost(y, pin, rep):
    si, so, sp = ring_s(XR, y), ring_s(XL, y), hb_s(pin)
    a, b, c = rd(S, si), rd(S, sp), rd(S, so)
    v = np.maximum(np.maximum(a, b), c if rep <= 1 else c / 2); q = S[int(np.argmin(v))]
    arc(si, q); arc(sp, q); arc(q, so)
    return float(v.min())

def dn_cost(y, rep):
    a, b = ring_s(XL, y), ring_s(XR, y); arc(a, b)
    return float(rd(a, b)) / (2 if rep <= 1 else 3)

# ---------- arrangements
def uniform(n):
    p = (H - 2 * E) / n
    return [E + p * (k + 0.5) for k in range(n)]
def band(n, pitch, bottom=True):
    ys = [E + pitch * (k + 0.5) for k in range(n)]
    return ys if bottom else [H - y for y in ys]

def smart(n, slots, costfn):
    # each bit sorted by "which slot is cheapest" and then takes slots in order (greedy): first compute each bit's cost at every slot (slots sorted by y),
    # sort by the position of the best slot and hand out slots in order (keeps relative order -> each bit as close as possible to its preferred position)
    slots = sorted(slots)
    pref = []
    for k in range(n):
        cs = [costfn(k, y) for y in slots[::max(1, len(slots) // 40)]]
        pref.append((int(np.argmin(cs)), k))
    pref.sort()
    out = [0.0] * n
    for i, (_, k) in enumerate(pref): out[k] = slots[i]
    return out

def load(arcs):
    nb = int(math.ceil(RP / STEP)); L = np.zeros(nb + 1)
    for a, b in arcs:
        a %= RP; b %= RP
        if a > b: a, b = b, a
        if b - a > RP / 2: a, b = b, a + RP          # take the shorter way (across s = 0)
        i, j = int(a / STEP), int(b / STEP)
        if j < nb: L[i] += 1; L[j] -= 1
        else: L[i] += 1; L[nb] -= 1; L[0] += 1; L[j - nb] -= 1
    L = np.cumsum(L)[:nb]
    sb = np.arange(nb) * STEP
    side = np.where(sb < RW, 0, np.where(sb < RW + RH, 1, np.where(sb < 2 * RW + RH, 2, 3)))
    return [int(L[side == k].max()) for k in range(4)]
def evaluate(name, yd, yu, rep, bias):
    global ARCS
    ARCS = []
    dn = np.array([dn_cost(y, rep) for y in yd])
    lr, lp = [], []
    for k, (f, j, pins) in enumerate(DNBITS):
        r = local_cost(yd[k], pins, rep, bias)
        if r: lr.append(r[0]); lp.append(r[1])
    lr, lp = np.array(lr), np.array(lp)
    up = np.array([up_cost(yu[k], UPBITS[k], rep) for k in range(NUP)])
    ld = load(ARCS); ARCS = None
    def s(v): return f"{v.max():6.0f} / {np.median(v):5.0f}  >600 {int((v > 600).sum()):4d}  >700 {int((v > 700).sum()):4d}"
    print(f"  {name:34s} REP {rep}  bias {bias:3.0f}")
    print(f"      downstream register segment max / median  {s(dn)}")
    print(f"      local register segment max / median  {s(lr)}   to hard-block input max {lp.max():5.0f}")
    print(f"      upstream segment       max / median  {s(up)}")
    print(f"      wires through the most crowded point of each channel (estimate)  bottom {ld[0]}  right {ld[1]}  top {ld[2]}  left {ld[3]}")
    return max(dn.max(), lr.max(), up.max())

if __name__ == '__main__':
    print(f"tile {W:.2f} x {H:.2f}, hard block {BW_} at ({x0}, {y0}); ring x {XL:.3f} / {XR:.3f}, y {YB:.3f} / {YT:.3f}, perimeter {RP:.1f} um")
    nloc = sum(1 for b in DNBITS if b[2])
    print(f"downstream {NDN} bits ({nloc} of them go into the local u_dl and connect to hard-block inputs), upstream {NUP} bits")
    A_d, A_u = uniform(NDN), uniform(NUP)
    print("== calibration: arrangement A (current: uniform fill on the left and right edges) + REP 1, bias 500 -- should be close to the tilev10f log u_dm 832 / uq 1062 / u_dl 1080 (582 to pin)")
    evaluate("A uniform fill", A_d, A_u, 1, 500)
    PD, PU = 0.192, 0.256                    # pin pitch: 4 M4 tracks, 4 M6 tracks
    B_d, B_u = band(NDN, PD, True), band(NUP, PU, False)
    print(f"== arrangement B: dn packed in the lower part of the left/right edges (pitch {PD}, spans {NDN * PD:.0f} um), up packed in the upper part (pitch {PU}, spans {NUP * PU:.0f} um), bits in order")
    # arrangement C: same bands, each bit picks its position by its own cost (greedy)
    for rep, bias in ((1, 500), (2, 300)):
        print(f"-------- REP {rep}")
        evaluate("A uniform fill", A_d, A_u, rep, bias)
        evaluate("B dn lower / up upper (bit order)", B_d, B_u, rep, bias)
        # costs used for ordering are always computed with REP 1 (REP 2's local cost needs the m x c matrix, too slow); used only for ordering, evaluation still uses the real REP
        def dfn(k, y, bias=bias):
            r = local_cost(y, DNBITS[k][2], 1, bias)
            return max(dn_cost(y, 1), r[2] if r else 0)
        def ufn(k, y): return up_cost(y, UPBITS[k], 1)
        C_d = smart(NDN, B_d, dfn); C_u = smart(NUP, B_u, ufn)
        evaluate("C dn lower / up upper (by cost)", C_d, C_u, rep, bias)
        D_d = smart(NDN, A_d, dfn); D_u = smart(NUP, A_u, ufn)
        evaluate("D uniform fill (by cost)", D_d, D_u, rep, bias)
