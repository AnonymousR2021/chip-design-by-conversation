#!/usr/bin/env python3
# lecg.py  (read-only on inputs; writes only to the given output path)
#   netdiff N0 N22      : structural proof that N22 = N0 + tied-on ICGs (ICGU step of r22)
#   merge   SYNTH FINAL OUT : find ICGs in FINAL not in SYNTH, match each to an original twin
#                         (same cell, CLK/ENA/SE from the same source through non-inverting buffers),
#                         rewire the clone's GCLK net to the twin's, drop the clone, write OUT.
import sys, re, collections
KW = {"module", "input", "output", "inout", "wire", "reg", "assign", "endmodule", "supply0", "supply1"}
HEAD = re.compile(r'^\s*(?:endmodule\s*)?([A-Za-z_][\w$]*)\s+(\\\S+|[A-Za-z_][\w$]*(?:\[\d+\])?)\s*\((.*)\)\s*$', re.S)
PIN = re.compile(r'\.(\w+)\s*\(')

def pins_of(body):
    out = {}; i = 0; n = len(body)
    while True:
        m = PIN.search(body, i)
        if not m: break
        j = m.end(); d = 1; k = j
        while k < n and d:
            c = body[k]
            if c == '\\':
                while k < n and not body[k].isspace(): k += 1
                continue
            if c == '(': d += 1
            elif c == ')': d -= 1
            k += 1
        out[m.group(1)] = body[j:k-1].strip()
        i = k
    return out

def parse(path):
    txt = open(path, encoding='latin-1').read()
    stmts = txt.split(';')
    inst = {}; assigns = []; bad = 0; mods = 0
    for idx, s in enumerate(stmts):
        t = re.sub(r'//[^\n]*', '', s).strip()   # v2: drop line comments, keep the statement after them
        if not t: continue
        w = t.split(None, 1)[0]
        if w == 'endmodule' and len(t.split()) > 1:
            t = t.split(None, 1)[1].strip(); w = t.split(None, 1)[0]
        if w == 'module': mods += 1; continue
        if w in KW:
            if w == 'assign': assigns.append(t[6:].strip())
            continue
        if w.startswith('//') or w.startswith('/*') or w.startswith('`'): continue
        m = HEAD.match(t)
        if not m: bad += 1; continue
        cell, name, body = m.group(1), m.group(2).strip(), m.group(3)
        inst[name] = (cell, pins_of(body), idx)
    return inst, assigns, stmts, bad, mods

def is_icg(c): return c.startswith('ICG')
def is_tie(c): return c.startswith('TIE')
def is_buf(c): return c.startswith('BUF') or c.startswith('HB')

class UF:
    def __init__(s): s.p = {}
    def f(s, x):
        p = s.p
        while p.get(x, x) != x:
            p[x] = p.get(p[x], p[x]); x = p[x]
        return x
    def u(s, a, b): s.p[s.f(a)] = s.f(b)

def aliases(assigns):
    uf = UF()
    for a in assigns:
        if '=' in a:
            l, r = a.split('=', 1); uf.u(l.strip(), r.strip())
    return uf

def netdiff(p0, p1):
    i0, a0, _, b0, m0 = parse(p0); i1, a1, _, b1, m1 = parse(p1)
    print(f"ND parsed: N0 inst {len(i0)} assign {len(a0)} unparsed {b0} modules {m0}; N22 inst {len(i1)} assign {len(a1)} unparsed {b1} modules {m1}")
    rem = [n for n in i0 if n not in i1]; add = [n for n in i1 if n not in i0]
    chg = [n for n in i0 if n in i1 and i0[n][:2] != i1[n][:2]]
    ac = collections.Counter(i1[n][0] for n in add)
    print(f"ND removed {len(rem)}  added {len(add)} {dict(ac)}  changed {len(chg)}")
    sa0, sa1 = set(a0), set(a1)
    print(f"ND assigns only-in-N0 {len(sa0 - sa1)}  only-in-N22 {len(sa1 - sa0)}")
    for x in list(sa1 - sa0)[:5]: print("   +assign", x[:150])
    uf = aliases(a1)
    gclk = {}; tieo = {}
    for n in add:
        c, p, _ = i1[n]
        if is_icg(c): gclk[uf.f(p.get('GCLK', ''))] = n
        elif is_tie(c):
            for k, v in p.items(): tieo[uf.f(v)] = c
    ok = (len(rem) == 0 and b0 == 0 and b1 == 0)
    if any(not (is_icg(i1[n][0]) or is_tie(i1[n][0])) for n in add): ok = False; print("ND FAIL: added cell that is not ICG/TIE")
    errs = collections.Counter(); used = collections.Counter()
    for n in chg:
        c0, q0, _ = i0[n]; c1, q1, _ = i1[n]
        if c0 != c1 or set(q0) != set(q1): errs['cell/pinset changed'] += 1; continue
        dp = [k for k in q0 if q0[k] != q1[k]]
        if dp != ['CLK']: errs['pins other than CLK changed'] += 1; continue
        g = gclk.get(uf.f(q1['CLK']))
        if g is None: errs['new CLK not driven by added ICG'] += 1; continue
        gc, gp, _ = i1[g]
        if uf.f(gp.get('CLK', '')) != uf.f(q0['CLK']) and uf.f(gp.get('CLK', '')) != uf.f(uf.f(q0['CLK'])): errs['ICG CLK != old CLK'] += 1; continue
        if tieo.get(uf.f(gp.get('ENA', ''))) is None or not tieo[uf.f(gp['ENA'])].startswith('TIEHI'): errs['ENA not TIEHI'] += 1; continue
        if 'SE' in gp and (tieo.get(uf.f(gp['SE'])) is None or not tieo[uf.f(gp['SE'])].startswith('TIELO')): errs['SE not TIELO'] += 1; continue
        used[g] += 1
    print(f"ND changed instances checked {len(chg)}; ok {sum(used.values())}; errors {dict(errs)}; ICGs used {len(used)} of {len(gclk)}")
    if errs or len(used) != len(gclk): ok = False
    print("ND VERDICT", "PASS: N22 = N0 + tied-on ICGs (ENA=TIEHI, SE=TIELO), only flop CLK pins rewired" if ok else "FAIL")

def merge(ps, pf, out):
    i0, _, _, b0, _ = parse(ps)
    i1, a1, stmts, b1, m1 = parse(pf)
    print(f"MG parsed: synth inst {len(i0)} unparsed {b0}; final inst {len(i1)} unparsed {b1} modules {m1}")
    seq0 = {n for n, v in i0.items() if 'DFF' in v[0] or is_icg(v[0]) or 'FAKE' in v[0]}
    seq1 = {n for n, v in i1.items() if 'DFF' in v[0] or is_icg(v[0]) or 'FAKE' in v[0]}
    print(f"MG sequential: synth {len(seq0)} final {len(seq1)}; only-in-synth {len(seq0 - seq1)}; only-in-final {len(seq1 - seq0)}")
    oc = collections.Counter(i1[n][0] for n in seq1 - seq0); print("MG only-in-final sequential cells:", dict(oc))
    uf = aliases(a1)
    drv = {}
    for n, (c, p, _) in i1.items():
        if is_buf(c) and 'Y' in p: drv[uf.f(p['Y'])] = p.get('A', '')
    def root(x):
        x = uf.f(x); seen = 0
        while x in drv and seen < 200: x = uf.f(drv[x]); seen += 1
        return x
    clones = [n for n in seq1 - seq0 if is_icg(i1[n][0])]
    others = [n for n in seq1 - seq0 if not is_icg(i1[n][0])]
    if others: print(f"MG STOP: {len(others)} non-ICG sequential cells only in final, e.g. {others[:5]}"); sys.exit(2)
    if seq0 - seq1: print(f"MG STOP: sequential cells missing in final, e.g. {list(seq0 - seq1)[:5]}"); sys.exit(2)
    key = {}
    for n in seq0 & seq1:
        c, p, _ = i1[n]
        if is_icg(c): key.setdefault((c, root(p.get('CLK', '')), root(p.get('ENA', '')), root(p.get('SE', ''))), []).append(n)
    remap = {}; bad = 0
    for n in clones:
        c, p, _ = i1[n]
        k = (c, root(p.get('CLK', '')), root(p.get('ENA', '')), root(p.get('SE', '')))
        tw = key.get(k, [])
        print(f"   clone {n} {c}  CLK<-{k[1][:40]} ENA<-{k[2][:40]} SE<-{k[3][:30]}  twins {tw[:3]}")
        if len(tw) != 1: bad += 1; continue
        remap[p['GCLK']] = i1[tw[0]][1]['GCLK']
    print(f"MG clones {len(clones)}; uniquely matched {len(remap)}; unmatched/ambiguous {bad}")
    if bad: print("MG STOP: not all clones have a unique twin"); sys.exit(2)
    nm = collections.Counter(i1[n][0] for n in i1 if re.search(r'clone|split', n, re.I))
    print("MG names with clone/split by cell (comb, informational):", dict(nm.most_common(8)))
    drop = {i1[n][2] for n in clones}; nre = 0
    def fix(x):
        return remap.get(x, x)
    with open(out, 'w', encoding='latin-1') as f:
        byidx = {v[2]: (n, v) for n, v in i1.items()}
        for idx, s in enumerate(stmts):
            if idx in drop: continue
            if idx in byidx:
                n, (c, p, _) = byidx[idx]
                if any(v in remap for v in p.values()):
                    nre += 1
                    pre = s[:len(s) - len(s.lstrip())]
                    nn = n + ' ' if n.startswith('\\') else n
                    s = pre + f"{c} {nn} (" + ",\n    ".join(f".{k}({fix(v)}{' ' if fix(v).startswith(chr(92)) else ''})" for k, v in p.items()) + ")"
            elif s.strip().startswith('assign'):
                l, _, r = s.partition('=')
                if r.strip() in remap: nre += 1; s = l + '= ' + remap[r.strip()] + (' ' if remap[r.strip()].startswith('\\') else '')
            f.write(s)
            if idx != len(stmts) - 1: f.write(';')
    print(f"MG wrote {out}: dropped {len(drop)} clone ICGs, rewired {nre} statements")
    print("MG OK")

if __name__ == '__main__':
    if sys.argv[1] == 'netdiff': netdiff(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'merge': merge(sys.argv[2], sys.argv[3], sys.argv[4])
