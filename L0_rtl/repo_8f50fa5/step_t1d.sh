#!/bin/bash
# T1d-1: prefill-side synthesis (ASAP7, 1 GHz target, clock gating on): MAC array gemm_top5 + nq / pj / mlp / kv_prep / attn_top, slice R = C = 8, S = 2.
#   Each module reports: frequency (after synthesis / after placement / after timing repair), area (standard cells + SRAM macros), clock-gating coverage (how many flip-flops are on gated clocks),
#   two power figures: placeholder toggle rate 0.1 (busy) / all data static (idle, only the clock running -> shows the gating effect).
#   Only syn/run_syn.py is changed (adds tasks, gating statistics, idle power) plus a new syn/sync_ram_macro.v; RTL untouched, simulation unaffected.
#   Also fixes the gating flow (G1 problem): flip-flops with both a synchronous reset and an enable used to be turned by dfflegalize into "no enable + mux", which clockgate cannot cover;
#   now rewritten in "enable first" form (enable = original enable | reset) and identical enables merged; local try on prefill's pj_top: gated 0 -> 211/585 flip-flops.
cd ~/chip3 || exit 1
[ "$(md5sum < syn/run_syn.py | cut -d' ' -f1)" = "034024405129881eb9d73ad45b9967b8" ] || { echo "syn/run_syn.py differs from my version, not overwriting"; tar czf "${DL:-$HOME/Downloads}/t1d_src_now.tgz" syn/run_syn.py syn/run_s7.sh; exit 1; }
mkdir -p bak_t1d && cp syn/run_syn.py bak_t1d/
cp t1d/syn/run_syn.py t1d/syn/sync_ram_macro.v syn/
export SYN_CG=1 SYN_OUTD=syn/out_t1d SYN_TLIM=3600
date
echo "== batch 1: gemm (MAC array) / nq / pj  (in parallel, about 20-60 minutes)"
./syn/run_s7.sh pf_gemm pf_nq pf_pj > /dev/null 2>&1; cp syn/s7_out.txt t1d_b1.txt
grep -a "SYN\[\|failed\|exceeded" t1d_b1.txt | cut -c1-900
date
echo "== batch 2: mlp / kv_prep / attn"
./syn/run_s7.sh pf_mlp pf_kv pf_attn > /dev/null 2>&1; cp syn/s7_out.txt t1d_b2.txt
grep -a "SYN\[\|failed\|exceeded" t1d_b2.txt | cut -c1-900
date
python3 - <<'PY' | tee t1d_summary.txt
import re, glob, os
print("== T1d summary (ASAP7, slice R=C=8, S=2)")
rows = []
for f in ("t1d_b1.txt", "t1d_b2.txt"):
    for l in open(f, errors="ignore"):
        m = re.match(r".*SYN\[asap7\] (\S+) \(.*?\): area (\d+) um\^2; (.*)", l)
        if m: rows.append((m.group(1), int(m.group(2)), m.group(3)))
for nm, a, rest in rows:
    f = re.findall(r"after timing repair (\d+) MHz", rest) or re.findall(r"after placement (\d+) MHz", rest) or re.findall(r"after synthesis (\d+) MHz", rest)
    sr = re.search(r"SRAM macros (\d+) .*? total (\d+) um\^2", rest)
    cg = re.search(r"of which (\d+) \((\d+)%\)", rest); ff = re.search(r"flip-flops (\d+)", rest)
    pb = re.search(r"power \(placeholder toggle rate 0.1\) .*?Total ([\d.]+) mW", rest); pi = re.search(r"idle power .*?Total ([\d.]+) mW", rest)
    bits = 0
    mf = f"syn/out_t1d/{nm}/macros.txt"
    if os.path.exists(mf):
        for l in open(mf):
            w, d, m_, c = map(int, l.split()); bits += w * d * c
    print(f"{nm:8s} freq {f[-1] if f else '?':>5s} MHz | standard cells {a:>7d} um2 + SRAM {int(sr.group(2)) if sr else 0:>7d} um2 ({sr.group(1) if sr else 0} blocks, {bits/8/1024:.0f} KB)"
          f" | flip-flops {ff.group(1) if ff else '?'} gated {cg.group(2) if cg else '?'}% | power busy(0.1) {pb.group(1) if pb else '?'} / idle {pi.group(1) if pi else '?'} mW"
          + (f" | if these bits were stored in flip-flops: >= {bits*0.2916/1e6:.2f} mm2 (flip-flops alone)" if bits else ""))
if len(rows) < 6: print(f"only {len(rows)}/6 modules have results, see t1d_b1.txt / t1d_b2.txt")
PY
n=$(grep -c "MHz |" t1d_summary.txt)
if [ "$n" -ge 1 ]; then
  git add syn/run_syn.py syn/sync_ram_macro.v step_t1d.sh t1d_summary.txt && git commit -qm "T1d-1: prefill-side synthesis (ASAP7, gating), frequency/area/gating coverage/idle power" && git log --oneline | head -1
else echo "no results, not committing, restoring run_syn.py"; cp bak_t1d/run_syn.py syn/; fi
