# B0: generates test_b0.py from test_pd.py: classifies every prefill cycle (matrix computing / matrix waiting for weights / each vector phase / other), prints one B0 line at the end of prefill
import sys
s = open("test_pd.py").read()
a1 = "    cocotb.start_soon(mon())\n"; a2 = "    per = M * DB\n"
if s.count(a1) != 1 or s.count(a2) != 1: sys.exit("test_pd.py does not have the structure I expected, test_b0.py not generated")
mon = '''    b0 = {}; b0_stop = [False]
    def _b0v(h):
        try:
            v = h.value; return int(v) if v.is_resolvable else 0
        except Exception:
            return 0
    try:
        b0_ww = dut.gem.wait_w
    except Exception:
        b0_ww = None
    b0_sig = [(getattr(dut, n), k) for n, k in (("nq_busy", "nq"), ("at_busy", "attn"), ("pj_busy", "pj"), ("ml_busy", "mlp"))]
    b0_gb = dut.gem_busy
    async def mon_b0():
        while not b0_stop[0]:
            await FallingEdge(dut.clk)
            if _b0v(b0_gb):
                k = "G_wait" if (b0_ww is not None and _b0v(b0_ww)) else "G_run"
            else:
                k = "other"
                for h, nm in b0_sig:
                    if _b0v(h): k = "V_" + nm; break
            b0[k] = b0.get(k, 0) + 1
    cocotb.start_soon(mon_b0())
'''
rep = '''    b0_stop[0] = True
    _t = sum(b0.values()) or 1
    dut._log.info(f"B0 R={R} C={C} M={M} DM={DM} H={H} D={D} F={F} NL={NL} total={_t} " + " ".join(f"{k}={v}" for k, v in sorted(b0.items())))
'''
s = s.replace(a1, a1 + mon).replace(a2, rep + a2)
open("test_b0.py", "w").write(s); print("test_b0.py generated")
