"""Whole-chip estimate v1: speed (token/s, ms) and energy (J), compared with Jetson AGX Thor.
Inputs: spec draft v0.2 (workload bytes/MAC, Pi0.5 latency model), ASAP7 measurements (PE 0.29 mW@1GHz at full load, decode engine W5 power), dec_core simulation (91% bandwidth utilization).
"""
BW = 273e9                       # B/s, same 256-bit LPDDR5X as Thor
E_PE = 0.29e-12                  # J/MAC, ASAP7 measured PE (incl. flip-flops + clock, full load)
OVH_DEC = 6.0                    # vector/attention/SRAM multiple relative to gemv during decode (W5: total 52 mW / gemv 8.5 mW)
P_STATIC = {"gated": 2.0, "ungated": 68.0}   # W; ungated = ~90% of 76 W for 262K PE at full load (flip-flops + clock)
E_BIT = {"low": 3e-12, "mid": 4e-12, "high": 6e-12}       # DRAM J/bit (incl. IO), assumption, to be verified

llm = {  # name: (DRAM bytes read per token, GMAC, Thor measured token/s)
    "Qwen3-8B INT4": (4.05e9, 8.2, 46.4),
    "Qwen3-30B-A3B INT4": (1.67e9, 3.8, 76.7),
}
THOR_P_LLM = (40.0, 75.0)        # W, whole-module power of Thor running LLM generation, not verified (bandwidth bound, below full load)

print("== LLM generation (batch 1, context 2K)")
for nm, (B, gmac, thor_tps) in llm.items():
    for util in (0.80, 0.91):
        t = B / (BW * util)
        for g, ps in P_STATIC.items():
            e = {k: B * 8 * eb + gmac * 1e9 * E_PE * OVH_DEC + ps * t for k, eb in E_BIT.items()}
            print(f"{nm:<20} utilization {util:.0%}: {1 / t:6.1f} tok/s ({1 / t / thor_tps:4.2f}x Thor) | {g}: "
                  f"{e['mid'] * 1e3:6.0f} mJ/token (range {e['low'] * 1e3:.0f}-{e['high'] * 1e3:.0f}) -> {1 / e['mid']:5.2f} tok/J")
        if util == 0.91:
            dram = B * 8 * E_BIT['mid']; chip = gmac * 1e9 * E_PE * OVH_DEC; st = P_STATIC['gated'] * t
            print(f"   breakdown (gated, mid): DRAM {dram * 1e3:.0f} mJ, on-chip compute {chip * 1e3:.0f} mJ, static {st * 1e3:.0f} mJ")
    lo, hi = THOR_P_LLM
    print(f"{'Thor':<20} {thor_tps:.1f} tok/s, at {lo:.0f}-{hi:.0f} W -> {lo / thor_tps * 1e3:.0f}-{hi / thor_tps * 1e3:.0f} mJ/token "
          f"({thor_tps / hi:.2f}-{thor_tps / lo:.2f} tok/J)\n")

print("== Pi0.5 one inference (3 cameras, prompt 200, 50 action tokens, 10 denoising steps)")
GMAC = 2511
for lab, ms, B in (("D 262K MAC", 23e-3, 3.10e9), ("D + experts resident in SRAM", 18e-3, 1.70e9)):
    for g, ps in P_STATIC.items():
        e = {k: GMAC * 1e9 * E_PE + B * 8 * eb + ps * ms for k, eb in E_BIT.items()}
        print(f"{lab:<18} {ms * 1e3:.0f} ms | {g}: {e['mid']:.2f} J (range {e['low']:.2f}-{e['high']:.2f})")
    print(f"   breakdown (gated, mid): array {GMAC * 1e9 * E_PE:.2f} J, DRAM {B * 8 * 4e-12:.2f} J, static {2 * ms:.3f} J")
print("Thor (2 cameras, action length 10, lighter workload): 49 ms; 75-130 W -> %.1f-%.1f J; FlashRT 20.33 ms (not verified)" % (75 * .049, 130 * .049))

print("\n== rough area estimate (ASAP7 7nm predictive process)")
pe = 262144 * 87e-6
for mb in (16, 32):
    sram = mb / 1024 * 350
    print(f"PE array {pe:.1f} mm^2 + SRAM {mb} MB {sram:.1f} mm^2 + decode engine/vector/control ~5 mm^2 + LPDDR5X PHY ~15 mm^2 (assumed) = {pe + sram + 20:.0f} mm^2")
