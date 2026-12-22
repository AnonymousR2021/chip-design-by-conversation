"""SRAM macro generator (ASAP7 7nm, TT 0.7V 25C): given word width W / depth D / write-mask granularity MW, generate Liberty (.lib) + LEF (.lef).
Same idea as OpenROAD's bsg_fakeram: the macro is just a black box with area / pin / timing / power models, used for placement and timing/power estimation.
Model parameters (all collected below; to be stated in the paper; can later be replaced by CACTI / OpenRAM results):
  bit cell 0.216 x 0.125 um (= 0.027 um^2, the order of an ASAP7 6T high-density cell)
  array: rows = D / cm, columns = W * cm, cm (column mux) chosen from 1/2/4/8 to make the array close to square
  periphery: row decoder 3.0 um wide, column periphery (sense amps / write drivers / IO) 4.0 um tall, 0.5 um border all around
  access time tcq = 60 + 0.12 * rows + 0.02 * columns + 15 * log2(D) ps;  setup 60 ps, hold 10 ps
  read energy / bit = 5 + 0.01 * rows fJ, plus column half-select (cm-1) * 0.002 * rows fJ/bit, decoder 2 * log2(D) fJ;  write = 1.2 x read
  leakage 25 pW / bit + periphery 2000 pW
Usage: python3 gen_sram.py output_dir W D MW [W D MW ...]   (each group generates <dir>/sram_<W>x<D>_m<MW>.lib / .lef)"""
import math
import os
import sys

BW, BH = 0.216, 0.125          # bit cell (um)
DEC_W, COL_H, MARG = 3.0, 4.0, 0.5
SITE_W, ROW_H = 0.054, 0.270   # ASAP7 site
PIN_PITCH, PIN_W = 0.072, 0.024


def name(W, D, MW):
    return f"sram_{W}x{D}_m{MW}"


def model(W, D, MW):
    best = None
    for cm in (1, 2, 4, 8):
        if D % cm or D // cm < 4:
            continue
        rows, cols = D // cm, W * cm
        aw, ah = cols * BW, rows * BH
        r = max(aw, ah) / max(1e-9, min(aw, ah))
        if best is None or r < best[0]:
            best = (r, cm, rows, cols, aw, ah)
    if best is None:
        best = (0, 1, D, W, W * BW, D * BH)
    _, cm, rows, cols, aw, ah = best
    npins = 2 * 16 + 2 * W + W // MW + 3
    w = aw + DEC_W + 2 * MARG
    h = max(ah + COL_H + 2 * MARG, (npins / 2 + 2) * PIN_PITCH)
    w = math.ceil(w / SITE_W) * SITE_W
    h = math.ceil(h / ROW_H) * ROW_H
    lg = math.log2(max(D, 2))
    tcq = 60 + 0.12 * rows + 0.02 * cols + 15 * lg
    ebit = 5 + 0.01 * rows + (cm - 1) * 0.002 * rows
    er = W * ebit + 2 * lg
    ew = 1.2 * er
    leak = 25 * W * D + 2000
    return dict(cm=cm, rows=rows, cols=cols, w=round(w, 3), h=round(h, 3), area=round(w * h, 3),
                tcq=round(tcq, 1), er=round(er, 2), ew=round(ew, 2), leak=round(leak, 1))


def ports(W, MW):
    # (name, direction, width)
    return [("clk", "input", 0), ("re", "input", 0), ("ra", "input", 16), ("rd", "output", W),
            ("we", "input", 0), ("wa", "input", 16), ("wd", "input", W), ("wm", "input", W // MW)]


def lib(W, D, MW, m):
    n = name(W, D, MW)
    widths = sorted({w for _, _, w in ports(W, MW) if w > 0})
    L = [f"library ({n}) {{",
         "  technology (cmos); delay_model : table_lookup; revision : 1.0;",
         '  time_unit : "1ps"; voltage_unit : "1V"; current_unit : "1mA"; pulling_resistance_unit : "1kohm";',
         '  leakage_power_unit : "1pW"; capacitive_load_unit (1, ff);',
         "  nom_process : 1; nom_temperature : 25; nom_voltage : 0.7;",
         "  operating_conditions (tt) { process : 1; temperature : 25; voltage : 0.7; }",
         "  default_operating_conditions : tt;",
         "  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50; output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;",
         "  slew_lower_threshold_pct_rise : 10; slew_lower_threshold_pct_fall : 10; slew_upper_threshold_pct_rise : 90; slew_upper_threshold_pct_fall : 90;",
         "  slew_derate_from_library : 1; default_max_transition : 320; default_fanout_load : 1; default_inout_pin_cap : 1; default_input_pin_cap : 1; default_output_pin_cap : 0;",
         "  default_cell_leakage_power : 0; default_leakage_power_density : 0;"]
    for w in widths:
        L.append(f"  type (b{w}) {{ base_type : array; data_type : bit; bit_width : {w}; bit_from : {w - 1}; bit_to : 0; downto : true; }}")
    L += [f"  cell ({n}) {{", f"    area : {m['area']};", "    interface_timing : true;", f"    cell_leakage_power : {m['leak']};",
          "    pin (clk) { direction : input; capacitance : 2.0; clock : true;",
          *[f"      internal_power () {{ when : \"{w}\"; rise_power (scalar) {{ values (\"{e:.2f}\"); }} fall_power (scalar) {{ values (\"0\"); }} }}"
            for w, e in (("re * !we", m['er']), ("!re * we", m['ew']), ("re * we", m['er'] + m['ew']), ("!re * !we", 0.05 * m['er']))],
          "    }"]

    def cons(indent):
        return [f"{indent}timing () {{ related_pin : \"clk\"; timing_type : setup_rising;",
                f"{indent}  rise_constraint (scalar) {{ values (\"60\"); }} fall_constraint (scalar) {{ values (\"60\"); }} }}",
                f"{indent}timing () {{ related_pin : \"clk\"; timing_type : hold_rising;",
                f"{indent}  rise_constraint (scalar) {{ values (\"10\"); }} fall_constraint (scalar) {{ values (\"10\"); }} }}"]
    for pn, d, w in ports(W, MW):
        if pn == "clk":
            continue
        head = f"    pin ({pn}) {{" if w == 0 else f"    bus ({pn}) {{ bus_type : b{w};"
        L.append(head + f" direction : {d};")
        if d == "input":
            L.append("      capacitance : 1.0;")
            L += cons("      ")
        else:
            L += ["      max_capacitance : 60;",
                  "      timing () { related_pin : \"clk\"; timing_type : rising_edge; timing_sense : non_unate;",
                  f"        cell_rise (scalar) {{ values (\"{m['tcq']}\"); }} cell_fall (scalar) {{ values (\"{m['tcq']}\"); }}",
                  "        rise_transition (scalar) { values (\"30\"); } fall_transition (scalar) { values (\"30\"); } }"]
        L.append("    }")
    L += ["  }", "}"]
    return "\n".join(L) + "\n"


def lef(W, D, MW, m):
    n = name(W, D, MW)
    pins = []
    for pn, d, w in ports(W, MW):
        if w == 0:
            pins.append((pn, d))
        else:
            pins += [(f"{pn}[{i}]", d) for i in range(w)]
    half = (len(pins) + 1) // 2
    L = ["VERSION 5.7 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', f"MACRO {n}", "  CLASS BLOCK ;", f"  FOREIGN {n} 0 0 ;",
         "  ORIGIN 0 0 ;", f"  SIZE {m['w']:.3f} BY {m['h']:.3f} ;", "  SYMMETRY X Y ;"]
    for k, (pn, d) in enumerate(pins):
        x0 = 0.0 if k < half else m['w'] - PIN_W
        y0 = 0.5 + (k % half) * PIN_PITCH
        L += [f"  PIN {pn}", f"    DIRECTION {'INPUT' if d == 'input' else 'OUTPUT'} ;", "    USE SIGNAL ;",
              "    PORT", "      LAYER M4 ;", f"        RECT {x0:.3f} {y0:.3f} {x0 + PIN_W:.3f} {y0 + PIN_W:.3f} ;", "    END", f"  END {pn}"]
    L += ["  OBS", "    LAYER M1 ;", f"      RECT 0 0 {m['w']:.3f} {m['h']:.3f} ;", "    LAYER M2 ;", f"      RECT 0 0 {m['w']:.3f} {m['h']:.3f} ;",
          "    LAYER M3 ;", f"      RECT 0 0 {m['w']:.3f} {m['h']:.3f} ;", "  END", f"END {n}", "END LIBRARY"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    a = list(map(int, sys.argv[2:]))
    for i in range(0, len(a), 3):
        W, D, MW = a[i:i + 3]
        m = model(W, D, MW)
        open(f"{out}/{name(W, D, MW)}.lib", "w").write(lib(W, D, MW, m))
        open(f"{out}/{name(W, D, MW)}.lef", "w").write(lef(W, D, MW, m))
        print(f"{name(W, D, MW)}: {m['w']} x {m['h']} um = {m['area']} um^2, column mux {m['cm']}, tcq {m['tcq']} ps, read {m['er']} fJ, write {m['ew']} fJ, leakage {m['leak'] / 1e6:.3f} uW")
