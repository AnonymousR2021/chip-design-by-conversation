"""Makes the gemm_top5 instances in nq_top / attn_top / pj_top / mlp_top "externalizable":
   parameter EXT_GEMM=0 (default): behavior exactly as before (internal instance); =1: the GEMM bus (gm_* outputs, gx_* inputs) is provided by an external shared GEMM core."""
import re, sys

# gemm input ports -> width expressions; output ports: busy done stall_cnt o_rdata
IN_W = {
 "cfg_ks": "16", "cfg_mb": "16", "cfg_nb": "16", "cfg_nblk": "16", "cfg_shift1": "5", "cfg_out8": "1", "cfg_int8": "1",
 "cfg_wsrc": "1", "cfg_wbase": "32", "cfg_mbase": "16", "cfg_rsrow": "1", "aw_we": "1", "aw_row": "16", "aw_addr": "16",
 "aw_data": "C*8", "cfg_gelu": "1", "cfg_res": "1", "start": "1", "a_we": "1", "a_wsel": "16", "a_waddr": "16", "a_wdata": "8",
 "d_we": "1", "d_waddr": "32", "d_wdata": "S*C*4", "r_we": "1", "r_waddr": "16", "r_wdata": "C*16", "rs_we": "1",
 "rs_waddr": "16", "rs_wdata": "16", "s2_we": "1", "s2_waddr": "16", "s2_wdata": "5", "s_we": "1", "s_waddr": "32",
 "s_wdata": "S*C*4", "m_we": "1", "m_waddr": "16", "m_wdata": "C*16", "o_raddr": "16"}
ORDER = list(IN_W.keys())


def split_top(txt):
    items, depth, cur = [], 0, ""
    for ch in txt:
        if ch in "([{": depth += 1
        if ch in ")]}": depth -= 1
        if ch == "," and depth == 0:
            items.append(cur); cur = ""
        else:
            cur += ch
    if cur.strip(): items.append(cur)
    return [i.strip() for i in items if i.strip()]


def port_decl():
    outs = []
    for p in ORDER:
        w = IN_W[p]
        outs.append(f"output {'' if w == '1' else '[' + w + '-1:0] '}gm_{p}")
    ins = ["input gx_busy", "input gx_done", "input [C*16-1:0] gx_o_rdata"]
    return outs, ins


def transform_gemm_module(src, inst_name="g"):
    i0 = src.index("gemm_top5 #(")
    j = src.index(") " + inst_name + " (", i0)
    param_txt = src[i0:j + 1]                          # gemm_top5 #(....)
    k0 = j + len(") " + inst_name + " (")
    k1 = src.index("\n    );", k0)
    conns = split_top(src[k0:k1])
    cmap = {}
    for c in conns:
        m = re.match(r"\.(\w+)\((.*)\)$", c, re.S)
        assert m, c
        cmap[m.group(1)] = m.group(2).strip()
    for p in ORDER:
        assert p in cmap, (p, list(cmap))
    busy, done, ordata = cmap["busy"], cmap["done"], cmap["o_rdata"]
    lines = ["    // ---- GEMM bus: EXT_GEMM=0 internal instance, =1 provided by the external shared GEMM core ----"]
    for p in ORDER:
        lines.append(f"    assign gm_{p} = {cmap[p]};")
    lines.append("    generate if (EXT_GEMM == 0) begin : G_INT")
    lines.append("        " + param_txt + " " + inst_name + " (")
    lines.append("            .clk(clk), .rst(rst),")
    ports = [f".{p}(gm_{p})" for p in ORDER]
    ports += [f".busy({busy})", f".done({done})", ".stall_cnt()", f".o_rdata({ordata})"]
    lines.append("            " + ",\n            ".join(ports))
    lines.append("        );")
    lines.append("    end else begin : G_EXT")
    lines.append(f"        assign {busy} = gx_busy;")
    lines.append(f"        assign {done} = gx_done;")
    lines.append(f"        assign {ordata} = gx_o_rdata;")
    lines.append("    end endgenerate")
    new = src[:i0] + "\n".join(lines).lstrip() + src[k1 + len("\n    );"):]
    return add_ports(new)


def add_ports(s, with_params=True):
    outs, ins = port_decl()
    # parameters
    a = s.index("\n) (\n")
    s = s[:a] + ",\n    parameter EXT_GEMM = 0" + s[a:]
    # ports
    b = s.index("\n);\n", a)
    s = s[:b] + ",\n    " + ",\n    ".join(outs + ins) + s[b:]
    return s


def transform_attn_block(src):
    s = src
    a = s.index("\n) (\n")
    s = s[:a] + ",\n    parameter EXT_GEMM = 0" + s[a:]
    outs, ins = port_decl()
    b = s.index("\n);\n", a)
    s = s[:b] + ",\n    " + ",\n    ".join(outs + ins) + s[b:]
    # attn_top instance: add parameters and connections
    i0 = s.index("attn_top #(")
    s = s[:i0] + s[i0:].replace(".LUTFILE(LUTFILE))", ".LUTFILE(LUTFILE), .EXT_GEMM(EXT_GEMM))", 1)
    k1 = s.index("\n    );", i0)
    conns = [f".gm_{p}(gm_{p})" for p in ORDER] + [".gx_busy(gx_busy)", ".gx_done(gx_done)", ".gx_o_rdata(gx_o_rdata)"]
    s = s[:k1] + ",\n        " + ", ".join(conns) + s[k1:]
    return s


if __name__ == "__main__":
    for f in ("nq_top.v", "attn_top.v", "pj_top.v", "mlp_top.v"):
        s = open(f).read()
        assert "EXT_GEMM" not in s, f
        open(f, "w").write(transform_gemm_module(s))
        print("ok", f)
    s = open("attn_block.v").read()
    assert "EXT_GEMM" not in s
    open("attn_block.v", "w").write(transform_attn_block(s))
    print("ok attn_block.v")
