"""cos / sin tables for RoPE (Q1.15, max 32767): position pos, frequency index i (i=0..127 for head_dim=256), theta=10000.
    angle = pos * theta^(-2*i/head_dim);  cos_q = clamp(round(cos(angle) * 32768), -32768, 32767)."""
import math


def rope_cs(pos, i, head_dim=256, theta=10000.0):
    ang = pos * theta ** (-2.0 * i / head_dim)
    c = max(-32768, min(32767, int(round(math.cos(ang) * 32768.0))))
    s = max(-32768, min(32767, int(round(math.sin(ang) * 32768.0))))
    return c, s
