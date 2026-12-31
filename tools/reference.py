"""Independent NumPy reference implementations for the MoonBit Mamba library.

Used only at development time to generate golden test constants
(`golden_data.mbt`). The MoonBit test suite has no Python dependency.

All math is performed in float64; constants are rounded to float32 when emitted.
"""

import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x > 20.0, x, np.where(x < -20.0, np.exp(x), np.log1p(np.exp(x))))


def discretize_dt(raw, bias, dt_min, dt_max):
    return np.clip(softplus(raw + bias), dt_min, dt_max)


def rmsnorm_rows(x, weight, eps):
    # x: [rows, dim]
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * weight


def conv1d_causal(x, w, b):
    """x: [B, T, C], w: [C, K], b: [C]. Left padding K-1 zeros."""
    B, T, C = x.shape
    K = w.shape[1]
    hist = np.zeros((B, C, K - 1), dtype=np.float64)
    out = np.zeros((B, T, C), dtype=np.float64)
    for t in range(T):
        cur = x[:, t, :]  # [B, C]
        vals = np.concatenate([hist, cur[:, :, None]], axis=2)  # [B, C, K]
        # w[:, k] multiplies x[t-k]; vals order is x[t-K+1] ... x[t]
        wk = w[:, ::-1]  # [C, K], k'=0 oldest
        out[:, t, :] = np.einsum("bck,ck->bc", vals, wk) + b
        if K > 1:
            hist = np.concatenate([hist[:, :, 1:], cur[:, :, None]], axis=2)
    return out


def mamba1_forward(cfg, p, x):
    B, T, dm = x.shape
    di, ds, dr = cfg["d_inner"], cfg["d_state"], cfg["dt_rank"]
    proj = x.reshape(B * T, dm) @ p["in_proj_w"].T  # [BT, 2di+dr+2ds]
    off_z = di
    off_dt = 2 * di
    off_b = off_dt + dr
    off_c = off_b + ds
    x_branch = proj[:, :di].reshape(B, T, di)
    z = proj[:, off_z : off_z + di].reshape(B, T, di)
    dt_raw = proj[:, off_dt : off_dt + dr]
    Bmat = proj[:, off_b : off_b + ds]
    Cmat = proj[:, off_c : off_c + ds]
    x_act_branch = silu(conv1d_causal(x_branch, p["conv_w"], p["conv_b"]))
    dt_lin = dt_raw @ p["dt_proj_w"].T + p["dt_bias"]  # [BT, di]
    dt = discretize_dt(dt_lin, 0.0, cfg["dt_min"], cfg["dt_max"]).reshape(B, T, di)
    A = -np.exp(p["a_log"])  # [di, ds]
    h = np.zeros((B, di, ds), dtype=np.float64)
    y = np.zeros((B, T, di), dtype=np.float64)
    for b in range(B):
        for t in range(T):
            xv = x_act_branch[b, t]  # [di]
            dtv = dt[b, t]  # [di]
            Bv = Bmat[b * T + t]  # [ds]
            Cv = Cmat[b * T + t]  # [ds]
            abar = np.exp(dtv[:, None] * A)  # [di, ds]
            bbar = dtv[:, None] * Bv[None, :]
            h[b] = abar * h[b] + bbar * xv[:, None]
            y[b, t] = (h[b] * Cv[None, :]).sum(axis=1) + p["D"] * xv
    gated = y * silu(z)
    out = gated.reshape(B * T, di) @ p["out_proj_w"].T + p["out_proj_b"]
    return out.reshape(B, T, dm), h.reshape(B * di * ds)


def mamba2_forward(cfg, p, x):
    B, T, dm = x.shape
    H, P, N, G = cfg["nheads"], cfg["headdim"], cfg["d_state"], cfg["ngroups"]
    di = H * P
    proj = x.reshape(B * T, dm) @ p["in_proj_w"].T
    off_z = di
    off_dt = 2 * di
    bc = G * N
    off_b = off_dt + H
    off_c = off_b + bc
    x_branch = proj[:, :di].reshape(B, T, di)
    z = proj[:, off_z : off_z + di].reshape(B, T, di)
    dt_raw = proj[:, off_dt : off_dt + H].reshape(B, T, H)
    Bmat = proj[:, off_b : off_b + bc].reshape(B, T, G, N)
    Cmat = proj[:, off_c : off_c + bc].reshape(B, T, G, N)
    x_act = silu(conv1d_causal(x_branch, p["conv_w"], p["conv_b"]))
    dt = discretize_dt(dt_raw, p["dt_bias"][None, None, :], cfg["dt_min"], cfg["dt_max"])
    A = -np.exp(p["a_log"])  # [H]
    D = p["D"]  # [H]
    h = np.zeros((B, H, N, P), dtype=np.float64)
    y = np.zeros((B, T, H, P), dtype=np.float64)
    hpg = H // G
    xh = x_act.reshape(B, T, H, P)
    for b in range(B):
        for t in range(T):
            for hh in range(H):
                g = hh // hpg
                alpha = np.exp(dt[b, t, hh] * A[hh])
                gamma = dt[b, t, hh]
                h[b, hh] = alpha * h[b, hh] + gamma * np.outer(
                    Bmat[b, t, g], xh[b, t, hh]
                )
                y[b, t, hh] = h[b, hh].T @ Cmat[b, t, g] + D[hh] * xh[b, t, hh]
    gated = y.reshape(B, T, di) * silu(z)
    out = gated.reshape(B * T, di) @ p["out_proj_w"].T + p["out_proj_b"]
    return out.reshape(B, T, dm), h.reshape(-1)


def ssd_recurrent(x, dt, Bn, Cn, A, D, batch, seq_len, H, P, G, N, init_state):
    """Standalone Mamba-2 SSD recurrent reference.

    x: [B,T,H,P], dt: [B,T,H], Bn/Cn: [B,T,G,N], A/D: [H], init_state: [B,H,N,P].
    """
    x = x.reshape(batch, seq_len, H, P)
    dt = dt.reshape(batch, seq_len, H)
    Bn = Bn.reshape(batch, seq_len, G, N)
    Cn = Cn.reshape(batch, seq_len, G, N)
    if init_state is None:
        h = np.zeros((batch, H, N, P), dtype=np.float64)
    else:
        h = init_state.reshape(batch, H, N, P).astype(np.float64).copy()
    y = np.zeros((batch, seq_len, H, P), dtype=np.float64)
    hpg = H // G
    for b in range(batch):
        for t in range(seq_len):
            for hh in range(H):
                g = hh // hpg
                alpha = np.exp(dt[b, t, hh] * A[hh])
                h[b, hh] = alpha * h[b, hh] + dt[b, t, hh] * np.outer(
                    Bn[b, t, g], x[b, t, hh]
                )
                y[b, t, hh] = h[b, hh].T @ Cn[b, t, g] + D[hh] * x[b, t, hh]
    return y.reshape(-1), h.reshape(-1)


def mamba3_scan(x, dt, a, lam, b, c, d, init_state=None, theta=None):
    x = np.asarray(x, dtype=np.float64)
    T, C = x.shape
    N = b.shape[1]
    h = np.zeros((N, C), dtype=np.float64) if init_state is None else init_state.astype(np.float64).copy()
    prev_b = np.zeros(N, dtype=np.float64)
    prev_x = np.zeros(C, dtype=np.float64)
    y = np.zeros((T, C), dtype=np.float64)
    for t in range(T):
        alpha = np.exp(dt[t] * a)
        beta = (1.0 - lam[t]) * dt[t] * alpha
        gamma = lam[t] * dt[t]
        if theta is not None:
            for j in range(N // 2):
                ang = theta[t, j]
                ct, st = np.cos(ang), np.sin(ang)
                n0, n1 = 2 * j, 2 * j + 1
                h0 = h[n0].copy()
                h1 = h[n1].copy()
                h[n0] = alpha * (h0 * ct - h1 * st)
                h[n1] = alpha * (h0 * st + h1 * ct)
                # beta term is rotated by the same R(theta_t); gamma term is not
                b0 = beta * prev_b[n0] * prev_x
                b1 = beta * prev_b[n1] * prev_x
                h[n0] = h[n0] + (b0 * ct - b1 * st) + gamma * b[t, n0] * x[t]
                h[n1] = h[n1] + (b0 * st + b1 * ct) + gamma * b[t, n1] * x[t]
        else:
            h = alpha * h
            for n in range(N):
                h[n] = h[n] + beta * prev_b[n] * prev_x + gamma * b[t, n] * x[t]
        for p in range(C):
            y[t, p] = d * x[t, p] + np.dot(c[t], h[:, p])
        prev_b = b[t].copy()
        prev_x = x[t].copy()
    return y, h, prev_b, prev_x


def mamba3_forward(cfg, p, x):
    B, T, dm = x.shape
    H, P, N, G, R = (
        cfg["nheads"],
        cfg["headdim"],
        cfg["d_state"],
        cfg["ngroups"],
        cfg["mimo_rank"],
    )
    x_dim = H * P * R
    bc_dim = G * R * N
    proj = x.reshape(B * T, dm) @ p["in_proj_w"].T
    off_z = x_dim
    off_dt = 2 * x_dim
    off_lam = off_dt + H
    off_rot = off_lam + H
    off_b = off_rot + H
    off_c = off_b + bc_dim
    x_branch = proj[:, :x_dim].reshape(B, T, x_dim)
    z = proj[:, off_z : off_z + x_dim].reshape(B, T, x_dim)
    dt_raw = proj[:, off_dt : off_dt + H].reshape(B, T, H)
    lam_raw = proj[:, off_lam : off_lam + H].reshape(B, T, H)
    rot_raw = proj[:, off_rot : off_rot + H].reshape(B, T, H)
    b_raw = proj[:, off_b : off_b + bc_dim].reshape(B, T, G, R, N)
    c_raw = proj[:, off_c : off_c + bc_dim].reshape(B, T, G, R, N)
    x_act = silu(conv1d_causal(x_branch, p["conv_w"], p["conv_b"])).reshape(
        B, T, H, P, R
    )
    dt = discretize_dt(dt_raw, p["dt_bias"][None, None, :], cfg["dt_min"], cfg["dt_max"])
    lam = sigmoid(lam_raw + p["lambda_bias"][None, None, :])
    if cfg["use_bcnorm"]:
        def norm_bc(raw, bias, weight):
            ms = np.mean(raw * raw, axis=-1, keepdims=True)
            return raw / np.sqrt(ms + cfg["eps"]) * weight[None, None, None, None, :] + bias[None, None, :, :, :]
        b_post = norm_bc(b_raw, p["b_bias"].reshape(G, R, N), p["b_norm_w"])
        c_post = norm_bc(c_raw, p["c_bias"].reshape(G, R, N), p["c_norm_w"])
    else:
        b_post = b_raw + p["b_bias"].reshape(G, R, N)
        c_post = c_raw + p["c_bias"].reshape(G, R, N)
    A = -np.exp(p["a_log"])
    D = p["D"]
    h = np.zeros((B, H, N, P), dtype=np.float64)
    prev_b = np.zeros((B, G, R, N), dtype=np.float64)
    prev_x = np.zeros((B, H, P, R), dtype=np.float64)
    y = np.zeros((B, T, H, P, R), dtype=np.float64)
    hpg = H // G
    half = N // 2
    freq = 10000.0 ** (-2.0 * np.arange(half) / N)
    for b in range(B):
        for t in range(T):
            for hh in range(H):
                g = hh // hpg
                alpha = np.exp(dt[b, t, hh] * A[hh])
                beta = (1.0 - lam[b, t, hh]) * dt[b, t, hh] * alpha
                gamma = lam[b, t, hh] * dt[b, t, hh]
                if cfg["complex_state"]:
                    theta_h = (rot_raw[b, t, hh] + p["rot_base"][hh]) * dt[b, t, hh]
                    for j in range(half):
                        ang = theta_h * freq[j]
                        ct, st = np.cos(ang), np.sin(ang)
                        n0, n1 = 2 * j, 2 * j + 1
                        h0 = h[b, hh, n0].copy()
                        h1 = h[b, hh, n1].copy()
                        h[b, hh, n0] = alpha * (h0 * ct - h1 * st)
                        h[b, hh, n1] = alpha * (h0 * st + h1 * ct)
                        for pp in range(P):
                            # beta term rotated by R(theta_t); gamma term unrotated
                            prev0 = np.sum(
                                prev_b[b, g, :, n0] * prev_x[b, hh, pp, :]
                            )
                            prev1 = np.sum(
                                prev_b[b, g, :, n1] * prev_x[b, hh, pp, :]
                            )
                            cur0 = np.sum(
                                b_post[b, t, g, :, n0] * x_act[b, t, hh, pp, :]
                            )
                            cur1 = np.sum(
                                b_post[b, t, g, :, n1] * x_act[b, t, hh, pp, :]
                            )
                            h[b, hh, n0, pp] += (
                                beta * (prev0 * ct - prev1 * st) + gamma * cur0
                            )
                            h[b, hh, n1, pp] += (
                                beta * (prev0 * st + prev1 * ct) + gamma * cur1
                            )
                else:
                    h[b, hh] *= alpha
                    for nn in range(N):
                        for pp in range(P):
                            add_prev = np.sum(
                                prev_b[b, g, :, nn] * prev_x[b, hh, pp, :]
                            )
                            add_cur = np.sum(
                                b_post[b, t, g, :, nn] * x_act[b, t, hh, pp, :]
                            )
                            h[b, hh, nn, pp] += beta * add_prev + gamma * add_cur
                for pp in range(P):
                    for rr in range(R):
                        val = D[hh] * x_act[b, t, hh, pp, rr]
                        for nn in range(N):
                            val += c_post[b, t, g, rr, nn] * h[b, hh, nn, pp]
                        y[b, t, hh, pp, rr] = val
            prev_x[b] = x_act[b, t].copy()
            prev_b[b] = b_post[b, t].copy()
    gated = y.reshape(B, T, x_dim) * silu(z)
    out = gated.reshape(B * T, x_dim) @ p["out_proj_w"].T + p["out_proj_b"]
    return out.reshape(B, T, dm), h.reshape(-1)
