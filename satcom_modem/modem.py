from __future__ import annotations
import hashlib, math
from pathlib import Path
import numpy as np

def dvb_s2x_16apsk_constellation(gamma: float = 2.85) -> tuple[np.ndarray, np.ndarray]:
    """Generate normalized DVB-S2X 4+12 16-APSK constellation points and 4-bit Gray labels."""
    r1 = 1.0
    r2 = gamma
    # Normalize average symbol energy to 1.0: (4*r1^2 + 12*r2^2) / 16 = 1
    scale = math.sqrt((4.0 * r1 * r1 + 12.0 * r2 * r2) / 16.0)
    r1 /= scale
    r2 /= scale

    pts = []
    bits = []
    # Inner ring: 4 points at pi/4 + k*pi/2 (MSB pair = 00)
    for k in range(4):
        ang = math.pi / 4.0 + k * (math.pi / 2.0)
        pts.append(r1 * np.exp(1j * ang))
        b = [0, 0, (k >> 1) & 1, k & 1]
        bits.append(b)
    # Outer ring: 12 points at k*pi/6 (MSB pair in {01, 10, 11})
    ring_prefixes = [(0, 1), (1, 0), (1, 1)]
    for k in range(12):
        ang = k * (math.pi / 6.0)
        pts.append(r2 * np.exp(1j * ang))
        pref = ring_prefixes[k // 4]
        sub = k % 4
        bits.append([pref[0], pref[1], (sub >> 1) & 1, sub & 1])

    return np.array(pts, dtype=np.complex128), np.array(bits, dtype=np.int32)

def build_regular_ldpc_parity_check(n: int = 256, dv: int = 3, dc: int = 8, seed: int = 2026) -> np.ndarray:
    """Construct Gallager-style sparse regular (dv, dc) LDPC parity-check matrix H of shape (m, n)."""
    rng = np.random.default_rng(seed)
    m_block = n // dc
    H_blocks = []
    base = np.zeros((m_block, n), dtype=np.int32)
    for r in range(m_block):
        base[r, r * dc : (r + 1) * dc] = 1
    H_blocks.append(base)
    for _ in range(dv - 1):
        perm = rng.permutation(n)
        H_blocks.append(base[:, perm])
    return np.vstack(H_blocks)

def ldpc_encode_zeros_or_codeword(H: np.ndarray, rng: np.random.default_rng) -> np.ndarray:
    """Generate valid LDPC codeword via Gaussian-elimination systematic generator over GF(2)."""
    m, n = H.shape
    M = H.copy() % 2
    pivots = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        ones = np.where(M[row:, col] == 1)[0]
        if len(ones) == 0:
            continue
        piv = ones[0] + row
        M[[row, piv]] = M[[piv, row]]
        for r in range(m):
            if r != row and M[r, col] == 1:
                M[r] ^= M[row]
        pivots.append((row, col))
        row += 1

    piv_cols = {c for _, c in pivots}
    free_cols = [c for c in range(n) if c not in piv_cols]
    cw = np.zeros(n, dtype=np.int32)
    cw[free_cols] = rng.integers(0, 2, size=len(free_cols))
    for r, c in reversed(pivots):
        cw[c] = int(np.sum(M[r, c + 1 :] * cw[c + 1 :]) % 2)
    return cw

def ldpc_decode_min_sum(H: np.ndarray, llr_in: np.ndarray, max_iter: int = 12, scale: float = 0.8) -> tuple[np.ndarray, int]:
    """Normalized Min-Sum Belief-Propagation LDPC soft decoder."""
    m, n = H.shape
    llr = np.asarray(llr_in, dtype=np.float64).copy()
    # Messages from check c to variable v
    c2v = np.zeros((m, n), dtype=np.float64)
    v2c = np.zeros((m, n), dtype=np.float64)
    mask = (H == 1)

    for v in range(n):
        v2c[mask[:, v], v] = llr[v]

    iters_used = max_iter
    for it in range(1, max_iter + 1):
        # Check node update
        for c in range(m):
            vs = np.where(mask[c])[0]
            msgs = v2c[c, vs]
            signs = np.where(msgs >= 0.0, 1.0, -1.0)
            tot_sign = float(np.prod(signs))
            abs_m = np.abs(msgs)
            for idx_local, v in enumerate(vs):
                others = np.delete(abs_m, idx_local)
                min1 = float(np.min(others)) if len(others) > 0 else 0.0
                c2v[c, v] = scale * tot_sign * signs[idx_local] * min1

        # Variable node update & hard decision
        post = llr.copy()
        for v in range(n):
            cs = np.where(mask[:, v])[0]
            post[v] += float(np.sum(c2v[cs, v]))
            for c in cs:
                v2c[c, v] = post[v] - c2v[c, v]

        hard = (post < 0.0).astype(np.int32)
        if np.all((H @ hard) % 2 == 0):
            iters_used = it
            return hard, iters_used

    return (post < 0.0).astype(np.int32), iters_used

def simulate_leo_dvbs2x_pass(
    es_n0_db: float = 11.5,
    fs: float = 2_000_000.0,
    cfo_hz: float = 28_500.0,
    doppler_rate_hz_s: float = -4_200.0,
    seed: int = 2026,
) -> dict:
    """End-to-end LEO Satcom pass: LDPC encode -> 16-APSK -> Doppler+chirp impairment -> 2nd-order PLL -> Soft LDPC."""
    rng = np.random.default_rng(seed)
    H = build_regular_ldpc_parity_check(n=256, dv=3, dc=8, seed=seed)
    # 16 LDPC codewords = 4096 coded bits = 1024 16-APSK symbols
    num_blocks = 16
    cws = np.array([ldpc_encode_zeros_or_codeword(H, rng) for _ in range(num_blocks)])
    bits_flat = cws.reshape(-1)

    const, bit_map = dvb_s2x_16apsk_constellation()
    sym_indices = np.zeros(len(bits_flat) // 4, dtype=np.int32)
    b4 = bits_flat.reshape(-1, 4)
    for idx in range(16):
        matches = np.all(b4 == bit_map[idx], axis=1)
        sym_indices[matches] = idx
    tx_syms = const[sym_indices]

    n_syms = len(tx_syms)
    t = np.arange(n_syms, dtype=np.float64) / fs
    phase_imp = 2.0 * math.pi * (cfo_hz * t + 0.5 * doppler_rate_hz_s * (t ** 2)) + 0.45
    noise_var = 10.0 ** (-es_n0_db / 10.0)
    noise = (rng.normal(0.0, math.sqrt(noise_var / 2.0), n_syms)
             + 1j * rng.normal(0.0, math.sqrt(noise_var / 2.0), n_syms))
    rx_syms = tx_syms * np.exp(1j * phase_imp) + noise

    # Head + Tail 32-symbol Unique Word (UW) direct 2D coherent de-chirp acquisition
    uw_head = np.arange(0, 32)
    uw_tail = np.arange(n_syms - 32, n_syms)
    uw_all = np.concatenate([uw_head, uw_tail])
    d_uw = rx_syms[uw_all] * np.conj(tx_syms[uw_all])
    t_uw = t[uw_all]

    # Coarse 2D coherent grid over LEO Doppler & Doppler-rate uncertainty
    cfo_grid = np.linspace(15_000.0, 45_000.0, 121)
    rate_grid = np.linspace(-12_000.0, 4_000.0, 33)
    best_score = -1.0
    best_cfo, best_rate = 28_500.0, -4_200.0
    for r_try in rate_grid:
        d_dechirped = d_uw * np.exp(-1j * math.pi * float(r_try) * (t_uw ** 2))
        scores = np.abs(d_dechirped @ np.exp(-1j * 2.0 * math.pi * np.outer(t_uw, cfo_grid)))
        idx_max = int(np.argmax(scores))
        if float(scores[idx_max]) > best_score:
            best_score = float(scores[idx_max])
            best_cfo, best_rate = float(cfo_grid[idx_max]), float(r_try)

    # Fine 2D coherent refinement around coarse lock
    cfo_fine = np.linspace(best_cfo - 300.0, best_cfo + 300.0, 61)
    rate_fine = np.linspace(best_rate - 600.0, best_rate + 600.0, 25)
    for r_try in rate_fine:
        d_dechirped = d_uw * np.exp(-1j * math.pi * float(r_try) * (t_uw ** 2))
        scores = np.abs(d_dechirped @ np.exp(-1j * 2.0 * math.pi * np.outer(t_uw, cfo_fine)))
        idx_max = int(np.argmax(scores))
        if float(scores[idx_max]) > best_score:
            best_score = float(scores[idx_max])
            best_cfo, best_rate = float(cfo_fine[idx_max]), float(r_try)

    est_cfo, est_rate = best_cfo, best_rate

    # Pre-compensate trajectory & run fine 2nd-order decision-directed PLL
    phase_traj = 2.0 * math.pi * (est_cfo * t + 0.5 * est_rate * (t ** 2))
    rx_derot = rx_syms * np.exp(-1j * phase_traj)
    pilot_set = set(uw_all.tolist())
    ph = float(np.angle(np.sum(rx_derot[uw_all] * np.conj(tx_syms[uw_all]))))
    rx_locked = np.zeros_like(rx_derot)
    freq = 0.0
    alpha_p, beta_p = 0.02, 0.0003
    for k in range(n_syms):
        z = rx_derot[k] * np.exp(-1j * ph)
        rx_locked[k] = z
        ref = tx_syms[k] if k in pilot_set else const[int(np.argmin(np.abs(const - z)))]
        err = math.atan2((z * np.conj(ref)).imag, (z * np.conj(ref)).real)
        freq += beta_p * err
        ph += freq + alpha_p * err

    # Exact Max-Log LLR soft bit demapping for 16-APSK
    llrs = np.zeros((n_syms, 4), dtype=np.float64)
    inv_var = 1.0 / max(noise_var, 1e-6)
    for b_idx in range(4):
        idx0 = np.where(bit_map[:, b_idx] == 0)[0]
        idx1 = np.where(bit_map[:, b_idx] == 1)[0]
        d0 = np.min(np.abs(rx_locked[:, None] - const[idx0][None, :]) ** 2, axis=1)
        d1 = np.min(np.abs(rx_locked[:, None] - const[idx1][None, :]) ** 2, axis=1)
        llrs[:, b_idx] = (d1 - d0) * inv_var

    llr_flat = llrs.reshape(-1)
    hard_uncoded = (llr_flat < 0.0).astype(np.int32)
    ber_uncoded = float(np.mean(hard_uncoded != bits_flat))

    decoded_blocks = []
    iters_list = []
    for b in range(num_blocks):
        dec, it_u = ldpc_decode_min_sum(H, llr_flat[b * 256 : (b + 1) * 256], max_iter=12)
        decoded_blocks.append(dec)
        iters_list.append(it_u)
    ber_ldpc = float(np.mean(np.array(decoded_blocks).reshape(-1) != bits_flat))

    return {
        "es_n0_db": es_n0_db,
        "true_cfo_hz": cfo_hz,
        "est_cfo_hz": round(est_cfo, 1),
        "true_doppler_rate_hz_s": doppler_rate_hz_s,
        "est_doppler_rate_hz_s": round(est_rate, 1),
        "ber_uncoded_16apsk": round(ber_uncoded, 6),
        "ber_ldpc_decoded": round(ber_ldpc, 6),
        "avg_ldpc_iterations": round(float(np.mean(iters_list)), 2),
        "rx_raw": rx_syms,
        "rx_locked": rx_locked,
    }

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
