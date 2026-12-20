import json, subprocess, sys
import numpy as np
from satcom_modem.modem import (
    build_regular_ldpc_parity_check,
    dvb_s2x_16apsk_constellation,
    ldpc_decode_min_sum,
    ldpc_encode_zeros_or_codeword,
    simulate_leo_dvbs2x_pass,
)

def test_dvbs2x_16apsk_unit_energy():
    const, bits = dvb_s2x_16apsk_constellation()
    assert const.shape == (16,) and bits.shape == (16, 4)
    assert np.isclose(np.mean(np.abs(const) ** 2), 1.0, atol=1e-6)

def test_ldpc_systematic_encoding_satisfies_parity():
    rng = np.random.default_rng(12)
    H = build_regular_ldpc_parity_check(n=256, dv=3, dc=8, seed=12)
    cw = ldpc_encode_zeros_or_codeword(H, rng)
    assert np.all((H @ cw) % 2 == 0)

def test_ldpc_min_sum_corrects_channel_errors():
    rng = np.random.default_rng(34)
    H = build_regular_ldpc_parity_check(n=256, dv=3, dc=8, seed=34)
    cw = ldpc_encode_zeros_or_codeword(H, rng)
    bpsk = 1.0 - 2.0 * cw.astype(np.float64)
    rx = bpsk + rng.normal(0.0, 0.65, size=256)
    dec, _ = ldpc_decode_min_sum(H, 2.0 * rx / (0.65 ** 2), max_iter=15)
    assert np.array_equal(dec, cw)

def test_leo_dvbs2x_doppler_lock_and_ldpc_waterfall():
    res = simulate_leo_dvbs2x_pass(es_n0_db=11.5, cfo_hz=28_500.0, doppler_rate_hz_s=-4_200.0)
    assert abs(res["est_cfo_hz"] - 28_500.0) < 100.0
    assert res["ber_ldpc_decoded"] < 0.002

def test_cli_self_test():
    r = subprocess.run([sys.executable, "-m", "satcom_modem", "--self-test"], capture_output=True, text=True, check=True)
    assert json.loads(r.stdout)["ber_ldpc_decoded"] < 0.002
