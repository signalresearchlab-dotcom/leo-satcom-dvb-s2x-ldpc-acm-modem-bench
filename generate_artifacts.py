import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from satcom_modem.modem import (
    dvb_s2x_16apsk_constellation,
    sha256_file,
    simulate_leo_dvbs2x_pass,
)

def main():
    ref = simulate_leo_dvbs2x_pass(es_n0_db=11.5, cfo_hz=28_500.0, doppler_rate_hz_s=-4_200.0, seed=2026)
    iq_path = Path("data/leo_dvbs2x_16apsk_doppler_2msps.cf32")
    ref["rx_raw"].astype(np.complex64).tofile(iq_path)

    # Plot 1: DVB-S2X 4+12 16-APSK Constellation (Spinning Doppler vs Locked PLL)
    const, _ = dvb_s2x_16apsk_constellation()
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.4), dpi=140)
    ax[0].scatter(ref["rx_raw"].real, ref["rx_raw"].imag, s=8, alpha=0.45, color="#d62728")
    ax[0].set_title("Uncompensated LEO Doppler + Rate Ring Blur")
    ax[1].scatter(ref["rx_locked"].real, ref["rx_locked"].imag, s=8, alpha=0.55, color="#1f77b4", label="Recovered Rx")
    ax[1].scatter(const.real, const.imag, s=45, marker="x", color="black", lw=1.4, label="Ideal DVB-S2X 4+12")
    ax[1].set_title(f"Locked 16-APSK (LDPC BER={ref['ber_ldpc_decoded']:.5f})")
    ax[1].legend(loc="upper right")
    for a in ax:
        a.axhline(0, color="gray", lw=0.7); a.axvline(0, color="gray", lw=0.7)
        a.set_xlim(-1.55, 1.55); a.set_ylim(-1.55, 1.55); a.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("plots/01_dvbs2x_16apsk_constellation_lock.png"); plt.close()

    # Plot 2: LDPC Min-Sum Belief-Propagation Waterfall (Uncoded vs Soft LDPC)
    esn0_grid = [7.5, 8.5, 9.5, 10.5, 11.5]
    ber_unc, ber_ldpc = [], []
    for e_db in esn0_grid:
        r_e = simulate_leo_dvbs2x_pass(es_n0_db=e_db, seed=2026)
        ber_unc.append(max(r_e["ber_uncoded_16apsk"], 1e-5))
        ber_ldpc.append(max(r_e["ber_ldpc_decoded"], 1e-5))

    plt.figure(figsize=(8.2, 4.2), dpi=140)
    plt.semilogy(esn0_grid, ber_unc, "o--", color="#d62728", label="Hard-Decision Uncoded 16-APSK")
    plt.semilogy(esn0_grid, ber_ldpc, "s-", lw=2.1, color="#2ca02c", label="Normalized Min-Sum LDPC Soft Decoder")
    plt.grid(True, which="both", alpha=0.35); plt.xlabel("Es/N0 (dB)"); plt.ylabel("Bit Error Rate (BER)")
    plt.title("LEO Satcom DVB-S2X 16-APSK + LDPC Coding Gain Waterfall")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/02_ldpc_min_sum_ber_waterfall.png"); plt.close()

    # Plot 3: LEO Orbital Doppler Frequency Ramp Tracking
    t_ms = np.arange(1024, dtype=np.float64) / 2_000.0
    f_true = (28_500.0 - 4_200.0 * (t_ms / 1e3)) / 1e3
    f_est = (ref["est_cfo_hz"] + ref["est_doppler_rate_hz_s"] * (t_ms / 1e3)) / 1e3
    plt.figure(figsize=(8.2, 4.0), dpi=140)
    plt.plot(t_ms, f_true, "k--", lw=1.8, label="True LEO Pass Doppler Trajectory")
    plt.plot(t_ms, f_est, color="#1f77b4", lw=1.6, label=f"Tracked FLL/PLL Trajectory (Est CFO={ref['est_cfo_hz']} Hz)")
    plt.grid(True, alpha=0.3); plt.xlabel("Frame Time (ms)"); plt.ylabel("Carrier Doppler Offset (kHz)")
    plt.title("LEO Satellite Doppler & Doppler-Rate Acquisition")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/03_leo_doppler_ramp_tracking.png"); plt.close()

    # Plot 4: DVB-S2X Adaptive Coding & Modulation (ACM) Rain-Fade Spectral Efficiency
    cn_db = np.array([2.0, 5.0, 8.0, 11.5, 15.0])
    modes = ["QPSK 1/2", "QPSK 3/4", "8-PSK 3/4", "16-APSK 3/4", "32-APSK 4/5"]
    eff_bps_hz = [1.0, 1.5, 2.25, 3.0, 4.0]
    plt.figure(figsize=(8.2, 4.1), dpi=140)
    bars = plt.bar(modes, eff_bps_hz, color=["#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"])
    for b, c in zip(bars, cn_db):
        plt.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.08, f"Es/N0≥{c}dB", ha="center", fontsize=8.5)
    plt.ylim(0, 4.6); plt.grid(True, axis="y", alpha=0.3); plt.ylabel("Spectral Efficiency (bits/s/Hz)")
    plt.title("DVB-S2X Adaptive Coding & Modulation (ACM) Rain-Fade Profile")
    plt.tight_layout(); plt.savefig("plots/04_dvbs2x_acm_spectral_efficiency.png"); plt.close()

    rep = {
        "capture_file": str(iq_path),
        "capture_sha256": sha256_file(iq_path),
        "standard": "ETSI EN 302 307-2 (DVB-S2X) / 3GPP 5G NTN",
        "reference_run": {k: v for k, v in ref.items() if not hasattr(v, "shape")},
        "acm_modes": dict(zip(modes, eff_bps_hz)),
        "hardware_status": "NOT_EXECUTED (synthetic 2 MSPS complex64 LEO Satcom benchmark)",
    }
    Path("reports/leo_satcom_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep["reference_run"], indent=2))

if __name__ == "__main__":
    main()
