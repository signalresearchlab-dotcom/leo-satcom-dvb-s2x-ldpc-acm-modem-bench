# LEO Satcom & 5G NTN DVB-S2X 16-APSK, Doppler-Rate PLL & LDPC Modem Bench

Aerospace & satellite communications DSP engine implementing **ETSI DVB-S2X `4+12` `16-APSK` ring constellation & Max-Log LLR soft demapping**, **LEO orbital Doppler + Doppler-rate (`df/dt`) tracking PLL**, **Gallager sparse `LDPC` Normalized Min-Sum belief-propagation decoding**, and **Adaptive Coding & Modulation (`ACM`)** rain-fade profiling.

## Diagnostic Visualizations
![DVB-S2X 16-APSK Constellation Lock](plots/01_dvbs2x_16apsk_constellation_lock.png)
![LDPC Min-Sum BER Waterfall](plots/02_ldpc_min_sum_ber_waterfall.png)
![LEO Doppler Ramp Tracking](plots/03_leo_doppler_ramp_tracking.png)
![DVB-S2X ACM Spectral Efficiency](plots/04_dvbs2x_acm_spectral_efficiency.png)

## Quickstart & CLI
```bash
pip install numpy matplotlib pytest
pytest -v
python3 -m satcom_modem --self-test
python3 generate_artifacts.py
```

## Sample Capture & Provenance
- **IQ File:** `data/leo_dvbs2x_16apsk_doppler_2msps.cf32` (`complex64`, `2 MSPS`, `1024`-symbol `16-APSK` LEO pass under `+28.5 kHz` Doppler + `-4.2 kHz/s` chirp rate)
- **Audit Report & SHA-256:** `reports/leo_satcom_report.json`
- **Verification Status:** `5/5 pytest` passing (`hardware_status: NOT_EXECUTED`).

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/leo-satcom-dvb-s2x-ldpc-acm-modem-bench/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
