from __future__ import annotations
import argparse, json
from satcom_modem.modem import simulate_leo_dvbs2x_pass

def main() -> int:
    ap = argparse.ArgumentParser(description="LEO Satcom DVB-S2X 16-APSK & LDPC Modem Bench CLI")
    ap.add_argument("--esn0", type=float, default=11.5, help="Es/N0 (dB)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in LEO 16-APSK + LDPC self-test")
    args = ap.parse_args()

    res = simulate_leo_dvbs2x_pass(es_n0_db=args.esn0)
    out = {k: v for k, v in res.items() if not hasattr(v, "shape")}
    print(json.dumps(out, indent=2))
    return 0 if (out["ber_ldpc_decoded"] < 0.002 and abs(out["est_cfo_hz"] - out["true_cfo_hz"]) < 100.0) else 1

if __name__ == "__main__":
    raise SystemExit(main())
