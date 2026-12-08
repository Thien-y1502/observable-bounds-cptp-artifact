"""Reproducibility check for 16_J53_Observable_Bounds_CPTP frozen tables."""

from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXP_SCRIPT = ROOT / "experiments" / "verify_frozen_records.py"
SUMMARY_JSON = ROOT / "experiments" / "frozen_verification_summary.json"


def main() -> None:
    subprocess.run([sys.executable, str(EXP_SCRIPT)], check=True)
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert abs(data["analytic_coeff"] + 0.099015571166) < 1e-10
    assert abs(data["eps_002_norm"] + 0.0982444473) < 1e-8
    assert abs(data["min_choi_08"] - 0.0370313313) < 1e-8
    assert abs(data["trace_dist_08"] - 0.0004168004) < 1e-8
    assert data["max_commuting_frob_diff"] < 1e-14
    assert abs(data["min_ccp_outlier"] + 0.5170276) < 1e-5
    print("All 16_J53 frozen checks verified cleanly.")


if __name__ == "__main__":
    main()
