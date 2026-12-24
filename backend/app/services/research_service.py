import csv
import math
from pathlib import Path
from ..core.config import PROJECT_ROOT

# Only explicitly approved aggregate reports; never expose private prediction files.
REPORTS = {
    "independent_evaluation": "phase5/independent_evaluation_summary.csv",
    "cross_dataset_f1": "phase5/cross_dataset_f1_comparison.csv",
    "racer_vs_equal": "phase5/racer_vs_equal_fusion.csv",
    "calibration": "phase6/calibration_summary.csv",
    "validation_calibration": "phase6/validation_calibration.csv",
    "selective_prediction": "phase6/selective_prediction_results.csv",
    "risk_coverage": "phase6/risk_coverage_results.csv",
    "robustness": "phase6/real_robustness_summary.csv",
    "modality_attribution": "phase6/modality_attribution_summary.csv",
    "paired_bootstrap": "phase6/paired_bootstrap_comparison.csv",
}

class ResearchService:
    def __init__(self, results_root=PROJECT_ROOT / "results"):
        self.root = Path(results_root).resolve()

    def _path(self, key):
        path = (self.root / REPORTS[key]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Invalid report location")
        return path

    def catalog(self):
        return [{"id": key, "available": self._path(key).is_file()} for key in REPORTS]

    @staticmethod
    def _value(value):
        if value is None or value.strip() == "":
            return None
        try:
            number = float(value)
        except ValueError:
            return value
        if not math.isfinite(number):
            return None
        return int(number) if number.is_integer() and abs(number) < 2**53 else number

    def read(self, key):
        path = self._path(key)
        if not path.is_file():
            raise FileNotFoundError(key)
        if path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("Report too large")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            if not columns or len(set(columns)) != len(columns):
                raise ValueError("Invalid report header")
            rows = []
            row_limit = 50000 if key == "risk_coverage" else 20000
            for row in reader:
                if len(rows) >= row_limit or None in row or any(v is None for v in row.values()):
                    raise ValueError("Invalid report rows or size")
                rows.append({k: self._value(v) for k, v in row.items()})
        return {"report": key, "columns": columns, "row_count": len(rows), "rows": rows}
