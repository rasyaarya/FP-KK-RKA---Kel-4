"""Lokasi standar file proyek, diturunkan dari root repositori.

Dipakai oleh script di ``src/runners``, ``src/analysis``, dan notebook agar
tidak ada path yang bergantung pada folder kerja (cwd) saat dijalankan.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_CSV = ROOT / "data" / "raw" / "cell2cell.csv"

RESULTS_DIR = ROOT / "results"
RESULTS_MAIN = RESULTS_DIR / "main"          # hasil resmi nested CV 3x3 per metode
RESULTS_TUNING = RESULTS_DIR / "tuning"      # hasil tuning hyperparameter
RESULTS_ANALYSIS = RESULTS_DIR / "analysis"  # komparasi, feature importance, SHAP
RESULTS_RERUNS = RESULTS_DIR / "reruns"      # keluaran run ulang dari notebook (diabaikan git)
FIGURES_DIR = RESULTS_DIR / "figures"
