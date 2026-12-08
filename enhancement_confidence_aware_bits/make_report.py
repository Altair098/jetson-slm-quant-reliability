"""Write every final output straight from the result files (one command, safe to re-run).

    PYTHONDONTWRITEBYTECODE=1 ~/miniforge3/envs/orin/bin/python make_report.py

Produces:
  results/tables/main_results.csv     one row per configuration (also final_results.csv)
  results/tables/main_results.tex     booktabs table (also final_results.tex)
  results/tables/final_per_dataset.csv, final_comparisons.csv (McNemar + bootstrap CIs)
  figures/size_vs_accuracy.png, size_vs_ece.png, final_size_vs_ece_scaled.png,
          final_size_vs_nll_scaled.png
  REPORT_auto.md                      every number read from the CSVs
The work is done by src/final_report.py; this wrapper only adds the main_results.* names.
"""
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True                      # never write .pyc into ../repo/src
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import final_report  # noqa: E402


def main():
    final_report.main()
    tables = HERE / "results" / "tables"
    shutil.copyfile(tables / "final_results.csv", tables / "main_results.csv")
    shutil.copyfile(tables / "final_results.tex", tables / "main_results.tex")
    print("wrote results/tables/main_results.csv and main_results.tex")


if __name__ == "__main__":
    main()
