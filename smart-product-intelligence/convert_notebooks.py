#!/usr/bin/env python
"""
convert_notebooks.py
====================
Converts all .py percent-format files in notebooks/ to .ipynb Jupyter notebooks.

Usage:
    python convert_notebooks.py           # convert all
    python convert_notebooks.py 01 03     # convert only 01 and 03

Requires jupytext:
    pip install jupytext
"""

import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
NB_DIR = ROOT / "notebooks"

def convert(targets: list[str]) -> None:
    py_files = sorted(NB_DIR.glob("*.py"))

    if targets:
        py_files = [f for f in py_files if any(t in f.stem for t in targets)]

    if not py_files:
        print("No matching .py files found.")
        return

    for py_file in py_files:
        ipynb_file = py_file.with_suffix(".ipynb")
        print(f"  Converting {py_file.name} → {ipynb_file.name} …")
        result = subprocess.run(
            ["jupytext", "--to", "notebook", str(py_file)],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"    ❌ Error: {result.stderr.strip()}")
        else:
            print(f"    ✅ Done")

    print(f"\nConverted {len(py_files)} notebooks.")
    print("Open them with: jupyter notebook notebooks/")


if __name__ == "__main__":
    targets = sys.argv[1:]
    convert(targets)
