#!/usr/bin/env python3
"""Runs all 10 Applied Physics for Robotics 1 Lab Simulations."""
import glob, os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
scripts = sorted(glob.glob(os.path.join(here, "lab_*.py")))
for s in scripts:
    print(f"=== Running {os.path.basename(s)} ===")
    subprocess.run([sys.executable, s], check=True)
print("\nAll 10 lab simulations completed. Plots saved in ./plots/")
