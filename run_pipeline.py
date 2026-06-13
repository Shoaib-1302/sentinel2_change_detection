"""
run_pipeline.py — Master runner: executes all 4 parts in sequence.
"""
import subprocess, sys, time

parts = [
    ("Part 1: Data Preparation",           "part1_data_preparation.py"),
    ("Part 2: Change Detection",           "part2_change_detection.py"),
    ("Part 3: Feature Extraction/Storage", "part3_feature_extraction.py"),
    ("Part 4: Visualisation",              "part4_visualisation.py"),
]

print("=" * 60)
print("  Sentinel-2 Change Detection Pipeline")
print("=" * 60)

for label, script in parts:
    print(f"\n>>> {label}")
    t0 = time.time()
    result = subprocess.run([sys.executable, script], capture_output=False)
    if result.returncode != 0:
        print(f"ERROR in {script} (exit {result.returncode}). Aborting.")
        sys.exit(result.returncode)
    print(f"    Done in {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("  Pipeline finished successfully.")
print("  Outputs are in:  outputs/")
print("  Database:        data/change_features.db")
print("=" * 60)
