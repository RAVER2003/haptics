from pathlib import Path
import os
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config_oval.json"

if not CONFIG_FILE.is_file():
    raise FileNotFoundError(CONFIG_FILE)

environment = os.environ.copy()
environment["PAD_CONFIG_FILE"] = str(CONFIG_FILE)

# Run these sequentially so validation and inspection use the new file.
scripts = [
    "learn_sofa.py",
    "validate_results.py",
    "inspect_results.py",
]

for name in scripts:
    script_path = PROJECT_ROOT / "src" / "core" / name

    print(f"\nRunning {name}...", flush=True)

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
    )

print("\nOval simulation and checks completed.")