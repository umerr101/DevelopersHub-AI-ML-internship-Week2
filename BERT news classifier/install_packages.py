"""
install_packages.py
-------------------
Resumable package installer that works around flaky network connections.

Strategy:
  1. Use `pip install --dry-run --report` to resolve all wheel URLs
  2. Download each wheel using curl.exe (supports -C - resume from partial download)
  3. Install all wheels from local directory with pip --no-index

Usage:
    .venv\Scripts\python.exe install_packages.py
"""

import os
import sys
import json
import subprocess
import time
from pathlib import Path

# Force UTF-8 output on Windows to avoid emoji encoding errors
if sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

PYTHON  = sys.executable
WHEELS  = Path("./wheels")
WHEELS.mkdir(exist_ok=True)

PACKAGES = [
    "transformers",
    "datasets",
    "scikit-learn",
    "gradio",
    "accelerate",
]

# ── Step 1: Resolve URLs via pip --report ────────────────────────────────────
def resolve_urls(packages):
    print("=" * 60)
    print("Resolving package URLs …")
    print("=" * 60)
    report_file = Path("./pip_report.json")

    result = subprocess.run(
        [PYTHON, "-m", "pip", "install", "--dry-run",
         "--report", str(report_file), "--ignore-installed"] + packages,
        capture_output=True, text=True
    )

    if not report_file.exists():
        print("ERROR: pip report not generated. pip output:")
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        sys.exit(1)

    with open(report_file, encoding="utf-8") as f:
        report = json.load(f)
    report_file.unlink(missing_ok=True)

    items = []
    for item in report.get("install", []):
        info = item.get("download_info", {})
        url  = info.get("url", "")
        if not url:
            continue
        url_clean = url.split("#")[0]
        filename  = url_clean.split("/")[-1]
        items.append({
            "name":     item.get("metadata", {}).get("name", "unknown"),
            "version":  item.get("metadata", {}).get("version", ""),
            "url":      url_clean,
            "filename": filename,
        })
    return items

# ── Step 2: Download with curl.exe (resume support) ─────────────────────────
def download_with_curl(url, dest: Path, max_attempts=30):
    print(f"\n  Downloading {dest.name} …")
    for attempt in range(1, max_attempts + 1):
        existing = dest.stat().st_size if dest.exists() else 0
        if existing:
            print(f"    Resuming from {existing/1024/1024:.1f} MB (attempt {attempt})")
        else:
            print(f"    Starting fresh (attempt {attempt})")

        result = subprocess.run(
            ["curl.exe",
             "-L",           # follow redirects
             "-C", "-",      # resume
             "--retry", "5",
             "--retry-delay", "3",
             "--connect-timeout", "30",
             "--max-time", "120",
             "-o", str(dest),
             url],
            capture_output=True, text=True
        )

        if result.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
            size_mb = dest.stat().st_size / 1024 / 1024
            print(f"    [OK] {dest.name} ({size_mb:.1f} MB)")
            return True
        else:
            print(f"    [WARN] curl exit code {result.returncode}: {result.stderr[-200:]}")
            time.sleep(3)

    print(f"    [FAIL] Failed to download {dest.name} after {max_attempts} attempts")
    return False

# ── Step 3: Install from local wheels ────────────────────────────────────────
def install_from_local(wheels_dir: Path):
    print("\n" + "=" * 60)
    print("Installing from local wheels …")
    print("=" * 60)
    result = subprocess.run(
        [PYTHON, "-m", "pip", "install",
         "--no-index",
         "--find-links", str(wheels_dir),
         "--no-deps"] + PACKAGES,
        capture_output=False
    )
    return result.returncode == 0

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    # Resolve all wheel URLs
    items = resolve_urls(PACKAGES)
    print(f"\nFound {len(items)} packages to download:\n")
    for it in items:
        print(f"  {it['name']}=={it['version']}")

    # Download each wheel
    print()
    failed = []
    for it in items:
        dest = WHEELS / it["filename"]
        if dest.exists():
            size = dest.stat().st_size
            # skip if file looks complete (> 10 KB)
            if size > 10_240:
                print(f"  [SKIP] {it['filename']} already downloaded ({size/1024/1024:.1f} MB)")
                continue
        ok = download_with_curl(it["url"], dest)
        if not ok:
            failed.append(it["name"])

    if failed:
        print(f"\n[FAIL] Failed to download: {failed}")
        sys.exit(1)

    # Install all at once from local wheels
    print("\n" + "=" * 60)
    print("All wheels downloaded. Installing …")
    print("=" * 60)
    result = subprocess.run(
        [PYTHON, "-m", "pip", "install",
         "--find-links", str(WHEELS),
         "--retries", "0"] + PACKAGES,
        capture_output=False
    )

    if result.returncode == 0:
        print("\n[SUCCESS] All packages installed successfully!")
        print("   Run `python train.py` to start fine-tuning.")
    else:
        print("\n[FAIL] Installation failed. Check output above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
