# rpp BQuant downloader (step 5.2). Paste into ONE BQuant notebook cell and run it.
# Edit only the three paths below. It installs nothing and changes nothing in the repo.
#
# Output: a folder and a zip named bq-<UTC time>-<id> in OUT_DIR. Download the .zip from the
# BQuant file browser, then on your PC run:  uv run rpp ingest <workspace> <the .zip>

import sys
from pathlib import Path

REPO_DIR = Path("/project/retirement-portfolio-platform-main")  # folder with pyproject.toml
SPEC = REPO_DIR / "config/bquant/test-universe.yaml"
OUT_DIR = Path("/project/rpp-bundles")

assert (REPO_DIR / "src/rpp/data/bquant/downloader.py").is_file(), f"repo not found at {REPO_DIR}"
for mod in ("pandas", "pyarrow", "yaml"):
    try:
        __import__(mod)
    except ImportError:
        raise SystemExit(
            f"{mod} is missing in this BQuant environment: tell Claude, don't pip install"
        ) from None
sys.path.insert(0, str(REPO_DIR / "src"))

import bql  # noqa: E402

from rpp.data.bquant.downloader import DownloadSpec, remove_partials, run_download  # noqa: E402

bq = bql.Service()
spec = DownloadSpec.from_yaml_text(SPEC.read_text(encoding="utf-8"))
print(f"spec {spec.name}: {len(spec.securities)} securities, {spec.start} to {spec.end}")
remove_partials(OUT_DIR)
zip_path = run_download(bq, spec, OUT_DIR)
