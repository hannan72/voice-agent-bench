"""Make self-contained copies of notebooks that run without access to the GitHub repo.

The setup cell that clones the repo is replaced by one that unpacks the committed code (``git archive`` of HEAD:
``vab/``, ``requirements.txt``, ``LICENSE``), embedded as base64. Upload the result to Kaggle (File > Import
Notebook) or Colab (File > Upload notebook) and run it as usual.

    python tools/make_standalone.py notebooks/05_*.ipynb notebooks/06_*.ipynb --out ../kaggle-runs
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATHS = ["vab", "requirements.txt", "LICENSE"]

KAGGLE_META = {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True,
               "language": "python", "sourceType": "notebook"}

SETUP = '''\
# Self-contained copy of voice-agent-bench: the code is embedded below (commit {commit}), so this notebook does not
# need access to the GitHub repo. Kaggle: Settings > Accelerator "GPU T4 x2", Internet on. Colab: T4 GPU runtime.
import base64, io, os, zipfile
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # Kaggle's T4 x2: measure one GPU, like Colab
CODE_COMMIT = "{commit}"
BUNDLE = """
{bundle}
"""
os.makedirs("voice-agent-bench", exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode("".join(BUNDLE.split())))).extractall("voice-agent-bench")
os.chdir("voice-agent-bench")
print("code commit", CODE_COMMIT, "| files:", sorted(os.listdir(".")))
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
'''


def bundle() -> tuple[str, str]:
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *PATHS], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"uncommitted changes in the bundled paths, commit them first:\n{dirty}")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    data = subprocess.run(["git", "archive", "--format=zip", "HEAD", *PATHS], cwd=ROOT, capture_output=True,
                          check=True).stdout
    return commit, "\n".join(textwrap.wrap(base64.b64encode(data).decode(), 100))


def make(nb_path: Path, out_dir: Path, commit: str, b64: str) -> Path:
    nb = json.loads(nb_path.read_text())
    setup = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "git\", \"clone\"" in "".join(c["source"])]
    if len(setup) != 1:
        raise SystemExit(f"{nb_path.name}: expected exactly one clone cell, found {len(setup)}")
    src = SETUP.format(commit=commit, bundle=b64)
    nb["cells"][setup[0]]["source"] = src.splitlines(keepends=True)
    nb["cells"][setup[0]]["outputs"] = []
    nb["cells"][setup[0]]["execution_count"] = None
    nb.setdefault("metadata", {})["kaggle"] = KAGGLE_META
    out = out_dir / nb_path.name.replace(".ipynb", "_standalone.ipynb")
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("notebooks", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    commit, b64 = bundle()
    for nb in a.notebooks:
        out = make(nb, a.out, commit, b64)
        print(f"{out}  ({out.stat().st_size / 1024:.0f} KB, code commit {commit})")


if __name__ == "__main__":
    main()
