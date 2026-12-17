"""Pack the project for Colab.

Writes
  dist/PhysicsLab-Agent.zip                      code + data (no venv, caches, scratch results)
  dist/PhysicsLab_Agent_Colab_bundle.ipynb       the Colab notebook with the zip embedded,
                                                 so only ONE file has to be uploaded to Colab
"""
import base64
import copy
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
SKIP_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", "results_tmp", "dist", "results"}

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if p.is_dir() or SKIP_DIRS & set(rel.parts) or p.suffix == ".zip":
            continue
        z.write(p, f"PhysicsLab-Agent/{rel.as_posix()}")
DIST.mkdir(exist_ok=True)
(DIST / "PhysicsLab-Agent.zip").write_bytes(buf.getvalue())

nb = json.loads((ROOT / "notebooks" / "PhysicsLab_Agent_Colab.ipynb").read_text(encoding="utf-8"))
bundle_cell = {
    "cell_type": "code", "execution_count": None, "outputs": [],
    "metadata": {"cellView": "form"},
    "source": ["#@title Embedded project bundle (run this cell first)\n",
               f"BUNDLE_B64 = \"{base64.b64encode(buf.getvalue()).decode()}\"\n",
               "print('bundle loaded:', len(BUNDLE_B64) * 3 // 4, 'bytes')"],
}
bundled = copy.deepcopy(nb)
bundled["cells"].insert(1, bundle_cell)
(DIST / "PhysicsLab_Agent_Colab_bundle.ipynb").write_text(json.dumps(bundled, indent=1), encoding="utf-8")
for f in sorted(DIST.iterdir()):
    print(f, f"{f.stat().st_size / 1e6:.2f} MB")
