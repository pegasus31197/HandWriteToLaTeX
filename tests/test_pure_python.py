"""normalize、metrics、vocab 與腳本必須是純 Python：import 後不可載入 torch。"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    "src.data.inkml",
    "src.data.labels",
    "src.data.normalize",
    "src.data.render",
    "src.data.vocab",
    "src.eval.metrics",
    "scripts.analyze_errors",
    "scripts.build_vocab",
    "scripts.fetch_crohme",
    "scripts.fetch_crohme_dev",
    "scripts.fetch_mathwriting",
    "scripts.inventory_labels",
    "scripts.prepare_crohme",
    "scripts.prepare_crohme_dev",
    "scripts.prepare_mathwriting",
    "scripts.seen_overlap",
]


def test_modules_do_not_import_torch():
    code = (
        "import importlib, sys\n"
        f"for name in {MODULES!r}:\n"
        "    importlib.import_module(name)\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
