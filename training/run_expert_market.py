"""run_market.py with the expert policies registered (scripted agents with strategy expert_*).

    python training/run_expert_market.py --config configs/haggle_test.yaml --launch-vllm
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.expert import register  # noqa: E402

register()
sys.argv[0] = str(ROOT / "run_market.py")
import runpy  # noqa: E402
runpy.run_path(str(ROOT / "run_market.py"), run_name="__main__")
