"""Show one counterfactual pair: same question, one controlled visual change, answer flips.

    python examples/inspect_counterfactual.py artifacts/demo [group_id]
"""
import sys
from pathlib import Path

from safesight.cli import cmd_inspect
from safesight.dataset import Dataset

root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/demo")
cmd_inspect(Dataset.load(root), sys.argv[2] if len(sys.argv) > 2 else None, root / "inspect_pair.png")
