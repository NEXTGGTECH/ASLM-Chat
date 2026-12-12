# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import sys
from pathlib import Path


# Tool directory, repository root and the two roots that make up the sandbox namespace package.
TOOL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOL_ROOT.parent.parent
SANDBOX_ROOT = REPO_ROOT / "Tools" / "mcp-sandbox"

# Let tests import the application and the sandbox temporal runtime directly.
for path in (REPO_ROOT, SANDBOX_ROOT / "supervisor", SANDBOX_ROOT / "src"):
    entry = str(path)
    if entry not in sys.path:
        sys.path.insert(0, entry)
