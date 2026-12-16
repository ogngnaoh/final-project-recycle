"""Check optional frontend patches in temporary copies; never edit the checkout."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

BASE_REF = "27a30f0be34f6640948bf8acec862859c4cc44ec"
FILES = (
    "frontend/static/js/scan.js",
    "frontend/static/css/style.css",
    "frontend/templates/index.html",
)
NEW_SCRIPT = "frontend/static/js/webcam-capture.js"


def prepare(root, target):
    """Extract only the frozen frontend files into an independent scratch repo."""
    subprocess.run(["git", "init", "-q", str(target)], check=True)
    for name in FILES:
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            subprocess.check_output(["git", "show", f"{BASE_REF}:{name}"], cwd=root)
        )


def apply(target, patch):
    """Require a clean patch application, without fuzzy matching or reject files."""
    subprocess.run(["git", "apply", "--check", str(patch)], cwd=target, check=True)
    subprocess.run(["git", "apply", str(patch)], cwd=target, check=True)


def main():
    """Verify both application orders and execute synthetic browser-boundary tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default="node", help="Node.js 18+ executable")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    framing = root / "backend/frontend-webcam-capture.patch"
    confidence = root / "backend/frontend-confidence-label.patch"
    with tempfile.TemporaryDirectory(prefix="ecosort-capture-check-") as directory:
        first, second = Path(directory) / "first", Path(directory) / "second"
        for target, patches in (
            (first, (framing, confidence)),
            (second, (confidence, framing)),
        ):
            prepare(root, target)
            for patch in patches:
                apply(target, patch)
        for name in (*FILES, NEW_SCRIPT):
            if (first / name).read_bytes() != (second / name).read_bytes():
                raise ValueError(f"Patch order changes {name}")
        for name in (NEW_SCRIPT, FILES[0]):
            subprocess.run([args.node, "--check", str(first / name)], check=True)
        subprocess.run(
            [args.node, "--test", str(root / "backend/tests/webcam_capture.test.cjs")],
            env={**os.environ, "CAPTURE_SCRIPT": str(first / NEW_SCRIPT)},
            check=True,
        )
    print("Both patch orders produce identical files; capture checks passed.")


if __name__ == "__main__":
    main()
