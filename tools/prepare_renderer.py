"""Create an isolated nvdiffrast_acc64 copy for the solver."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

FILES = Path(__file__).resolve().parents[1] / "third_party" / "nvdiffrast"


def verify(root, index, version):
    for name, digests in index.items():
        p = root / name
        if (
            not p.resolve().is_relative_to(root.resolve())
            or not p.is_file()
            or hashlib.sha256(p.read_bytes()).hexdigest() != digests[version]
        ):
            raise ValueError(
                f"{name} does not match the expected build. Use NVlabs/nvdiffrast v0.3.3."
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, default=Path(".mira_deps"))
    a = p.parse_args()
    spec = importlib.util.find_spec("nvdiffrast")
    if spec is None:
        raise SystemExit("Install nvdiffrast v0.3.3 first.")
    src = Path(spec.origin).resolve().parent
    index = json.loads((FILES / "hashes.json").read_text())
    verify(src, index, 0)
    root = a.target.resolve()
    dst = root / "nvdiffrast_acc64"
    if dst.exists():
        verify(dst, index, 1)
        print("Already verified", dst)
        return
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp) / "build"
        for name in index:
            (work / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src / name, work / name)
        subprocess.run(
            ["patch", "--batch", "-p1", "-i", str(FILES / "acc64.diff")], cwd=work, check=True
        )
        verify(work, index, 1)
        shutil.copyfile(FILES / "LICENSE.txt", work / "LICENSE.txt")
        work.rename(dst)
    print("Verified", dst)


if __name__ == "__main__":
    main()
