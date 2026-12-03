"""Inventory an explicitly prepared local bundle. Never download or execute artifacts."""
import argparse
import json
from pathlib import Path

from check_offline import sha256_file


def build_manifest(root):
    root = Path(root).resolve()
    paths = [root / "requirements.lock"]
    for directory in ("wheelhouse", "models"):
        paths.extend(path for path in (root / directory).rglob("*") if path.is_file())
    artifacts = []
    for path in sorted(set(paths)):
        if root not in path.resolve().parents or not path.is_file():
            raise ValueError(f"Отсутствующий файл или symlink за пределы пакета: {path}")
        artifacts.append({"path": path.relative_to(root).as_posix(),
                          "size": path.stat().st_size, "sha256": sha256_file(path)})
    return {"schema": 1, "status": "inventoried_not_runtime_tested", "artifacts": artifacts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Выходной manifest уже существует; укажите новое имя")
    manifest = build_manifest(args.root)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
