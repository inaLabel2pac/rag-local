"""Verify offline bundle checksums; this does not prove OS-level network isolation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_bundle(root, manifest):
    root = Path(root).resolve()
    errors = []
    if not isinstance(manifest, dict) or manifest.get("schema") != 1:
        return ["Некорректная схема manifest"]
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return ["Автономный пакет не подготовлен: список artifacts пуст"]
    seen = set()
    for item in artifacts:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            errors.append("Некорректная запись artifacts")
            continue
        relative = item["path"]
        path = (root / relative).resolve()
        if (Path(relative).is_absolute() or root not in path.parents or relative in seen):
            errors.append(f"Недопустимый или повторяющийся путь: {relative}")
            continue
        seen.add(relative)
        if not path.is_file():
            errors.append(f"Отсутствует: {relative}")
        elif path.stat().st_size != item.get("size") or sha256_file(path) != item.get("sha256"):
            errors.append(f"Не совпадает размер/SHA-256: {relative}")
    wheels = {str(path.relative_to(root)).replace("\\", "/") for path in (root / "wheelhouse").glob("*.whl")}
    if not wheels:
        errors.append("wheelhouse не содержит wheels")
    if wheels - seen:
        errors.append("В wheelhouse есть wheels без контрольных сумм в manifest")
    if "requirements.lock" not in seen:
        errors.append("requirements.lock отсутствует в manifest")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        manifest_path = args.manifest or args.root / "models_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        errors = verify_bundle(args.root, manifest)
    except (OSError, ValueError, TypeError) as error:
        errors = [str(error)]
    print(json.dumps({"files_verified": not errors, "errors": errors,
                      "network_isolation_tested": False,
                      "models_runtime_tested": False}, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
