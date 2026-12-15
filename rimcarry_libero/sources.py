"""Check the code and assets used by the two upstream projects."""

from hashlib import sha256
from pathlib import Path


def digest(root, pattern):
    h = sha256()
    n = 0
    for p in sorted(root.glob(pattern), key=lambda p: p.relative_to(root).as_posix()):
        if ".git" in p.parts or "__pycache__" in p.parts or not p.is_file():
            continue
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(sha256(p.read_bytes()).digest())
        n += 1
    return n, h.hexdigest()


def main():
    import os

    import roboeval
    import yaml

    lib = Path(os.environ["LIBERO_ROOT"]).resolve(strict=True)
    settings = Path(os.environ["LIBERO_CONFIG_PATH"])
    expected = (
        (lib, "**/*", 1116, "0afb778a3c1511d64450af8bccde021cf72cd8fc13cf5726de532a7a4d7b4111"),
        (
            Path(roboeval.__file__).parent,
            "**/*.py",
            19,
            "e72bad8b81bd318ca8a736c3ad60f12bc9d1fcc93082502ba3b9ab5526b7eee0",
        ),
    )
    for folder, pattern, n, key in expected:
        name = folder.name
        count, actual = digest(folder, pattern)
        print(name, count, actual)
        if (count, actual) != (n, key):
            raise RuntimeError(f"Check {name} revision and use a clean checkout with LF endings")

    root = lib / "libero" / "libero"
    settings.mkdir(parents=True, exist_ok=True)
    unused = settings / "datasets"
    unused.mkdir(exist_ok=True)
    cfg = {
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "assets": str(root / "assets"),
        "init_states": str(root / "init_files"),
        "datasets": str(unused),
    }
    out = settings / "config.yaml"
    if out.exists():
        if yaml.safe_load(out.read_text(encoding="utf-8")) != cfg:
            raise RuntimeError("Select an unused LIBERO_CONFIG_PATH")
    else:
        with out.open("x", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)


if __name__ == "__main__":
    main()
