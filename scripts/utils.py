from pathlib import Path

ROOT = Path(__file__).parent.parent


def require_files(*paths: Path, hint: str = "") -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        msg = "missing required file(s):\n" + "\n".join(f"    - {p.relative_to(ROOT)}" for p in missing)
        if hint:
            msg += f"\n  {hint}"
        raise FileNotFoundError(msg)
