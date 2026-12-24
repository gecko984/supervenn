"""Require the current project version to have a changelog section."""

import re
import sys
import tomllib
from pathlib import Path


def has_version_entry(changelog: str, version: str) -> bool:
    """Return whether the changelog has a level-two heading for this exact version."""
    heading = re.compile(
        rf"^##\s+\[?v?{re.escape(version)}\]?(?:\s+-\s+.*)?\s*$",
        re.MULTILINE,
    )
    return heading.search(changelog) is not None


def check_changelog(root: Path) -> str:
    """Return the project version when it has a matching changelog section."""
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]
    if not isinstance(version, str):
        raise ValueError("project.version in pyproject.toml must be a string")

    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    if not has_version_entry(changelog, version):
        raise ValueError(
            f"CHANGELOG.md has no section for supervenn {version}; "
            "add or rename the release heading before publishing"
        )
    return version


def main() -> int:
    """Run the release-time changelog check from the repository root."""
    root = Path(__file__).resolve().parents[1]
    try:
        version = check_changelog(root)
    except (FileNotFoundError, KeyError, ValueError, tomllib.TOMLDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"CHANGELOG.md has an entry for supervenn {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
