import tempfile
import unittest
from pathlib import Path

from scripts.check_changelog import check_changelog, has_version_entry


class TestChangelogCheck(unittest.TestCase):

    def test_project_has_an_entry_for_current_version(self):
        root = Path(__file__).resolve().parents[1]
        version = check_changelog(root)
        self.assertTrue(version)

    def test_missing_version_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproject.toml").write_text(
                '[project]\nversion = "1.2.3"\n',
                encoding="utf-8",
            )
            (root / "CHANGELOG.md").write_text(
                "# Changelog\n\n## [1.2.2] - 2026-01-01\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "1.2.3"):
                check_changelog(root)

    def test_supported_heading_forms(self):
        self.assertTrue(has_version_entry("## 1.2.3\n", "1.2.3"))
        self.assertTrue(has_version_entry("## [1.2.3] - 2026-01-01\n", "1.2.3"))
        self.assertTrue(has_version_entry("## v1.2.3\n", "1.2.3"))
        self.assertFalse(has_version_entry("## 1.2.30\n", "1.2.3"))


if __name__ == "__main__":
    unittest.main()
