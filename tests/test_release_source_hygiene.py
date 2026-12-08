from pathlib import Path
import re


ROOT = Path(__file__).parents[1]


def test_release_has_no_internal_absolute_paths():
    assert (ROOT / ".gitignore").is_file()

    roots = ("home", "workspace", "users", "data", "mnt")
    absolute_path = re.compile(r"(?<![\w./])/(?:" + "|".join(roots) + r")/", re.I)
    for path in ROOT.rglob("*"):
        if any(part in {".git", "__pycache__", ".pytest_cache", "build", "dist"}
               for part in path.relative_to(ROOT).parts):
            continue
        if not path.is_file() or path.suffix not in {
            ".md",
            ".py",
            ".sh",
            ".toml",
            ".txt",
            ".env",
            ".yaml",
            ".yml",
        }:
            continue
        text = path.read_text(errors="ignore")
        assert not absolute_path.search(text), "{} contains an internal absolute path".format(path)
