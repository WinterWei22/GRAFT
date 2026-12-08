from pathlib import Path
import subprocess

ROOT = Path(__file__).parents[1]


def test_only_reranking_entrypoints_are_shipped():
    names = {"train_graft.sh", "infer_graft.py"}
    assert {p.name for p in (ROOT / "scripts").iterdir() if p.is_file()} == names
    readme = (ROOT / "README.md").read_text()
    assert len(readme.splitlines()) <= 70
    for name in names:
        assert "scripts/" + name in readme
    assert {p.name for p in (ROOT / "configs").iterdir() if p.is_dir() and any(p.iterdir())} == {"grpo"}

def test_public_grpo_profiles_define_every_launcher_variable():
    launcher = (ROOT / "scripts/train_graft.sh").read_text()
    required_block = launcher.split("required_variables=(", 1)[1].split(")", 1)[0]
    required = {
        line.strip()
        for line in required_block.splitlines()
        if line.strip()
    }
    for profile in (
        "lightweight.env",
        "balanced.env",
        "larger_context.env",
    ):
        command = (
            "set -a; source configs/grpo/{}; "
            "for name in {}; do "
            "if [[ -z \"${{!name:-}}\" ]]; then exit 7; fi; "
            "done"
        ).format(profile, " ".join(sorted(required)))
        result = subprocess.run(
            ["bash", "-c", command],
            cwd=ROOT,
            check=False,
        )
        assert result.returncode == 0, profile
