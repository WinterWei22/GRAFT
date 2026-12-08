import os
import re
import subprocess
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "train_graft.sh"


def test_shell_syntax():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_missing_values_fail_before_launch():
    env = {"PATH": os.environ["PATH"]}
    run = subprocess.run(
        ["bash", str(SCRIPT)],
        env=env,
        text=True,
        capture_output=True,
    )
    assert run.returncode != 0
    assert "Missing required environment variable" in run.stderr


def test_memory_and_trainer_choices_are_caller_supplied():
    text = SCRIPT.read_text()
    for name in (
        "VERL_CONFIG_LAYOUT",
        "USE_DYNAMIC_BATCH_SIZE",
        "LAYERED_SUMMON",
        "CRITIC_WARMUP_STEPS",
        "ROLLOUT_TOP_K",
        "ROLLOUT_TOP_P",
        "ROLLOUT_IGNORE_EOS",
    ):
        assert name in text


def test_supports_single_verl_reward_layout():
    text = SCRIPT.read_text()
    assert "reward.custom_reward_function.path" in text
    assert "custom_reward_function.path" in text
    assert "reward.reward_manager.name" in text
    assert "reward_model.reward_manager" not in text


def _rendered_launch(layout):
    text = SCRIPT.read_text()
    block = re.search(r"required_variables=\(\n(.*?)\n\)", text, re.S)
    assert block is not None
    names = [line.strip() for line in block.group(1).splitlines() if line.strip()]
    env = {"PATH": os.environ["PATH"], **{name: "x" for name in names}}
    env["PYTHON_BIN"] = "/bin/echo"
    env["VERL_CONFIG_LAYOUT"] = layout
    return subprocess.run(
        ["bash", str(SCRIPT)],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    ).stdout


def test_current_layout_renders_current_reward_arguments():
    output = _rendered_launch("current")
    assert "reward.custom_reward_function.path=" in output
    assert "reward.reward_manager.name=naive" in output
    assert "+trainer.mode=standard" not in output
