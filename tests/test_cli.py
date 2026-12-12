import subprocess
import sys


def test_cli_help():
    """The CLI exposes expected subcommands."""
    result = subprocess.run(
        [sys.executable, "-m", "voicepaw2", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "prepare" in result.stdout
    assert "train" in result.stdout
    assert "arena" in result.stdout
    assert "convert" in result.stdout
