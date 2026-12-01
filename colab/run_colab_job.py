"""Google Colab CLI batch runner with guaranteed runtime teardown (Google AI Pro guard).

Launches a remote command on a Colab GPU (e.g., A100-40G or L4) via ``google-colab-cli``,
mounts/syncs persistent checkpoints and chunk outputs to Google Drive, and ALWAYS shuts
down the Colab runtime in a ``finally`` block to prevent compute-unit billing lag.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
from typing import Callable, List, Optional


DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/jnd_illusions"


def build_remote_shell_command(
    repo_dir: str,
    drive_root: str,
    command: str,
    *,
    install_requirements: bool = False,
) -> str:
    """Compose the remote shell script executed inside the Colab GPU runtime."""
    steps = [
        "set -euo pipefail",
        f"mkdir -p {shlex.quote(drive_root)}/checkpoints {shlex.quote(drive_root)}/runs",
        f"cd {shlex.quote(repo_dir)}",
    ]
    if install_requirements:
        steps.append("pip install -q -r colab/requirements_colab.txt")
    # Symlink persistent checkpoint/output directories to Google Drive so chunks survive disconnects
    steps.append(f"ln -sfn {shlex.quote(drive_root)}/checkpoints .checkpoints")
    steps.append(command)
    return " && ".join(steps)


def build_colab_cli_exec_args(
    gpu: str,
    remote_cmd: str,
    *,
    cli_bin: str = "colab",
    runtime_name: Optional[str] = None,
) -> List[str]:
    args = [cli_bin, "exec", "--gpu", gpu]
    if runtime_name:
        args.extend(["--runtime", runtime_name])
    args.extend(["--", "bash", "-lc", remote_cmd])
    return args


def build_colab_cli_stop_args(
    *,
    cli_bin: str = "colab",
    runtime_name: Optional[str] = None,
) -> List[str]:
    args = [cli_bin, "stop"]
    if runtime_name:
        args.extend(["--runtime", runtime_name])
    return args


def run_colab_job(
    gpu: str,
    command: str,
    *,
    repo_dir: str = "/content/JND_adversarial_illusions",
    drive_root: str = DEFAULT_DRIVE_ROOT,
    install_requirements: bool = False,
    cli_bin: str = "colab",
    runtime_name: Optional[str] = None,
    dry_run: bool = False,
    runner: Callable[[List[str]], int] = lambda cmd: subprocess.run(cmd, check=False).returncode,
) -> int:
    """Execute a command on Colab via CLI and guarantee runtime termination on exit or error."""
    remote_cmd = build_remote_shell_command(
        repo_dir=repo_dir,
        drive_root=drive_root,
        command=command,
        install_requirements=install_requirements,
    )
    exec_args = build_colab_cli_exec_args(gpu, remote_cmd, cli_bin=cli_bin, runtime_name=runtime_name)
    stop_args = build_colab_cli_stop_args(cli_bin=cli_bin, runtime_name=runtime_name)

    if dry_run:
        print("DRY RUN EXEC:", " ".join(shlex.quote(a) for a in exec_args))
        print("DRY RUN STOP:", " ".join(shlex.quote(a) for a in stop_args))
        return 0

    exit_code = 1
    try:
        exit_code = int(runner(exec_args))
    finally:
        # Always terminate runtime to protect Google AI Pro's 200 CU/month budget
        stop_rc = int(runner(stop_args))
        if stop_rc != 0:
            print(f"WARNING: Colab runtime stop returned exit code {stop_rc}; verify runtime is stopped!")
    return exit_code


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a resumable job on Colab GPU with auto-teardown.")
    parser.add_argument("--gpu", default="A100", choices=["T4", "L4", "A100"], help="Colab GPU tier (Google AI Pro).")
    parser.add_argument("--cmd", required=True, help="Shell command to execute inside the repo on Colab.")
    parser.add_argument("--repo_dir", default="/content/JND_adversarial_illusions")
    parser.add_argument("--drive_root", default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--install_reqs", action="store_true")
    parser.add_argument("--cli_bin", default="colab", help="google-colab-cli executable name.")
    parser.add_argument("--runtime", default=None, help="Optional named Colab runtime.")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    rc = run_colab_job(
        gpu=args.gpu,
        command=args.cmd,
        repo_dir=args.repo_dir,
        drive_root=args.drive_root,
        install_requirements=args.install_reqs,
        cli_bin=args.cli_bin,
        runtime_name=args.runtime,
        dry_run=args.dry_run,
    )
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
