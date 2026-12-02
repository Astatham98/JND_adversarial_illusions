"""Google Colab CLI batch runner with guaranteed runtime teardown (Google AI Pro guard).

Drives the official ``google-colab-cli`` (``colab``) lifecycle:
1. ``colab new -s <session> --gpu <GPU>`` (provisions VM, unless ``--reuse_session``)
2. ``colab drivemount -s <session>`` (mounts Google Drive, unless ``--no_drivemount``)
3. ``colab exec -s <session>`` piping an IPython ``%%bash`` cell over stdin
4. ``colab stop -s <session>`` inside a ``finally:`` block (unless ``--keep``) so you
   never leak Google AI Pro compute units on errors or disconnects.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import uuid
from typing import Callable, List, Optional


DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/jnd_illusions"
DEFAULT_REPO_URL = "https://github.com/Astatham98/JND_adversarial_illusions.git"


def build_remote_bash_cell(
    repo_dir: str,
    drive_root: str,
    command: str,
    *,
    repo_url: str = DEFAULT_REPO_URL,
    install_requirements: bool = False,
) -> str:
    """Compose the IPython ``%%bash`` cell piped to ``colab exec``."""
    q_drive = shlex.quote(drive_root)
    q_repo = shlex.quote(repo_dir)
    q_url = shlex.quote(repo_url)

    lines = [
        "%%bash",
        "set -euo pipefail",
        f"mkdir -p {q_drive}/checkpoints {q_drive}/runs",
        f"if [ ! -d {q_repo} ]; then git clone {q_url} {q_repo}; fi",
        f"cd {q_repo}",
    ]
    if install_requirements:
        lines.append("pip install --progress-bar off -r colab/requirements_colab.txt")
    # Symlink persistent checkpoints, AudioCLIP weights, and datasets from Drive when present
    lines.extend(
        [
            f"ln -sfn {q_drive}/checkpoints .checkpoints",
            f"if [ -f {q_drive}/bpe/AudioCLIP-Full-Training.pt ]; then "
            f"ln -sfn {q_drive}/bpe/AudioCLIP-Full-Training.pt bpe/AudioCLIP-Full-Training.pt; fi",
            f"if [ -d {q_drive}/data ]; then ln -sfn {q_drive}/data data; fi",
            command,
        ]
    )
    return "\n".join(lines) + "\n"


def build_colab_new_args(
    gpu: str,
    session: str,
    *,
    cli_bin: str = "colab",
    high_mem: bool = False,
) -> List[str]:
    args = [cli_bin, "new", "-s", session, "--gpu", gpu]
    if high_mem:
        args.append("--high-mem")
    return args


def build_colab_drivemount_args(
    session: str,
    *,
    cli_bin: str = "colab",
) -> List[str]:
    return [cli_bin, "drivemount", "-s", session]


def build_colab_exec_args(
    session: str,
    *,
    cli_bin: str = "colab",
    timeout: int = 1800,
) -> List[str]:
    return [cli_bin, "exec", "-s", session, "--timeout", str(int(timeout))]


def build_colab_stop_args(
    session: str,
    *,
    cli_bin: str = "colab",
) -> List[str]:
    return [cli_bin, "stop", "-s", session]


def _default_runner(cmd: List[str], stdin_text: Optional[str] = None) -> int:
    env = os.environ.copy()
    # Guard against cold kernel WebSocket timeouts (#285) and long 503 retry stalls (#236)
    env.setdefault("REQUEST_TIMEOUT", "60")
    env.setdefault("COLAB_CLI_RETRY_BACKOFF", "2")
    return int(
        subprocess.run(
            cmd,
            input=stdin_text,
            text=True,
            env=env,
            check=False,
        ).returncode
    )


def run_colab_job(
    gpu: str,
    command: str,
    *,
    repo_dir: str = "/content/JND_adversarial_illusions",
    repo_url: str = DEFAULT_REPO_URL,
    drive_root: str = DEFAULT_DRIVE_ROOT,
    install_requirements: bool = False,
    cli_bin: str = "colab",
    session: Optional[str] = None,
    high_mem: bool = False,
    mount_drive: bool = True,
    reuse_session: bool = False,
    keep_alive: bool = False,
    timeout: int = 1800,
    dry_run: bool = False,
    runner: Optional[Callable[[List[str], Optional[str]], int]] = None,
) -> int:
    """Execute a command on a Colab GPU via ``google-colab-cli`` with guaranteed teardown."""
    if not dry_run and runner is None and shutil.which(cli_bin) is None:
        raise FileNotFoundError(
            f"Colab CLI executable '{cli_bin}' was not found on PATH. "
            "Install it with `uv tool install google-colab-cli` or `pip install google-colab-cli`."
        )

    exec_runner = runner if runner is not None else _default_runner
    session_name = session or f"jnd-{uuid.uuid4().hex[:6]}"

    new_args = build_colab_new_args(gpu, session_name, cli_bin=cli_bin, high_mem=high_mem)
    mount_args = build_colab_drivemount_args(session_name, cli_bin=cli_bin)
    exec_args = build_colab_exec_args(session_name, cli_bin=cli_bin, timeout=timeout)
    stop_args = build_colab_stop_args(session_name, cli_bin=cli_bin)
    bash_cell = build_remote_bash_cell(
        repo_dir=repo_dir,
        drive_root=drive_root,
        command=command,
        repo_url=repo_url,
        install_requirements=install_requirements,
    )

    if dry_run:
        if not reuse_session:
            print("DRY RUN NEW:  ", " ".join(shlex.quote(a) for a in new_args))
        if mount_drive:
            print("DRY RUN MOUNT:", " ".join(shlex.quote(a) for a in mount_args))
        print("DRY RUN EXEC: ", " ".join(shlex.quote(a) for a in exec_args))
        print("--- STDIN ---\n" + bash_cell.rstrip() + "\n--- END STDIN ---")
        if not keep_alive:
            print("DRY RUN STOP: ", " ".join(shlex.quote(a) for a in stop_args))
        return 0

    exit_code = 1
    session_active = reuse_session
    try:
        if not reuse_session:
            new_rc = int(exec_runner(new_args, None))
            if new_rc != 0:
                return new_rc
            session_active = True

        if mount_drive:
            mount_rc = int(exec_runner(mount_args, None))
            if mount_rc != 0:
                return mount_rc

        exit_code = int(exec_runner(exec_args, bash_cell))
    finally:
        # Always terminate runtime unless explicitly kept alive (protects 200 CU/month budget)
        if session_active and not keep_alive:
            stop_rc = int(exec_runner(stop_args, None))
            if stop_rc != 0:
                print(
                    f"WARNING: `{cli_bin} stop -s {session_name}` returned exit code {stop_rc}; "
                    "verify runtime is stopped with `colab sessions`!"
                )
    return exit_code


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a resumable job on Colab GPU with auto-teardown.")
    parser.add_argument(
        "--gpu",
        default="T4",
        choices=["T4", "L4", "A100", "H100"],
        help="Colab GPU tier (default: T4).",
    )
    parser.add_argument("--cmd", required=True, help="Shell command to execute inside the repo on Colab.")
    parser.add_argument("--session", "-s", default=None, help="Colab session name (auto-generated if omitted).")
    parser.add_argument("--repo_dir", default="/content/JND_adversarial_illusions")
    parser.add_argument("--repo_url", default=DEFAULT_REPO_URL)
    parser.add_argument("--drive_root", default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--install_reqs", action="store_true", help="Install colab/requirements_colab.txt.")
    parser.add_argument("--high_mem", action="store_true", help="Request a high-RAM machine shape.")
    parser.add_argument("--no_drivemount", action="store_true", help="Skip `colab drivemount` (e.g. already mounted).")
    parser.add_argument("--reuse_session", action="store_true", help="Reuse an existing `-s` session instead of `colab new`.")
    parser.add_argument("--keep", action="store_true", help="Keep the session alive after completion (do not auto-stop).")
    parser.add_argument("--timeout", type=int, default=1800, help="Kernel silence timeout in seconds for `colab exec` (default: 1800).")
    parser.add_argument("--cli_bin", default="colab", help="google-colab-cli executable name.")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    rc = run_colab_job(
        gpu=args.gpu,
        command=args.cmd,
        repo_dir=args.repo_dir,
        repo_url=args.repo_url,
        drive_root=args.drive_root,
        install_requirements=args.install_reqs,
        cli_bin=args.cli_bin,
        session=args.session,
        high_mem=args.high_mem,
        mount_drive=not args.no_drivemount,
        reuse_session=args.reuse_session,
        keep_alive=args.keep,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
