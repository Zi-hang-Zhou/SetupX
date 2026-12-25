#!/usr/bin/env python3
"""
Reuse the claude_code base image to launch a dedicated container for a single
repository and run Claude Code.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import docker
from dotenv import load_dotenv
from docker.errors import ImageNotFound


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLAUDE_DIR = Path(__file__).resolve().parent
IMAGE_FINGERPRINT_LABEL = "ai.setup_agent.claude_runner_fingerprint"

load_dotenv(PROJECT_ROOT / ".env", override=True)
load_dotenv(PROJECT_ROOT / ".env.local", override=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run claude code inside Docker")
    parser.add_argument("--repository", required=True)
    parser.add_argument("--repo-url", required=True)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--task-file", required=True)
    return parser.parse_args()


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing environment variable: {name}")
    return value


def get_env_value(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    raise ValueError(f"Missing environment variable; at least one of these must be set: {', '.join(names)}")


def to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def get_exec_timeout_sec() -> int:
    raw = os.getenv("CLAUDE_CODE_EXEC_TIMEOUT_SEC", "").strip()
    if not raw:
        return 3600
    try:
        value = int(raw)
    except ValueError:
        return 3600
    return value if value > 0 else 3600


def build_runner_fingerprint() -> str:
    hasher = hashlib.sha256()
    build_markers = [
        f"CLAUDE_CODE_CLI_NPM_SPEC={os.getenv('CLAUDE_CODE_CLI_NPM_SPEC', '@anthropic-ai/claude-code')}",
        f"CLAUDE_CODE_NPM_REGISTRY={os.getenv('CLAUDE_CODE_NPM_REGISTRY', 'https://registry.npmjs.org')}",
    ]
    for marker in build_markers:
        hasher.update(marker.encode("utf-8"))
        hasher.update(b"\0")

    paths = [
        CLAUDE_DIR / "Dockerfile",
        CLAUDE_DIR / "package.json",
        CLAUDE_DIR / "tsconfig.json",
        *sorted((CLAUDE_DIR / "src").rglob("*")),
    ]
    for path in paths:
        if not path.is_file():
            continue
        relative_path = path.relative_to(CLAUDE_DIR)
        hasher.update(str(relative_path).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def ensure_base_image(client: docker.DockerClient, image_tag: str, rebuild: bool) -> None:
    fingerprint = build_runner_fingerprint()
    if not rebuild:
        try:
            image = client.images.get(image_tag)
            labels = image.labels or {}
            if labels.get(IMAGE_FINGERPRINT_LABEL) == fingerprint:
                return
            print(
                f"Claude Code base image fingerprint mismatch, rebuilding: {image_tag}",
                file=sys.stderr,
            )
        except ImageNotFound:
            pass

    print(f"Building Claude Code base image: {image_tag}", file=sys.stderr)
    build_env = os.environ.copy()
    build_env["DOCKER_BUILDKIT"] = "0"
    build_command = [
        "docker",
        "build",
        "--network",
        "host",
        "-t",
        image_tag,
        "--label",
        f"{IMAGE_FINGERPRINT_LABEL}={fingerprint}",
        "--build-arg",
        f"CLAUDE_CODE_CLI_NPM_SPEC={os.getenv('CLAUDE_CODE_CLI_NPM_SPEC', '@anthropic-ai/claude-code')}",
        "--build-arg",
        f"CLAUDE_CODE_NPM_REGISTRY={os.getenv('CLAUDE_CODE_NPM_REGISTRY', 'https://registry.npmjs.org')}",
        str(CLAUDE_DIR),
    ]
    build_result = subprocess.run(
        build_command,
        text=True,
        capture_output=True,
        env=build_env,
        check=False,
    )
    if build_result.stdout:
        print(build_result.stdout, end="", file=sys.stderr)
    if build_result.stderr:
        print(build_result.stderr, end="", file=sys.stderr)
    if build_result.returncode != 0:
        raise RuntimeError(f"Failed to build base image, exit code={build_result.returncode}")

    image = client.images.get(image_tag)
    print(f"Base image build complete: {image.id[:12]}", file=sys.stderr)


def run_exec(container_id: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    command = [
        "docker",
        "exec",
        container_id,
        "npm",
        "run",
        "benchmark-internal",
        "--",
        *args,
    ]
    with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8") as stdout_file, tempfile.NamedTemporaryFile(
        mode="w+",
        encoding="utf-8",
    ) as stderr_file:
        process = subprocess.Popen(
            command,
            text=True,
            stdout=stdout_file,
            stderr=stderr_file,
        )
        try:
            return_code = process.wait(timeout=get_exec_timeout_sec())
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.wait()
            raise RuntimeError(
                f"claude code execution timed out; still running after {get_exec_timeout_sec()} seconds"
            ) from exc

        stdout_file.flush()
        stderr_file.flush()
        stdout_file.seek(0)
        stderr_file.seek(0)
        return subprocess.CompletedProcess(
            args=command,
            returncode=return_code,
            stdout=stdout_file.read(),
            stderr=stderr_file.read(),
        )


def collect_container_env() -> dict[str, str]:
    env = {
        "ANTHROPIC_AUTH_TOKEN": get_env_value("ANTHROPIC_AUTH_TOKEN", "OPENCODE_API_KEY"),
        "ANTHROPIC_BASE_URL": get_env_value("ANTHROPIC_BASE_URL", "OPENCODE_BASE_URL"),
        "BENCHMARK_WORKSPACE_DIR": os.getenv("BENCHMARK_WORKSPACE_DIR", "/workspace"),
        "IS_SANDBOX": "1",  # lets Claude Code skip permissions as root
    }

    model = get_env_value("CLAUDE_CODE_MODEL", "ANTHROPIC_MODEL", "OPENCODE_MODEL")
    env["CLAUDE_CODE_MODEL"] = model
    env["ANTHROPIC_MODEL"] = model

    optional_names = [
        "ANTHROPIC_SMALL_FAST_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "CLAUDE_CODE_SMALL_FAST_MODEL",
        "CLAUDE_CODE_MAX_TURNS",
        "CLAUDE_CODE_OUTPUT_FORMAT",
    ]
    for name in optional_names:
        value = os.getenv(name, "").strip()
        if value:
            env[name] = value

    if "ANTHROPIC_SMALL_FAST_MODEL" not in env:
        env["ANTHROPIC_SMALL_FAST_MODEL"] = os.getenv("OPENCODE_MODEL", "").strip() or model
    if "CLAUDE_CODE_SMALL_FAST_MODEL" not in env:
        env["CLAUDE_CODE_SMALL_FAST_MODEL"] = env["ANTHROPIC_SMALL_FAST_MODEL"]

    return env


def main() -> int:
    args = parse_args()
    task_prompt = Path(args.task_file).read_text(encoding="utf-8")
    image_tag = os.getenv("CLAUDE_CODE_BASE_IMAGE", "claude-code-benchmark:latest")
    rebuild_image = to_bool(os.getenv("CLAUDE_CODE_REBUILD_IMAGE"), default=False)

    client = docker.from_env()
    ensure_base_image(client, image_tag, rebuild_image)

    container = client.containers.run(
        image_tag,
        command="sleep infinity",
        detach=True,
        working_dir="/runner",
        environment=collect_container_env(),
        network_mode="host",
    )

    try:
        exec_result = run_exec(
            container.id,
            [
                "--repository",
                args.repository,
                "--repo-url",
                args.repo_url,
                "--revision",
                args.revision,
                "--task-prompt",
                task_prompt,
            ],
        )
        if exec_result.stdout:
            print(exec_result.stdout, end="")
        if exec_result.stderr:
            print(exec_result.stderr, end="", file=sys.stderr)
        if exec_result.returncode != 0:
            raise RuntimeError(f"claude code execution failed, exit code={exec_result.returncode}")

        print(f"container_id={container.id}")
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        container.remove(force=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
