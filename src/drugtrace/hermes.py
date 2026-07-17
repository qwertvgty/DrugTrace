from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass
from typing import Protocol

from drugtrace.config import Settings


class HermesExecutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class HermesInvocation:
    profile: str
    model: str | None
    prompt: str
    stdout: str
    stderr: str
    exit_code: int
    duration_ms: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    token_usage_estimated: bool


class AgentRunner(Protocol):
    async def run(
        self, profile: str, prompt: str, model: str | None = None
    ) -> HermesInvocation: ...


def estimate_tokens(text: str) -> int:
    # Deliberately conservative fallback for providers that omit usage metadata.
    return max(1, (len(text) + 3) // 4)


def _usage_from_stderr(stderr: str) -> tuple[int, int] | None:
    match = re.search(
        r"input_tokens[=:]\s*(\d+).*?output_tokens[=:]\s*(\d+)",
        stderr,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


class HermesRunner:
    """Runs Hermes in one-shot mode without a shell and captures its audit envelope."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def command(self, profile: str, prompt: str, model: str | None) -> list[str]:
        one_shot_args = ["-z", prompt]
        if self.settings.hermes_toolsets:
            one_shot_args.extend(["-t", self.settings.hermes_toolsets])
        if model:
            one_shot_args.extend(["--model", model])
        if self.settings.hermes_docker_container:
            profile_home = f"{self.settings.hermes_docker_home.rstrip('/')}/profiles/{profile}"
            return [
                "docker",
                "exec",
                "-e",
                f"HERMES_HOME={profile_home}",
                self.settings.hermes_docker_container,
                self.settings.hermes_cli,
                *one_shot_args,
            ]
        hermes_args = [self.settings.hermes_cli, "--profile", profile, *one_shot_args]
        if not self.settings.hermes_use_wsl:
            return hermes_args
        command = ["wsl.exe"]
        if self.settings.hermes_wsl_distro:
            command.extend(["--distribution", self.settings.hermes_wsl_distro])
        command.extend(["--exec", *hermes_args])
        return command

    async def run(self, profile: str, prompt: str, model: str | None = None) -> HermesInvocation:
        command = self.command(profile, prompt, model)
        started = time.perf_counter()
        environment = os.environ.copy()
        environment["HERMES_SOURCE"] = "tool"
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=environment,
            )
        except OSError as exc:
            raise HermesExecutionError(f"unable to start Hermes: {exc}") from exc
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(), timeout=self.settings.hermes_timeout_seconds
            )
        except TimeoutError as exc:
            process.kill()
            await process.wait()
            raise HermesExecutionError(
                f"Hermes exceeded {self.settings.hermes_timeout_seconds:g}s timeout"
            ) from exc

        stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
        duration_ms = round((time.perf_counter() - started) * 1000)
        usage = _usage_from_stderr(stderr)
        estimated = usage is None
        input_tokens, output_tokens = usage or (
            estimate_tokens(prompt),
            estimate_tokens(stdout),
        )
        invocation = HermesInvocation(
            profile=profile,
            model=model,
            prompt=prompt,
            stdout=stdout,
            stderr=stderr,
            exit_code=process.returncode or 0,
            duration_ms=duration_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            token_usage_estimated=estimated,
        )
        if invocation.exit_code != 0:
            detail = stderr or stdout or "no diagnostic output"
            raise HermesExecutionError(
                f"Hermes exited with code {invocation.exit_code}: {detail[:1000]}"
            )
        if not stdout:
            raise HermesExecutionError("Hermes returned an empty response")
        return invocation
