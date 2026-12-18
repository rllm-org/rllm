"""ArktorHarness: runs the Arktor CLI headless inside the sandbox.

Arktor takes its model from ``ARKTOR_LLM_*`` env vars, which point it at the
gateway as an OpenAI-compatible provider, and everything else from the
``arktor.yaml`` named by ``ARKTOR_CONFIG``. ``-p`` runs one task
non-interactively, with every tool call auto-approved.

Besides the main agent's calls, Arktor makes model calls for sub-agents and
for compacting context. With ``ARKTOR_LLM_SEND_REQUEST_CONTEXT`` on, each
request carries an ``X-Arktor-Context`` header naming the calling agent and
the call's purpose; list it in ``rllm.gateway.trace_headers`` and
:meth:`ArktorHarness.trace_key` splits every rollout into one trajectory per
agent, compaction and goal check.

``run()`` returns ``None``; the gateway captures every LLM call and the
engine builds the trajectory.
"""

from __future__ import annotations

import json
import shlex
from typing import TYPE_CHECKING

from rllm.harnesses.cli_harness import BaseCliHarness
from rllm.sandbox.protocol import Sandbox
from rllm.types import AgentConfig, Task

if TYPE_CHECKING:
    from rllm_model_gateway.models import TraceRecord

# Arktor counts tokens with tiktoken, which downloads its encodings on first
# use. The install fetches them into _TIKTOKEN_DIR while the sandbox can still
# reach the internet: tasks may run the agent without it.
_INSTALL_SCRIPT = r"""
set -e
export DEBIAN_FRONTEND=noninteractive
if ! { export PATH="$HOME/.local/bin:$PATH"; command -v arktor >/dev/null 2>&1; }; then
    if ! command -v curl >/dev/null 2>&1; then
        if command -v apt-get >/dev/null 2>&1; then
            apt-get update -qq && apt-get install -y -qq curl ca-certificates
        elif command -v apk >/dev/null 2>&1; then
            apk add --no-cache curl bash ca-certificates
        fi
    fi
    if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    export PATH="$HOME/.local/bin:$PATH"
    uv tool install --python 3.12 __REQUIREMENT__
    mkdir -p __TIKTOKEN_DIR__
    TIKTOKEN_CACHE_DIR=__TIKTOKEN_DIR__ "$(uv tool dir)/arktor/bin/python" -c \
        "import tiktoken; [tiktoken.get_encoding(name) for name in ('cl100k_base', 'o200k_base')]"
fi
arktor --version >/dev/null
"""

# The config and stdout log, in a directory any agent user can write.
_ARKTOR_DIR = "/tmp/arktor"
_CONFIG_PATH = f"{_ARKTOR_DIR}/arktor.yaml"
_TIKTOKEN_DIR = "/opt/arktor/tiktoken"
# The request header naming each call's agent and purpose, lowercase as the gateway records it.
_CONTEXT_HEADER = "x-arktor-context"


class ArktorHarness(BaseCliHarness):
    """Run Arktor headless inside the sandbox."""

    name = "arktor"
    sandbox_backend = "docker"
    stdout_log_path = f"{_ARKTOR_DIR}/stdout.log"
    # Arktor release to install.
    version: str = "0.6.0"
    # Upper bound on agent steps (``--max-steps``); None leaves the run unbounded.
    max_steps: int | None = None
    # Settings for arktor.yaml, e.g. ``{"llm": {"temperature": 1.0}, "memory": {"max_tokens": 262144}}``.
    # The provider, model, endpoint and key come from build_env and override the file's.
    arktor_config: dict | None = None

    def install_script(self) -> str:
        requirement = shlex.quote(f"arktor[cli,app]=={self.version}")
        return _INSTALL_SCRIPT.replace("__REQUIREMENT__", requirement).replace("__TIKTOKEN_DIR__", _TIKTOKEN_DIR)

    def build_env(self, task: Task, config: AgentConfig) -> dict[str, str]:
        _, model_id, _ = self.ensure_provider_prefix(config.model)
        return {
            "ARKTOR_CONFIG": _CONFIG_PATH,
            "ARKTOR_LLM_PROVIDER": "openai",
            "ARKTOR_LLM_BASE_URL": config.base_url,
            "ARKTOR_LLM_API_KEY": self.gateway_api_key(config, "OPENAI_API_KEY"),
            "ARKTOR_LLM_MODEL": model_id,
            "ARKTOR_LLM_SEND_REQUEST_CONTEXT": "true",
            "TIKTOKEN_CACHE_DIR": _TIKTOKEN_DIR,
        }

    def write_configs(
        self,
        sandbox: Sandbox,
        task: Task,
        config: AgentConfig,
        env: dict[str, str],
    ) -> None:
        """Write the arktor.yaml that ``ARKTOR_CONFIG`` names, so neither a repo's own
        arktor.yaml nor a bootstrapped ``~/.arktor/arktor.yaml`` is read instead."""
        content = json.dumps(self.arktor_config or {}, indent=2)  # JSON is valid YAML
        self._exec_agent(sandbox, self._heredoc_write(_CONFIG_PATH, content), env=env)

    def build_invocation(
        self,
        instruction: str,
        task: Task,
        config: AgentConfig,
    ) -> str:
        # ``--output-format json`` prints the run's events as NDJSON.
        max_steps = f"--max-steps {self.max_steps} " if self.max_steps is not None else ""
        return (
            f"{self._cd_prefix(task)}"
            'export PATH="$HOME/.local/bin:$PATH"; '
            f"arktor -p {shlex.quote(instruction)} --output-format json {max_steps}"
            f"</dev/null 2>&1 | tee {shlex.quote(self.stdout_log_path)}"
        )

    def trace_key(self, trace: TraceRecord) -> str | None:
        """Key each call by its ``X-Arktor-Context``: an agent's own calls by the agent's name, so the
        main agent and each sub-agent get a trajectory; a compaction or goal check by agent, kind and
        call number, so each gets its own. None without a readable header."""
        raw = (trace.metadata or {}).get("request_headers", {}).get(_CONTEXT_HEADER)
        if not raw:
            return None
        try:
            context = json.loads(raw)
            agent, call = context["agent"]["name"], context["call"]
            kind = call["kind"]
        except (ValueError, KeyError, TypeError):
            return None
        return agent if kind == "agent" else f"{agent}/{kind}/{call.get('seq')}"
