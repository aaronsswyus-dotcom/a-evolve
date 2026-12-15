"""OEMSensorAdaptAgent -- BaseAgent subclass with safe hot-reloaded harness hooks."""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
from typing import Any

from agent_evolve.algorithms.unified.openai_compat import OpenAICompatProvider
from agent_evolve.llm.base import LLMMessage
from agent_evolve.protocol.base_agent import BaseAgent
from agent_evolve.types import Task, Trajectory

from .verifier import extract_json_object

logger = logging.getLogger(__name__)

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
PLACEHOLDER_KEYS = {"", "your_key_here", "sk-your-key-here", "changeme"}


def load_deepseek_api_key(repo_root: Path | None = None) -> str | None:
    """Load DEEPSEEK_API_KEY from environment or local .env using stdlib only."""
    env_val = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_val and env_val not in PLACEHOLDER_KEYS:
        return env_val

    base = repo_root or Path(__file__).resolve().parents[2]
    dotenv_path = base / ".env"
    if dotenv_path.exists():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export ") :].strip()
            if key != "DEEPSEEK_API_KEY":
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1].strip()
            if value and value not in PLACEHOLDER_KEYS:
                return value
    return None


class OEMSensorAdaptAgent(BaseAgent):
    """Evolvable agent for multi-OEM heterogeneous sensor calibration.

    Loads prompts, skills, memory, and optional ``harness.py`` from the workspace.
    All ``harness.py`` hooks are executed inside crash-proof exception boundaries
    with deep-copied inputs so buggy evolved code never crashes the evolution loop.
    """

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        llm: Any | None = None,
        model: str = DEEPSEEK_MODEL,
        base_url: str = DEEPSEEK_BASE_URL,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> None:
        self._llm = llm
        self.model = model
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.temperature = temperature
        super().__init__(workspace_dir)

    @property
    def llm(self) -> Any:
        if self._llm is None:
            api_key = load_deepseek_api_key()
            if not api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY is not configured in environment or repo .env."
                )
            self._llm = OpenAICompatProvider(
                model=self.model,
                api_key=api_key,
                base_url=self.base_url,
            )
        return self._llm

    # ── Safe harness hook execution ──────────────────────────────────────────

    def _safe_call_hook(
        self,
        hook_name: str,
        args: tuple[Any, ...],
        fallback: Any,
        hook_events: list[dict[str, Any]],
        expected_type: type | tuple[type, ...] | None = None,
    ) -> Any:
        """Invoke a workspace harness.py hook with copy isolation and exception safety."""
        hook = self.harness_hook(hook_name)
        if hook is None:
            hook_events.append({"hook": hook_name, "status": "absent"})
            return fallback

        try:
            isolated_args = tuple(copy.deepcopy(a) for a in args)
            result = hook(*isolated_args)
            if expected_type is not None and not isinstance(result, expected_type):
                msg = (
                    f"hook '{hook_name}' returned {type(result).__name__}, "
                    f"expected {expected_type}"
                )
                logger.warning(msg)
                hook_events.append({"hook": hook_name, "status": "type_error", "error": msg})
                return fallback
            hook_events.append({"hook": hook_name, "status": "ok"})
            return result
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.warning("Harness hook '%s' raised exception (isolated): %s", hook_name, err_msg)
            hook_events.append({"hook": hook_name, "status": "error", "error": err_msg})
            return fallback

    def _assemble_system_prompt(self, hook_events: list[dict[str, Any]]) -> str:
        """Build full system prompt from workspace prompt, skills, memories, and optional hook."""
        parts = [self.system_prompt.strip()]

        if self.skills:
            parts.append("\n## Evolved Calibration Skills")
            for skill in self.skills:
                skill_path = self.workspace.skills_dir / skill.name / "SKILL.md"
                if skill_path.exists():
                    content = skill_path.read_text(encoding="utf-8")
                    body = content.split("---", 2)[-1].strip() if content.startswith("---") and content.count("---") >= 2 else content.strip()
                    parts.append(f"\n### Skill: {skill.name}\n{body}")

        if self.memories:
            parts.append("\n## Recent Calibration Notes")
            for mem in self.memories[-8:]:
                text = mem.get("content") or json.dumps(mem, ensure_ascii=False)
                parts.append(f"- {text}")

        default_prompt = "\n".join(p for p in parts if p)
        return self._safe_call_hook(
            "build_system_prompt",
            (default_prompt, self.skills, self.memories),
            fallback=default_prompt,
            hook_events=hook_events,
            expected_type=str,
        )

    # ── BaseAgent interface ──────────────────────────────────────────────────

    def solve(self, task: Task) -> Trajectory:
        """Run preprocess hook -> LLM inference -> postprocess hook with token logging."""
        hook_events: list[dict[str, Any]] = []
        raw_config = task.metadata.get("raw_config", {})
        targets = task.metadata.get("calibration_targets", [])

        # 1) Optional workspace preprocess_config hook
        pre_default: dict[str, Any] = {"raw_config": raw_config}
        pre_result = self._safe_call_hook(
            "preprocess_config",
            (raw_config, targets),
            fallback=pre_default,
            hook_events=hook_events,
            expected_type=dict,
        )

        # 2) Build system & user prompts
        system_prompt = self._assemble_system_prompt(hook_events)
        user_message = task.input
        if pre_result and pre_result != pre_default:
            user_message += (
                "\n\n### Preprocessor Harness Output\n"
                "```json\n"
                f"{json.dumps(pre_result, indent=2, ensure_ascii=False, default=str)}\n"
                "```"
            )

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_message),
        ]

        # 3) LLM inference
        response = self.llm.complete(
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        usage = dict(response.usage or {})
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        raw_llm_output = response.content or ""

        # 4) Optional workspace postprocess_output hook
        final_output = raw_llm_output
        parsed_llm, _ = extract_json_object(raw_llm_output)
        if parsed_llm is not None:
            post_result = self._safe_call_hook(
                "postprocess_output",
                (parsed_llm, raw_config, targets),
                fallback=parsed_llm,
                hook_events=hook_events,
                expected_type=dict,
            )
            try:
                final_output = json.dumps(post_result, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                logger.warning("postprocess_output not strictly JSON serializable: %s", exc)
                hook_events.append(
                    {"hook": "postprocess_output_serialize", "status": "error", "error": str(exc)}
                )
                final_output = raw_llm_output
        else:
            hook_events.append({"hook": "postprocess_output", "status": "skipped_invalid_json"})

        steps = [
            {
                "type": "solve_summary",
                "model": self.model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "hook_events": hook_events,
            }
        ]
        conversation = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": final_output},
        ]

        return Trajectory(
            task_id=task.id,
            output=final_output,
            steps=steps,
            conversation=conversation,
        )
