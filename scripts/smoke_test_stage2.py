"""Stage 2 smoke test: Windows Git history-preserving rollback + DeepSeek Tool Calling.

Uses only the Python standard library for .env loading and exercises real
A-Evolve classes:
  - agent_evolve.contract.workspace.AgentWorkspace
  - agent_evolve.engine.versioning.VersionControl
  - agent_evolve.algorithms.unified.openai_compat.OpenAICompatProvider
  - agent_evolve.llm.base.LLMMessage
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

from agent_evolve.algorithms.unified.openai_compat import OpenAICompatProvider
from agent_evolve.contract.workspace import AgentWorkspace
from agent_evolve.engine.versioning import VersionControl
from agent_evolve.llm.base import LLMMessage

REPO_ROOT = Path(__file__).resolve().parent.parent
DOTENV_PATH = REPO_ROOT / ".env"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
PLACEHOLDER_KEYS = {"", "your_key_here", "sk-your-key-here", "changeme"}


def load_deepseek_api_key(dotenv_path: Path = DOTENV_PATH) -> tuple[str | None, str]:
    """Read DEEPSEEK_API_KEY from env or local .env using stdlib only."""
    env_val = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_val and env_val not in PLACEHOLDER_KEYS:
        return env_val, "environment"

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
                return value, str(dotenv_path)

    return None, "missing"


def verify_windows_git_rollback() -> None:
    """Verify AgentWorkspace + VersionControl history-preserving rollback on Windows."""
    print("=== [1/2] Windows Git History-Preserving Rollback Test ===")
    with tempfile.TemporaryDirectory(prefix="aevolve_git_smoke_") as tmp:
        ws_root = Path(tmp) / "workspace"
        ws = AgentWorkspace(ws_root)
        vc = VersionControl(ws_root)

        initial_prompt = "Baseline sensor calibration prompt v0.\n"
        ws.write_prompt(initial_prompt)
        vc.init()
        vc.commit(message="pre-evo-1: baseline state", tag="pre-evo-1")

        # Mutate system prompt and add an extra skill
        ws.write_prompt("Mutated bad prompt v1 that regresses holdout score.\n")
        ws.write_skill(
            "bad-calibration-rule",
            "---\nname: bad-calibration-rule\ndescription: Temporary bad skill\n---\nIgnore extrinsics.\n",
        )
        vc.commit(message="evo-1: mutated prompt and added bad skill", tag="evo-1")

        assert ws.read_prompt() != initial_prompt, "Prompt mutation was not written"
        assert len(ws.list_skills()) == 1, "Expected 1 skill before rollback"

        # Roll back to pre-evo-1 (history-preserving new commit)
        vc.rollback_to_tag("pre-evo-1")

        restored_prompt = ws.read_prompt()
        remaining_skills = ws.list_skills()
        git_log = vc.get_log(n=10)

        assert restored_prompt == initial_prompt, (
            f"Prompt not restored: got {restored_prompt!r}, expected {initial_prompt!r}"
        )
        assert remaining_skills == [], (
            f"Extra skill was not removed on rollback: {remaining_skills}"
        )
        assert "rollback to pre-evo-1" in git_log, "Missing rollback commit in git log"
        assert "evo-1:" in git_log, "Rejected evo-1 commit was not preserved in git log"

        print("Restored prompts/system.md:", repr(restored_prompt))
        print("Remaining skills after rollback:", remaining_skills)
        print("git log --oneline:")
        for line in git_log.splitlines():
            print(f"  {line}")
        print("[PASS] Windows Git history-preserving rollback verified.\n")


def verify_deepseek_api(api_key: str) -> None:
    """Verify OpenAICompatProvider complete() and single-tool converse_loop() on DeepSeek."""
    print("=== [2/2] DeepSeek API & Tool Calling Smoke Test ===")
    provider = OpenAICompatProvider(
        model=DEEPSEEK_MODEL,
        api_key=api_key,
        base_url=DEEPSEEK_BASE_URL,
    )

    # 1) Simple complete()
    resp_simple = provider.complete(
        messages=[
            LLMMessage(role="system", content="You are concise. Reply in under 15 words."),
            LLMMessage(role="user", content="Reply with exactly: DEEPSEEK_OK"),
        ],
        max_tokens=64,
        temperature=0.0,
    )
    print("1) complete() output:", repr(resp_simple.content.strip()))
    print("   complete() usage :", json.dumps(resp_simple.usage))

    # 2) Single-tool converse_loop(..., max_turns=3)
    tool_calls_log: list[dict[str, object]] = []

    def compute_lever_arm_norm(tx: float, ty: float, tz: float) -> str:
        norm = math.sqrt(float(tx) ** 2 + float(ty) ** 2 + float(tz) ** 2)
        result = {"tx": tx, "ty": ty, "tz": tz, "norm_m": round(norm, 6)}
        tool_calls_log.append(result)
        return json.dumps(result)

    tool_spec = {
        "name": "compute_lever_arm_norm",
        "description": (
            "Compute the exact 3D Euclidean lever-arm distance in meters "
            "for a sensor translation vector (tx, ty, tz)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tx": {"type": "number", "description": "X translation in meters"},
                "ty": {"type": "number", "description": "Y translation in meters"},
                "tz": {"type": "number", "description": "Z translation in meters"},
            },
            "required": ["tx", "ty", "tz"],
        },
    }

    resp_tool = provider.converse_loop(
        system_prompt=(
            "You are a sensor calibration assistant. Always call the tool "
            "`compute_lever_arm_norm` to calculate Euclidean distance before answering."
        ),
        user_message=(
            "Use `compute_lever_arm_norm` for LiDAR translation tx=3.0, ty=4.0, tz=0.0 "
            "and report the returned norm_m."
        ),
        tools=[tool_spec],
        tool_executor={"compute_lever_arm_norm": compute_lever_arm_norm},
        max_tokens=256,
        max_turns=3,
    )

    assert len(tool_calls_log) >= 1, "Expected DeepSeek to invoke compute_lever_arm_norm at least once"

    print("2) converse_loop() tool_calls:", json.dumps(tool_calls_log))
    print("   converse_loop() output    :", repr(resp_tool.content.strip()))
    print("   converse_loop() usage     :", json.dumps(resp_tool.usage))

    total_in = resp_simple.usage.get("input_tokens", 0) + resp_tool.usage.get("input_tokens", 0)
    total_out = resp_simple.usage.get("output_tokens", 0) + resp_tool.usage.get("output_tokens", 0)
    print(f"Total DeepSeek usage: input_tokens={total_in}, output_tokens={total_out}")
    print("[PASS] DeepSeek complete() and Tool Calling converse_loop() verified.\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 smoke test for A-Evolve on Windows.")
    parser.add_argument(
        "--git-only",
        action="store_true",
        help="Run only the local Windows Git rollback check (no API calls).",
    )
    args = parser.parse_args()

    verify_windows_git_rollback()

    if args.git_only:
        print("Skipped DeepSeek API test (--git-only).")
        return 0

    api_key, source = load_deepseek_api_key()
    if not api_key:
        print(
            f"[SKIP] No valid DEEPSEEK_API_KEY found in environment or {DOTENV_PATH}.\n"
            f"Please create {DOTENV_PATH} with DEEPSEEK_API_KEY=<your_real_key> and re-run."
        )
        return 2

    print(f"Loaded DEEPSEEK_API_KEY from: {source} (value redacted)")
    verify_deepseek_api(api_key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
