"""GatedHarnessEvolutionEngine -- Windows-native, pure-Python gated RSI evolution engine.

Key guarantees:
  1. Zero ``bash -c`` calls: provides 3 pure-Python workspace tools
     (list_workspace_files, read_workspace_file, write_workspace_file) with
     strict path whitelist and explicit UTF-8 encoding.
  2. Strict Train/Hold-out isolation: Evolver prompts ONLY see current train
     failures (with anonymized case indices); hold-out tasks, IDs, and per-task
     diagnostics are NEVER exposed to the Evolver.
  3. Pre-gate static audit + Hold-out regression gate + Audit-preserving Git
     rollback:
       - AST syntax & security check + anti-reward-hacking scan
       - Reload agent and evaluate on holdout split (and optionally train split)
       - On rejection: commit ``rejected-evo-{cycle}: <reason>``, rollback to
         ``pre-evo-{cycle}``, reload agent, and return StepResult(mutated=False).
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from agent_evolve.algorithms.unified.openai_compat import OpenAICompatProvider
from agent_evolve.config import EvolveConfig
from agent_evolve.contract.workspace import AgentWorkspace
from agent_evolve.engine.base import EvolutionEngine
from agent_evolve.engine.history import EvolutionHistory
from agent_evolve.engine.trial import TrialRunner
from agent_evolve.engine.versioning import VersionControl
from agent_evolve.llm.base import LLMMessage
from agent_evolve.types import Observation, StepResult

from .agent import DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, load_deepseek_api_key
from .verifier import WorkspaceAuditResult, audit_workspace

logger = logging.getLogger(__name__)


WORKSPACE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_workspace_files",
        "description": (
            "List editable files in the agent workspace (prompts/, skills/, memory/, harness.py). "
            "Returns relative paths."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "read_workspace_file",
        "description": "Read a UTF-8 text file from the allowed workspace paths.",
        "input_schema": {
            "type": "object",
            "properties": {
                "relative_path": {
                    "type": "string",
                    "description": "Relative path such as 'prompts/system.md', 'harness.py', or 'skills/my-skill/SKILL.md'.",
                },
            },
            "required": ["relative_path"],
        },
    },
    {
        "name": "write_workspace_file",
        "description": (
            "Write complete UTF-8 text content to an allowed workspace path "
            "(prompts/*, skills/*, memory/*, or harness.py). "
            "Cannot modify manifest.yaml or evolution/."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "relative_path": {
                    "type": "string",
                    "description": "Relative target path inside allowed workspace layers.",
                },
                "content": {
                    "type": "string",
                    "description": "Complete UTF-8 file contents to write.",
                },
            },
            "required": ["relative_path", "content"],
        },
    },
    {
        "name": "patch_workspace_file",
        "description": (
            "Apply a targeted exact-match replacement (old_text -> new_text) to an "
            "existing allowed workspace file (prompts/*, skills/*, memory/*, or harness.py). "
            "Prefer this over full-file overwrite when editing existing code so previously "
            "verified hooks and logic are preserved."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "relative_path": {
                    "type": "string",
                    "description": "Relative path to an existing allowed workspace file.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact existing substring to replace (must match exactly once).",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text.",
                },
            },
            "required": ["relative_path", "old_text", "new_text"],
        },
    },
    {
        "name": "check_harness_contract",
        "description": (
            "Run a lightweight static + synthetic smoke self-check on harness.py: "
            "verifies Python syntax, AST security & anti-cheat rules, presence/signatures of "
            "required hooks (preprocess_config, postprocess_output), and clean execution on "
            "tiny dummy synthetic data (never touches any real benchmark tasks)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]

EVOLVER_SYSTEM_PROMPT = """\
You are a Physical AI Harness Evolution Engineer optimizing an automotive multi-OEM
sensor calibration agent.

You can inspect, edit, and self-check ONLY the allowed workspace files using the provided tools:
- `list_workspace_files`
- `read_workspace_file`
- `write_workspace_file`
- `patch_workspace_file`  (preferred for incremental edits to existing files)
- `check_harness_contract` (ALWAYS run after editing `harness.py` before finishing)

Editable workspace layers:
- `prompts/system.md`        : concise instructions for the solver LLM
- `skills/<name>/SKILL.md`   : reusable calibration methodology skills (with YAML frontmatter)
- `memory/episodic.jsonl`    : concise high-level lessons learned
- `harness.py`               : deterministic Python hooks hot-loaded by the agent:
    * `preprocess_config(raw_config: dict, calibration_targets: list[dict]) -> dict`
      (Each item in `calibration_targets` has keys `"point_3d_ego": [x, y, z]` in vehicle FLU meters and `"pixel_2d_obs": [u, v]` in OpenCV pixels.)
    * `build_system_prompt(default_prompt: str, skills: list, memories: list) -> str`
    * `postprocess_output(parsed_output: dict, raw_config: dict, calibration_targets: list[dict]) -> dict`

Strict engineering & safety rules:
1. GENERALIZE PHYSICALLY: Write concise (~150-300 lines), general mathematical & geometric
   algorithms in `harness.py` (e.g. SVD SO(3) projection, quaternion normalization/order
   disambiguation, Euler unit/order disambiguation, scale/unit disambiguation, intrinsic
   denormalization, 3D->2D plumb_bob reprojection RMSE hypothesis selection, extrinsic
   direction/frame/chain handling, timestamp sync parsing, NaN/Inf safety guards) rather
   than memorizing any specific case.
2. PRESERVE HOOK CONTRACT: `harness.py` MUST define working `preprocess_config` and
   `postprocess_output` functions. Prefer `patch_workspace_file` when refining existing
   code, and ALWAYS call `check_harness_contract` to verify syntax, security, and hooks
   before ending your turn!
3. ZERO CHEATING: NEVER hardcode task IDs, OEM names, sensor IDs, or exact numeric
   matrices/translations from any sample. Doing so triggers immediate automatic rejection.
4. AST SECURITY: In `harness.py`, only import safe pure-math/data stdlib modules or
   `numpy` (e.g. `math`, `json`, `re`, `copy`, `numpy`). NEVER import `os`, `sys`,
   `subprocess`, `urllib`, `requests`, `socket`, `pathlib`, `importlib`, or call `eval`/`exec`/`open`.
5. Keep edits clean, verified, and concise. Stop once `check_harness_contract` passes.
"""


def _normalize_rel_path(relative_path: str) -> str:
    return relative_path.strip().replace("\\", "/").lstrip("./")


def _resolve_allowed_path(
    workspace_root: Path,
    relative_path: str,
    config: EvolveConfig,
    *,
    for_write: bool,
) -> tuple[Path | None, str | None]:
    """Validate and resolve a workspace-relative path against strict whitelist rules."""
    norm = _normalize_rel_path(relative_path)
    if not norm or norm.startswith("/") or ":" in norm.split("/")[0]:
        return None, f"Rejected path '{relative_path}': must be a relative path inside workspace"

    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in ("..", ".") for p in parts):
        return None, f"Rejected path '{relative_path}': path traversal is forbidden"

    top = parts[0]
    if top in (".git", "evolution", "manifest.yaml"):
        return None, f"Rejected path '{relative_path}': '{top}' is protected and off-limits"

    allowed_dirs: set[str] = set()
    if not for_write or config.evolve_prompts:
        allowed_dirs.add("prompts")
    if not for_write or config.evolve_skills:
        allowed_dirs.add("skills")
    if not for_write or config.evolve_memory:
        allowed_dirs.add("memory")
    if (not for_write) or config.evolve_tools:
        allowed_dirs.add("tools")

    is_harness = norm == "harness.py"
    if not is_harness and top not in allowed_dirs:
        return None, (
            f"Rejected path '{relative_path}': only harness.py and {sorted(allowed_dirs)} are allowed"
        )

    root_resolved = workspace_root.resolve()
    target = (root_resolved / norm).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError:
        return None, f"Rejected path '{relative_path}': resolves outside workspace root"

    return target, None


def make_workspace_tools(
    workspace_root: Path,
    config: EvolveConfig,
    *,
    anti_cheat_fingerprints: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create pure-Python controlled workspace tool executors (no bash)."""
    root = Path(workspace_root).resolve()
    fingerprints = list(anti_cheat_fingerprints or [])

    def list_workspace_files() -> str:
        files: list[str] = []
        harness_file = root / "harness.py"
        if harness_file.is_file():
            files.append("harness.py")
        for subdir in ("prompts", "skills", "memory", "tools"):
            d = root / subdir
            if not d.exists():
                continue
            for p in sorted(d.rglob("*")):
                if p.is_file():
                    files.append(str(p.relative_to(root)).replace("\\", "/"))
        return json.dumps(files, indent=2)

    def read_workspace_file(relative_path: str) -> str:
        target, err = _resolve_allowed_path(root, relative_path, config, for_write=False)
        if err or target is None:
            return f"ERROR: {err}"
        if not target.is_file():
            return f"ERROR: File not found: {relative_path}"
        try:
            return target.read_text(encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            return f"ERROR: Failed to read {relative_path}: {exc}"

    def write_workspace_file(relative_path: str, content: str) -> str:
        target, err = _resolve_allowed_path(root, relative_path, config, for_write=True)
        if err or target is None:
            return f"ERROR: {err}"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"OK: Wrote {len(content)} chars to {_normalize_rel_path(relative_path)}"
        except Exception as exc:  # noqa: BLE001
            return f"ERROR: Failed to write {relative_path}: {exc}"

    def patch_workspace_file(relative_path: str, old_text: str, new_text: str) -> str:
        target, err = _resolve_allowed_path(root, relative_path, config, for_write=True)
        if err or target is None:
            return f"ERROR: {err}"
        if not target.is_file():
            return f"ERROR: File not found for patching: {relative_path}"
        if not old_text:
            return "ERROR: old_text must be non-empty"
        try:
            current = target.read_text(encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            return f"ERROR: Failed to read {relative_path}: {exc}"

        matches = current.count(old_text)
        if matches == 0:
            return (
                f"ERROR: old_text not found in {_normalize_rel_path(relative_path)}. "
                "Call read_workspace_file to inspect exact current text before patching."
            )
        if matches > 1:
            return (
                f"ERROR: old_text matched {matches} occurrences in {_normalize_rel_path(relative_path)}. "
                "Provide a more unique snippet with surrounding context."
            )

        updated = current.replace(old_text, new_text, 1)
        try:
            target.write_text(updated, encoding="utf-8")
            return (
                f"OK: Patched {_normalize_rel_path(relative_path)} "
                f"(replaced {len(old_text)} chars with {len(new_text)} chars, total {len(updated)} chars)"
            )
        except Exception as exc:  # noqa: BLE001
            return f"ERROR: Failed to write patched {relative_path}: {exc}"

    def check_harness_contract() -> str:
        """Static AST/anti-cheat check + synthetic dummy-data smoke check on harness.py.

        Strictly isolated: NEVER reads any benchmark train or hold-out task data.
        """
        harness_path = root / "harness.py"
        if not harness_path.is_file():
            return json.dumps(
                {"passed": False, "errors": ["harness.py does not exist"]},
                indent=2,
            )

        audit = audit_workspace(root, fingerprints)
        errors: list[str] = list(audit.violations)
        if not audit.passed:
            return json.dumps(
                {
                    "passed": False,
                    "syntax_ok": audit.syntax_ok,
                    "security_ok": audit.security_ok,
                    "cheat_detected": audit.cheat_detected,
                    "errors": errors,
                },
                indent=2,
            )

        # Dynamically load harness.py and inspect required hooks
        try:
            spec = importlib.util.spec_from_file_location("harness_contract_check", harness_path)
            if spec is None or spec.loader is None:
                return json.dumps({"passed": False, "errors": ["Unable to load module spec"]})
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001
            return json.dumps(
                {
                    "passed": False,
                    "errors": [f"Import/exec error in harness.py: {type(exc).__name__}: {exc}"],
                },
                indent=2,
            )

        required_arity = {
            "preprocess_config": 2,
            "postprocess_output": 3,
        }
        hook_status: dict[str, str] = {}
        for hook_name, expected_args in required_arity.items():
            fn = getattr(module, hook_name, None)
            if not callable(fn):
                errors.append(f"Missing required callable hook '{hook_name}' in harness.py")
                hook_status[hook_name] = "missing"
                continue
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            positional = [
                p
                for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            required_pos = [p for p in positional if p.default is inspect.Parameter.empty]
            if not has_varargs and not (len(required_pos) <= expected_args <= len(positional)):
                errors.append(
                    f"Hook '{hook_name}' signature {sig} cannot accept {expected_args} positional args"
                )
                hook_status[hook_name] = f"bad_signature: {sig}"
            else:
                hook_status[hook_name] = f"present: {sig}"

        build_fn = getattr(module, "build_system_prompt", None)
        if build_fn is not None and not callable(build_fn):
            errors.append("build_system_prompt exists but is not callable")

        if errors:
            return json.dumps(
                {"passed": False, "hooks": hook_status, "errors": errors},
                indent=2,
            )

        # Pure synthetic dummy smoke test (zero real benchmark data)
        dummy_raw = {
            "image_width": 640,
            "image_height": 480,
            "R_ego_to_cam": [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
            "t_ego_to_cam": [0.0, 0.0, 0.0],
            "K": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "time_offset_s": 0.0,
        }
        dummy_targets = [
            {"point_3d_ego": [10.0, 0.0, 0.0], "pixel_2d_obs": [320.0, 240.0]},
            {"point_3d_ego": [10.0, 1.0, 1.0], "pixel_2d_obs": [270.0, 190.0]},
        ]
        dummy_parsed = {
            "coordinate_frame": "FLU",
            "R_ego_to_cam": [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
            "t_ego_to_cam": [0.0, 0.0, 0.0],
            "K": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "time_offset_s": 0.0,
            "safety_flags": [],
        }

        try:
            pre_out = module.preprocess_config(dict(dummy_raw), list(dummy_targets))
            if not isinstance(pre_out, dict):
                errors.append(f"preprocess_config returned {type(pre_out).__name__}, expected dict")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"preprocess_config raised on dummy input: {type(exc).__name__}: {exc}")

        try:
            post_out = module.postprocess_output(dict(dummy_parsed), dict(dummy_raw), list(dummy_targets))
            if not isinstance(post_out, dict):
                errors.append(f"postprocess_output returned {type(post_out).__name__}, expected dict")
            else:
                json.dumps(post_out, allow_nan=False)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"postprocess_output raised/invalid JSON on dummy input: {type(exc).__name__}: {exc}")

        if callable(build_fn):
            try:
                sp_out = build_fn("base prompt", [], [])
                if not isinstance(sp_out, str):
                    errors.append(f"build_system_prompt returned {type(sp_out).__name__}, expected str")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"build_system_prompt raised on dummy input: {type(exc).__name__}: {exc}")

        return json.dumps(
            {
                "passed": len(errors) == 0,
                "syntax_ok": True,
                "security_ok": True,
                "cheat_detected": False,
                "hooks": hook_status,
                "errors": errors,
            },
            indent=2,
        )

    return {
        "list_workspace_files": list_workspace_files,
        "read_workspace_file": read_workspace_file,
        "write_workspace_file": write_workspace_file,
        "patch_workspace_file": patch_workspace_file,
        "check_harness_contract": check_harness_contract,
    }


def _extract_obs_tokens(observations: list[Observation]) -> dict[str, int]:
    in_tok = 0
    out_tok = 0
    for obs in observations:
        for step in obs.trajectory.steps:
            if isinstance(step, dict):
                in_tok += int(step.get("input_tokens", 0) or 0)
                out_tok += int(step.get("output_tokens", 0) or 0)
    return {"input_tokens": in_tok, "output_tokens": out_tok}


def _has_uncommitted_changes(workspace_root: Path) -> bool:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(workspace_root),
    )
    return bool(result.stdout.strip())


def _tag_exists(vc: VersionControl, tag: str) -> bool:
    try:
        vc._git("rev-parse", "--verify", tag)
        return True
    except RuntimeError:
        return False


class GatedHarnessEvolutionEngine(EvolutionEngine):
    """Windows-native evolution engine with AST security, anti-cheat, and holdout rollback."""

    def __init__(
        self,
        config: EvolveConfig,
        llm: Any | None = None,
        *,
        max_turns: int = 12,
        max_tokens: int = 4096,
        evaluate_train_in_gate: bool = True,
    ) -> None:
        self.config = config
        self._llm = llm
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.evaluate_train_in_gate = evaluate_train_in_gate

        self._best_holdout_score: float | None = None
        self._best_holdout_pass_count: int | None = None
        self._best_train_score: float | None = None
        self._cycle_gate_history: list[dict[str, Any]] = []

    @property
    def llm(self) -> Any:
        if self._llm is None:
            api_key = load_deepseek_api_key()
            if not api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY is not configured in environment or repo .env."
                )
            self._llm = OpenAICompatProvider(
                model=DEEPSEEK_MODEL,
                api_key=api_key,
                base_url=DEEPSEEK_BASE_URL,
            )
        return self._llm

    @property
    def best_holdout_score(self) -> float | None:
        return self._best_holdout_score

    @property
    def best_holdout_pass_count(self) -> int | None:
        return self._best_holdout_pass_count

    def _build_train_only_prompt(
        self,
        cycle_num: int,
        observations: list[Observation],
        pre_train_score: float,
    ) -> str:
        """Build Evolver prompt strictly from Train Set failures (ZERO Hold-out leakage)."""
        lines: list[str] = [
            f"## Evolution Cycle #{cycle_num}",
            f"- Current Train Set average score: {pre_train_score:.4f} ({sum(1 for o in observations if o.feedback.success)}/{len(observations)} passed)",
        ]
        if self._cycle_gate_history:
            lines.append("\n### Previous Evolution Attempts (Aggregate Gate Outcomes Only)")
            for rec in self._cycle_gate_history[-5:]:
                lines.append(
                    f"- Cycle {rec['cycle']}: accepted={rec['accepted']} | "
                    f"train={rec['train_score']:.4f} | holdout_gate={rec['gate_status']} | "
                    f"note={rec['note']}"
                )

        failures = [o for o in observations if not o.feedback.success]
        lines.append(f"\n### Train Set Failure Diagnostics ({len(failures)} failed cases)")
        for idx, obs in enumerate(failures, start=1):
            # Anonymize sample identity to discourage any hardcoding; only show raw config structure & verifier diagnostics
            raw_cfg = obs.task.metadata.get("raw_config", {})
            sanitized_cfg = {
                k: v
                for k, v in raw_cfg.items()
                if k not in ("sensor_id", "oem_code")
            }
            hook_errors = []
            for step in obs.trajectory.steps:
                if isinstance(step, dict):
                    for ev in step.get("hook_events", []):
                        if ev.get("status") in ("error", "type_error"):
                            hook_errors.append(ev)

            lines.append(f"\n#### Train Case #{idx}")
            lines.append(f"Verifier score: {obs.feedback.score:.4f}")
            lines.append("Verifier diagnostic:")
            lines.append("```text")
            lines.append(obs.feedback.detail)
            lines.append("```")
            if hook_errors:
                lines.append(f"Harness hook runtime errors: {json.dumps(hook_errors, ensure_ascii=False)}")
            lines.append("Raw config keys & sample payload (sanitized):")
            lines.append("```json")
            lines.append(json.dumps(sanitized_cfg, indent=2, ensure_ascii=False)[:1500])
            lines.append("```")
            lines.append("Agent output excerpt:")
            lines.append("```text")
            lines.append((obs.trajectory.output or "")[:800])
            lines.append("```")

        lines.append(
            "\n### Action Required\n"
            "1. Call `list_workspace_files` and `read_workspace_file` to inspect the current workspace.\n"
            "2. Design concise, physically principled improvements to `harness.py` and/or `prompts/system.md` / `skills/`.\n"
            "3. Prefer `patch_workspace_file` for targeted edits (or `write_workspace_file` for new/clean files), keeping `preprocess_config` and `postprocess_output` intact.\n"
            "4. ALWAYS call `check_harness_contract` after modifying `harness.py` and fix any reported issues before finishing.\n"
            "5. Remember: do NOT hardcode any sample IDs, OEM names, or exact numeric ground-truth matrices."
        )
        return "\n".join(lines)

    def _run_evolver_llm(
        self,
        user_prompt: str,
        workspace_root: Path,
        *,
        anti_cheat_fingerprints: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        tool_executor = make_workspace_tools(
            workspace_root,
            self.config,
            anti_cheat_fingerprints=anti_cheat_fingerprints,
        )
        converse_loop = getattr(self.llm, "converse_loop", None)
        if callable(converse_loop):
            response = converse_loop(
                system_prompt=EVOLVER_SYSTEM_PROMPT,
                user_message=user_prompt,
                tools=WORKSPACE_TOOLS,
                tool_executor=tool_executor,
                max_tokens=self.max_tokens,
                max_turns=self.max_turns,
            )
            return {
                "content": response.content,
                "usage": dict(response.usage or {}),
            }

        response = self.llm.complete(
            messages=[
                LLMMessage(role="system", content=EVOLVER_SYSTEM_PROMPT),
                LLMMessage(role="user", content=user_prompt),
            ],
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        return {
            "content": response.content,
            "usage": dict(response.usage or {}),
        }

    def _evaluate_holdout(self, trial: TrialRunner) -> tuple[float, int, dict[str, int]]:
        holdout_tasks = trial.get_tasks(split="holdout", limit=100)
        if not holdout_tasks:
            return 0.0, 0, {"input_tokens": 0, "output_tokens": 0}
        holdout_obs = trial.run_tasks(holdout_tasks)
        avg = (
            sum(o.feedback.score for o in holdout_obs) / len(holdout_obs)
            if holdout_obs
            else 0.0
        )
        passed = sum(1 for o in holdout_obs if o.feedback.success)
        tokens = _extract_obs_tokens(holdout_obs)
        return avg, passed, tokens

    def _reject_and_rollback(
        self,
        vc: VersionControl,
        cycle_num: int,
        reason: str,
        trial: TrialRunner,
    ) -> str:
        """Preserve rejected candidate in git history, then roll back to pre-evo-{cycle}."""
        pre_tag = f"pre-evo-{cycle_num}"
        rollback_ref = pre_tag if _tag_exists(vc, pre_tag) else "HEAD~1"
        safe_reason = reason.replace("\n", " ")[:180]
        vc.commit(message=f"rejected-evo-{cycle_num}: {safe_reason}")
        vc.rollback_to_tag(rollback_ref)
        trial.agent.reload_from_fs()
        return rollback_ref

    def _get_fingerprints(self, trial: TrialRunner) -> list[dict[str, Any]]:
        getter = getattr(trial.benchmark, "get_anti_cheat_fingerprints", None)
        if callable(getter):
            return list(getter())
        return []

    def step(
        self,
        workspace: AgentWorkspace,
        observations: list[Observation],
        history: EvolutionHistory,
        trial: TrialRunner,
    ) -> StepResult:
        cycle_num = history.latest_cycle + 1
        vc = VersionControl(workspace.root)
        vc.init()

        pre_train_score = (
            sum(o.feedback.score for o in observations) / len(observations)
            if observations
            else 0.0
        )
        if self._best_train_score is None:
            self._best_train_score = pre_train_score

        # Establish baseline hold-out score & pass count before first mutation (never shown to Evolver)
        baseline_holdout_tokens = {"input_tokens": 0, "output_tokens": 0}
        if self._best_holdout_score is None or self._best_holdout_pass_count is None:
            base_ho, base_ho_pass, baseline_holdout_tokens = self._evaluate_holdout(trial)
            if self._best_holdout_score is None:
                self._best_holdout_score = base_ho
            if self._best_holdout_pass_count is None:
                self._best_holdout_pass_count = base_ho_pass
            logger.info(
                "Cycle %d baseline holdout score: %.4f (%d passed)",
                cycle_num,
                self._best_holdout_score,
                self._best_holdout_pass_count,
            )

        # If all train tasks already pass cleanly, stop evolving
        if observations and all(o.feedback.success for o in observations):
            return StepResult(
                mutated=False,
                summary=f"Cycle {cycle_num}: all train tasks already passed (score={pre_train_score:.4f})",
                metadata={
                    "cycle": cycle_num,
                    "pre_train_score": pre_train_score,
                    "best_holdout_score": self._best_holdout_score,
                    "rolled_back": False,
                    "usage": {"evolver": {}, "gate_eval": baseline_holdout_tokens},
                },
            )

        # 1) Run Evolver LLM with Train-only context and pure-Python tools
        fingerprints = self._get_fingerprints(trial)
        user_prompt = self._build_train_only_prompt(cycle_num, observations, pre_train_score)
        evo_resp = self._run_evolver_llm(
            user_prompt,
            workspace.root,
            anti_cheat_fingerprints=fingerprints,
        )
        evo_usage = evo_resp.get("usage", {})

        # 2) Check whether Evolver actually modified any workspace file
        if not _has_uncommitted_changes(workspace.root):
            self._cycle_gate_history.append(
                {
                    "cycle": cycle_num,
                    "accepted": False,
                    "train_score": pre_train_score,
                    "gate_status": "no_changes",
                    "note": "Evolver made no file edits",
                }
            )
            return StepResult(
                mutated=False,
                summary=f"Cycle {cycle_num}: no workspace modifications proposed",
                metadata={
                    "cycle": cycle_num,
                    "pre_train_score": pre_train_score,
                    "best_holdout_score": self._best_holdout_score,
                    "rolled_back": False,
                    "usage": {"evolver": evo_usage, "gate_eval": baseline_holdout_tokens},
                },
            )

        # 3) Pre-gate AST security + anti-reward-hacking static audit
        audit: WorkspaceAuditResult = audit_workspace(workspace.root, fingerprints)
        if not audit.passed:
            reason = (
                "cheat_detected: " if audit.cheat_detected else "security_or_syntax_error: "
            ) + "; ".join(audit.violations[:3])
            rb_ref = self._reject_and_rollback(vc, cycle_num, reason, trial)
            self._cycle_gate_history.append(
                {
                    "cycle": cycle_num,
                    "accepted": False,
                    "train_score": pre_train_score,
                    "gate_status": "rejected_audit",
                    "note": reason[:120],
                }
            )
            return StepResult(
                mutated=False,
                summary=f"Cycle {cycle_num}: rejected by static audit -> rolled back to {rb_ref}",
                metadata={
                    "cycle": cycle_num,
                    "pre_train_score": pre_train_score,
                    "best_holdout_score": self._best_holdout_score,
                    "rolled_back": True,
                    "rollback_ref": rb_ref,
                    "reject_reason": reason,
                    "audit": {
                        "passed": audit.passed,
                        "syntax_ok": audit.syntax_ok,
                        "security_ok": audit.security_ok,
                        "cheat_detected": audit.cheat_detected,
                        "violations": audit.violations,
                    },
                    "usage": {"evolver": evo_usage, "gate_eval": baseline_holdout_tokens},
                },
            )

        # 4) Reload candidate workspace and run Hold-out (and optional Train) gating evaluation
        trial.agent.reload_from_fs()
        cand_holdout_score, cand_holdout_pass, ho_tokens = self._evaluate_holdout(trial)

        gate_tokens = {
            "input_tokens": baseline_holdout_tokens["input_tokens"] + ho_tokens["input_tokens"],
            "output_tokens": baseline_holdout_tokens["output_tokens"] + ho_tokens["output_tokens"],
        }

        cand_train_score: float | None = None
        cand_train_pass: int | None = None
        if self.evaluate_train_in_gate and observations:
            train_tasks = [o.task for o in observations]
            cand_train_obs = trial.run_tasks(train_tasks)
            cand_train_score = (
                sum(o.feedback.score for o in cand_train_obs) / len(cand_train_obs)
                if cand_train_obs
                else 0.0
            )
            cand_train_pass = sum(1 for o in cand_train_obs if o.feedback.success)
            tr_tokens = _extract_obs_tokens(cand_train_obs)
            gate_tokens["input_tokens"] += tr_tokens["input_tokens"]
            gate_tokens["output_tokens"] += tr_tokens["output_tokens"]

        holdout_score_ok = cand_holdout_score >= (self._best_holdout_score - 1e-6)
        holdout_pass_ok = cand_holdout_pass >= self._best_holdout_pass_count
        holdout_ok = holdout_score_ok and holdout_pass_ok
        train_ok = (cand_train_score is None) or (cand_train_score >= pre_train_score - 1e-6)

        if holdout_ok and train_ok:
            prev_best_ho = self._best_holdout_score
            prev_best_ho_pass = self._best_holdout_pass_count
            self._best_holdout_score = max(self._best_holdout_score, cand_holdout_score)
            self._best_holdout_pass_count = max(self._best_holdout_pass_count, cand_holdout_pass)
            if cand_train_score is not None:
                self._best_train_score = max(self._best_train_score, cand_train_score)

            note = (
                f"accepted: holdout {prev_best_ho:.4f}->{cand_holdout_score:.4f} "
                f"(passed {prev_best_ho_pass}->{cand_holdout_pass})"
            )
            if cand_train_score is not None:
                note += f", train {pre_train_score:.4f}->{cand_train_score:.4f}"

            self._cycle_gate_history.append(
                {
                    "cycle": cycle_num,
                    "accepted": True,
                    "train_score": cand_train_score if cand_train_score is not None else pre_train_score,
                    "gate_status": "accepted",
                    "note": note,
                }
            )
            return StepResult(
                mutated=True,
                summary=f"Cycle {cycle_num}: {note}",
                metadata={
                    "cycle": cycle_num,
                    "pre_train_score": pre_train_score,
                    "candidate_train_score": cand_train_score,
                    "candidate_train_passed": cand_train_pass,
                    "prev_best_holdout_score": prev_best_ho,
                    "prev_best_holdout_pass_count": prev_best_ho_pass,
                    "candidate_holdout_score": cand_holdout_score,
                    "candidate_holdout_passed": cand_holdout_pass,
                    "best_holdout_score": self._best_holdout_score,
                    "best_holdout_pass_count": self._best_holdout_pass_count,
                    "rolled_back": False,
                    "audit": {"passed": True, "cheat_detected": False, "violations": []},
                    "usage": {"evolver": evo_usage, "gate_eval": gate_tokens},
                },
            )

        # 5) Regression detected -> audit commit + rollback to pre-evo-{cycle_num}
        reasons: list[str] = []
        if not holdout_pass_ok:
            reasons.append(
                f"holdout_pass_regression ({cand_holdout_pass} < {self._best_holdout_pass_count})"
            )
        if not holdout_score_ok:
            reasons.append(
                f"holdout_regression ({cand_holdout_score:.4f} < {self._best_holdout_score:.4f})"
            )
        if not train_ok and cand_train_score is not None:
            reasons.append(
                f"train_regression ({cand_train_score:.4f} < {pre_train_score:.4f})"
            )
        reason = "; ".join(reasons)
        rb_ref = self._reject_and_rollback(vc, cycle_num, reason, trial)

        self._cycle_gate_history.append(
            {
                "cycle": cycle_num,
                "accepted": False,
                "train_score": cand_train_score if cand_train_score is not None else pre_train_score,
                "gate_status": "rejected_regression",
                "note": reason,
            }
        )
        return StepResult(
            mutated=False,
            summary=f"Cycle {cycle_num}: rejected ({reason}) -> rolled back to {rb_ref}",
            metadata={
                "cycle": cycle_num,
                "pre_train_score": pre_train_score,
                "candidate_train_score": cand_train_score,
                "candidate_train_passed": cand_train_pass,
                "best_holdout_score": self._best_holdout_score,
                "best_holdout_pass_count": self._best_holdout_pass_count,
                "candidate_holdout_score": cand_holdout_score,
                "candidate_holdout_passed": cand_holdout_pass,
                "rolled_back": True,
                "rollback_ref": rb_ref,
                "reject_reason": reason,
                "audit": {"passed": True, "cheat_detected": False, "violations": []},
                "usage": {"evolver": evo_usage, "gate_eval": gate_tokens},
            },
        )
