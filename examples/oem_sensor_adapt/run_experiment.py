"""Stage 4 experiment runner: 6-round DeepSeek Harness RSI closed-loop on OEM Sensor Adapt.

Runs strictly serially (concurrency=1) in an isolated gitignored workspace
(``examples/oem_sensor_adapt/.run_workspace/``), preserves ``seed_workspace/``
untouched, writes per-round JSON checkpoints, and exports reproducible artifacts
to ``examples/oem_sensor_adapt/results/``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_evolve.algorithms.unified.openai_compat import OpenAICompatProvider
from agent_evolve.config import EvolveConfig
from agent_evolve.contract.workspace import AgentWorkspace
from agent_evolve.engine.history import EvolutionHistory
from agent_evolve.engine.loop import EvolutionLoop
from agent_evolve.engine.trial import TrialRunner
from agent_evolve.engine.versioning import VersionControl
from agent_evolve.llm.base import LLMMessage, LLMResponse
from agent_evolve.types import Observation, StepResult
from agent_evolve.utils.logging import setup_logging
from examples.oem_sensor_adapt.agent import (
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    OEMSensorAdaptAgent,
    load_deepseek_api_key,
)
from examples.oem_sensor_adapt.benchmark import OEMSensorAdaptBenchmark
from examples.oem_sensor_adapt.engine import GatedHarnessEvolutionEngine

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
SEED_WORKSPACE = BASE_DIR / "seed_workspace"
RUN_WORKSPACE = BASE_DIR / ".run_workspace"
RESULTS_DIR = BASE_DIR / "results"
FINAL_WORKSPACE_DIR = RESULTS_DIR / "final_workspace"
METRICS_JSON_PATH = RESULTS_DIR / "metrics_summary.json"
GIT_LOG_PATH = RESULTS_DIR / "workspace_git_log.txt"


class RetryingLLMProvider:
    """Thin retry wrapper around OpenAICompatProvider for transient API timeouts/429s."""

    def __init__(
        self,
        inner: OpenAICompatProvider,
        *,
        max_retries: int = 3,
        backoff_s: tuple[float, ...] = (2.0, 5.0, 10.0),
    ) -> None:
        self._inner = inner
        self._max_retries = max_retries
        self._backoff_s = backoff_s

    def _call_with_retry(self, fn_name: str, *args: Any, **kwargs: Any) -> LLMResponse:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                return getattr(self._inner, fn_name)(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise
                delay = self._backoff_s[min(attempt, len(self._backoff_s) - 1)]
                logger.warning(
                    "LLM %s transient error (attempt %d/%d): %s — retrying in %.1fs",
                    fn_name,
                    attempt + 1,
                    self._max_retries,
                    exc,
                    delay,
                )
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def complete(
        self,
        messages: list[LLMMessage],
        max_tokens: int = 2048,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> LLMResponse:
        return self._call_with_retry(
            "complete",
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )

    def converse_loop(
        self,
        system_prompt: str,
        user_message: str,
        tools: list[dict[str, Any]],
        tool_executor: dict[str, Any],
        max_tokens: int = 6144,
        max_turns: int = 12,
    ) -> LLMResponse:
        return self._call_with_retry(
            "converse_loop",
            system_prompt=system_prompt,
            user_message=user_message,
            tools=tools,
            tool_executor=tool_executor,
            max_tokens=max_tokens,
            max_turns=max_turns,
        )


def _git_cmd(repo_dir: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(repo_dir),
    )
    return proc.stdout.strip()


def _summarize_observations(observations: list[Observation]) -> dict[str, Any]:
    per_task: list[dict[str, Any]] = []
    in_tok = 0
    out_tok = 0
    for obs in observations:
        t_in = 0
        t_out = 0
        hook_events: list[dict[str, Any]] = []
        for step in obs.trajectory.steps:
            if isinstance(step, dict):
                t_in += int(step.get("input_tokens", 0) or 0)
                t_out += int(step.get("output_tokens", 0) or 0)
                hook_events.extend(step.get("hook_events", []))
        in_tok += t_in
        out_tok += t_out
        raw = obs.feedback.raw or {}
        rmse = raw.get("rmse_px")
        per_task.append(
            {
                "task_id": obs.task.id,
                "split": obs.task.metadata.get("split", ""),
                "success": obs.feedback.success,
                "score": round(obs.feedback.score, 6),
                "rmse_px": round(float(rmse), 4) if isinstance(rmse, (int, float)) and rmse < 1e9 else None,
                "ortho_err": raw.get("ortho_err"),
                "t_err_m": raw.get("t_err_m"),
                "time_err_s": raw.get("time_err_s"),
                "safety_ok": raw.get("safety_ok"),
                "input_tokens": t_in,
                "output_tokens": t_out,
                "hook_errors": [e for e in hook_events if e.get("status") in ("error", "type_error")],
            }
        )
    avg_score = (
        sum(o.feedback.score for o in observations) / len(observations)
        if observations
        else 0.0
    )
    passed = sum(1 for o in observations if o.feedback.success)
    return {
        "avg_score": round(avg_score, 6),
        "passed": passed,
        "total": len(observations),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "per_task": per_task,
    }


def _evaluate_split(
    agent: OEMSensorAdaptAgent,
    benchmark: OEMSensorAdaptBenchmark,
    split: str,
) -> dict[str, Any]:
    tasks = benchmark.get_tasks(split=split, limit=100)
    obs_list: list[Observation] = []
    for task in tasks:
        traj = agent.solve(task)
        fb = benchmark.evaluate(task, traj)
        obs_list.append(Observation(task=task, trajectory=traj, feedback=fb))
    return _summarize_observations(obs_list)


def _rmtree_windows_safe(path: Path) -> None:
    """Remove a directory tree including Windows read-only .git/objects files."""
    if not path.exists():
        return

    def _handle_readonly(func: Any, target_path: str, _exc: Any) -> None:
        os.chmod(target_path, stat.S_IWRITE)
        func(target_path)

    shutil.rmtree(path, onexc=_handle_readonly)


def _export_final_workspace(src: Path, dst: Path) -> None:
    _rmtree_windows_safe(dst)

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in (".git", "__pycache__", ".pytest_cache")}

    shutil.copytree(src, dst, ignore=_ignore)


class InstrumentedGatedEngine(GatedHarnessEvolutionEngine):
    """Wraps GatedHarnessEvolutionEngine to record per-round checkpoints & git metadata."""

    def __init__(
        self,
        config: EvolveConfig,
        llm: Any,
        *,
        run_workspace: Path,
        checkpoint_state: dict[str, Any],
        checkpoint_path: Path,
        max_turns: int = 12,
        max_tokens: int = 6144,
    ) -> None:
        super().__init__(
            config=config,
            llm=llm,
            max_turns=max_turns,
            max_tokens=max_tokens,
            evaluate_train_in_gate=True,
        )
        self._run_workspace = run_workspace
        self._state = checkpoint_state
        self._checkpoint_path = checkpoint_path
        self._pending_round: dict[str, Any] | None = None
        self._cycle_start_ts: float = time.perf_counter()

    def _save_checkpoint(self) -> None:
        self._checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self._checkpoint_path.write_text(
            json.dumps(self._state, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def step(
        self,
        workspace: AgentWorkspace,
        observations: list[Observation],
        history: EvolutionHistory,
        trial: TrialRunner,
    ) -> StepResult:
        step_t0 = time.perf_counter()
        cycle_num = history.latest_cycle + 1
        train_obs_summary = _summarize_observations(observations)
        prev_best_ho = self._best_holdout_score

        result = super().step(workspace, observations, history, trial)
        step_elapsed = time.perf_counter() - step_t0

        meta = result.metadata or {}
        usage = meta.get("usage", {}) or {}
        evo_u = usage.get("evolver", {}) or {}
        gate_u = usage.get("gate_eval", {}) or {}

        solver_in = train_obs_summary["input_tokens"]
        solver_out = train_obs_summary["output_tokens"]
        evo_in = int(evo_u.get("input_tokens", 0) or 0)
        evo_out = int(evo_u.get("output_tokens", 0) or 0)
        gate_in = int(gate_u.get("input_tokens", 0) or 0)
        gate_out = int(gate_u.get("output_tokens", 0) or 0)

        if result.mutated:
            decision = "Accept"
            active_train = meta.get("candidate_train_score")
            if active_train is None:
                active_train = train_obs_summary["avg_score"]
            active_train_passed = (
                f"{meta['candidate_train_passed']}/{train_obs_summary['total']}"
                if meta.get("candidate_train_passed") is not None
                else f"{train_obs_summary['passed']}/{train_obs_summary['total']}"
            )
            active_holdout = meta.get("candidate_holdout_score", self._best_holdout_score)
            active_holdout_passed = f"{meta.get('candidate_holdout_passed', self._best_holdout_pass_count or 0)}/5"
        elif meta.get("rolled_back"):
            decision = "Rollback"
            active_train = train_obs_summary["avg_score"]
            active_train_passed = f"{train_obs_summary['passed']}/{train_obs_summary['total']}"
            active_holdout = prev_best_ho if prev_best_ho is not None else self._best_holdout_score
            active_holdout_passed = f"{self._best_holdout_pass_count or 0}/5"
        elif "all train tasks already passed" in (result.summary or ""):
            decision = "Saturated"
            active_train = train_obs_summary["avg_score"]
            active_train_passed = f"{train_obs_summary['passed']}/{train_obs_summary['total']}"
            active_holdout = prev_best_ho if prev_best_ho is not None else self._best_holdout_score
            active_holdout_passed = f"{self._best_holdout_pass_count or 0}/5"
        else:
            decision = "NoChange"
            active_train = train_obs_summary["avg_score"]
            active_train_passed = f"{train_obs_summary['passed']}/{train_obs_summary['total']}"
            active_holdout = prev_best_ho if prev_best_ho is not None else self._best_holdout_score
            active_holdout_passed = f"{self._best_holdout_pass_count or 0}/5"

        total_elapsed = time.perf_counter() - self._cycle_start_ts

        self._pending_round = {
            "round": cycle_num,
            "pre_train_score": train_obs_summary["avg_score"],
            "pre_train_passed": f"{train_obs_summary['passed']}/{train_obs_summary['total']}",
            "train_score": round(float(active_train), 6),
            "train_passed": active_train_passed,
            "holdout_score": round(float(active_holdout or 0.0), 6),
            "holdout_passed": active_holdout_passed,
            "candidate_train_score": meta.get("candidate_train_score"),
            "candidate_train_passed": meta.get("candidate_train_passed"),
            "candidate_holdout_score": meta.get("candidate_holdout_score"),
            "candidate_holdout_passed": meta.get("candidate_holdout_passed"),
            "gate_decision": decision,
            "rollback_reason": meta.get("reject_reason"),
            "audit": meta.get("audit"),
            "summary": result.summary,
            "tokens": {
                "solver_input": solver_in,
                "solver_output": solver_out,
                "evolver_input": evo_in,
                "evolver_output": evo_out,
                "gate_eval_input": gate_in,
                "gate_eval_output": gate_out,
                "total_input": solver_in + evo_in + gate_in,
                "total_output": solver_out + evo_out + gate_out,
            },
            "step_elapsed_s": round(step_elapsed, 2),
            "elapsed_s": round(total_elapsed, 2),
        }
        return result

    def on_cycle_end(self, accepted: bool, score: float) -> None:
        super().on_cycle_end(accepted, score)
        if self._pending_round is None:
            return

        rec = self._pending_round
        cycle_num = rec["round"]
        commit_hash = _git_cmd(self._run_workspace, "rev-parse", "--short", "HEAD")
        tag_name = f"evo-{cycle_num}"

        rejected_hash = None
        if rec["gate_decision"] == "Accept":
            diff_stat = _git_cmd(
                self._run_workspace, "diff", "--stat", f"pre-evo-{cycle_num}", "HEAD"
            )
        elif rec["gate_decision"] == "Rollback":
            rejected_hash = _git_cmd(
                self._run_workspace,
                "log",
                f"--grep=rejected-evo-{cycle_num}:",
                "-n",
                "1",
                "--format=%h",
            )
            diff_stat = (
                _git_cmd(
                    self._run_workspace,
                    "diff",
                    "--stat",
                    f"pre-evo-{cycle_num}",
                    rejected_hash,
                )
                if rejected_hash
                else ""
            )
        else:
            diff_stat = ""

        rec["commit_hash"] = commit_hash
        rec["rejected_commit_hash"] = rejected_hash or None
        rec["git_tag"] = tag_name
        rec["diff_stat"] = diff_stat

        self._state["rounds"].append(rec)
        self._state["updated_at"] = datetime.now().isoformat()
        self._save_checkpoint()

        logger.info(
            "=== Round %d Complete | decision=%s | train=%.4f | holdout=%.4f | commit=%s (%s) | tokens=%d in / %d out | %.1fs ===",
            cycle_num,
            rec["gate_decision"],
            rec["train_score"],
            rec["holdout_score"],
            commit_hash,
            tag_name,
            rec["tokens"]["total_input"],
            rec["tokens"]["total_output"],
            rec["elapsed_s"],
        )

        self._pending_round = None
        self._cycle_start_ts = time.perf_counter()


def main() -> int:
    setup_logging("INFO")

    api_key = load_deepseek_api_key()
    if not api_key:
        logger.error("DEEPSEEK_API_KEY not found in environment or local .env.")
        return 1

    _rmtree_windows_safe(RESULTS_DIR)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _rmtree_windows_safe(RUN_WORKSPACE)
    shutil.copytree(SEED_WORKSPACE, RUN_WORKSPACE)

    vc = VersionControl(RUN_WORKSPACE)
    vc.init()
    evo0_hash = _git_cmd(RUN_WORKSPACE, "rev-parse", "--short", "HEAD")

    base_provider = OpenAICompatProvider(
        model=DEEPSEEK_MODEL,
        api_key=api_key,
        base_url=DEEPSEEK_BASE_URL,
    )
    retrying_llm = RetryingLLMProvider(base_provider)

    benchmark = OEMSensorAdaptBenchmark()
    agent = OEMSensorAdaptAgent(
        RUN_WORKSPACE,
        llm=retrying_llm,
        model=DEEPSEEK_MODEL,
        base_url=DEEPSEEK_BASE_URL,
        max_tokens=2048,
        temperature=0.0,
    )

    state: dict[str, Any] = {
        "experiment": "oem_sensor_adapt_harness_rsi_6rounds",
        "model": DEEPSEEK_MODEL,
        "started_at": datetime.now().isoformat(),
        "config": {
            "batch_size": 7,
            "max_cycles": 6,
            "egl_window": 10,
            "solve_workers": 1,
            "evolver_max_turns": 12,
            "evolver_max_tokens": 6144,
        },
        "rounds": [],
    }

    # ── Round 0: Baseline Evaluation (Train 7 + Hold-out 5) ─────────────────
    logger.info("=== Starting Round 0 (Baseline) Evaluation ===")
    r0_t0 = time.perf_counter()
    r0_train = _evaluate_split(agent, benchmark, "train")
    r0_holdout = _evaluate_split(agent, benchmark, "holdout")
    r0_elapsed = time.perf_counter() - r0_t0

    round0_record = {
        "round": 0,
        "train_score": r0_train["avg_score"],
        "train_passed": f"{r0_train['passed']}/{r0_train['total']}",
        "holdout_score": r0_holdout["avg_score"],
        "holdout_passed": f"{r0_holdout['passed']}/{r0_holdout['total']}",
        "gate_decision": "Baseline",
        "rollback_reason": None,
        "commit_hash": evo0_hash,
        "git_tag": "evo-0",
        "diff_stat": "Initial seed_workspace baseline",
        "tokens": {
            "solver_input": r0_train["input_tokens"] + r0_holdout["input_tokens"],
            "solver_output": r0_train["output_tokens"] + r0_holdout["output_tokens"],
            "evolver_input": 0,
            "evolver_output": 0,
            "gate_eval_input": 0,
            "gate_eval_output": 0,
            "total_input": r0_train["input_tokens"] + r0_holdout["input_tokens"],
            "total_output": r0_train["output_tokens"] + r0_holdout["output_tokens"],
        },
        "elapsed_s": round(r0_elapsed, 2),
        "train_per_task": r0_train["per_task"],
        "holdout_per_task": r0_holdout["per_task"],
    }
    state["rounds"].append(round0_record)
    METRICS_JSON_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "=== Round 0 Baseline | train=%.4f (%s) | holdout=%.4f (%s) | commit=%s (evo-0) | %.1fs ===",
        round0_record["train_score"],
        round0_record["train_passed"],
        round0_record["holdout_score"],
        round0_record["holdout_passed"],
        evo0_hash,
        r0_elapsed,
    )

    # ── Rounds 1 ~ 6: Full EvolutionLoop ────────────────────────────────────
    config = EvolveConfig(
        batch_size=7,
        max_cycles=6,
        egl_window=10,
        solve_workers=1,
        evolve_prompts=True,
        evolve_skills=True,
        evolve_memory=True,
        evolve_tools=False,
        evolver_model=DEEPSEEK_MODEL,
        evolver_max_tokens=6144,
    )
    engine = InstrumentedGatedEngine(
        config=config,
        llm=retrying_llm,
        run_workspace=RUN_WORKSPACE,
        checkpoint_state=state,
        checkpoint_path=METRICS_JSON_PATH,
        max_turns=12,
        max_tokens=6144,
    )
    # Seed Round 0 baseline scores & pass count into the gate so Round 1 compares directly against Round 0
    engine._best_holdout_score = r0_holdout["avg_score"]
    engine._best_holdout_pass_count = r0_holdout["passed"]
    engine._best_train_score = r0_train["avg_score"]
    engine._cycle_start_ts = time.perf_counter()

    loop = EvolutionLoop(agent=agent, benchmark=benchmark, engine=engine, config=config)
    evo_result = loop.run(cycles=6)

    # ── Final Post-Evolution Evaluation Snapshot (per-task breakdown) ───────
    logger.info("=== Running Final Per-Task Evaluation Snapshot ===")
    agent.reload_from_fs()
    final_t0 = time.perf_counter()
    final_train = _evaluate_split(agent, benchmark, "train")
    final_holdout = _evaluate_split(agent, benchmark, "holdout")
    final_elapsed = time.perf_counter() - final_t0

    total_in = (
        sum(r["tokens"]["total_input"] for r in state["rounds"])
        + final_train["input_tokens"]
        + final_holdout["input_tokens"]
    )
    total_out = (
        sum(r["tokens"]["total_output"] for r in state["rounds"])
        + final_train["output_tokens"]
        + final_holdout["output_tokens"]
    )

    state["finished_at"] = datetime.now().isoformat()
    state["evolution_loop_result"] = {
        "cycles_completed": evo_result.cycles_completed,
        "final_loop_score": evo_result.final_score,
        "score_history": evo_result.score_history,
        "converged": evo_result.converged,
    }
    state["final_evaluation"] = {
        "train_score": final_train["avg_score"],
        "train_passed": f"{final_train['passed']}/{final_train['total']}",
        "holdout_score": final_holdout["avg_score"],
        "holdout_passed": f"{final_holdout['passed']}/{final_holdout['total']}",
        "elapsed_s": round(final_elapsed, 2),
        "tokens": {
            "input_tokens": final_train["input_tokens"] + final_holdout["input_tokens"],
            "output_tokens": final_train["output_tokens"] + final_holdout["output_tokens"],
        },
        "train_per_task": final_train["per_task"],
        "holdout_per_task": final_holdout["per_task"],
    }
    state["total_tokens"] = {
        "input_tokens": total_in,
        "output_tokens": total_out,
        "grand_total_tokens": total_in + total_out,
    }

    METRICS_JSON_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export safe final workspace (excluding .git/) and workspace git log snapshot
    _export_final_workspace(RUN_WORKSPACE, FINAL_WORKSPACE_DIR)
    git_log_stat = _git_cmd(RUN_WORKSPACE, "log", "--stat", "--decorate")
    GIT_LOG_PATH.write_text(git_log_stat + "\n", encoding="utf-8")

    logger.info(
        "=== Experiment Finished | Final Train=%.4f (%s) | Final Holdout=%.4f (%s) | Grand Total Tokens=%d in / %d out (%d total) ===",
        final_train["avg_score"],
        state["final_evaluation"]["train_passed"],
        final_holdout["avg_score"],
        state["final_evaluation"]["holdout_passed"],
        total_in,
        total_out,
        total_in + total_out,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
