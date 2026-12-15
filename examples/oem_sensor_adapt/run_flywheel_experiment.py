"""Stage 5 controlled experiment: OOD Data Flywheel Backflow breaking static saturation.

Starts from the Stage 4 saturated workspace (``examples/oem_sensor_adapt/results/final_workspace/``),
copies it into an isolated gitignored directory (``examples/oem_sensor_adapt/.run_workspace_flywheel/``),
injects 2 zero-leakage OOD backflow Train samples (``veh_cal_fw_01..02`` -> 9 Train total),
keeps the 5 Hold-out tasks (``veh_cal_08..12``) completely unchanged and isolated, and runs
Flywheel Round 0 Baseline + 3 evolution cycles with ``deepseek-chat`` (serial concurrency=1).

All artifacts are exported strictly to ``examples/oem_sensor_adapt/results_flywheel/``
without modifying ``examples/oem_sensor_adapt/results/``.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_evolve.algorithms.unified.openai_compat import OpenAICompatProvider
from agent_evolve.config import EvolveConfig
from agent_evolve.engine.loop import EvolutionLoop
from agent_evolve.engine.versioning import VersionControl
from agent_evolve.utils.logging import setup_logging
from examples.oem_sensor_adapt.agent import (
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    OEMSensorAdaptAgent,
    load_deepseek_api_key,
)
from examples.oem_sensor_adapt.benchmark import OEMSensorAdaptBenchmark
from examples.oem_sensor_adapt.run_experiment import (
    InstrumentedGatedEngine,
    RetryingLLMProvider,
    _evaluate_split,
    _export_final_workspace,
    _git_cmd,
    _rmtree_windows_safe,
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
SATURATED_START_WORKSPACE = BASE_DIR / "results" / "final_workspace"
RUN_WORKSPACE_FLYWHEEL = BASE_DIR / ".run_workspace_flywheel"
RESULTS_FLYWHEEL_DIR = BASE_DIR / "results_flywheel"
FINAL_WORKSPACE_DIR = RESULTS_FLYWHEEL_DIR / "final_workspace"
METRICS_JSON_PATH = RESULTS_FLYWHEEL_DIR / "metrics_summary.json"
GIT_LOG_PATH = RESULTS_FLYWHEEL_DIR / "workspace_git_log.txt"


def _copy_saturated_seed(src: Path, dst: Path) -> None:
    """Copy Stage 4 saturated workspace into clean flywheel run directory."""
    if not src.is_dir():
        raise FileNotFoundError(
            f"Stage 4 saturated workspace not found at {src}. Run Stage 4 first."
        )
    _rmtree_windows_safe(dst)

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {
            n
            for n in names
            if n in (".git", "__pycache__", ".pytest_cache", "evolution")
        }

    shutil.copytree(src, dst, ignore=_ignore)


def main() -> int:
    setup_logging("INFO")

    api_key = load_deepseek_api_key()
    if not api_key:
        logger.error("DEEPSEEK_API_KEY not found in environment or local .env.")
        return 1

    _rmtree_windows_safe(RESULTS_FLYWHEEL_DIR)
    RESULTS_FLYWHEEL_DIR.mkdir(parents=True, exist_ok=True)
    _copy_saturated_seed(SATURATED_START_WORKSPACE, RUN_WORKSPACE_FLYWHEEL)

    vc = VersionControl(RUN_WORKSPACE_FLYWHEEL)
    vc.init()
    evo0_hash = _git_cmd(RUN_WORKSPACE_FLYWHEEL, "rev-parse", "--short", "HEAD")

    base_provider = OpenAICompatProvider(
        model=DEEPSEEK_MODEL,
        api_key=api_key,
        base_url=DEEPSEEK_BASE_URL,
    )
    retrying_llm = RetryingLLMProvider(base_provider)

    benchmark = OEMSensorAdaptBenchmark(include_flywheel_backflow=True)
    agent = OEMSensorAdaptAgent(
        RUN_WORKSPACE_FLYWHEEL,
        llm=retrying_llm,
        model=DEEPSEEK_MODEL,
        base_url=DEEPSEEK_BASE_URL,
        max_tokens=2048,
        temperature=0.0,
    )

    state: dict[str, Any] = {
        "experiment": "oem_sensor_adapt_flywheel_backflow_3rounds",
        "model": DEEPSEEK_MODEL,
        "started_at": datetime.now().isoformat(),
        "seed_source": "results/final_workspace (Stage 4 Round 2/6 saturated state)",
        "config": {
            "batch_size": 9,
            "max_cycles": 3,
            "egl_window": 10,
            "solve_workers": 1,
            "evolver_max_turns": 12,
            "evolver_max_tokens": 6144,
            "train_tasks": 9,
            "holdout_tasks": 5,
        },
        "rounds": [],
    }

    # ── Flywheel Round 0: Saturated Start Evaluation (9 Train + 5 Hold-out) ──
    logger.info("=== Starting Flywheel Round 0 (Backflow Baseline) Evaluation ===")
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
        "gate_decision": "Flywheel-Baseline",
        "rollback_reason": None,
        "commit_hash": evo0_hash,
        "rejected_commit_hash": None,
        "git_tag": "evo-0",
        "diff_stat": "Initialized from Stage 4 saturated final_workspace + 2 OOD backflow Train tasks",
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
        "=== Flywheel Round 0 | train=%.4f (%s) | holdout=%.4f (%s) | commit=%s (evo-0) | %.1fs ===",
        round0_record["train_score"],
        round0_record["train_passed"],
        round0_record["holdout_score"],
        round0_record["holdout_passed"],
        evo0_hash,
        r0_elapsed,
    )

    # ── Flywheel Rounds 1 ~ 3: Full EvolutionLoop ───────────────────────────
    config = EvolveConfig(
        batch_size=9,
        max_cycles=3,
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
        run_workspace=RUN_WORKSPACE_FLYWHEEL,
        checkpoint_state=state,
        checkpoint_path=METRICS_JSON_PATH,
        max_turns=12,
        max_tokens=6144,
    )
    engine._best_holdout_score = r0_holdout["avg_score"]
    engine._best_holdout_pass_count = r0_holdout["passed"]
    engine._best_train_score = r0_train["avg_score"]
    engine._cycle_start_ts = time.perf_counter()

    loop = EvolutionLoop(agent=agent, benchmark=benchmark, engine=engine, config=config)
    evo_result = loop.run(cycles=3)

    # ── Final Post-Flywheel Per-Task Evaluation Snapshot ────────────────────
    logger.info("=== Running Final Flywheel Per-Task Evaluation Snapshot ===")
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

    _export_final_workspace(RUN_WORKSPACE_FLYWHEEL, FINAL_WORKSPACE_DIR)
    git_log_stat = _git_cmd(RUN_WORKSPACE_FLYWHEEL, "log", "--stat", "--decorate")
    GIT_LOG_PATH.write_text(git_log_stat + "\n", encoding="utf-8")

    logger.info(
        "=== Flywheel Experiment Finished | Final Train=%.4f (%s) | Final Holdout=%.4f (%s) | Grand Total Tokens=%d in / %d out (%d total) ===",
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
