"""OEMSensorAdaptBenchmark -- BenchmarkAdapter implementation for multi-OEM calibration."""

from __future__ import annotations

import json
from typing import Any

from agent_evolve.algorithms.unified.types import FeedbackCapability
from agent_evolve.benchmarks.base import BenchmarkAdapter
from agent_evolve.types import Feedback, Task, Trajectory

from .dataset import (
    CalibrationSample,
    build_dataset,
    build_flywheel_backflow_samples,
    get_ground_truth_fingerprints,
)
from .verifier import verify_calibration_output


class OEMSensorAdaptBenchmark(BenchmarkAdapter):
    """Deterministic physical benchmark for heterogeneous OEM sensor calibration.

    Strictly separates 7 train tasks (or 9 when ``include_flywheel_backflow=True``)
    and 5 holdout tasks. All ground-truth parameters are kept inside the benchmark
    object (never exposed inside Task.input).
    """

    def __init__(self, *, include_flywheel_backflow: bool = False) -> None:
        self._samples: list[CalibrationSample] = build_dataset()
        if include_flywheel_backflow:
            self._samples.extend(build_flywheel_backflow_samples())
        self._by_id: dict[str, CalibrationSample] = {s.task_id: s for s in self._samples}
        self._by_split: dict[str, list[CalibrationSample]] = {
            "train": [s for s in self._samples if s.split == "train"],
            "holdout": [s for s in self._samples if s.split == "holdout"],
        }
        self.feedback_capability = FeedbackCapability(
            has_pass_fail=True,
            has_partial_score=True,
            has_per_claim=False,
            has_per_test=False,
            solver_may_propose=False,
            judge_available=False,
        )

    def get_tasks(self, split: str = "train", limit: int = 10) -> list[Task]:
        """Return tasks for the requested split ('train' or 'holdout'/'test')."""
        resolved_split = "holdout" if split in ("holdout", "test") else "train"
        selected = self._by_split.get(resolved_split, [])[:limit]
        tasks: list[Task] = []
        for sample in selected:
            payload = {
                "oem_code": sample.oem_code,
                "image_width": sample.image_width,
                "image_height": sample.image_height,
                "raw_sensor_config": sample.raw_config,
                "calibration_targets": sample.calibration_targets,
            }
            task_input = (
                "Normalize and verify the following heterogeneous OEM camera-LiDAR "
                "calibration configuration into the standard vehicle FLU JSON schema.\n\n"
                "```json\n"
                f"{json.dumps(payload, indent=2, ensure_ascii=False)}\n"
                "```"
            )
            tasks.append(
                Task(
                    id=sample.task_id,
                    input=task_input,
                    metadata={
                        "split": sample.split,
                        "oem_code": sample.oem_code,
                        "raw_config": sample.raw_config,
                        "calibration_targets": sample.calibration_targets,
                        "image_width": sample.image_width,
                        "image_height": sample.image_height,
                    },
                )
            )
        return tasks

    def evaluate(self, task: Task, trajectory: Trajectory) -> Feedback:
        """Deterministically evaluate agent output against physical geometry."""
        sample = self._by_id.get(task.id)
        if sample is None:
            return Feedback(
                success=False,
                score=0.0,
                detail=f"Unknown task_id: {task.id}",
            )
        return verify_calibration_output(trajectory.output, sample)

    def get_anti_cheat_fingerprints(self) -> list[dict[str, Any]]:
        """Provide numeric & identifier fingerprints across ALL splits for static auditing."""
        return get_ground_truth_fingerprints(self._samples)
