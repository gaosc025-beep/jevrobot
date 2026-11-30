"""Start the Waypoint hierarchy workbench or run a single task."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import uvicorn

from jev_robot.app import StartRequest, create_app
from jev_robot.runtime import DEFAULT_DATA_DIR, DEFAULT_MAX_PARALLEL_RUNS
from jev_robot.waypoint_schema import DEFAULT_PHYSICS_SECONDS


def main():
    parser = argparse.ArgumentParser(description="Jev Robot: Waypoint hierarchy")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--max-parallel-runs", type=int, default=DEFAULT_MAX_PARALLEL_RUNS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--run-task", metavar="TASK_ID", help="Run a dataset task with GPT and Jev")
    parser.add_argument("--use-simulator-truth", action=argparse.BooleanOptionalAction, default=False,
                        help="Use the simulator-truth baseline (default: RGB-D and encoders)")
    parser.add_argument("--consent", action="store_true",
                        help="Authorize sending task observations to GPT/Jev within the request budgets")
    parser.add_argument("--instruction", default="")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--init-state-id", type=int)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--max-gpt-calls", type=int)
    parser.add_argument("--gpt-model")
    parser.add_argument("--gpt-reasoning-effort")
    parser.add_argument("--max-reobservations", type=int, default=10)
    parser.add_argument("--max-physics-seconds", type=float, default=DEFAULT_PHYSICS_SECONDS)
    parser.add_argument("--max-decisions", type=int)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.run_task:
        from jev_robot.live import run_task

        if not args.consent:
            parser.error("--run-task requires --consent for GPT/Jev requests and data sharing")
        directory = args.output or args.data_dir / (
            "cli-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        try:
            request = StartRequest(
                task_id=args.run_task, instruction=args.instruction, consent=args.consent,
                use_simulator_truth=args.use_simulator_truth, seed=args.seed, init_state_id=args.init_state_id,
                max_calls=args.max_calls, max_gpt_calls=args.max_gpt_calls, max_decisions=args.max_decisions,
                gpt_model=args.gpt_model, gpt_reasoning_effort=args.gpt_reasoning_effort,
                max_reobservations=args.max_reobservations, max_physics_seconds=args.max_physics_seconds,
            )
            disclosure = ("Sends the dataset task, simulator geometry, robot state and execution feedback"
                          if args.use_simulator_truth else
                          "Sends the task, RGB-D observations, calibration, encoders and execution feedback")
            print(f"{disclosure} to GPT/Jev. Request limits: GPT {request.max_gpt_calls}, "
                  f"Jev {request.max_calls}.", flush=True)
            summary = run_task(directory, request, timeout=args.timeout)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        except (OSError, RuntimeError, ValueError) as exc:
            parser.exit(1, f"Waypoint execution failed: {exc}\n")
        report = summary["report"]
        success = report.get("status") == "completed" and (report.get("completion") or {}).get("verified") is True
        if not args.use_simulator_truth:
            success = success and report.get("independent_task_success") is True
        raise SystemExit(0 if success else 1)

    try:
        app = create_app(args.data_dir, max_parallel_runs=args.max_parallel_runs)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Unable to start Jev Robot: {exc}\n")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
