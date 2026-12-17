"""Start the Waypoint hierarchy workbench or run a single task."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import uvicorn

from cap_policy.agents.agent_client import MODEL_PROVIDERS
from jev_robot.app import CONTROL_MODES, DIRECT_MODES, StartRequest, create_app
from jev_robot.runtime import DEFAULT_DATA_DIR, DEFAULT_MAX_PARALLEL_RUNS
from jev_robot.waypoint_schema import DEFAULT_PHYSICS_SECONDS


def main():
    parser = argparse.ArgumentParser(description="Jev Robot: Waypoint hierarchy")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8096, help="HTTP port (default: %(default)s)")
    parser.add_argument("--max-parallel-runs", type=int, default=DEFAULT_MAX_PARALLEL_RUNS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--run-task", metavar="TASK_ID", help="Run a dataset task with VLM and Jev")
    parser.add_argument("--control-mode", choices=CONTROL_MODES, default=CONTROL_MODES[0])
    parser.add_argument("--experience-mode", choices=["auto", "shadow", "frozen", "off"], default="auto",
                        help="RGB-D waypoint experience policy for this run or workbench default")
    parser.add_argument("--codex-source", help="Codex profile for this task, e.g. profile:chatgpt:work")
    parser.add_argument("--max-tool-calls", type=int, help="Codex robot tool call limit (not an API request limit)")
    parser.add_argument("--use-simulator-truth", action=argparse.BooleanOptionalAction, default=False,
                        help="Use the simulator-truth baseline (default: RGB-D and encoders)")
    parser.add_argument("--consent", action="store_true",
                        help="Authorize sending task observations to VLM/Jev within the request budgets")
    parser.add_argument("--instruction", default="")
    parser.add_argument("--seed", type=int, default=None, help="Override the dataset task's default seed")
    parser.add_argument("--init-state-id", type=int)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--max-gpt-calls", type=int)
    parser.add_argument("--vlm-provider", choices=MODEL_PROVIDERS, default="gpt")
    parser.add_argument("--gpt-model", "--vlm-model")
    parser.add_argument("--gpt-reasoning-effort", "--vlm-reasoning-effort")
    parser.add_argument("--max-reobservations", type=int, default=10)
    parser.add_argument("--max-physics-seconds", type=float, default=DEFAULT_PHYSICS_SECONDS)
    parser.add_argument("--max-decisions", type=int)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.run_task:
        from jev_robot import codex_control
        from jev_robot.live import run_task

        if not args.consent:
            parser.error("--run-task requires --consent for VLM/Jev requests and data sharing")
        directory = args.output or args.data_dir / (
            "cli-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        try:
            request = StartRequest(
                task_id=args.run_task, instruction=args.instruction, consent=args.consent,
                control_mode=args.control_mode, max_tool_calls=args.max_tool_calls, experience_mode=args.experience_mode,
                codex_source=args.codex_source,
                use_simulator_truth=args.use_simulator_truth, seed=args.seed, init_state_id=args.init_state_id,
                max_calls=args.max_calls, max_gpt_calls=args.max_gpt_calls, max_decisions=args.max_decisions,
                vlm_provider=args.vlm_provider, gpt_model=args.gpt_model, gpt_reasoning_effort=args.gpt_reasoning_effort,
                max_reobservations=args.max_reobservations, max_physics_seconds=args.max_physics_seconds,
            )
            if args.control_mode == 'codex-tools':
                print("Codex receives the task, requested images, calibration, measurements and robot state. "
                      f"Optional SAM3.1 receives RGB. Up to {request.max_tool_calls} robot tool calls.", flush=True)
            elif args.control_mode in DIRECT_MODES:
                print("The selected VLM receives the task, camera images, depth preview, calibration, robot "
                      f"state and execution feedback. Up to {request.max_gpt_calls} VLM requests.", flush=True)
            else:
                source = ("simulator geometry" if args.use_simulator_truth else
                          "fixed and available wrist RGB, depth previews, calibration and measured surfaces")
                visual = ("" if args.use_simulator_truth else
                          " Independent goal and rotation checks send relevant task evidence and images to Jev. "
                          "SAM3.1 receives RGB for segmentation and tracking.")
                print(f"{args.vlm_provider} receives the task, {source}, robot state and execution feedback. "
                      f"Jev receives local choices, relevant measurements, checks and channel errors.{visual} "
                      f"Up to {request.max_gpt_calls} VLM and {request.max_calls or 0} Jev requests.", flush=True)
            try:
                summary = run_task(directory, request, timeout=args.timeout,
                                   experience_root=None if args.output else args.data_dir)
            except codex_control.SourceCheckError as exc:
                if not exc.login or not sys.stdin.isatty():
                    raise
                if input('登录已失效，打开浏览器重新授权并继续？[y/N] ').strip().lower() not in ('y', 'yes'):
                    raise
                codex_control.verify_source(exc.source, renew=True)
                if request.control_mode == codex_control.CONTROL_MODE:
                    request = request.model_copy(update={'codex_source': exc.source})
                summary = run_task(directory, request, timeout=args.timeout,
                                   experience_root=None if args.output else args.data_dir)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        except (OSError, RuntimeError, ValueError) as exc:
            parser.exit(1, f"Waypoint execution failed: {exc}\n")
        report = summary["report"]
        if args.control_mode in DIRECT_MODES:
            raise SystemExit(0 if summary['run_status'] == 'succeeded' else 1)
        success = report.get("status") == "completed" and (report.get("completion") or {}).get("verified") is True
        if not args.use_simulator_truth:
            success = success and report.get("independent_task_success") is True
        raise SystemExit(0 if success else 1)

    try:
        app = create_app(args.data_dir, max_parallel_runs=args.max_parallel_runs, experience_mode=args.experience_mode)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Unable to start Jev Robot: {exc}\n")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
