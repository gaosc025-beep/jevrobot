"""Local workbench for the Waypoint hierarchy."""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cap_policy.agents.agent_client import AgentError
from cap_policy.agents.gpt_source import set_source, source_status
from cap_policy.coding.programs import ProgramArtifact
from cap_policy.runtime.service import ACTIVE
from jev_robot import waypoint_control
from jev_robot.client import API_URL, MODEL, JevError, api_key
from jev_robot.embodied_motion import MOTION_VERSION
from jev_robot.runtime import (
    DEFAULT_DATA_DIR,
    DEFAULT_MAX_PARALLEL_RUNS,
    RESUMABLE_STATUSES,
    create_service,
)
from jev_robot.understanding import provider_status
from jev_robot.waypoint_planner import planner_config, planner_model_options
from jev_robot.waypoint_prompts import PROMPT_VERSION
from jev_robot.waypoint_report import effective_report, trace_view, ui_report
from jev_robot.waypoint_schema import CONTROL_MODE as WAYPOINT_MODE
from jev_robot.waypoint_schema import DEFAULT_MAX_JEV_CALLS, DEFAULT_PHYSICS_SECONDS, PROTOCOL
from jev_robot.waypoint_sensors import SENSOR_PROGRAM_PREFIX, observation_sources, require_sensor_adapter
from jev_robot.waypoint_visuals import OBSERVATION_FILE, observation_records


class StartRequest(BaseModel):
    task_id: str = Field(min_length=1, max_length=200)
    mode: Literal["text"] = "text"
    control_mode: Literal["waypoint-hierarchical"] = WAYPOINT_MODE
    state_mode: Literal["full"] = "full"
    use_simulator_truth: bool = Field(default=False, strict=True)
    instruction: str = Field(default="", max_length=2000)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1, strict=True)
    init_state_id: int | None = Field(default=None, ge=0, strict=True)
    max_calls: int | None = Field(default=None, ge=1, strict=True)
    max_gpt_calls: int | None = Field(default=None, ge=1, le=512, strict=True)
    gpt_model: str | None = Field(default=None, min_length=1, max_length=200)
    gpt_reasoning_effort: str | None = Field(default=None, min_length=1, max_length=60)
    max_decisions: int | None = Field(default=None, ge=1, strict=True)
    max_reobservations: int = Field(default=10, ge=0, le=20, strict=True)
    max_physics_seconds: float = Field(default=DEFAULT_PHYSICS_SECONDS, gt=0, le=600)
    consent: bool = Field(default=False, strict=True)
    preview: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def request_budget(self):
        if self.max_calls is None:
            self.max_calls = 2 * self.max_decisions if self.max_decisions else DEFAULT_MAX_JEV_CALLS
        if not self.preview and self.max_calls < 2:
            raise ValueError("A hierarchical round requires at least two Jev requests")
        if self.max_decisions is None:
            self.max_decisions = max(1, self.max_calls // 2)
        if self.max_gpt_calls is None:
            self.max_gpt_calls = min(self.max_decisions, 512)
        if not self.use_simulator_truth and not self.preview and self.max_gpt_calls < 2:
            raise ValueError("Sensor hierarchy needs one scene-grounding and at least one waypoint GPT request")
        return self


class ResumeRequest(BaseModel):
    consent: Literal[True]


class GptSourceRequest(BaseModel):
    source: Literal["relay", "openai"]


def program_for(options):
    # The simulator executes a fixed adapter with validated options.
    source = ("from jev_robot.waypoint_controller import execute\n\n"
              f"OPTIONS = {options!r}\n\n"
              "def run(robot, skills):\n    return execute(robot, skills, OPTIONS)\n")
    prefix = ("jev_robot_waypoint_hierarchical_" if options["use_simulator_truth"]
              else SENSOR_PROGRAM_PREFIX)
    return ProgramArtifact(id=prefix + options["mode"], source=source, origin="jev_robot")


def start_waypoint(runs, request, *, retain_scene=False, resume_from=None):
    if not request.preview and not request.consent:
        raise ValueError("Explicit API data-sharing and budget consent is required.")
    task = runs.plugin.task(request.task_id)
    instruction = request.instruction.strip() or task["language"]
    if request.use_simulator_truth and instruction != task["language"].strip():
        raise ValueError("Waypoint instruction must match the trusted dataset goal")
    if not request.preview:
        if not request.use_simulator_truth:
            require_sensor_adapter()
        config = planner_config(model=request.gpt_model, reasoning_effort=request.gpt_reasoning_effort,
                                require_images=not request.use_simulator_truth)
        if not request.use_simulator_truth and not config.supports_images:
            raise ValueError("Sensor waypoint requires an enabled image-capable GPT profile")
        api_key()
    options = request.model_dump(exclude={"preview", "consent", "seed", "init_state_id"})
    options["instruction"] = instruction
    run = runs.start(
        request.task_id, request.seed, mode="preview" if request.preview else "run",
        realtime=False, init_state_id=request.init_state_id, program=program_for(options),
        record_preview=request.preview,
        retain_jev_scene=retain_scene and not request.preview and task["dataset"] == "libero",
        **({"resume_from": resume_from} if resume_from is not None else {}),
    )
    directory = runs._run_dir(run["id"]) / "jev"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "execution.json").write_text(
        json.dumps(options, ensure_ascii=False, indent=2), encoding="utf-8")
    return run


def create_app(data_dir=DEFAULT_DATA_DIR, *, service=None, max_parallel_runs=DEFAULT_MAX_PARALLEL_RUNS):
    runs = service or create_service(data_dir, max_parallel_runs=max_parallel_runs)
    max_parallel_runs = runs.max_parallel_runs
    start_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            runs.close()

    app = FastAPI(title="Jev Robot", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware,
                       allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])
    app.state.run_service = runs
    static = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.middleware("http")
    async def local_mutations(request: Request, call_next):
        origin = request.headers.get("origin")
        if (request.method not in {"GET", "HEAD", "OPTIONS"}
                and ((origin and origin != str(request.base_url).rstrip("/"))
                     or request.headers.get("sec-fetch-site") == "cross-site")):
            return JSONResponse({"detail": "Cross-origin mutations are disabled."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def get_run(identifier):
        try:
            return runs.get_run(identifier)
        except KeyError:
            raise HTTPException(404, "Run not found") from None

    def execution_options(identifier):
        try:
            path = runs._run_dir(identifier) / "jev/execution.json"
            options = json.loads(path.read_text(encoding="utf-8"))
            return options if isinstance(options, dict) else {}
        except (KeyError, OSError, json.JSONDecodeError):
            return {}

    def resume_request(run, options):
        if (run.get("mode") != "run" or run["status"] not in RESUMABLE_STATUSES
                or not (run.get("scene") or {}).get("available")
                or options.get("task_id") != run.get("task_id")):
            return None
        try:
            return StartRequest.model_validate({**options, "seed": run["seed"],
                "init_state_id": run.get("init_state_id"), "preview": False, "consent": False})
        except (ValueError, KeyError):
            return None

    def waypoint_directories(identifier):
        current = (runs._run_dir(identifier) / "jev/waypoint").resolve()
        yield current
        # The worker can move a run into its archive while a request reads it.
        for root in runs.storage_dirs:
            for path in root.glob(f"tasks/*/runs/{identifier}/jev/waypoint"):
                if path.resolve() != current:
                    yield path

    @app.get("/")
    @app.get("/text")
    def index():
        return FileResponse(static / "index.html")

    @app.get("/api/catalog")
    def catalog():
        return {**runs.catalog(), "control_modes": [WAYPOINT_MODE],
                "action_space": waypoint_control.action_space(),
                "waypoint_gpt_options": planner_model_options(),
                "waypoint_sensor_gpt_options": planner_model_options(require_images=True),
                "waypoint_observation_sources": observation_sources()}

    @app.get("/api/status")
    def status():
        try:
            api_key()
            configured = True
        except (JevError, OSError):
            configured = False
        gpt = provider_status("gpt")
        active_runs = [run for run in runs.list_runs() if run["status"] in ACTIVE]
        active = active_runs[0] if active_runs else None
        truth = bool(execution_options(active["id"]).get("use_simulator_truth")) if active else False
        return {"provider": "TypeSafe", "model": MODEL, "configured": configured,
                "gpt_source": get_gpt_source(), "gpt_configured": gpt["configured"] and gpt["supports_images"],
                "waypoint_gpt_configured": gpt["configured"], "gpt_model": gpt["model"],
                "gpt_reasoning_effort": gpt["reasoning_effort"],
                "backend": "typesafe_api", "endpoint": API_URL, "controller": PROTOCOL,
                "control_modes": [WAYPOINT_MODE], "active_run": active, "active_runs": active_runs,
                "max_parallel_runs": max_parallel_runs, "question_version": PROMPT_VERSION,
                "motion_executor": MOTION_VERSION, "waypoint_observation_sources": observation_sources(),
                "use_simulator_truth": truth,
                "observation_source": "privileged_simulator_state" if truth else "robot_sensors"}

    @app.get("/api/gpt-source")
    def get_gpt_source():
        try:
            return source_status()
        except (AgentError, OSError) as exc:
            return {"source": None, "locked": "CAP_GPT_SOURCE" in os.environ, "error": str(exc)}

    @app.post("/api/gpt-source")
    def update_gpt_source(request: GptSourceRequest):
        with start_lock:
            if runs.occupied_run_count():
                raise HTTPException(409, "请先停止正在运行的任务，再切换 GPT API 来源。")
            try:
                return set_source(request.source)
            except AgentError as exc:
                raise HTTPException(400, str(exc)) from None
            except OSError:
                raise HTTPException(503, "无法保存 GPT API 来源，请检查配置目录权限。") from None

    @app.get("/api/runs")
    def history():
        records = []
        for run in runs.list_runs():
            options = execution_options(run["id"])
            records.append({**run, "control_mode": WAYPOINT_MODE,
                            "use_simulator_truth": options.get("use_simulator_truth"),
                            "instruction": options.get("instruction") or run.get("instruction"),
                            "resume_available": resume_request(run, options) is not None})
        return {"runs": records, "can_delete": True}

    def submit(request, *, resume_from=None):
        if runs.occupied_run_count() >= max_parallel_runs:
            raise HTTPException(409, f"已达并行上限（{max_parallel_runs} 项）。")
        try:
            return start_waypoint(runs, request, retain_scene=True, resume_from=resume_from)
        except (AgentError, JevError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        except OSError:
            raise HTTPException(503, "Unable to read configuration or persist the run.") from None

    @app.post("/api/runs", status_code=201)
    def start(request: StartRequest):
        with start_lock:
            return submit(request)

    @app.delete("/api/runs/{identifier}")
    def delete_run(identifier: str):
        with start_lock:
            try:
                runs.delete_run(identifier)
            except KeyError:
                raise HTTPException(404, "Run not found") from None
            except (RuntimeError, ValueError) as exc:
                raise HTTPException(409, str(exc)) from None
            except OSError:
                logging.getLogger(__name__).exception("Unable to remove run %s", identifier)
                raise HTTPException(500, "删除记录文件失败，请检查磁盘权限后重试。") from None
        return {"id": identifier}

    @app.post("/api/runs/{identifier}/resume", status_code=201)
    def resume(identifier: str, request: ResumeRequest):
        with start_lock:
            run = get_run(identifier)
            original = resume_request(run, execution_options(identifier))
            if original is None:
                raise HTTPException(409, "该任务的仿真现场或运行配置不可用于续跑。")
            return submit(original.model_copy(update={"consent": request.consent}), resume_from=identifier)

    @app.get("/api/runs/{identifier}")
    def detail(identifier: str):
        run = get_run(identifier)
        execution = execution_options(identifier)
        run = {**run, "resume_available": resume_request(run, execution) is not None}
        directory = runs._run_dir(identifier) / "jev"
        result = {"run": run, "execution": execution, "events": runs.events(identifier), "trace": []}
        try:
            report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            report = None
        trace = trace_view(str(directory / "trace.jsonl"))
        try:
            result["trace"], result["trace_view"] = trace.read()
        except FileNotFoundError:
            trace = None
        if report is not None:
            report = effective_report(report, run)
            observation = next((event.get("data", {}).get("observation")
                                for event in reversed(result["trace"])
                                if event.get("type") == "waypoint_observation"), None)
            result["report"] = (trace.report(report, run=run, observation=observation) if trace else
                                ui_report(report, run=run, observation=observation))
        result["waypoint_observations"] = next(
            (records for root in waypoint_directories(identifier) if (records := observation_records(root))), [])
        return result

    @app.post("/api/runs/{identifier}/stop")
    def stop(identifier: str):
        with start_lock:
            run = get_run(identifier)
            if run["status"] not in ACTIVE:
                return run
            directory = runs._run_dir(identifier) / "jev"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "cancel").touch()
            return runs.stop(identifier)

    @app.get("/api/runs/{identifier}/frame")
    def frame(identifier: str):
        run = get_run(identifier)
        _, jpeg, _ = runs.live_frame(identifier)
        if jpeg is not None:
            return Response(jpeg, media_type="image/jpeg")
        saved_frame = run.get("last_frame")
        if run["status"] not in ACTIVE | {"queued"} and isinstance(saved_frame, str):
            try:
                return FileResponse(runs.artifact(identifier, saved_frame), media_type="image/jpeg")
            except (ValueError, FileNotFoundError):
                pass
        return Response(status_code=204)

    @app.get("/api/runs/{identifier}/video")
    def video(identifier: str):
        get_run(identifier)
        try:
            return FileResponse(runs.artifact(identifier, "video.mp4"), media_type="video/mp4")
        except (ValueError, FileNotFoundError):
            raise HTTPException(404, "Video is not ready") from None

    @app.get("/api/runs/{identifier}/archive/{filename}")
    def archive(identifier: str, filename: str):
        get_run(identifier)
        is_image = bool(re.fullmatch(r"[0-9]{3,}-image\.jpg", filename))
        if Path(filename).name != filename or not (filename.endswith(".json") or is_image):
            raise HTTPException(404, "Archive not found")
        path = runs._run_dir(identifier) / "jev" / filename
        if not path.is_file() or path.is_symlink():
            raise HTTPException(404, "Archive not found")
        return FileResponse(path, media_type="image/jpeg" if is_image else "application/json", filename=filename)

    @app.get("/api/runs/{identifier}/waypoint/{folder}/{filename}")
    def waypoint_archive(identifier: str, folder: str, filename: str):
        get_run(identifier)
        if folder == "gpt" and re.fullmatch(r"\d{4}-(request|response)\.json", filename):
            relative = Path("gpt") / filename
        elif folder == "state" and (filename == "task-spec.json" or re.fullmatch(r"wp_\d{4}\.json", filename)):
            relative = Path(filename)
        elif folder == "observation" and OBSERVATION_FILE.fullmatch(filename):
            relative = Path(filename)
        else:
            raise HTTPException(404, "Waypoint archive not found")
        for root in waypoint_directories(identifier):
            path = root / relative
            if path.is_file() and not path.is_symlink():
                return FileResponse(path, media_type="image/jpeg" if filename.endswith(".jpg") else "application/json")
        raise HTTPException(404, "Waypoint archive not found")

    return app
