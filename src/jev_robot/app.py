"""Local robot task workbench."""
from __future__ import annotations

import asyncio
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

from cap_policy.agents import codex_profiles
from cap_policy.agents.agent_client import MODEL_PROVIDERS, AgentError, RelayClient, agents_config_path, load_config
from cap_policy.agents.gpt_source import set_source, source_status
from cap_policy.coding.programs import ProgramArtifact
from cap_policy.runtime.service import ACTIVE
from jev_robot import waypoint_control
from jev_robot import codex_control
from jev_robot.client import API_URL, MODEL, JevError, api_key
from jev_robot.decision_models import DecisionPool, benchmark, decision_model
from jev_robot.embodied_motion import MOTION_VERSION
from jev_robot.experience_store import DATASETS as EXPERIENCE_DATASETS, for_run, sync
from jev_robot.waypoint_evolution import overview
from jev_robot.runtime import (
    DEFAULT_DATA_DIR,
    DEFAULT_MAX_PARALLEL_RUNS,
    RESUMABLE_STATUSES,
    create_service,
    task_wall_seconds,
)
from jev_robot.understanding import provider_status
from jev_robot.vlm_direct import CONTROL_MODE as VLM_MODE
from jev_robot.vlm_direct import DATASETS as VLM_DATASETS
from jev_robot.vlm_direct import DEFAULT_MAX_GPT_CALLS as VLM_DEFAULT_MAX_CALLS
from jev_robot.vlm_direct import PROGRAM_PREFIX as VLM_PROGRAM_PREFIX
from jev_robot.waypoint_planner import planner_config, planner_model_options
from jev_robot.waypoint_prompts import PROMPT_VERSION
from jev_robot.waypoint_report import effective_report, trace_view, ui_report
from jev_robot.waypoint_schema import CONTROL_MODE as WAYPOINT_MODE
from jev_robot.waypoint_schema import DEFAULT_MAX_JEV_CALLS, DEFAULT_PHYSICS_SECONDS, PROTOCOL
from jev_robot.waypoint_sensors import SENSOR_PROGRAM_PREFIX, observation_sources, require_sensor_adapter
from jev_robot.waypoint_visuals import OBSERVATION_FILE, observation_records

DIRECT_MODES = {VLM_MODE, codex_control.CONTROL_MODE}
CONTROL_MODES = [WAYPOINT_MODE, VLM_MODE, codex_control.CONTROL_MODE]


class StartRequest(BaseModel):
    task_id: str = Field(min_length=1, max_length=200)
    mode: Literal["text"] = "text"
    control_mode: Literal["waypoint-hierarchical", "vlm-direct", "codex-tools"] = WAYPOINT_MODE
    state_mode: Literal["full"] = "full"
    use_simulator_truth: bool = Field(default=False, strict=True)
    experience_mode: Literal["auto", "shadow", "frozen", "off"] = "auto"
    instruction: str = Field(default="", max_length=2000)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1, strict=True)
    init_state_id: int | None = Field(default=None, ge=0, strict=True)
    max_calls: int | None = Field(default=None, ge=1, strict=True)
    max_gpt_calls: int | None = Field(default=None, ge=1, le=512, strict=True)
    max_tool_calls: int | None = Field(default=None, ge=1, le=512, strict=True)
    codex_source: str | None = Field(default=None, max_length=160)
    vlm_provider: Literal["gpt", "deepseek"] = "gpt"
    gpt_model: str | None = Field(default=None, min_length=1, max_length=200)
    decision_model: str | None = Field(default=None, min_length=1, max_length=32)
    gpt_reasoning_effort: str | None = Field(default=None, min_length=1, max_length=60)
    max_decisions: int | None = Field(default=None, ge=1, strict=True)
    max_reobservations: int = Field(default=10, ge=0, le=20, strict=True)
    max_physics_seconds: float = Field(default=DEFAULT_PHYSICS_SECONDS, gt=0, le=600)
    consent: bool = Field(default=False, strict=True)
    preview: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def request_budget(self):
        if self.decision_model is not None:
            decision_model(self.decision_model)
            if self.control_mode != WAYPOINT_MODE:
                raise ValueError("只有 Waypoint 分层使用小脑模型。")
        if self.codex_source is not None and (self.control_mode != codex_control.CONTROL_MODE or not self.codex_source):
            raise ValueError("Codex 来源仅适用于自主工具控制")
        if self.control_mode in DIRECT_MODES:
            if self.use_simulator_truth:
                raise ValueError("Direct VLM does not use simulator truth")
            if self.control_mode == codex_control.CONTROL_MODE:
                if self.vlm_provider != "gpt":
                    raise ValueError("Codex 自主工具控制使用独立的 Codex 来源。")
                if self.max_gpt_calls is not None:
                    raise ValueError('Codex CLI uses max_tool_calls, not max_gpt_calls')
                self.max_tool_calls = self.max_tool_calls or 50
            elif self.max_gpt_calls is None:
                self.max_gpt_calls = VLM_DEFAULT_MAX_CALLS
            return self
        if self.max_calls is None:
            self.max_calls = 2 * self.max_decisions if self.max_decisions else DEFAULT_MAX_JEV_CALLS
        if not self.preview and self.max_calls < 2:
            raise ValueError("A hierarchical round requires at least two Jev requests")
        if self.max_decisions is None:
            self.max_decisions = max(1, self.max_calls // 2)
        if self.max_gpt_calls is None:
            self.max_gpt_calls = min(self.max_decisions, 512)
        if not self.use_simulator_truth and not self.preview and self.max_gpt_calls < 2:
            raise ValueError("Sensor hierarchy needs one scene-grounding and at least one waypoint VLM request")
        return self


class ResumeRequest(BaseModel):
    consent: Literal[True]


class DecisionRequest(BaseModel):
    model: str | None = Field(..., min_length=1, max_length=32)


class GptSourceRequest(BaseModel):
    source: str = Field(min_length=1, max_length=160)


def program_for(options, *, native_instruction=False):
    # The simulator executes a fixed adapter with validated options.
    argument = ('{**OPTIONS, "instruction": robot.native_instruction}' if native_instruction else 'OPTIONS')
    direct = options.get("control_mode") in DIRECT_MODES
    codex = options.get("control_mode") == codex_control.CONTROL_MODE
    module = "codex_control" if codex else "vlm_direct" if direct else "waypoint_controller"
    parameters = "robot" if direct else "robot, skills"
    source = (f"from jev_robot.{module} import execute\n\n"
              f"OPTIONS = {options!r}\n\n"
              f"def run({parameters}):\n    return execute({parameters}, {argument})\n")
    prefix = codex_control.PROGRAM_PREFIX if codex else VLM_PROGRAM_PREFIX if direct else (
        "jev_robot_waypoint_hierarchical_" if options["use_simulator_truth"] else SENSOR_PROGRAM_PREFIX)
    return ProgramArtifact(id=prefix + options["mode"], source=source, origin="jev_robot")


def check_codex_login(request):
    if request.preview or not request.consent or request.control_mode != codex_control.CONTROL_MODE:
        return request
    source = request.codex_source or codex_profiles.current_source()
    if source and source.split(':')[:2] == ['profile', 'chatgpt']:
        codex_control.verify_source(source)
    return request.model_copy(update={'codex_source': source})


def start_waypoint(runs, request, *, retain_scene=False, resume_from=None, prepare_decision=None):
    if not request.preview and not request.consent:
        raise ValueError("Explicit API data-sharing and budget consent is required.")
    task = runs.plugin.task(request.task_id)
    direct = request.control_mode in DIRECT_MODES
    if direct and task['dataset'] not in VLM_DATASETS:
        raise ValueError("Direct VLM is available for LIBERO, LIBERO-PRO and RoboLab")
    if task.get('sensor_only') and request.use_simulator_truth and not request.preview:
        raise ValueError('RoboDojo evaluation requires the RGB-D waypoint mode')
    if task.get('seed_choices'):
        if request.seed is None:
            request = request.model_copy(update={'seed': task['default_seed']})
        if request.seed not in task['seed_choices']:
            raise ValueError('RoboDojo evaluation seed must be 0, 1 or 2')
    instruction = request.instruction.strip() or task["language"]
    if request.use_simulator_truth and instruction != task["language"].strip():
        raise ValueError("Waypoint instruction must match the trusted dataset goal")
    if not request.preview and request.control_mode == codex_control.CONTROL_MODE:
        codex_control.require_codex()
        if request.codex_source:
            codex_profiles.read_profile(request.codex_source, cli=True)
    elif not request.preview:
        if not direct and not request.use_simulator_truth:
            require_sensor_adapter()
        config = planner_config(provider=request.vlm_provider, model=request.gpt_model,
                                reasoning_effort=request.gpt_reasoning_effort,
                                require_images=not request.use_simulator_truth)
        if codex_profiles.is_chatgpt(getattr(config, 'api_source', None)):
            codex_control.verify_source(config.api_source)
        if not request.use_simulator_truth and not config.supports_images:
            mode_label = "Direct VLM" if direct else "Sensor waypoint"
            raise ValueError(f"{mode_label} requires an enabled image-capable VLM profile")
        if not direct and request.decision_model is None:
            api_key()
    excluded = {"preview", "consent", "seed", "init_state_id", "experience_mode"}
    if request.control_mode == codex_control.CONTROL_MODE:
        excluded.add("vlm_provider")
    if request.preview or request.decision_model is None:
        excluded.add("decision_model")
    if not request.codex_source:
        excluded.add('codex_source')
    if direct:
        excluded.update({"max_calls", "max_decisions", "max_reobservations"})
    excluded.add('max_gpt_calls' if request.control_mode == codex_control.CONTROL_MODE else 'max_tool_calls')
    options = request.model_dump(exclude=excluded)
    if "decision_model" in options:
        if prepare_decision is None:
            raise ValueError("请通过 Jev Robot 工作台加载本地小脑模型。")
        options["decision_repository"] = decision_model(request.decision_model).repo
        options["decision_load_seconds"] = prepare_decision(request.decision_model)
    if not request.preview:
        options["timeout"] = task_wall_seconds(task)
    options["instruction"] = instruction
    if task.get('native_instruction'):
        options['instruction'] = ''
    if not request.preview and not direct and not request.use_simulator_truth:
        root = getattr(runs, "experience_root", None) or getattr(runs, "data_dir", None)
        if resume_from:
            # Resuming a live scene must not switch the policy halfway through.
            previous = json.loads((runs._run_dir(resume_from) / "jev/execution.json").read_bytes())
            options["evolution"] = previous.get("evolution") or {"mode": "off", "selection": "off"}
        elif root and task.get("dataset") in EXPERIENCE_DATASETS:
            options["evolution"] = for_run(root, task, request, options, config)
    run = runs.start(
        request.task_id, request.seed, mode="preview" if request.preview else "run",
        realtime=False, init_state_id=request.init_state_id,
        program=program_for(options, native_instruction=task.get('native_instruction', False)),
        record_preview=request.preview,
        retain_jev_scene=retain_scene and not request.preview and task["dataset"] == "libero",
        **({"resume_from": resume_from} if resume_from is not None else {}),
    )
    directory = runs._run_dir(run["id"]) / "jev"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "execution.json").write_text(
        json.dumps(options, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**run, "control_mode": request.control_mode, "decision_model": options.get("decision_model")}


def create_app(data_dir=DEFAULT_DATA_DIR, *, service=None, max_parallel_runs=DEFAULT_MAX_PARALLEL_RUNS,
               experience_mode="auto"):
    runs = service or create_service(data_dir, max_parallel_runs=max_parallel_runs)
    max_parallel_runs = runs.max_parallel_runs
    start_lock = threading.Lock()
    decisions = DecisionPool()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            try:
                runs.close()
            finally:
                decisions.close()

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

    def prepare_decision(key):
        # Called under start_lock, so a new run cannot lose its server during registration.
        active_models = {model for run in runs.list_runs() if run["status"] in ACTIVE
                         if (model := execution_options(run["id"]).get("decision_model"))}
        return decisions.select(key, active_models=active_models)

    @app.post("/api/decision-model")
    def select_decision(request: DecisionRequest):
        try:
            with start_lock:
                prepare_decision(request.model)
                return decisions.status()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None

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
        providers = {key: {"options": planner_model_options(provider=key),
                           "vision_options": planner_model_options(provider=key, require_images=True)}
                     for key in MODEL_PROVIDERS}
        return {**runs.catalog(), "control_modes": CONTROL_MODES,
                "decision_benchmark": benchmark(),
                "vlm_direct_datasets": VLM_DATASETS,
                "action_space": waypoint_control.action_space(),
                "vlm_providers": providers,
                "waypoint_gpt_options": providers["gpt"]["options"],
                "waypoint_sensor_gpt_options": providers["gpt"]["vision_options"],
                "waypoint_observation_sources": observation_sources()}

    @app.get("/api/status")
    def status():
        try:
            api_key()
            configured = True
        except (JevError, OSError):
            configured = False
        vlm_status = {key: provider_status(key) for key in MODEL_PROVIDERS}
        gpt = vlm_status["gpt"]
        active_runs = []
        for run in runs.list_runs():
            if run["status"] in ACTIVE:
                options = execution_options(run["id"])
                active_runs.append({**run, "control_mode": options.get("control_mode", WAYPOINT_MODE),
                                    "decision_model": options.get("decision_model")})
        active = active_runs[0] if active_runs else None
        truth = bool(execution_options(active["id"]).get("use_simulator_truth")) if active else False
        return {"provider": "TypeSafe", "model": MODEL, "configured": configured,
                "decision_pool": decisions.status(),
                "vlm_status": vlm_status,
                "gpt_source": get_gpt_source(), "gpt_configured": gpt["configured"] and gpt["supports_images"],
                "waypoint_gpt_configured": gpt["configured"], "gpt_model": gpt["model"],
                "gpt_reasoning_effort": gpt["reasoning_effort"],
                "backend": "typesafe_api", "endpoint": API_URL, "controller": PROTOCOL,
                "codex_sources": codex_control.source_options(),
                "codex_current": codex_control.current_source_status(),
                "control_modes": CONTROL_MODES, "codex_cli_available": bool(codex_control.binary()),
                "active_run": active, "active_runs": active_runs,
                "max_parallel_runs": max_parallel_runs, "question_version": PROMPT_VERSION,
                "motion_executor": MOTION_VERSION, "waypoint_observation_sources": observation_sources(),
                "use_simulator_truth": truth,
                "observation_source": "privileged_simulator_state" if truth else "robot_sensors"}

    @app.get("/api/experience/{dataset}")
    def experience_status(dataset: str):
        if dataset not in EXPERIENCE_DATASETS:
            raise HTTPException(404, "Unknown dataset")
        return overview(*sync(runs.data_dir, dataset, action="status"))

    @app.get("/api/gpt-source")
    def get_gpt_source():
        try:
            return source_status()
        except (AgentError, OSError) as exc:
            return {"source": None, "locked": "CAP_GPT_SOURCE" in os.environ, "error": str(exc)}

    @app.exception_handler(codex_control.SourceCheckError)
    async def source_error(request, exc):
        return JSONResponse({'detail': str(exc), 'source': exc.source, 'login': exc.login, 'key_rejected': exc.key_rejected},
                            status_code=401 if exc.login else 400)

    @app.post("/api/codex-source/{action}")
    def check_source(action: Literal['verify', 'renew'], request: GptSourceRequest):
        try:
            codex_control.verify_source(request.source, renew=action == 'renew')
        except codex_control.SourceCheckError:
            raise
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return {'source': request.source, 'verified': True}

    @app.post("/api/gpt-source")
    def update_gpt_source(request: GptSourceRequest):
        if runs.occupied_run_count() or 'CAP_GPT_SOURCE' in os.environ:
            raise HTTPException(409, '任务正在运行或来源已锁定，无法切换。')
        try:
            if request.source.startswith(codex_profiles.PREFIX):
                if request.source not in codex_profiles.choices(cli=True):
                    raise HTTPException(400, 'GPT API 来源不可用。')
                codex_control.verify_source(request.source)
                if codex_profiles.is_chatgpt(request.source):
                    load_config(path=agents_config_path('gpt'), api_source=request.source)
            else:
                config = load_config(path=agents_config_path('gpt'), api_source=request.source)
                try:
                    models = asyncio.run(RelayClient(config).list_models())
                except AgentError as exc:
                    if 'HTTP 401' in str(exc):
                        raise codex_control.SourceCheckError(request.source, 21) from None
                    raise
                if not config.enabled or config.model not in models:
                    raise HTTPException(400, '模型未启用或不在该来源的可用列表中。')
        except codex_control.SourceCheckError:
            raise
        except (AgentError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from None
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
            records.append({**run, "control_mode": options.get("control_mode", WAYPOINT_MODE),
                            "decision_model": options.get("decision_model"),
                            "use_simulator_truth": options.get("use_simulator_truth"),
                            "instruction": options.get("instruction") or run.get("instruction"),
                            "resume_available": resume_request(run, options) is not None})
        return {"runs": records, "can_delete": True}

    def submit(request, *, resume_from=None):
        try:
            if "experience_mode" not in request.model_fields_set:
                request = request.model_copy(update={"experience_mode": experience_mode})
            request = check_codex_login(request)
            with start_lock:
                if runs.occupied_run_count() >= max_parallel_runs:
                    raise HTTPException(409, f"已达并行上限（{max_parallel_runs} 项）。")
                if resume_from and resume_request(get_run(resume_from), execution_options(resume_from)) is None:
                    raise HTTPException(409, "该任务已不可续跑。")
                return start_waypoint(runs, request, retain_scene=True, resume_from=resume_from,
                                      prepare_decision=prepare_decision)
        except codex_control.SourceCheckError:
            raise
        except (AgentError, JevError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        except OSError:
            raise HTTPException(503, "Unable to read configuration or persist the run.") from None

    @app.post("/api/runs", status_code=201)
    def start(request: StartRequest):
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
        run = {**run, "control_mode": execution.get("control_mode", WAYPOINT_MODE),
               "decision_model": execution.get("decision_model"),
               "resume_available": resume_request(run, execution) is not None}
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
        result["waypoint_observations"] = [] if run["control_mode"] in DIRECT_MODES else next(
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
        is_image = bool(re.fullmatch(r"[0-9]{3,}-image(?:-[0-9]{2})?\.jpg", filename))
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
