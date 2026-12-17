"""One local System One server per workbench. A run pins its own model in execution.json."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from cap_policy import PROJECT_ROOT

HOME = PROJECT_ROOT / ".artifacts" / "jev-decision-models"
DRAFT = "google/gemma-4-26B-A4B-it-assistant"


@dataclass(frozen=True)
class DecisionModel:
    label: str
    repo: str
    port: int
    engine: str

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


# Only these local assets and loopback addresses can be selected by the browser.
MODELS = {
    "ultra": DecisionModel("D3 Ultra NVFP4 · 26B", "vllm-sr/d3-ultra-NVFP4", 19964, "d3"),
    "flash": DecisionModel("D3 Flash · 8B", "vllm-sr/d3-flash", 19963, "d3"),
    "nano": DecisionModel("D3.1 Nano · 2B", "vllm-sr/d3.1-nano", 19962, "d3"),
    "one4": DecisionModel("OneJev 1.6 · 4B", "OmniJev/OneJev1.6-4B", 19965, "bridge"),
    "valen4": DecisionModel("Valen Decision 1.5 · 4B", "Valen-Team/Valen-Decision-1.5-4B", 19966, "bridge"),
    "sing": DecisionModel("SingVL S1 · 27B", "inclusionAI/SingVL_S1_27B", 19968, "bridge"),
    "vlx": DecisionModel("VLX-Decide 1.0 · 2B", "omlab/VLX-Decide-1.0-2B", 19969, "bridge"),
    "vlx27": DecisionModel("VLX-Decide 1.0 · 27B", "omlab/VLX-Decide-1.0-27B", 19970, "bridge"),
    "span": DecisionModel("Span 02 · 26B A4B", "respanai/span-02", 19971, "span"),
}


def decision_model(key: str) -> DecisionModel:
    if key not in MODELS:
        raise ValueError("小脑模型不在本机支持列表中。")
    return MODELS[key]


def benchmark():
    """Optional local comparison. A fresh checkout has no device-specific measurements."""
    try:
        data = json.loads((HOME / "comparison.json").read_bytes())
        if data["version"] == 1 and data["rows"] and all(
                row["id"] in MODELS and row["repo"] == MODELS[row["id"]].repo for row in data["rows"]):
            return data
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


_CUDA_LIBS = {"sing": "sing-libs", "vlx": "vlx-libs", "vlx27": "vlx-libs"}


def _runtime(key):
    return HOME / ("venv" if key in {"nano", "valen4"} else "fast") / "bin/python"


def _span_binary():
    return HOME / "span-src/engine/target/release/dllm-server"


def installation(key):
    spec = decision_model(key)
    ready = False
    count = total = size = 0
    try:
        for repo in ([spec.repo, DRAFT] if spec.engine == "span" else [spec.repo]):
            root = HOME / "weights" / repo
            files = json.loads((root / "metadata.hf").read_bytes())["siblings"]
            shards = [item for item in files if "/" not in item["rfilename"]
                      and item["rfilename"].endswith(".safetensors")]
            if not shards:
                raise ValueError("Empty index")
            for item in shards:
                path = root / item["rfilename"]
                size += item["size"]
                total += 1
                count += int(path.is_file() and path.stat().st_size == item["size"])
        ready = count == total and (_span_binary() if spec.engine == "span" else _runtime(key)).is_file()
        if key in _CUDA_LIBS:
            kernel = HOME / "deps-cu13/causal_conv1d-1.7.0"
            ready = ready and (HOME / _CUDA_LIBS[key]).is_dir() and any(kernel.glob("causal_conv1d_cuda*.so"))
        if key == "sing":
            ready = ready and (HOME / "sing-src/inference/model.py").is_file()
    except (OSError, ValueError, KeyError, TypeError):
        ready = False
    return {"id": key, "label": spec.label, "repo": spec.repo, "installed": ready,
            "shards": count, "total_shards": total, "weight_gb": round(size / 1e9, 2)}


def _command(key):
    spec = decision_model(key)
    model = HOME / "weights" / spec.repo
    port = str(spec.port)
    if spec.engine == "span":
        return [_span_binary(), "--bind", f"127.0.0.1:{port}", "--model", model,
                "--spec-draft", HOME / "weights" / DRAFT, "--max-len", "131072", "--budget-ms", "0",
                "--tau", "0.8", "--cap", "1024", "--think-ms", "750", "--think-cost", model / "think_cost.json",
                "--image-soft-tokens", "560", "--serial", "--no-prefix-cache", "--spec-max-branches", "16",
                "--pages", "12000", "--kv-gb", "24"]
    if spec.engine == "d3":
        return [_runtime(key), "-c", "from vllm_srun.cli import main; main()", "serve", model,
                "--device", "cuda:0", "--served-model-name", "jev-latest", "--host", "127.0.0.1", "--port", port,
                "--batch-window-ms", "0", "--threads", "4", "--load-attempts", "1",
                "--max-num-batched-tokens", "32768", "--max-num-seqs", "32", "--systemone-schema", "vllm-sr/5.0"]
    return [_runtime(key), Path(__file__).with_name("local_systemone.py"), HOME, spec.repo, port]


def _environment(key):
    # Preserve the CUDA setup. The model processes need no API credentials or proxies.
    names = ("HOME", "PATH", "LANG", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "TMPDIR")
    env = {name: os.environ[name] for name in names if name in os.environ}
    paths = [HOME / "srdeps"]
    if key in {"nano", "valen4"}:
        paths.insert(0, HOME / "tri38")
    if key in _CUDA_LIBS:
        paths = [HOME / _CUDA_LIBS[key], HOME / "deps-cu13/causal_conv1d-1.7.0", *paths]
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               USE_HUB_KERNELS="NO", HF_HOME=str(HOME / "hfcache"), TORCH_HOME=str(HOME / "torchcache"),
               TRITON_CACHE_DIR=str(HOME / "triton"), TORCHINDUCTOR_CACHE_DIR=str(HOME / "inductor"),
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    return env


def _healthy(client, spec):
    try:
        response = client.get(spec.url + "/health")
        if response.status_code != 200:
            return False
        info = response.json()
        if spec.engine == "span":
            return info.get("ok") and info.get("model") == "span-02"
        if info.get("status") != "ready":
            return False
        return info.get("model") == "jev-latest" if spec.engine == "d3" else info.get("name") == spec.repo
    except (httpx.HTTPError, ValueError):
        return False


def _warmup(key):
    """Compile both model paths with synthetic inputs before the simulator clock starts."""
    import numpy as np
    from jev_robot.client import JevClient

    client = JevClient(local_model=key, max_calls=2, max_overload_attempts=1,
                       long_context=True, require_highest=False)
    client.http.timeout = httpx.Timeout(120, connect=5)
    try:
        client.ask({"target": "open"}, {"gripper": {
            "type": "choice", "instructions": "Select the requested gripper state.",
            "criteria": {"open": "Open gripper", "close": "Close gripper"}}})
        rgb = np.zeros((512, 512, 3), dtype=np.uint8)
        rgb[128:384, 128:384] = 255
        client.ask({"goal": "Find the white square."}, {"visible": {
            "type": "choice", "instructions": "Is the square visible?",
            "criteria": {"yes": "The square is visible.", "no": "The square is not visible."}}}, rgb=rgb)
    finally:
        client.close()


class DecisionPool:
    """Switches are serialized by the same lock as run submission. Status reads never wait for GPU loading."""

    def __init__(self):
        self._process = None
        self.loaded = self.loading = None
        self.load_seconds = None
        self.error = None

    def status(self):
        proc = self._process
        alive = proc is not None and proc.poll() is None
        failed = self.loaded and not alive and not self.loading
        return {"models": [installation(key) for key in MODELS], "loaded": self.loaded if alive else None,
                "loading": self.loading, "load_seconds": self.load_seconds if alive else None,
                "error": "本地服务已退出，请重新加载。" if failed else self.error}

    def close(self):
        proc = self._process
        self.loaded = None
        self.load_seconds = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        self._process = None
        self.error = None

    def select(self, key, *, active_models):
        if active_models and (key is None or active_models != {key}):
            raise RuntimeError("运行中的任务正在使用小脑模型，结束后才能切换或释放显存。")
        if key is None:
            self.close()
            return
        spec = decision_model(key)
        if not installation(key)["installed"]:
            raise ValueError(f"{spec.label} 的权重或运行环境尚未就绪。")
        if self.loaded == key and self._process is not None and self._process.poll() is None:
            return 0.0
        if active_models:
            raise RuntimeError("任务使用的本地服务已离线，请先停止该任务。")
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", spec.port))
            except OSError:
                raise RuntimeError(f"本地端口 {spec.port} 已占用，未接管其他服务。") from None
        self.loading = key
        try:
            self.close()
            start = time.monotonic()
            log = HOME / "logs" / (key + ".log")
            log.parent.mkdir(exist_ok=True)
            with log.open("ab") as output:
                self._process = subprocess.Popen(_command(key), cwd=HOME, env=_environment(key),
                                                 stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                                 start_new_session=True)
            deadline = time.monotonic() + 300
            with httpx.Client(timeout=2, trust_env=False) as client:
                while self._process.poll() is None and time.monotonic() < deadline:
                    if _healthy(client, spec) and self._process.poll() is None:
                        _warmup(key)
                        self.loaded = key
                        self.load_seconds = round(time.monotonic() - start, 3)
                        return self.load_seconds
                    time.sleep(.4)
            raise RuntimeError("Server exited or timed out")
        except (RuntimeError, OSError, ValueError, httpx.HTTPError, subprocess.SubprocessError) as exc:
            self.close()
            if (HOME / "logs").is_dir():
                with (HOME / "logs" / (key + ".log")).open("a") as output:
                    print("Local startup failed:", type(exc).__name__, str(exc)[:500], file=output)
            self.error = f"{spec.label} 加载失败。请检查显存及 .artifacts/jev-decision-models/logs/{key}.log。"
            raise RuntimeError(self.error) from exc
        finally:
            self.loading = None
