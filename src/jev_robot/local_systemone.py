"""Loopback System One adapter for the dedicated model environments.

Run by DecisionPool only. Keep all GPU imports out of the workbench and simulation workers.
"""
from __future__ import annotations

import base64
import gzip
import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

LIMIT = 32 * 1024**2
JPEG = "data:image/jpeg;base64,"


def compact(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def images(url):
    from PIL import Image

    if not url:
        return []
    with Image.open(BytesIO(base64.b64decode(url[len(JPEG):], validate=True))) as image:
        if image.format != "JPEG" or not all(280 <= n <= 1568 for n in image.size):
            raise ValueError("Expected one JevClient camera image")
        return [image.convert("RGB")]


def decode(raw, encoding):
    if encoding == "gzip":
        with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
            raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Request too large")
    request = json.loads(raw)
    if request["model"] != "jev-latest":
        raise ValueError("Expected jev-latest")
    state, url = request["state"], None
    if "assets" in request:
        if len(request["assets"]) != 1:
            raise ValueError("Expected one asset")
        asset = request["assets"][state.pop("camera")]
        if asset["type"] != "image" or asset["format"] != "jpg":
            raise ValueError("Expected one JPEG")
        url = JPEG + asset["data_base64"]
    return state, request["questions"], url


def predictor(home, repo):
    path = home / "weights" / repo
    if repo == "inclusionAI/SingVL_S1_27B":
        sys.path.insert(0, str(home / "sing-src"))
        from inference.model import SingVLS1

        model = SingVLS1(str(path), device="cuda:0")

        def sing(state, questions, url):
            result, _ = model.predict(state, questions, images(url))
            return result

        return sing
    if repo in {"omlab/VLX-Decide-1.0-2B", "omlab/VLX-Decide-1.0-27B"}:
        sys.path.insert(0, str(path))
        from vlx_decide import VLXDecide

        engine = VLXDecide.from_pretrained(path, verify="full", local_files_only=True, device="cuda:0")
        counts = []

        def measure(module, args, kwargs):
            mask = kwargs.get("attention_mask")
            counts.append(mask.sum() if mask is not None else kwargs["input_ids"].numel())

        # The stock handler reports latency only. Count the real non-padding inputs for usage.
        engine.model.register_forward_pre_hook(measure, with_kwargs=True)

        def vlx(state, questions, url):
            counts.clear()
            answers = engine.decide({"state": state, "questions": questions, "images": images(url), "videos": []})
            if not counts or any("error" in answer for answer in answers.values()):
                raise ValueError("Incomplete decision")
            return {"model": repo, "answers": answers,
                    "usage": {"input_tokens": sum(map(int, counts)), "output_tokens": 0}}

        return vlx
    if repo == "Valen-Team/Valen-Decision-1.5-4B":
        from transformers import AutoModel, Qwen3VLProcessor

        model = AutoModel.from_pretrained(str(path), local_files_only=True, trust_remote_code=True,
                                          use_kernels=False, dtype="auto", attn_implementation="sdpa",
                                          device_map={"": 0}).eval()
        processor = Qwen3VLProcessor.from_pretrained(str(path), local_files_only=True)

        def valen(state, questions, url):
            state = compact(state)
            qs = {k: {**v, "instructions": compact(v["instructions"])} for k, v in questions.items()}
            if url:
                content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": state}]
                state = {"messages": [{"role": "user", "content": content}]}
            return model.predict({"state": state, "questions": qs}, processor=processor, execution="shared_state")

        return valen
    if repo == "OmniJev/OneJev1.6-4B":
        from flide import Engine
        from flide.formats.schema import SystemOneRequest

        engine = Engine(str(path), device="cuda:0", budget=16384, capture=4096)

        def one(state, questions, url):
            payload = {"state": state, "questions": questions}
            if url:
                payload.update(state={**state, "camera": "<image:1>"}, media=[{"type": "image", "data": url}])
            answer, _ = engine.decide(SystemOneRequest(**payload))
            answer.model = repo
            return answer.model_dump()

        return one
    raise ValueError("Unknown local model")


def main(home, repo, port):
    import torch

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    predict = predictor(home, repo)
    torch.cuda.synchronize()
    active = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(90)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def respond(self, code, result):
            body = compact(result).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.respond(200, {"status": "ready", "name": repo})
            elif self.path == "/v1/models":
                self.respond(200, {"data": [{"id": "jev-latest", "owned_by": repo}]})
            else:
                self.respond(404, {"error": "not_found"})

        def do_POST(self):
            try:
                size = int(self.headers["Content-Length"])
                if self.path != "/v1/systemone" or not 0 < size <= LIMIT:
                    raise ValueError("Invalid request")
                args = decode(self.rfile.read(size), self.headers.get("Content-Encoding"))
            except (ValueError, KeyError, TypeError, AttributeError, OSError, EOFError):
                self.close_connection = True
                self.respond(400, {"error": "Invalid System One request"})
                return
            try:
                with active, torch.inference_mode():
                    result = predict(*args)
                    torch.cuda.synchronize()
            except Exception as exc:
                self.respond(500, {"error": type(exc).__name__})
                return
            self.respond(200, result)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
