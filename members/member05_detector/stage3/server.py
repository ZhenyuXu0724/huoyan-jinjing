"""Member 7 browser camera bench with local frozen model inference."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
import threading
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
import webbrowser

# The bundled Windows Python uses an isolated ._pth file.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import CLASSES, MODEL_CONFIG, REFERENCE_COUNTS, ROOT, InputError, load_adapter, runtime_settings

STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
MAX_BYTES = 32 * 1024 * 1024


class ModelRegistry:
    def __init__(self, configs=MODEL_CONFIG):
        self.configs = configs
        self.loaded = {}
        self.errors = {}
        # A single local worker keeps CPU inference predictable across browser tabs.
        self.lock = threading.Lock()

    def warm_up(self):
        from PIL import Image

        buffer = BytesIO()
        Image.new("RGB", (640, 360), "white").save(buffer, format="JPEG")
        warmup = buffer.getvalue()
        for model_id, config in self.configs.items():
            print(f"Loading {model_id}  {config['label']} ...", flush=True)
            try:
                adapter = load_adapter(model_id)
                adapter.predict(warmup)
            except Exception as exc:
                self.errors[model_id] = str(exc)
                print(f"{model_id}: {exc}", file=sys.stderr, flush=True)
            else:
                self.loaded[model_id] = adapter
                print(f"Ready  {model_id}  {adapter.version}", flush=True)

    def describe(self):
        return {
            model_id: {
                "label": config["label"], "ready": model_id in self.loaded,
                "kind": self.loaded[model_id].kind if model_id in self.loaded else None,
                "version": self.loaded[model_id].version if model_id in self.loaded else None,
                "error": self.errors.get(model_id),
            } for model_id, config in self.configs.items()
        }


class Handler(BaseHTTPRequestHandler):
    def respond(self, code, data, content_type="application/json"):
        if isinstance(data, dict):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        if self.path in STATIC:
            file, mime = STATIC[self.path]
            self.respond(200, (ROOT / file).read_bytes(), mime)
        elif self.path == "/models":
            self.respond(200, {"models": self.server.registry.describe(), "classes": CLASSES,
                               "reference_counts": REFERENCE_COUNTS, "environment": self.server.environment})
        else:
            self.respond(404, {"error": "地址不存在。"})

    def do_POST(self):
        target = urlsplit(self.path)
        if target.path != "/predict":
            self.respond(404, {"error": "地址不存在。"})
            return
        host = self.headers.get("Host")
        if host not in self.server.local_hosts or self.headers.get("Origin") != "http://" + host:
            self.respond(403, {"error": "请从本机检查台页面发起检测。"})
            return
        try:
            self.connection.settimeout(15)
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BYTES:
                raise InputError("照片为空或超过 32 MiB。")
            model_id = parse_qs(target.query).get("model", [""])[0]
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise InputError("图像上传未完成。")
            # Keep the original Member 7 JSON POST format usable.
            if self.headers.get_content_type() == "application/json":
                body = json.loads(raw)
                model_id, raw = body["model"], base64.b64decode(body["image"], validate=True)
            if model_id not in self.server.registry.configs:
                raise InputError("请选择本测试台已加载的模型。")
            registry = self.server.registry
            if model_id not in registry.loaded:
                self.respond(503, {"status": "MODEL_UNAVAILABLE",
                                   "error": registry.errors.get(model_id, "模型未就绪。")})
                return
            with registry.lock:
                result = registry.loaded[model_id].predict(raw)
            self.respond(200, {"status": "OK", "model": model_id,
                               "inference_ms": result["processing_ms"], **result})
        except (InputError, KeyError, ValueError, TypeError, TimeoutError) as exc:
            self.respond(400, {"status": "INPUT_ERROR", "error": str(exc)})
        except Exception as exc:
            print(f"Prediction error: {exc}", file=sys.stderr)
            self.respond(500, {"status": "INFERENCE_ERROR", "error": "模型推理失败，请检查启动窗口。"})

    def log_message(self, template, *args):
        if template.startswith('"%s"') and self.command == "POST" and str(args[1]) == "200":
            return
        super().log_message(template, *args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8768)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    configs = MODEL_CONFIG
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        url = f"http://127.0.0.1:{args.port}"
        if not args.no_browser:
            try:
                with urlopen(url + "/models", timeout=2) as response:
                    ready = json.load(response)["models"]
                if set(ready) == set(configs) and any(item["ready"] for item in ready.values()):
                    print(f"Bench already running at {url}", flush=True)
                    webbrowser.open(url)
                    return
            except (OSError, KeyError, TypeError, ValueError):
                pass
        p.exit(2, f"Could not bind to 127.0.0.1:{args.port}. Is the bench already open? {exc}\n")
    with server:
        port = server.server_port
        server.local_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        server.registry = ModelRegistry(configs)
        server.registry.warm_up()
        if not server.registry.loaded:
            p.exit(2, "No model started. Check the frozen weights and reproduction runtime.\n")
        server.environment = {**runtime_settings(), "os": platform.platform(),
                              "processor": platform.processor(), "python": platform.python_version()}
        url = f"http://127.0.0.1:{port}"
        print(f"Open {url}   Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
