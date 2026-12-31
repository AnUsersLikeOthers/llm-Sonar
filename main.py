from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sonar import generate, load_model

ROOT = Path(__file__).resolve().parent


class SonarRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            content = (ROOT / "templates" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return
        if self.path == "/api/status":
            model = self.server.model
            self.send_json(
                {
                    "name": "LLM Sonar",
                    "parameters": model.parameter_count(),
                    "vocabulary": model.vocab_size,
                }
            )
            return
        self.send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        if self.path != "/api/generate":
            self.send_json({"error": "not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 16384:
                raise ValueError("invalid request size")
            payload = json.loads(self.rfile.read(length))
            prompt = payload.get("prompt", "")
            if not isinstance(prompt, str):
                raise ValueError("prompt must be text")
            max_new_tokens = min(max(int(payload.get("max_new_tokens", 80)), 1), 160)
            temperature = min(max(float(payload.get("temperature", 0.8)), 0.0), 2.0)
            top_k = min(max(int(payload.get("top_k", 40)), 0), 256)
            text = generate(
                self.server.model,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
            self.send_json({"text": text})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self.send_json({"error": str(error)}, status=400)

    def send_json(self, payload: dict, status: int = 200) -> None:
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


class SonarServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], model) -> None:
        self.model = model
        super().__init__(address, SonarRequestHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interface locale LLM Sonar")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "sonar.pt")
    parser.add_argument("--prompt", help="générer du texte dans le terminal")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        parser.error(f"checkpoint introuvable : {args.checkpoint}")
    model = load_model(args.checkpoint)

    if args.prompt is not None:
        print(generate(model, args.prompt))
        return

    server = SonarServer(("127.0.0.1", args.port), model)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Interface locale : {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
