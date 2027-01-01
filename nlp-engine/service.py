import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Lock
from typing import Any

from settings import MAX_TEXT_LENGTH, MODEL_NAME


HOST = os.environ.get("NLP_HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", os.environ.get("NLP_PORT", "5002")))
NLP_MODE = os.environ.get("NLP_MODE", "full").strip().lower()
NLP: Any | None = None
_NLP_LOCK = Lock()


def _get_nlp() -> Any:
    global NLP
    if NLP is None:
        with _NLP_LOCK:
            if NLP is None:
                from humanizer import load_nlp

                NLP = load_nlp()
    return NLP


class NlpRequestHandler(BaseHTTPRequestHandler):
    server_version = "MehediNlp/1.0"

    def _send_json(
        self,
        status: int,
        payload: dict,
        include_body: bool = True,
    ) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        if include_body:
            self.wfile.write(encoded)

    def _send_health(self, include_body: bool) -> None:
        self._send_json(200, {
            "status": "ok",
            "engine": "spaCy + NLTK",
            "model": os.environ.get("SPACY_MODEL", MODEL_NAME),
        }, include_body=include_body)

    def do_GET(self) -> None:
        if self.path not in {"/", "/health"}:
            self._send_json(404, {"error": "Route not found."})
            return
        self._send_health(include_body=True)

    def do_HEAD(self) -> None:
        if self.path not in {"/", "/health"}:
            self._send_json(404, {"error": "Route not found."}, include_body=False)
            return
        self._send_health(include_body=False)

    def do_POST(self) -> None:
        if self.path not in {"/process", "/detect"}:
            self._send_json(404, {"error": "Route not found."})
            return
        content_length = self.headers.get("Content-Length")
        if content_length is None:
            self._send_json(411, {"error": "Content-Length header is required."})
            return
        try:
            length = int(content_length)
        except ValueError:
            self._send_json(400, {"error": "Content-Length must be an integer."})
            return
        if length < 1 or length > MAX_TEXT_LENGTH * 4:
            self._send_json(413, {"error": "Request body is empty or too large."})
            return

        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request body must contain valid JSON."})
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            self._send_json(400, {"error": "JSON body must include a string 'text' field."})
            return
        if len(payload["text"]) > MAX_TEXT_LENGTH:
            self._send_json(400, {
                "error": f"Text must be {MAX_TEXT_LENGTH} characters or fewer."
            })
            return

        if NLP_MODE == "lightweight" and self.path == "/detect":
            self._send_json(503, {
                "error": "AI-text detection is disabled in NLP_MODE=lightweight."
            })
            return

        try:
            if self.path == "/detect":
                from detector import detect_text
                from local_models import load_detector

                result = detect_text(
                    payload["text"],
                    _get_nlp(),
                    load_detector(),
                )
            else:
                from humanizer import process_text

                nlp = _get_nlp()
                paraphraser = None
                if NLP_MODE == "full":
                    from local_models import load_paraphraser

                    paraphraser = load_paraphraser()
                result = process_text(
                    payload["text"],
                    nlp,
                    paraphraser,
                )
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return
        except Exception as error:
            print(f"NLP processing failed: {error}", file=sys.stderr)
            self._send_json(500, {"error": "The NLP engine could not process this text."})
            return
        self._send_json(200, result)

    def log_message(self, format_string: str, *args: object) -> None:
        print(f"NLP HTTP: {format_string % args}", file=sys.stderr)


def main() -> None:
    if NLP_MODE not in {"full", "lightweight"}:
        raise RuntimeError("NLP_MODE must be either 'full' or 'lightweight'.")
    server = HTTPServer((HOST, PORT), NlpRequestHandler)
    print(
        f"NLP engine listening on http://{HOST}:{PORT} (mode={NLP_MODE})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping NLP engine.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
