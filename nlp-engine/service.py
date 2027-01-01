import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from detector import detect_text
from humanizer import MAX_TEXT_LENGTH, load_nlp, process_text
from local_models import load_detector, load_paraphraser


HOST = os.environ.get("NLP_HOST", "127.0.0.1")
PORT = int(os.environ.get("NLP_PORT", os.environ.get("PORT", "5002")))
NLP = load_nlp()


class NlpRequestHandler(BaseHTTPRequestHandler):
    server_version = "MehediNlp/1.0"

    def _send_json(self, status: int, payload: dict) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path != "/health":
            self._send_json(404, {"error": "Route not found."})
            return
        self._send_json(200, {
            "status": "ok",
            "engine": "spaCy + NLTK",
            "model": os.environ.get("SPACY_MODEL", "en_core_web_md"),
        })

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

        try:
            if self.path == "/detect":
                result = detect_text(
                    payload["text"],
                    NLP,
                    load_detector(),
                )
            else:
                result = process_text(
                    payload["text"],
                    NLP,
                    load_paraphraser(),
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
    server = ThreadingHTTPServer((HOST, PORT), NlpRequestHandler)
    print(f"NLP engine listening on http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping NLP engine.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
