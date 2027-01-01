import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
from http.server import HTTPServer
from unittest.mock import patch

import service


class ServiceStartupTests(unittest.TestCase):
    def test_defaults_bind_all_interfaces_and_keep_the_local_port(self):
        environment = os.environ.copy()
        for key in ("NLP_HOST", "PORT", "NLP_PORT"):
            environment.pop(key, None)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import service; assert service.HOST == '0.0.0.0'; "
                "assert service.PORT == 5002",
            ],
            cwd=os.path.dirname(__file__),
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_import_does_not_load_spacy_or_transformers(self):
        code = (
            "import sys; import service; "
            "assert not {'spacy', 'torch', 'transformers'} & sys.modules.keys()"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=os.path.dirname(__file__),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_process_binds_before_loading_the_nlp_model(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        environment = os.environ.copy()
        environment["NLP_HOST"] = "0.0.0.0"
        environment["NLP_MODE"] = "lightweight"
        environment["PORT"] = str(port)
        environment["NLP_PORT"] = "5002"
        process = subprocess.Popen(
            [sys.executable, "service.py"],
            cwd=os.path.dirname(__file__),
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + 10
            response = None
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    connection = http.client.HTTPConnection(
                        "127.0.0.1", port, timeout=1
                    )
                    connection.request("GET", "/health")
                    response = connection.getresponse()
                    payload = json.loads(response.read())
                    connection.close()
                    break
                except OSError:
                    time.sleep(0.1)
            self.assertIsNotNone(response, "service did not open the assigned HTTP port")
            self.assertEqual(response.status, 200)
            self.assertEqual(payload["status"], "ok")
        finally:
            if process.poll() is None:
                process.terminate()
            process.communicate(timeout=5)

    def _request(self, method, path, body=None):
        server = HTTPServer(("127.0.0.1", 0), service.NlpRequestHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            connection = http.client.HTTPConnection(*server.server_address)
            encoded = json.dumps(body).encode("utf-8") if body is not None else None
            connection.request(method, path, body=encoded, headers={
                "Content-Type": "application/json",
            })
            response = connection.getresponse()
            response_body = response.read()
            payload = json.loads(response_body) if response_body else None
            connection.close()
            return response.status, payload
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_health_does_not_load_the_nlp_model(self):
        service.NLP = None
        status, payload = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["engine"], "spaCy + NLTK")
        self.assertIn("model", payload)
        self.assertIsNone(service.NLP)

    def test_root_and_head_are_health_routes(self):
        status, payload = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")

        status, payload = self._request("HEAD", "/")
        self.assertEqual(status, 200)
        self.assertIsNone(payload)

        status, payload = self._request("HEAD", "/health")
        self.assertEqual(status, 200)
        self.assertIsNone(payload)

    def test_lightweight_detection_is_explicitly_unavailable(self):
        service.NLP = None
        with patch.object(service, "NLP_MODE", "lightweight"):
            status, payload = self._request(
                "POST",
                "/detect",
                {"text": "A valid sentence for checking the detection route."},
            )
        self.assertEqual(status, 503)
        self.assertIn("disabled", payload["error"])
        self.assertIsNone(service.NLP)

    def test_lightweight_processing_skips_the_transformer_paraphraser(self):
        result = {"transformedText": "rule-based result"}
        with (
            patch.object(service, "NLP_MODE", "lightweight"),
            patch.object(service, "_get_nlp", return_value="nlp"),
            patch("humanizer.process_text", return_value=result) as process_text,
        ):
            status, payload = self._request(
                "POST",
                "/process",
                {"text": "A valid sentence for checking lightweight processing."},
            )

        self.assertEqual(status, 200)
        self.assertEqual(payload, result)
        process_text.assert_called_once_with(
            "A valid sentence for checking lightweight processing.",
            "nlp",
            None,
        )


if __name__ == "__main__":
    unittest.main()
