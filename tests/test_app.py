import json
import threading
import unittest
import urllib.request

from main import SonarServer
from sonar.model import SonarModel


class SonarAppTests(unittest.TestCase):
    def setUp(self):
        model = SonarModel(d_model=32, n_heads=4, n_layers=1, max_seq_len=16, ff_mult=2)
        self.server = SonarServer(("127.0.0.1", 0), model)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_status_endpoint(self):
        with urllib.request.urlopen(self.base_url + "/api/status") as response:
            data = json.load(response)
        self.assertEqual(data["name"], "LLM Sonar")
        self.assertIn("parameters", data)

    def test_generation_endpoint(self):
        request = urllib.request.Request(
            self.base_url + "/api/generate",
            data=json.dumps({"prompt": "Bonjour", "max_new_tokens": 2, "temperature": 0}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            data = json.load(response)
        self.assertIn("text", data)


if __name__ == "__main__":
    unittest.main()
