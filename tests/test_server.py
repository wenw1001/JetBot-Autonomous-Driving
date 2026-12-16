import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import app as server
    from fastapi.testclient import TestClient
    from openai import OpenAIError
except ImportError as error:
    raise unittest.SkipTest("server dependencies are not installed") from error


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.openai = mock.Mock()
        self.create = self.openai.chat.completions.create
        server.app.dependency_overrides[server.get_client] = lambda: self.openai
        self.addCleanup(server.app.dependency_overrides.clear)
        self.client = TestClient(server.app)

    def post(self, image):
        return self.client.post("/describe", files={"file": ("f.jpg", image)})

    def test_sends_the_image_and_returns_the_answer(self):
        message = SimpleNamespace(content="stop sign")
        self.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=message)]
        )
        response = self.post(b"abc")
        self.assertEqual(response.json(), {"description": "stop sign"})
        content = self.create.call_args.kwargs["messages"][0]["content"]
        url = content[1]["image_url"]["url"]
        self.assertEqual(url, "data:image/jpeg;base64,YWJj")

    def test_openai_failure_is_a_502(self):
        self.create.side_effect = OpenAIError("boom")
        self.assertEqual(self.post(b"abc").status_code, 502)

    def test_oversized_image_is_rejected_before_calling_openai(self):
        response = self.post(b"x" * (server.MAX_IMAGE_BYTES + 1))
        self.assertEqual(response.status_code, 413)
        self.create.assert_not_called()
