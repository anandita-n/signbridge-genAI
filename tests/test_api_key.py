import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app, llm_engine


class TestApiKeyEntry(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_rejected_key_is_not_used(self):
        before = llm_engine.api_key
        with patch.object(llm_engine, "key_works", return_value=False):
            res = self.client.post("/api/key", json={"api_key": "bad"})
        self.assertEqual(res.status_code, 400)
        self.assertEqual(llm_engine.api_key, before)

    def test_accepted_key_is_used_and_not_echoed(self):
        with patch.object(llm_engine, "key_works", return_value=True), \
             patch.object(llm_engine, "update_api_key") as update:
            res = self.client.post("/api/key", json={"api_key": "  test-key  "})
        self.assertEqual(res.status_code, 200)
        update.assert_called_once_with("test-key")
        self.assertNotIn("test-key", res.text)


if __name__ == "__main__":
    unittest.main()
