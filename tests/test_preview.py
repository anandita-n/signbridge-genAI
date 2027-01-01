import unittest

from fastapi.testclient import TestClient

from app.main import app


class TestPreviewRecognition(unittest.TestCase):
    def test_preview_classifies_without_typing(self):
        client = TestClient(app)
        client.post("/api/buffer/clear")
        hand = [{"x": 0.5 + i * 0.01, "y": 0.5 - i * 0.01, "z": 0.0} for i in range(21)]
        for _ in range(15):
            res = client.post("/api/recognize/landmarks",
                              json={"landmarks": hand, "confidence_threshold": 0.01, "preview": True})
            self.assertEqual(res.status_code, 200)
        self.assertIn("candidates", res.json()["prediction"])
        self.assertEqual(res.json()["stabilizer"], {})
        self.assertFalse(client.get("/api/buffer").json().get("full_text", ""))


if __name__ == "__main__":
    unittest.main()
