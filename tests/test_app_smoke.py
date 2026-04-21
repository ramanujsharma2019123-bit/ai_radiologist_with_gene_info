import unittest

from fastapi.testclient import TestClient

from app import app


class AppSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_home_route(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "active")
        self.assertEqual(body["docs"], "/docs")

    def test_healthz_route(self):
        response = self.client.get("/healthz")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("models", body)
        self.assertEqual(set(body["models"].keys()), {"xray", "mri", "ultrasound"})

    def test_predict_requires_loaded_model(self):
        files = {"file": ("test.png", b"fake", "image/png")}
        response = self.client.post("/predict", files=files)
        self.assertIn(response.status_code, (400, 503))


if __name__ == "__main__":
    unittest.main()
