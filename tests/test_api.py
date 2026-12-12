from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_consent_required():
    response = client.post("/api/analyze", files={"image": ("x.jpg", b"not-an-image", "image/jpeg")})
    assert response.status_code == 400

def test_invalid_mime_rejected():
    response = client.post("/api/analyze",
        data={"consent": "true"},
        files={"image": ("x.txt", b"hello", "text/plain")})
    assert response.status_code == 415
