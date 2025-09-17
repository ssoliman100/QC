from fastapi.testclient import TestClient
from app.main import app

def test_read_root():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "Explanation Evaluator" in response.text

def test_evaluate():
    client = TestClient(app)
    response = client.post("/evaluate", data={"explanation": "This is a test explanation."})
    assert response.status_code == 200
    assert "Score:" in response.text
