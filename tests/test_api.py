import os
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["status"] == "healthy"
    assert "service" in json_data

def test_create_session():
    response = client.post("/create-session", params={"doc_id": 1})
    assert response.status_code == 200
    json_data = response.json()
    assert "session_id" in json_data
    assert json_data["doc_id"] == 1

def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    json_data = response.json()
    assert "total_queries" in json_data
    assert "success_rate" in json_data

def test_upload_and_query_flow(tmp_path):
    test_file = tmp_path / "api_test.txt"
    test_file.write_text("Artificial Intelligence and Machine Learning are transforming document search systems.")
    
    # 1. Upload document
    with open(test_file, "rb") as f:
        upload_res = client.post(
            "/upload-document",
            files={"file": ("api_test.txt", f, "text/plain")}
        )
    assert upload_res.status_code == 200
    upload_data = upload_res.json()
    assert upload_data["status"] == "uploaded"
    assert upload_data["filename"] == "api_test.txt"
    doc_id = upload_data["doc_id"]

    # 2. Create session
    session_res = client.post("/create-session", params={"doc_id": doc_id})
    assert session_res.status_code == 200
    session_id = session_res.json()["session_id"]

    # 3. Query document
    query_res = client.post(
        "/query",
        json={
            "session_id": session_id,
            "doc_id": doc_id,
            "query": "What is transforming search systems?",
            "use_query_expansion": False,
            "top_k": 3
        }
    )
    assert query_res.status_code == 200
    query_data = query_res.json()
    assert query_data["session_id"] == session_id
    assert "Artificial Intelligence" in query_data["response"] or len(query_data["response"]) > 0

    # 4. Get session summary
    summary_res = client.get(f"/session/{session_id}")
    assert summary_res.status_code == 200
    assert summary_res.json()["total_turns"] == 1
