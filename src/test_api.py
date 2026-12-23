import pytest
from fastapi.testclient import TestClient
from src.Analyzer_API import app 
from src.Analyzer_API import ResumeAnalysis
import src.Analyzer_API as main
from types import SimpleNamespace
import ollama
from src.Analyzer_API import analyze_with_ollama

client = TestClient(app)

def mock_analysis():
    return ResumeAnalysis(
        candidate_name="John Smith",
        score=80,
        matched_skills=[
            "Python", "SQL"
        ],
        missing_skills=[
            "Docker"
        ],
        extracted_skills=[
            "Python", "SQL", "FastAPI"
        ],
        years_of_experience=3,
        education="BSc Computer Science",
        strengths=["Python development"],
        gaps=["Docker experience missing"],
        skill_evidence=["Developed Python projects"],
        reasoning="Good skill match."
    )

def mock_usage():
    return {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "total_tokens": 150
    }


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_analyze_success(monkeypatch):
    def fake_llm(resume, job):
        return mock_analysis(), mock_usage()

    monkeypatch.setattr(
        main,
        "analyze_with_ollama",
        fake_llm
    )

    response = client.post(
        "/analyze",
        data={
            "resume_text": "John Smith Python developer",
            "job_description": "Python developer required"
        }
    )

    assert response.status_code == 200
    assert response.json()["candidate_name"] == "John Smith"
    assert response.json()["score"] == 80

def test_invalid_json_then_success(monkeypatch):
    calls = {"count": 0}
    def fake_llm(resume, job):
        calls["count"] += 1
        if calls["count"] == 1:
            raise main.LLMServiceError(
                "Invalid JSON response"
            )
        return mock_analysis(), mock_usage()

    monkeypatch.setattr(
        main,
        "analyze_with_ollama",
        fake_llm
    )
    response = client.post(
        "/analyze",
        data={
            "resume_text": "John Smith Python developer",
            "job_description": "Python developer"
        }
    )
    assert response.status_code == 502
    assert calls["count"] == 1

def test_empty_file():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        },
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain"
            )
        }
    )
    assert response.status_code == 400

def test_wrong_file_type():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        },
        files={
            "file": (
                "resume.exe",
                b"some content",
                "application/octet-stream"
            )
        }
    )
    assert response.status_code == 415

def test_text_and_file_not_allowed_together():
    response = client.post(
        "/analyze",
        data={
            "resume_text": "Python developer",
            "job_description": "Python developer"
        },
        files={
            "file": (
                "resume.txt",
                b"Python developer",
                "text/plain"
            )
        }
    )
    assert response.status_code == 400

def test_invalid_llm_response(monkeypatch):
    def fake_llm(resume, job):
        raise main.LLMServiceError(
            "Invalid JSON after retries"
        )

    monkeypatch.setattr(
        main,
        "analyze_with_ollama",
        fake_llm
    )
    response = client.post(
        "/analyze",
        data={
            "resume_text": "Python developer",
            "job_description": "Python developer"
        }
    )
    assert response.status_code == 502

def test_missing_input():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        })
    assert response.status_code == 400



VALID_JSON = """
{
    "candidate_name": "John Smith",
    "score": 80,
    "matched_skills": ["Python", "SQL"],
    "missing_skills": ["Docker"],
    "extracted_skills": ["Python", "SQL"],
    "years_of_experience": 3,
    "education": "BSc Computer Science",
    "strengths": ["Python"],
    "gaps": ["Docker"],
    "skill_evidence": ["Python project"],
    "reasoning": "Good match"
}
"""


def test_invalid_json_then_success(monkeypatch):
    class FakeClient:
        def __init__(self, **kwargs):
            self.calls = 0

        def chat(self, **kwargs):
            self.calls += 1

            if self.calls == 1:
                content = "{invalid json"

            else:
                content = VALID_JSON

            return SimpleNamespace(
                message=SimpleNamespace(
                    content=content
                ),
                prompt_eval_count=100,
                eval_count=50
            )

    monkeypatch.setattr(
        ollama,
        "Client",
        FakeClient
    )

    result, usage = analyze_with_ollama(
        "John Smith Python developer",
        "Python developer required"
    )
    assert result.candidate_name == "John Smith"

# Two attempts, each using 100 prompt + 50 completion tokens
    assert usage["prompt_tokens"] == 200
    assert usage["completion_tokens"] == 100
    assert usage["total_tokens"] == 300
