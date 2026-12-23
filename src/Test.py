import csv
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from Analyzer_API import app
from Analyzer_API import ResumeAnalysis
import Analyzer_API as main
from Analyzer_API import analyze_with_ollama

GOLDEN_RESUMES = [
    {
        "candidate_name": "John Smith",
        "resume": """
        John Smith.
        Python developer with 3 years experience.
        Skills: Python, SQL, FastAPI.
        Education: BSc Computer Science.
        """,
        "job_description": """
        Python developer.
        Required skills: Python, SQL, FastAPI, Docker.
        """,
        "expected_skills": [
            "python", "sql", "fastapi"
        ]
    },
    {
        "candidate_name": "Sarah Johnson",
        "resume": """
        Sarah Johnson.
        Data analyst with 2 years experience.
        Skills: Python, Excel, SQL, Power BI.
        Education: MSc Data Analytics.
        """,
        "job_description": """
        Data analyst.
        Required skills: Python, SQL, Power BI.
        """,
        "expected_skills": [
            "python", "excel", "sql", "power bi"
        ]
    },
    {
        "candidate_name": "David Brown",
        "resume": """
        David Brown.
        Frontend developer with 4 years experience.
        Skills: HTML, CSS, JavaScript, React.
        Education: BSc IT.
        """,
        "job_description": """
        Frontend developer.
        Required skills: HTML, CSS, JavaScript, React.
        """,
        "expected_skills": [
            "html", "css", "javascript", "react"
        ]
    },
    {
        "candidate_name": "Emily Davis",
        "resume": """
        Emily Davis.
        Machine learning engineer with 3 years experience.
        Skills: Python, TensorFlow, Pandas, NumPy.
        Education: MSc Computer Science.
        """,
        "job_description": """
        ML engineer.
        Required skills: Python, TensorFlow, PyTorch.
        """,
        "expected_skills": [
            "python", "tensorflow", "pandas", "numpy"
        ]
    },
    {
        "candidate_name": "Michael Wilson",
        "resume": """
        Michael Wilson.
        Backend developer with 5 years experience.
        Skills: Java, Spring Boot, SQL, Docker.
        Education: BTech Computer Science.
        """,
        "job_description": """
        Backend developer.
        Required skills: Java, SQL, Docker.
        """,
        "expected_skills": [
            "java", "spring boot", "sql", "docker"
        ]
    },
    {
        "candidate_name": "Olivia Taylor",
        "resume": """
        Olivia Taylor.
        Cloud engineer with 4 years experience.
        Skills: AWS, Docker, Kubernetes, Linux.
        Education: BSc IT.
        """,
        "job_description": """
        Cloud engineer.
        Required skills: AWS, Docker, Kubernetes.
        """,
        "expected_skills": [
            "aws", "docker", "kubernetes", "linux"
        ]
    },
    {
        "candidate_name": "James Anderson",
        "resume": """
        James Anderson.
        Database developer with 3 years experience.
        Skills: SQL, PostgreSQL, MySQL, Python.
        Education: BSc Computer Science.
        """,
        "job_description": """
        Database developer.
        Required skills: SQL, PostgreSQL, MySQL.
        """,
        "expected_skills": [
            "sql", "postgresql", "mysql", "python"
        ]
    },
    {
        "candidate_name": "Sophia Martin",
        "resume": """
        Sophia Martin.
        NLP engineer with 2 years experience.
        Skills: Python, NLP, Transformers, BERT.
        Education: MSc AI.
        """,
        "job_description": """
        NLP engineer.
        Required skills: Python, NLP, Transformers, BERT.
        """,
        "expected_skills": [
            "python", "nlp", "transformers", "bert"
        ]
    }
]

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
        }
    )
    assert response.status_code == 400


BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def normalize(skills):
    return {
        skill.strip().lower()
        for skill in skills
    }


def calculate_metrics(expected, predicted):
    expected = normalize(expected)
    predicted = normalize(predicted)
    true_positive = len(
        expected & predicted
    )
    false_positive = len(
        predicted - expected
    )
    false_negative = len(
        expected - predicted
    )
    precision = (
        true_positive /
        (true_positive + false_positive)
        if true_positive + false_positive
        else 0
    )
    recall = (
        true_positive /
        (true_positive + false_negative)
        if true_positive + false_negative
        else 0
    )
    accuracy = (
        true_positive /
        len(expected | predicted)
        if expected | predicted
        else 1
    )
    return precision, recall, accuracy

def run_evaluation():
    rows = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    score_differences = []

    for item in GOLDEN_RESUMES:
        print(
            "\nEvaluating:",
            item["candidate_name"]
        )
        expected = item["expected_skills"]
        run_scores = []
        for run_number in range(1, 3):
            result, usage = analyze_with_ollama(
                item["resume"],
                item["job_description"]
            )

            predicted = result.extracted_skills
            expected_set = normalize(expected)
            predicted_set = normalize(predicted)
            tp = len(expected_set & predicted_set)
            fp = len(predicted_set - expected_set)
            fn = len(expected_set - predicted_set)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            run_scores.append(result.score)
            rows.append({
                "candidate": item["candidate_name"],
                "run": run_number,
                "expected_skills": ", ".join(expected),
                "predicted_skills": ", ".join(predicted),
                "score": result.score,
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"]
            })
        score_differences.append(
            abs(run_scores[0] - run_scores[1])
        )
    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0
    )
    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )
    average_score_difference = (
        sum(score_differences) /
        len(score_differences)
    )
    accuracy = (
        total_tp /
        (total_tp + total_fp + total_fn)
        if total_tp + total_fp + total_fn
        else 0
    )
    output_file = (
        REPORT_DIR / "golden_set_results.csv"
    )
    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)
    print("\n========== EVALUATION ==========")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Extraction accuracy: {accuracy:.4f}")
    print(
        "Average score difference:",
        round(average_score_difference, 2)
    )
  

if __name__ == "__main__":
    run_evaluation()