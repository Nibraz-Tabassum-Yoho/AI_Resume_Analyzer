# AI Resume Analyzer

## 1. Project Overview

The AI Resume Analyzer is an LLM-based application that evaluates resumes against job descriptions.

It uses FastAPI for API development and Ollama for locally running the language model.

The application extracts candidate information, identifies matched and missing skills, calculates a resume score and provides an explanation.

## 2. Technologies Used

- Python
- FastAPI
- Ollama
- Qwen 2.5 3B
- Pydantic
- PyMuPDF
- Tiktoken
- Pytest
- HTTPX

## 3. Project Architecture

```text
User
  |
  v
FastAPI Application
  |
  v
Resume Input Validation
  |
  v
PDF/TXT Text Extraction
  |
  v
Token Limit Validation
  |
  v
Prompt Engineering
  |
  v
Ollama Local LLM
  |
  v
Pydantic Validation
  |
  v
Structured Resume Analysis
  |
  v
JSON API Response
```

## 4. Features

- Resume upload in PDF and TXT formats.
- Resume text input.
- Job description comparison.
- Candidate information extraction.
- Matched and missing skill identification.
- Resume score from 0 to 100.
- Token usage reporting.
- Local LLM processing using Ollama.
- File size and token limit validation.
- Timeout and error handling.
- Request ID logging.
- Batch resume analysis.
- Automated API testing.

## 5. Installation

Create a virtual environment:

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the model:

```bash
ollama pull qwen2.5:3b
```

## 6. Environment Configuration

Create a `.env` file:

```env
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
MAX_FILE_SIZE_MB=5
MAX_RESUME_TOKENS=6000
LLM_TIMEOUT_SECONDS=60
MAX_RETRIES=3
MAX_BATCH_CONCURRENCY=2
```

## 7. Run the Application

```bash
uvicorn src.Analyzer_API:app --reload
```

Swagger documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

## 8. API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | /health | Health check |
| POST | /analyze | Analyze one resume |
| POST | /analyze-batch | Analyze multiple resumes |

## 9. Example API Request

```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -F "resume_text=Python developer with 3 years experience" \
  -F "job_description=Python developer with SQL experience"
```

## 10. Evaluation

An eight-resume golden dataset is used to evaluate skill extraction.

Evaluation metrics include:

- Precision
- Recall
- F1 score
- Extraction accuracy
- Average score difference between two runs

## 11. Limitations

- LLM-generated scores may not always be accurate.
- Resume formatting can affect text extraction.
- Scanned PDFs require OCR, which is not implemented.
- The model may misunderstand skills or experience.
- Results depend on prompt quality and model capability.
- Token counting with Tiktoken is an approximation for the Ollama model.
- Local processing speed depends on available hardware.

## 12. Fairness Note

The application evaluates job-related skills and qualifications rather than personal characteristics.

It should not independently determine hiring decisions.

Human review is required before using the results in recruitment.

The model can make mistakes, and candidates should have an opportunity for fair human evaluation.


## 13. Conclusion

This project demonstrates how to build an AI-powered resume analysis API using FastAPI, Pydantic and Ollama, with structured extraction, error handling, automated testing and evaluation.