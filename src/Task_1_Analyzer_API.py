from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional
import os
from pathlib import Path
from dotenv import load_dotenv
import pymupdf
import json
import logging
import ollama
import httpx
import asyncio
import uuid
import tiktoken

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
    Request
)

from fastapi.responses import RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.concurrency import run_in_threadpool


# =====================================================
# 1. LOGGING CONFIGURATION
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:3b"
)

MAX_FILE_SIZE_MB = int(
    os.getenv("MAX_FILE_SIZE_MB", "5")
)

MAX_RESUME_TOKENS = int(
    os.getenv("MAX_RESUME_TOKENS", "6000")
)

LLM_TIMEOUT_SECONDS = int(
    os.getenv("LLM_TIMEOUT_SECONDS", "120")
)

MAX_RETRIES = int(
    os.getenv("MAX_RETRIES", "3")
)

MAX_BATCH_CONCURRENCY = int(
    os.getenv("MAX_BATCH_CONCURRENCY", "2")
)

MAX_FILE_SIZE_BYTES = (
    MAX_FILE_SIZE_MB * 1024 * 1024
)

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".txt"
}

PROMPT_FILE = (
    BASE_DIR / "prompts" / "resume_analysis_prompt.txt"
)

REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ATTEMPT_LOG_FILE = (
    REPORT_DIR / "validation_attempts.log"
)

class ResumeAnalysis(BaseModel):
    candidate_name: str = Field(
        min_length=2,
        description="Candidate's name"
    )

    score: int = Field(
        ge=0,
        le=100
    )

    matched_skills: List[str]
    missing_skills: List[str]
    extracted_skills: List[str]

    years_of_experience: int = Field(
        ge=0,
        le=50
    )

    education: str
    strengths: List[str]
    gaps: List[str]
    skill_evidence: List[str]
    reasoning: str


class TokenUsage(BaseModel):
    prompt_tokens: int

    completion_tokens: int

    total_tokens: int


class AnalysisResponse(BaseModel):

    request_id: str

    candidate_name: str

    score: int

    matched_skills: List[str]

    missing_skills: List[str]

    extracted_skills: List[str]

    years_of_experience: int

    education: str

    strengths: List[str]

    gaps: List[str]

    skill_evidence: List[str]

    reasoning: str

    token_usage: TokenUsage

    estimated_cost_usd: float


# =====================================================
# 4. CUSTOM EXCEPTION
# =====================================================

class LLMServiceError(Exception):
    pass


# =====================================================
# 5. RESUME TEXT EXTRACTION
# =====================================================

def extract_resume_text(
    filename: str,
    file_content: bytes
) -> str:

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        raise ValueError(
            "Unsupported file type. Upload PDF or TXT."
        )

    if not file_content:

        raise ValueError(
            "Uploaded file is empty."
        )

    if extension == ".txt":

        try:

            text = file_content.decode(
                "utf-8"
            )

        except UnicodeDecodeError:

            raise ValueError(
                "TXT file must use UTF-8 encoding."
            )

    else:

        try:

            with pymupdf.open(
                stream=file_content,
                filetype="pdf"
            ) as document:

                text = "\n".join(
                    page.get_text()
                    for page in document
                )

        except Exception as error:

            raise ValueError(
                f"Unable to read PDF: {error}"
            )

    if not text.strip():

        raise ValueError(
            "No readable text found in resume."
        )

    return text.strip()


# =====================================================
# 6. TOKEN COUNTING
# =====================================================

def count_tokens(text: str) -> int:

    try:

        encoding = tiktoken.get_encoding(
            "cl100k_base"
        )

        return len(
            encoding.encode(text)
        )

    except Exception:

        logger.warning(
            "Token counting failed. Using word count."
        )

        return len(text.split())


# =====================================================
# 7. VALIDATION ATTEMPT LOGGING
# =====================================================

def log_attempt(
    attempt: int,
    prompt_tokens: int,
    completion_tokens: int,
    status: str,
    error: str = ""
):

    total_tokens = (
        prompt_tokens + completion_tokens
    )

    log_message = (
        f"Attempt: {attempt} | "
        f"Status: {status} | "
        f"Prompt Tokens: {prompt_tokens} | "
        f"Completion Tokens: {completion_tokens} | "
        f"Total Tokens: {total_tokens} | "
        f"Error: {error}\n"
    )

    with open(
        ATTEMPT_LOG_FILE,
        "a",
        encoding="utf-8"
    ) as log_file:

        log_file.write(log_message)

    logger.info(
        log_message.strip()
    )


# =====================================================
# 8. OLLAMA ANALYSIS WITH RETRY
# =====================================================

def analyze_with_ollama(
    resume_text: str,
    job_description: str
):

    if not PROMPT_FILE.exists():

        raise LLMServiceError(
            f"Prompt file not found: {PROMPT_FILE}"
        )

    try:

        prompt_template = PROMPT_FILE.read_text(
            encoding="utf-8"
        )

        # Replace placeholders instead of using format().
        # This avoids errors when the prompt contains JSON braces.

        original_prompt = (
            prompt_template
            .replace("{resume_text}", resume_text)
            .replace(
                "{job_description}",
                job_description
            )
        )

    except Exception as error:

        raise LLMServiceError(
            f"Unable to load prompt: {error}"
        )

    prompt = original_prompt

    client = ollama.Client(
        host=OLLAMA_URL,
        timeout=LLM_TIMEOUT_SECONDS
    )

    last_error = None

    total_usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0
    }

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        prompt_tokens = 0

        completion_tokens = 0

        try:

            logger.info(
                "Starting attempt %s/%s",
                attempt,
                MAX_RETRIES
            )

            response = client.chat(

                model=OLLAMA_MODEL,

                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],

                format=ResumeAnalysis.model_json_schema(),

                options={
                    "temperature": 0,
                    "num_predict": 1500
                }
            )

            response_text = (
                response.message.content
            )

            prompt_tokens = (
                response.prompt_eval_count or 0
            )

            completion_tokens = (
                response.eval_count or 0
            )

            # Accumulate usage across attempts

            total_usage["prompt_tokens"] += (
                prompt_tokens
            )

            total_usage["completion_tokens"] += (
                completion_tokens
            )

            total_usage["total_tokens"] += (
                prompt_tokens + completion_tokens
            )

            # -----------------------------------------
            # PYDANTIC VALIDATION
            # -----------------------------------------

            try:

                result = ResumeAnalysis.model_validate_json(
                    response_text
                )

                log_attempt(
                    attempt,
                    prompt_tokens,
                    completion_tokens,
                    "SUCCESS"
                )

                logger.info(
                    "Resume analysis completed successfully."
                )

                return result, total_usage

            except (
                ValidationError,
                ValueError,
                json.JSONDecodeError
            ) as error:

                last_error = error

                log_attempt(
                    attempt,
                    prompt_tokens,
                    completion_tokens,
                    "VALIDATION_FAILED",
                    str(error)
                )

                logger.warning(
                    "Validation failed on attempt %s: %s",
                    attempt,
                    error
                )

                # Send actual validation error back to Ollama

                prompt = (
                    original_prompt
                    + "\n\nYour previous response "
                    "failed Pydantic validation.\n\n"
                    + "Validation error:\n"
                    + str(error)
                    + "\n\nCorrect the previous response. "
                    "Return ONLY valid JSON with every "
                    "required field and the correct types. "
                    "Do not include Markdown."
                )

        except (
            httpx.TimeoutException,
            TimeoutError
        ) as error:

            last_error = error

            log_attempt(
                attempt,
                prompt_tokens,
                completion_tokens,
                "TIMEOUT",
                str(error)
            )

            logger.warning(
                "Ollama timeout on attempt %s",
                attempt
            )

        except (
            httpx.ConnectError,
            httpx.NetworkError
        ) as error:

            last_error = error

            log_attempt(
                attempt,
                prompt_tokens,
                completion_tokens,
                "CONNECTION_FAILED",
                str(error)
            )

            logger.exception(
                "Unable to connect to Ollama."
            )

        except ollama.ResponseError as error:

            last_error = error

            log_attempt(
                attempt,
                prompt_tokens,
                completion_tokens,
                "OLLAMA_ERROR",
                str(error)
            )

            logger.exception(
                "Ollama response error."
            )

        except Exception as error:

            last_error = error

            log_attempt(
                attempt,
                prompt_tokens,
                completion_tokens,
                "UNEXPECTED_ERROR",
                str(error)
            )

            logger.exception(
                "Unexpected LLM error."
            )

    raise LLMServiceError(
        f"Analysis failed after {MAX_RETRIES} attempts. "
        f"Last error: {last_error}"
    )


# =====================================================
# 9. FASTAPI APPLICATION
# =====================================================

app = FastAPI(

    title="AI Resume Analyzer",

    description=(
        "Resume analysis using local Ollama LLM"
    ),

    version="1.0.0"
)


# =====================================================
# 10. REQUEST ID MIDDLEWARE
# =====================================================

class RequestIDMiddleware(BaseHTTPMiddleware):

    async def dispatch(
        self,
        request,
        call_next
    ):

        request_id = str(uuid.uuid4())

        request.state.request_id = request_id

        logger.info(
            "Request started: %s %s ID=%s",
            request.method,
            request.url.path,
            request_id
        )

        response = await call_next(request)

        response.headers["X-Request-ID"] = request_id

        logger.info(
            "Request completed: ID=%s STATUS=%s",
            request_id,
            response.status_code
        )

        return response


app.add_middleware(
    RequestIDMiddleware
)


# =====================================================
# 11. ROOT ENDPOINT - OPEN SWAGGER
# =====================================================

@app.get(
    "/",
    include_in_schema=False
)
async def root():

    return RedirectResponse(
        url="/docs",
        status_code=307
    )


# =====================================================
# 12. RESUME ANALYSIS FUNCTION
# =====================================================

def analyze_resume_text(
    resume_text: str,
    job_description: str,
    request_id: str
):

    if not resume_text or not resume_text.strip():

        raise HTTPException(
            status_code=400,
            detail="Resume text cannot be empty."
        )

    if not job_description or not job_description.strip():

        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty."
        )

    # Check resume token limit

    token_count = count_tokens(
        resume_text
    )

    if token_count > MAX_RESUME_TOKENS:

        raise HTTPException(
            status_code=413,
            detail=(
                f"Resume exceeds the token limit of "
                f"{MAX_RESUME_TOKENS}."
            )
        )

    try:

        result, usage = analyze_with_ollama(
            resume_text,
            job_description
        )

        return AnalysisResponse(

            request_id=request_id,

            **result.model_dump(),

            token_usage=usage,

            estimated_cost_usd=0.0
        )

    except LLMServiceError as error:

        logger.exception(
            "Resume analysis failed: %s",
            error
        )

        message = str(error).lower()

        if any(
            keyword in message
            for keyword in [
                "timeout",
                "connect",
                "connection",
                "network"
            ]
        ):

            raise HTTPException(
                status_code=503,
                detail=(
                    "Local Ollama service is unavailable "
                    "or timed out. Please try again."
                )
            )

        raise HTTPException(
            status_code=502,
            detail=(
                "The AI service could not generate "
                "a valid analysis after retries."
            )
        )


# =====================================================
# 13. HEALTH CHECK ENDPOINT
# =====================================================

@app.get("/health")
def health():

    return {

        "status": "healthy",

        "service": "AI Resume Analyzer",

        "llm_provider": "Ollama",

        "model": OLLAMA_MODEL
    }


# =====================================================
# 14. SINGLE RESUME ANALYSIS ENDPOINT
# =====================================================

@app.post(
    "/analyze",
    response_model=AnalysisResponse
)
async def analyze(

    request: Request,

    job_description: str = Form(...),

    resume_text: Optional[str] = Form(None),

    file: Optional[UploadFile] = File(None)

):

    request_id = request.state.request_id

    # -----------------------------------------------
    # HANDLE TEXT AND FILE INPUT
    # -----------------------------------------------

    has_text = (
        resume_text is not None
        and bool(resume_text.strip())
    )

    # IMPORTANT:
    # An empty Swagger file field is not a real upload.

    has_file = (
        file is not None
        and bool(file.filename)
    )

    # Exactly one valid input must be provided.

    if has_text == has_file:

        if not has_text and not has_file:

            raise HTTPException(
                status_code=400,
                detail=(
                    "Please provide resume_text "
                    "or upload a resume file."
                )
            )

        raise HTTPException(
            status_code=400,
            detail=(
                "Provide exactly one input: "
                "resume_text or resume file. "
                "Do not provide both."
            )
        )

    if not job_description.strip():

        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty."
        )

    # -----------------------------------------------
    # FILE UPLOAD PROCESSING
    # -----------------------------------------------

    if has_file:

        filename = file.filename

        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:

            await file.close()

            raise HTTPException(
                status_code=415,
                detail="Only PDF and TXT files are allowed."
            )

        try:

            content = await file.read(
                MAX_FILE_SIZE_BYTES + 1
            )

            if len(content) > MAX_FILE_SIZE_BYTES:

                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Uploaded file exceeds "
                        f"{MAX_FILE_SIZE_MB} MB limit."
                    )
                )

            resume_text = extract_resume_text(
                filename,
                content
            )

        except ValueError as error:

            raise HTTPException(
                status_code=400,
                detail=str(error)
            )

        finally:

            await file.close()

    # -----------------------------------------------
    # RUN ANALYSIS
    # -----------------------------------------------

    return await run_in_threadpool(

        analyze_resume_text,

        resume_text,

        job_description,

        request_id
    )


# =====================================================
# 15. BATCH RESUME ANALYSIS ENDPOINT
# =====================================================

@app.post("/analyze-batch")
async def analyze_batch(

    request: Request,

    files: List[UploadFile] = File(...),

    job_description: str = Form(...)

):

    request_id = request.state.request_id

    if not job_description.strip():

        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty."
        )

    if not files:

        raise HTTPException(
            status_code=400,
            detail="Upload at least one resume."
        )

    semaphore = asyncio.Semaphore(
        MAX_BATCH_CONCURRENCY
    )

    async def process_file(upload):

        filename = upload.filename or "unknown"

        async with semaphore:

            try:

                extension = Path(filename).suffix.lower()

                if extension not in ALLOWED_EXTENSIONS:

                    return {
                        "filename": filename,
                        "error": "Unsupported file type.",
                        "status_code": 415
                    }

                content = await upload.read(
                    MAX_FILE_SIZE_BYTES + 1
                )

                if len(content) > MAX_FILE_SIZE_BYTES:

                    return {
                        "filename": filename,
                        "error": (
                            f"File exceeds "
                            f"{MAX_FILE_SIZE_MB} MB."
                        ),
                        "status_code": 413
                    }

                text = extract_resume_text(
                    filename,
                    content
                )

                result = await run_in_threadpool(

                    analyze_resume_text,

                    text,

                    job_description,

                    request_id
                )

                return {

                    "filename": filename,

                    "result": result.model_dump()

                }

            except HTTPException as error:

                return {

                    "filename": filename,

                    "error": error.detail,

                    "status_code": error.status_code

                }

            except ValueError as error:

                return {

                    "filename": filename,

                    "error": str(error),

                    "status_code": 400

                }

            except Exception:

                logger.exception(
                    "Batch analysis failed: %s",
                    filename
                )

                return {

                    "filename": filename,

                    "error": "Analysis failed.",

                    "status_code": 500

                }

            finally:

                await upload.close()

    results = await asyncio.gather(

        *[
            process_file(upload)
            for upload in files
        ]

    )

    successful = sum(
        1 for item in results
        if "result" in item
    )

    failed = len(results) - successful

    return {

        "request_id": request_id,

        "total_resumes": len(files),

        "successful": successful,

        "failed": failed,

        "results": results

    }
