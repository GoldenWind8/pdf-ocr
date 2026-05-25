import asyncio
import base64
import hashlib
import json
import re
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

load_dotenv()

import os

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")

app = FastAPI(title="PDF OCR Demo")
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

REQUIRED_FIELDS = [
    "fund_name_full",
    "date_effective",
    "ending_capital_balance",
    "total_commitment",
    "called_cum_amount",
    "uncalled_amount",
]

EXTRACTION_PROMPT = (
    "Analyze the attached Capital Account Statement PDF and extract the required "
    "financial data strictly according to the provided schema. Return null if you "
    "dont see anything."
)

GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "fund_name_full": {
            "type": "STRING",
            "description": "The full legal name of the fund. Not the investor.",
        },
        "date_effective": {
            "type": "STRING",
            "description": "The period ending date of the statement in YYYY-MM-DD format.",
        },
        "ending_capital_balance": {
            "type": "NUMBER",
            "description": "The ending capital account balance or value for the period.",
        },
        "total_commitment": {
            "type": "NUMBER",
            "description": "The total capital commitment of the investor to the fund.",
        },
        "called_cum_amount": {
            "type": "NUMBER",
            "description": "The cumulative contributions to date (total capital called/funded since inception).",
        },
        "uncalled_amount": {
            "type": "NUMBER",
            "description": "The ending unfunded or uncalled commitment amount.",
        },
        "net_distributions_cum": {
            "type": "NUMBER",
            "description": "The cumulative or since-inception distributions returned to the investor. If not explicitly stated, return null.",
        },
    },
    "required": REQUIRED_FIELDS,
}

MISTRAL_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "capital_account_statement_extraction",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": REQUIRED_FIELDS,
            "properties": {
                "fund_name_full": {
                    "type": "string",
                    "description": "The full legal name of the fund. Not the investor.",
                },
                "date_effective": {
                    "type": "string",
                    "description": "The reporting period ending date formatted strictly as YYYY-MM-DD.",
                },
                "ending_capital_balance": {
                    "type": "number",
                    "description": "The ending capital account balance for the period.",
                },
                "total_commitment": {
                    "type": "number",
                    "description": "The total capital commitment of the investor to this fund.",
                },
                "called_cum_amount": {
                    "type": "number",
                    "description": "The cumulative capital called or total contributions since inception.",
                },
                "uncalled_amount": {
                    "type": "number",
                    "description": "The remaining uncalled or unfunded capital commitment balance.",
                },
                "net_distributions_cum": {
                    "type": ["number", "null"],
                    "description": "The cumulative distributions returned to the investor. Null if not listed.",
                },
            },
        },
    },
}


def compute_sha256(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def clean_json_text(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json|js)?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    return json.loads(cleaned)


def validate_extraction(data: dict | None, source: str) -> dict:
    if data is None:
        return {"valid": False, "error": f"{source}_returned_null", "data": None}
    missing = [f for f in REQUIRED_FIELDS if data.get(f) is None]
    if missing:
        return {"valid": False, "error": "missing_required_fields", "missing": missing, "data": data}
    return {"valid": True, "data": data}


def run_guardrails(gemini_data: dict, mistral_data: dict) -> dict:
    numeric_fields = [
        "ending_capital_balance",
        "total_commitment",
        "called_cum_amount",
        "uncalled_amount",
    ]
    checks = {}
    for field in numeric_fields:
        val_a = gemini_data.get(field)
        val_b = mistral_data.get(field)
        if val_a is not None and val_b is not None:
            checks[field] = abs(float(val_a) - float(val_b)) < 0.01
        else:
            checks[field] = val_a is None and val_b is None

    all_pass = all(checks.values())
    failed = [k for k, v in checks.items() if not v]
    return {
        "passed": all_pass,
        "checks": checks,
        "failed_fields": failed if failed else "none",
    }


async def run_gemini_ocr(base64_pdf: str) -> dict:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    )
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": EXTRACTION_PROMPT},
                    {"inline_data": {"mime_type": "application/pdf", "data": base64_pdf}},
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_RESPONSE_SCHEMA,
        },
    }
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(url, json=body)
        resp.raise_for_status()
        result = resp.json()

    text = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text")
    if not text:
        raise ValueError("Gemini returned no text in response")
    return clean_json_text(text)


async def run_mistral_ocr(file_bytes: bytes, filename: str) -> dict:
    headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}"}

    async with httpx.AsyncClient(timeout=120) as client:
        # Step 1: Upload file
        upload_resp = await client.post(
            "https://api.mistral.ai/v1/files",
            headers=headers,
            files={"file": (filename, file_bytes, "application/pdf")},
            data={"purpose": "ocr"},
        )
        upload_resp.raise_for_status()
        file_id = upload_resp.json()["id"]

        # Step 2: Get signed URL
        url_resp = await client.get(
            f"https://api.mistral.ai/v1/files/{file_id}/url?expiry=24",
            headers=headers,
        )
        url_resp.raise_for_status()
        signed_url = url_resp.json()["url"]

        # Step 3: Run OCR
        ocr_body = {
            "model": "mistral-ocr-latest",
            "document": {"type": "document_url", "document_url": signed_url},
            "document_annotation_format": MISTRAL_JSON_SCHEMA,
            "include_image_base64": False,
        }
        ocr_resp = await client.post(
            "https://api.mistral.ai/v1/ocr",
            headers=headers,
            json=ocr_body,
        )
        ocr_resp.raise_for_status()
        ocr_result = ocr_resp.json()

    annotation = ocr_result.get("document_annotation")
    if not annotation or not isinstance(annotation, str):
        raise ValueError("Mistral returned no document_annotation")
    return clean_json_text(annotation)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/api/process")
async def process_pdf(file: UploadFile = File(...)):
    start_time = time.time()
    file_bytes = await file.read()
    filename = file.filename or "upload.pdf"
    sha256 = compute_sha256(file_bytes)
    b64 = base64.b64encode(file_bytes).decode()

    gemini_result = None
    mistral_result = None
    gemini_error = None
    mistral_error = None

    async def _gemini():
        nonlocal gemini_result, gemini_error
        try:
            gemini_result = await run_gemini_ocr(b64)
        except Exception as e:
            gemini_error = str(e)

    async def _mistral():
        nonlocal mistral_result, mistral_error
        try:
            mistral_result = await run_mistral_ocr(file_bytes, filename)
        except Exception as e:
            mistral_error = str(e)

    await asyncio.gather(_gemini(), _mistral())

    gemini_validation = validate_extraction(gemini_result, "gemini")
    mistral_validation = validate_extraction(mistral_result, "mistral")

    guardrails = None
    if gemini_validation["valid"] and mistral_validation["valid"]:
        guardrails = run_guardrails(gemini_result, mistral_result)

    elapsed = round(time.time() - start_time, 2)

    return {
        "filename": filename,
        "sha256": sha256,
        "processing_time_seconds": elapsed,
        "gemini": {
            "data": gemini_result,
            "validation": gemini_validation,
            "error": gemini_error,
        },
        "mistral": {
            "data": mistral_result,
            "validation": mistral_validation,
            "error": mistral_error,
        },
        "guardrails": guardrails,
    }
