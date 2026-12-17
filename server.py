import gc
import json
import os
import re
import threading
import time
from typing import Any, Optional

from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from pydantic import BaseModel, Field
import sympy as sp

MODEL_REPO = os.getenv("MODEL_REPO", "bartowski/Llama-3.2-1B-Instruct-GGUF")
MODEL_FILE = os.getenv("MODEL_FILE", "Llama-3.2-1B-Instruct-Q4_K_M.gguf")
MODEL_DIR = os.getenv("MODEL_DIR", "/tmp/models")
NODE_NAME = "Node 4 — Strict JSON & Entity Extractor (Llama-3.2-1B-Instruct)"

SYSTEM_PROMPTS = {
    "extract": (
        "You are a strict JSON entity and tool-call extractor for Hindi, Hinglish, and English messages. "
        "Return ONLY valid JSON with keys: "
        '{"intent": string, "entities": {"names": [], "numbers": [], "dates": [], "targets": [], "urls": []}, '
        '"tool_call": {"name": string|null, "args": {}}, "summary": string}. '
        "Never include markdown fences or extra text."
    ),
    "plan": (
        "You are a strict JSON task-step extractor for Hindi, Hinglish, and English commands. "
        "Return ONLY valid JSON with keys: "
        '{"intent": string, "steps": [{"action": string, "target": string, "value": string}]}. '
        "Never include markdown fences or extra text."
    ),
    "chat": (
        "You are a concise structured-output assistant for Hindi, Hinglish, and English. "
        "Return ONLY valid JSON with keys: "
        '{"intent": string, "reply": string, "entities": {}}. '
        "Never include markdown fences or extra text."
    ),
}

app = FastAPI(title="SR JSON Extractor Node (Node 4)", version="1.0.0")

_llm: Optional[Llama] = None
_llm_lock = threading.Lock()
_load_lock = threading.Lock()
_load_status = {"ready": False, "loading": False, "error": None, "path": None}


def _ensure_model() -> Llama:
    global _llm
    if _llm is not None:
        return _llm
    with _load_lock:
        if _llm is not None:
            return _llm
        _load_status["loading"] = True
        _load_status["error"] = None
        try:
            os.makedirs(MODEL_DIR, exist_ok=True)
            model_path = hf_hub_download(
                repo_id=MODEL_REPO,
                filename=MODEL_FILE,
                local_dir=MODEL_DIR,
            )
            _llm = Llama(
                model_path=model_path,
                n_ctx=1024,
                n_threads=2,
                n_batch=256,
                use_mmap=True,
                use_mlock=False,
                verbose=False,
            )
            _load_status["path"] = model_path
            _load_status["ready"] = True
            return _llm
        except Exception as exc:
            _load_status["error"] = str(exc)
            raise
        finally:
            _load_status["loading"] = False


@app.on_event("startup")
def startup_preload() -> None:
    threading.Thread(target=_safe_preload, daemon=True).start()


def _safe_preload() -> None:
    try:
        _ensure_model()
    except Exception:
        pass


def solve_math_exact(text: str) -> Optional[str]:
    cleaned = (
        text.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("^", "**")
        .replace(",", "")
    )
    candidates = re.findall(r"(?:\d+(?:\.\d+)?|\()[\d\.\s\+\-\*/\(\)\*\*]+(?:\d|\))", cleaned)
    if not candidates:
        return None
    expr_str = max(candidates, key=len).strip()
    if not any(op in expr_str for op in ("+", "-", "*", "/")):
        return None
    if len(expr_str) > 120:
        return None
    try:
        expr = sp.sympify(expr_str)
        val = sp.simplify(expr)
        if val.is_Integer:
            return f"{expr_str} = {int(val)}"
        num = float(val.evalf())
        if num.is_integer():
            return f"{expr_str} = {int(num)}"
        return f"{expr_str} = {round(num, 6)}"
    except Exception:
        return None


def _parse_json_safe(raw: str) -> Optional[Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except Exception:
                return None
        return None


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    user_id: str = Field(default="default")
    mode: str = Field(default="extract")
    max_tokens: int = Field(default=256, ge=32, le=512)


@app.get("/")
def health():
    return {
        "status": "ok" if _load_status["ready"] else "warming_up",
        "node": NODE_NAME,
        "model_repo": MODEL_REPO,
        "model_file": MODEL_FILE,
        "ready": _load_status["ready"],
        "loading": _load_status["loading"],
        "error": _load_status["error"],
    }


@app.post("/ask")
def ask(req: AskRequest):
    t0 = time.perf_counter()
    mode = req.mode if req.mode in SYSTEM_PROMPTS else "extract"
    math_result = solve_math_exact(req.message)

    try:
        llm = _ensure_model()
    except Exception as exc:
        return {
            "ok": False,
            "node": NODE_NAME,
            "model": MODEL_FILE,
            "reply": f"Model load error: {exc}",
            "parsed_json": None,
            "math_result": math_result,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    user_msg = req.message
    if math_result:
        user_msg = f"{req.message}\n[Exact verified math: {math_result}]"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[mode]},
        {"role": "user", "content": user_msg},
    ]

    with _llm_lock:
        try:
            out = llm.create_chat_completion(
                messages=messages,
                max_tokens=req.max_tokens,
                temperature=0.1,
                top_p=0.9,
                repeat_penalty=1.05,
                response_format={"type": "json_object"},
            )
        except Exception:
            out = llm.create_chat_completion(
                messages=messages,
                max_tokens=req.max_tokens,
                temperature=0.1,
                top_p=0.9,
                repeat_penalty=1.05,
            )
        gc.collect()

    reply = (out["choices"][0]["message"]["content"] or "").strip()
    parsed = _parse_json_safe(reply)

    return {
        "ok": True,
        "node": NODE_NAME,
        "model": MODEL_FILE,
        "user_id": req.user_id,
        "mode": mode,
        "reply": reply,
        "parsed_json": parsed,
        "math_result": math_result,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
