"""
api_server.py
==============
FastAPI server for your distilled Qwen model.
Optimized for A100 40GB: bfloat16 + Flash Attention 2.

Managed by systemd — auto-starts on reboot.
Nginx handles external HTTPS and proxies here.

Manual run:
    cd /opt/qwen && source venv/bin/activate
    python api_server.py
"""

import os, time, uuid, json, logging, threading
from contextlib import asynccontextmanager
from typing import Optional

import torch
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    BitsAndBytesConfig, TextIteratorStreamer,
)

# ── Config ──
load_dotenv("/opt/qwen/.env")
MODEL_PATH = os.getenv("MODEL_PATH", "/opt/qwen/output/final-model")
HOST       = os.getenv("HOST",       "127.0.0.1")
PORT       = int(os.getenv("PORT",   "8000"))
API_KEY    = os.getenv("API_KEY",    "")
USE_4BIT   = os.getenv("USE_4BIT",   "false").lower() == "true"

# ── Logging ──
os.makedirs("/opt/qwen/logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("/opt/qwen/logs/api.log"),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)

# ── Model state ──
state = {"model": None, "tokenizer": None, "started": None}


def load_model():
    log.info(f"Loading model: {MODEL_PATH}")
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    log.info(f"GPU: {torch.cuda.get_device_name(0)}  VRAM: {total:.0f}GB")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if USE_4BIT:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, quantization_config=bnb,
            device_map="auto", trust_remote_code=True,
        )
    else:
        # Full BF16 — best quality, A100 40GB handles 7B easily
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        )

    model.eval()
    state.update({"model": model, "tokenizer": tokenizer, "started": time.time()})
    used = torch.cuda.memory_allocated(0) / 1e9
    log.info(f"Model ready. VRAM: {used:.1f}GB / {total:.1f}GB")


# ── App ──
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield

app = FastAPI(title="Qwen API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ──
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages:      list[Message]
    max_tokens:    Optional[int]   = 512
    temperature:   Optional[float] = 0.7
    stream:        Optional[bool]  = False
    system_prompt: Optional[str]   = None

class OAIRequest(BaseModel):
    model:       Optional[str]   = "qwen-distilled"
    messages:    list[Message]
    max_tokens:  Optional[int]   = 512
    temperature: Optional[float] = 0.7
    stream:      Optional[bool]  = False


# ── Auth ──
def auth(request: Request):
    if API_KEY and request.headers.get("Authorization") != f"Bearer {API_KEY}":
        raise HTTPException(401, "Invalid API key")


# ── Inference ──
def infer(messages, max_tokens, temperature):
    tok = state["tokenizer"]
    mdl = state["model"]
    text   = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(mdl.device)
    plen   = inputs["input_ids"].shape[1]

    with torch.no_grad():
        out = mdl.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tok.eos_token_id,
            repetition_penalty=1.1,
        )

    new = out[0][plen:]
    return tok.decode(new, skip_special_tokens=True), plen, len(new)


def infer_stream(messages, max_tokens, temperature):
    tok     = state["tokenizer"]
    mdl     = state["model"]
    text    = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs  = tok(text, return_tensors="pt").to(mdl.device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    thread  = threading.Thread(target=mdl.generate, kwargs=dict(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=temperature,
        do_sample=temperature > 0,
        pad_token_id=tok.eos_token_id,
        streamer=streamer,
    ))
    thread.start()
    for token in streamer:
        yield token


# ── Endpoints ──

@app.get("/health")
def health():
    used  = torch.cuda.memory_allocated(0) / 1e9  if torch.cuda.is_available() else 0
    total = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    return {
        "status":        "ok",
        "model_loaded":  state["model"] is not None,
        "gpu":           torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "vram_used_gb":  round(used, 2),
        "vram_total_gb": round(total, 2),
        "uptime_s":      round(time.time() - state["started"], 0) if state["started"] else 0,
    }


@app.post("/chat")
async def chat(req: ChatRequest, request: Request):
    auth(request)
    if not state["model"]:
        raise HTTPException(503, "Model not loaded")

    msgs = []
    if req.system_prompt:
        msgs.append({"role": "system", "content": req.system_prompt})
    msgs += [{"role": m.role, "content": m.content} for m in req.messages]

    if req.stream:
        return StreamingResponse(
            infer_stream(msgs, req.max_tokens, req.temperature),
            media_type="text/plain"
        )

    t0 = time.time()
    reply, ptok, ctok = infer(msgs, req.max_tokens, req.temperature)
    log.info(f"/chat {ptok}+{ctok} tok {round(time.time()-t0,2)}s")

    return {
        "id":        f"chat-{uuid.uuid4().hex[:8]}",
        "response":  reply,
        "elapsed_s": round(time.time() - t0, 2),
        "usage":     {
            "prompt_tokens":     ptok,
            "completion_tokens": ctok,
            "total_tokens":      ptok + ctok,
        },
    }


@app.post("/v1/chat/completions")
async def oai(req: OAIRequest, request: Request):
    """OpenAI-compatible — works with OpenAI SDK by setting base_url."""
    auth(request)
    if not state["model"]:
        raise HTTPException(503, "Model not loaded")

    msgs = [{"role": m.role, "content": m.content} for m in req.messages]

    if req.stream:
        def sse():
            rid = f"chatcmpl-{uuid.uuid4().hex[:8]}"
            for token in infer_stream(msgs, req.max_tokens, req.temperature):
                chunk = {
                    "id": rid, "object": "chat.completion.chunk", "model": req.model,
                    "choices": [{"delta": {"content": token}, "index": 0, "finish_reason": None}]
                }
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")

    reply, ptok, ctok = infer(msgs, req.max_tokens, req.temperature)
    return {
        "id":      f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object":  "chat.completion",
        "created": int(time.time()),
        "model":   req.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
        "usage":   {"prompt_tokens": ptok, "completion_tokens": ctok, "total_tokens": ptok + ctok},
    }


if __name__ == "__main__":
    import uvicorn
    log.info(f"Starting on {HOST}:{PORT}")
    uvicorn.run(app, host=HOST, port=PORT, workers=1)
