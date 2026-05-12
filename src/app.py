import base64
import io
import json
import os
import time
import uuid
import threading
from typing import Any, Dict, List, Optional, Union

import requests
import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from PIL import Image
import soundfile as sf
from transformers import (
    AutoProcessor,
    AutoModelForCausalLM,
    TextIteratorStreamer,
)

MODEL_ID = os.getenv("MODEL_ID", "google/gemma-4-E4B-it")
ASSISTANT_MODEL_ID = os.getenv("ASSISTANT_MODEL_ID", "google/gemma-4-E4B-it-assistant")
API_KEY = os.getenv("API_KEY", "local-key")
DTYPE = torch.bfloat16

app = FastAPI(title="Gemma 4 OpenAI-Compatible Multimodal API")

processor = None
model = None
assistant_model = None


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: List[Dict[str, Any]]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.95
    max_tokens: Optional[int] = 512
    max_completion_tokens: Optional[int] = None
    stream: Optional[bool] = False


def check_auth(authorization: Optional[str]):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API key")


def decode_data_url(data_url: str) -> bytes:
    if "," not in data_url:
        raise HTTPException(status_code=400, detail="Invalid data URL")
    return base64.b64decode(data_url.split(",", 1)[1])


def load_image(url: str) -> Image.Image:
    if url.startswith("data:image/"):
        raw = decode_data_url(url)
    elif url.startswith("http://") or url.startswith("https://"):
        raw = requests.get(url, timeout=20).content
    else:
        with open(url, "rb") as f:
            raw = f.read()

    return Image.open(io.BytesIO(raw)).convert("RGB")


def load_audio_from_base64(data: str):
    raw = base64.b64decode(data)
    audio, sample_rate = sf.read(io.BytesIO(raw))

    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    audio = audio.astype("float32")

    return audio


def convert_openai_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    converted = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")

        if isinstance(content, str):
            converted.append({
                "role": role,
                "content": [{"type": "text", "text": content}],
            })
            continue

        parts = []

        for part in content:
            part_type = part.get("type")

            if part_type == "text":
                parts.append({
                    "type": "text",
                    "text": part.get("text", ""),
                })

            elif part_type == "image_url":
                image_url = part.get("image_url", {}).get("url")
                if not image_url:
                    raise HTTPException(status_code=400, detail="Missing image_url.url")

                parts.append({
                    "type": "image",
                    "image": load_image(image_url),
                })

            elif part_type == "input_audio":
                audio_obj = part.get("input_audio", {})
                audio_data = audio_obj.get("data")

                if not audio_data:
                    raise HTTPException(status_code=400, detail="Missing input_audio.data")

                audio = load_audio_from_base64(audio_data)

                parts.append({
                    "type": "audio",
                    "audio": audio,
                })

            else:
                raise HTTPException(status_code=400, detail=f"Unsupported content type: {part_type}")

        converted.append({
            "role": role,
            "content": parts,
        })

    return converted


def build_inputs(messages: List[Dict[str, Any]]):
    gemma_messages = convert_openai_messages(messages)

    inputs = processor.apply_chat_template(
    gemma_messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    return inputs


@app.on_event("startup")
def startup():
    global device, processor, model, assistant_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)

    print(f"Loading processor: {MODEL_ID}", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    print(f"Loading main model: {MODEL_ID}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=DTYPE,
    ).to(device)

    print(f"Loading assistant model: {ASSISTANT_MODEL_ID}", flush=True)
    assistant_model = AutoModelForCausalLM.from_pretrained(
        ASSISTANT_MODEL_ID,
        dtype=DTYPE,
    ).to(device)

    model.eval()
    assistant_model.eval()

    print("Startup complete", flush=True)


@app.get("/v1/models")
def list_models(authorization: Optional[str] = Header(default=None)):
    check_auth(authorization)

    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(
    request: ChatCompletionRequest,
    authorization: Optional[str] = Header(default=None),
):
    check_auth(authorization)

    max_new_tokens = request.max_completion_tokens or request.max_tokens or 512
    inputs = build_inputs(request.messages)

    do_sample = request.temperature is not None and request.temperature > 0

    generation_kwargs = {
        **inputs,
        "assistant_model": assistant_model,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": processor.tokenizer.eos_token_id,
    }

    if do_sample:
        generation_kwargs["temperature"] = request.temperature
        generation_kwargs["top_p"] = request.top_p

    if request.stream:
        return stream_response(request, generation_kwargs)

    with torch.inference_mode():
        output_ids = model.generate(**generation_kwargs)

    prompt_len = inputs["input_ids"].shape[-1]
    generated_ids = output_ids[0][prompt_len:]
    text = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": int(prompt_len),
            "completion_tokens": int(generated_ids.shape[-1]),
            "total_tokens": int(prompt_len + generated_ids.shape[-1]),
        },
    }


def stream_response(request: ChatCompletionRequest, generation_kwargs: Dict[str, Any]):
    streamer = TextIteratorStreamer(
        processor.tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    generation_kwargs["streamer"] = streamer

    def run_generation():
        with torch.inference_mode():
            model.generate(**generation_kwargs)

    thread = threading.Thread(target=run_generation)
    thread.start()

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def event_stream():
        for text in streamer:
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": text,
                        },
                        "finish_reason": None,
                    }
                ],
            }

            yield f"data: {json.dumps(chunk)}\n\n"

        final_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        }

        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")