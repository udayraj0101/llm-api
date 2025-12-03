import os
import requests
from fastapi import FastAPI, Depends, Header
from fastapi.responses import StreamingResponse, JSONResponse
from dotenv import load_dotenv

load_dotenv()

APP_KEY = os.getenv("API_KEY")
OLLAMA_URL = os.getenv("OLLAMA_URL")
MODEL = os.getenv("MODEL")

app = FastAPI()

# Authentication


def verify_key(authorization: str = Header(None)):
    if authorization != f"Bearer {APP_KEY}":
        return JSONResponse({"error": "Unauthorized"}, status_code=401)


@app.get("/v1/models")
def models(auth=Depends(verify_key)):
    return {
        "data": [
            {"id": MODEL, "object": "model"}
        ]
    }


@app.get("/v1/health")
def health():
    return {"status": "ok", "model": MODEL}


@app.post("/v1/chat/completions")
def chat(payload: dict, auth=Depends(verify_key)):
    messages = payload.get("messages", [])
    stream = payload.get("stream", False)

    ollama_payload = {
        "model": MODEL,
        "messages": messages,
        "stream": stream
    }

    if stream:
        def generate():
            with requests.post(f"{OLLAMA_URL}/api/chat", json=ollama_payload, stream=True) as r:
                for line in r.iter_lines():
                    if line:
                        yield f"data: {line.decode()}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    else:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=ollama_payload)
        return r.json()


@app.post("/v1/embeddings")
def embeddings(payload: dict, auth=Depends(verify_key)):
    text = payload.get("input")

    ollama_payload = {
        "model": MODEL,
        "input": text
    }

    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings", json=ollama_payload).json()

    return {
        "object": "embedding",
        "embedding": response.get("embedding"),
        "model": MODEL
    }
