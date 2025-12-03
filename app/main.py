import os
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
# 1. NEW IMPORT: For running synchronous code asynchronously
from starlette.concurrency import run_in_threadpool 

from .utils import read_text_from_bytes, chunk_text
from .vector_store import VectorStore

from openai import OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI(title="Local RAG Assistant - FastAPI")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Persistent vector store
vs = VectorStore(persist_path=os.path.join(BASE_DIR, "..", "data"))

SIMILARITY_THRESHOLD = 0.25


# -------------------------
# HOME PAGE
# -------------------------
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "count": len(vs.metadata)
    })


# -------------------------
# FAVICON (Stability Fix)
# -------------------------
@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204) 


# -------------------------
# FILE UPLOAD (Concurrency Fix Applied)
# -------------------------
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    content = await file.read()
    text = read_text_from_bytes(file.filename, content)

    chunks = chunk_text(text)
    print("[DEBUG] Chunks:", len(chunks))

    # *** 2. CONCURRENCY FIX: Run the slow embedding function in a threadpool ***
    chunks_added = await run_in_threadpool(
        vs.add_chunks, chunks, file.filename
    )

    return {
        "status": "ok",
        "file": file.filename,
        "chunks_added": chunks_added,
        "total_chunks": len(vs.metadata)
    }


# -------------------------
# ASK ENDPOINT (RAG Generation Fix Applied)
# -------------------------
class AskRequest(BaseModel):
    query: str
    top_k: int = 3


@app.post("/ask")
async def ask_question(req: AskRequest):
    # This search is fast and can remain synchronous relative to the rest of the code.
    results = await run_in_threadpool(vs.search, req.query, req.top_k)

    if not results or results[0]["score"] < SIMILARITY_THRESHOLD:
        return JSONResponse({
            "answer": "I don't have enough information in the uploaded documents.",
            "sources": []
        })

    # 1. Combine retrieved context (This is missing in your current file)
    context = "\n---\n".join([r["text"] for r in results])
    prompt = f"""
    You are a helpful assistant. Use the following context to answer the question.
    If the answer is not found in the context, state that you don't have enough information.

    CONTEXT:
    {context}

    QUESTION:
    {req.query}
    """

    # 2. Call OpenAI to generate the final answer (This is missing in your current file)
    try:
        response = await run_in_threadpool(
            client.chat.completions.create,
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Provide a clear and concise answer based ONLY on the provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0
        )
        answer_text = response.choices[0].message.content
    except Exception as e:
        print(f"OpenAI API Error: {e}")
        answer_text = "An error occurred while generating the answer using the language model. Check the server logs and API key."


    sources = [{
        "file": r["file_name"],
        "chunk_id": r["chunk_id"],
        "score": r["score"],
        "excerpt": r["text"][:400]
    } for r in results]

    return JSONResponse({"answer": answer_text, "sources": sources})


# -------------------------
# CLEAR STORE
# -------------------------
@app.post("/clear")
def clear_store():
    vs.clear()
    return {"status": "cleared"}