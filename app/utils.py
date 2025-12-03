# app/utils.py
import io
import csv
import pandas as pd
import PyPDF2
import docx
from typing import List
import re

def read_text_from_bytes(filename: str, file_bytes: bytes) -> str:
    """
    Read uploaded file bytes and extract text depending on extension.
    """
    lower = filename.lower()
    if lower.endswith(".txt"):
        try:
            return file_bytes.decode("utf-8")
        except:
            return file_bytes.decode("latin-1")

    if lower.endswith(".pdf"):
        
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        texts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                texts.append(text)
        return "\n".join(texts)

    if lower.endswith(".docx"):
        doc = docx.Document(io.BytesIO(file_bytes))
        return "\n".join([p.text for p in doc.paragraphs])

    if lower.endswith(".csv"):
        # read into pandas then convert to text
        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except Exception:
            # fallback to csv.reader
            s = file_bytes.decode("utf-8", errors="ignore")
            rows = list(csv.reader(s.splitlines()))
            df = pd.DataFrame(rows)
        return df.to_string(index=False)

    # default: try decode as text
    try:
        return file_bytes.decode("utf-8", errors="ignore")
    except:
        return ""
from PyPDF2 import PdfReader



def chunk_text(text: str, chunk_size_words: int = 400, overlap: int = 50) -> List[str]:
    if not text:
        return []

    import re
    text_clean = re.sub(r'\s+', ' ', text).strip()
    words = text_clean.split(" ")
    n = len(words)
    chunks = []
    i = 0
    while i < n:
        chunk_words = words[i: i + chunk_size_words]
        chunks.append(" ".join(chunk_words))
        i += chunk_size_words - overlap
    return chunks
