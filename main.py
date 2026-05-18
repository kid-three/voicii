import os
import logging
import tempfile


import whisper
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

# from typing import Annotated
from pydantic import BaseModel

logger = logging.getLogger(__name__)


app = FastAPI(title="Voici Transciption API")

class TranscriptionRequest(BaseModel):
    audio_file: UploadFile

_model = None

def get_model():
    global _model
    if _model is None:
        _model = whisper.load_model("base")

    return _model

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm", ".mp4"}
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB

_model = None

@app.post("/transcribe")
async def create_transcription(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    contents = await file.read(MAX_FILE_SIZE + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File too large. Max file size 25MB"
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        model = get_model()
        result = model.transcribe(tmp_path)
        transcript = result.get("text", "").strip()
    except Exception as exc:
        logger.exception("Transcription failed for file '%s'", file.filename)
        raise HTTPException(
            status_code=500,
            detail="Transcription failed. Please ensure the file contains valid audio"
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    return JSONResponse(content={"transcript": transcript})



