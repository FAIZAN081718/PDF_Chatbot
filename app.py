import os
import shutil
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import uvicorn

from load import DATA_LOADER
from split import SPLITTER
from model import EMBEDDING, LLM
from vector import VECTOR
from retriver import RETRIEVER
from prompt import prompt
from chain import RAG_CHAIN


# -------------------------------
# FASTAPI CONFIGURATION
# -------------------------------

fast_app = FastAPI(title="PAGALZIP AI PDF Chatbot")

fast_app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

templates = Jinja2Templates(directory="templates")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# -------------------------------
# AI MODELS
# -------------------------------

embedding = EMBEDDING().get_model()
llm = LLM().get_model()

rag = None
uploaded_files = []


# -------------------------------
# HOME PAGE
# -------------------------------

@fast_app.get("/", response_class=HTMLResponse)
def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "message": "",
            "answer": "",
            "question": "",
            "uploaded_files": uploaded_files
        }
    )


# -------------------------------
# MULTIPLE PDF UPLOAD
# -------------------------------

@fast_app.post("/upload", response_class=HTMLResponse)
def upload(
    request: Request,
    files: list[UploadFile] = File(...)
):

    global rag, uploaded_files

    try:

        if not files:
            raise ValueError("Please select at least one PDF.")

        all_documents = []
        current_files = []

        for file in files:

            if not file.filename:
                continue

            if Path(file.filename).suffix.lower() != ".pdf":
                raise ValueError(
                    f"{file.filename} is not a PDF file."
                )

            safe_name = Path(file.filename).name

            if safe_name in current_files:
                raise ValueError(
                    f"Duplicate filename: {safe_name}"
                )

            current_files.append(safe_name)

            path = os.path.join(UPLOAD_DIR, safe_name)

            with open(path, "wb") as f:
                shutil.copyfileobj(file.file, f)

            documents = DATA_LOADER(path).pdf_load()

            # Preserve original PDF filename in metadata
            for document in documents:
                document.metadata["source"] = safe_name

            all_documents.extend(documents)

        if not all_documents:
            raise ValueError("No readable PDF documents found.")

        # Split all PDF documents
        docs = SPLITTER().split(all_documents)

        if not docs:
            raise ValueError("No text could be extracted from PDFs.")

        # Create combined vector database
        vector_store = VECTOR().create_vectorstore(
            docs,
            embedding
        )

        # Create retriever
        retriever = RETRIEVER(vector_store).get_retriever()

        # Build RAG chain
        new_rag = RAG_CHAIN(retriever, prompt, llm)
        new_rag.build()

        rag = new_rag
        uploaded_files = current_files

        message = (
            f"Successfully processed {len(current_files)} PDF(s). "
            "You can now ask questions!"
        )

    except Exception as e:

        print("UPLOAD ERROR:", repr(e))

        message = f"Upload failed: {str(e)}"

    finally:

        for file in files:
            file.file.close()

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "message": message,
            "answer": "",
            "question": "",
            "uploaded_files": uploaded_files
        }
    )


# -------------------------------
# ASK QUESTIONS
# -------------------------------

@fast_app.post("/ask", response_class=HTMLResponse)
def ask(
    request: Request,
    question: str = Form(...)
):

    global rag

    if rag is None:

        message = "Please upload PDF documents first."
        answer = ""

    else:

        try:

            answer = rag.ask(question)
            message = ""

        except Exception as e:

            print("ASK ERROR:", repr(e))

            answer = ""
            message = f"Question failed: {str(e)}"

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "message": message,
            "answer": answer,
            "question": question,
            "uploaded_files": uploaded_files
        }
    )


# -------------------------------
# RUN APPLICATION
# -------------------------------

if __name__ == "__main__":

    uvicorn.run(
        app=fast_app,
        host="127.0.0.1",
        port=8000
    )