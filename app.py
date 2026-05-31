from __future__ import annotations

import mimetypes
import os
from functools import wraps
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.utils import secure_filename

from classifier import classify_text, load_model, train_model
from database import (
    authenticate_user,
    fetch_dashboard_stats,
    fetch_documents,
    initialize_database,
    save_document,
    search_documents,
    update_document_label,
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "document-intelligence-dev-key")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
app.config["UPLOAD_DIR"] = UPLOAD_DIR

initialize_database()
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


def current_user() -> dict[str, Any] | None:
    return session.get("user")


def json_error(message: str, status_code: int = 400):
    return jsonify({"success": False, "message": message}), status_code


def normalize_label(label: str | None) -> str:
    clean = (label or "").strip()
    return clean if clean else "unlabeled"


def sanitize_title(filename: str, fallback: str = "Uploaded document") -> str:
    stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    return stem.title() if stem else fallback


def read_text_file(file_path: Path) -> str:
    raw = file_path.read_bytes()
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def extract_text_from_upload(file_storage) -> tuple[str, dict[str, str]]:
    filename = secure_filename(file_storage.filename or "uploaded-file")
    extension = Path(filename).suffix.lower()
    mime_type = file_storage.mimetype or mimetypes.guess_type(filename)[0] or "application/octet-stream"
    saved_path = UPLOAD_DIR / filename
    file_storage.save(saved_path)

    content = ""
    if extension in {".txt", ".md", ".csv", ".json", ".log"}:
        content = read_text_file(saved_path)
    elif extension == ".pdf":
        try:
            import pdfplumber

            with pdfplumber.open(saved_path) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
            content = "\n".join(page for page in pages if page.strip())
        except Exception:
            content = ""
    elif extension in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        try:
            from PIL import Image
            import pytesseract

            image = Image.open(saved_path)
            content = pytesseract.image_to_string(image)
        except Exception:
            content = ""
    elif extension == ".docx":
        try:
            from docx import Document

            document = Document(saved_path)
            content = "\n".join(paragraph.text for paragraph in document.paragraphs)
        except Exception:
            content = ""
    else:
        content = read_text_file(saved_path)

    metadata = {
        "filename": filename,
        "mime_type": mime_type,
        "file_path": str(saved_path),
    }
    return content.strip(), metadata


def dashboard_context(query: str | None = None) -> dict[str, Any]:
    stats = fetch_dashboard_stats()
    recent_documents = fetch_documents(limit=12)
    search_results = search_documents(query) if query else []
    document_total = int(stats.get("document_total", 0))
    unlabeled_count = sum(1 for document in fetch_documents() if str(document.get("label", "")).strip().lower() == "unlabeled")

    return {
        "documents": recent_documents,
        "search_results": search_results,
        "document_count": document_total,
        "unlabeled_count": unlabeled_count,
        "label_counts": stats.get("label_counts", []),
        "source_counts": stats.get("source_counts", []),
        "latest_document": stats.get("latest_document"),
        "model_ready": load_model() is not None,
        "total_documents": document_total,
    }


@app.get("/login")
def login():
    return render_template("login.html", app_name="Document Intelligence Platform")


@app.post("/login")
def login_post():
    username = str(request.form.get("username", "")).strip()
    password = str(request.form.get("password", "")).strip()

    user = authenticate_user(username, password)
    if user is None:
        return render_template("login.html", app_name="Document Intelligence Platform", error="Invalid username or password.")

    session["user"] = {"id": user["id"], "username": user["username"], "role": user["role"]}
    return redirect(url_for("index"))


@app.get("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


@app.get("/")
@login_required
def index():
    query = request.args.get("q", "").strip() or None
    context = dashboard_context(query)
    context.update(
        {
            "app_name": "Document Intelligence Platform",
            "query": query or "",
            "user": current_user(),
        }
    )
    return render_template("index.html", **context)


@app.get("/api/state")
@login_required
def api_state():
    query = request.args.get("q", "").strip() or None
    return jsonify({"success": True, **dashboard_context(query), "user": current_user()})


@app.get("/api/search")
@login_required
def api_search():
    query = request.args.get("q", "").strip()
    if not query:
        return json_error("Provide a search query.")
    return jsonify({"success": True, "query": query, "results": search_documents(query)})


@app.post("/api/documents")
@login_required
def api_documents():
    payload = request.get_json(silent=True) or request.form
    title = str(payload.get("title", "")).strip()
    content = str(payload.get("content", "")).strip()
    label = normalize_label(payload.get("label"))

    if not content:
        return json_error("Document content is required.")

    document = save_document(title or "Untitled document", content, label)
    return jsonify({"success": True, "document": document, "state": dashboard_context()}), 201


@app.post("/api/upload")
@login_required
def api_upload():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return json_error("Choose a file to upload.")

    content, metadata = extract_text_from_upload(upload)
    if not content:
        return json_error("No text could be extracted from that file. Try OCR-ready images or readable PDFs.")

    label = normalize_label(request.form.get("label"))
    title = str(request.form.get("title", "")).strip() or sanitize_title(metadata["filename"])
    document = save_document(
        title,
        content,
        label,
        source="upload",
        filename=metadata["filename"],
        mime_type=metadata["mime_type"],
        file_path=metadata["file_path"],
    )
    return jsonify({"success": True, "document": document, "state": dashboard_context()}), 201


@app.post("/api/train")
@login_required
def api_train():
    documents = [document for document in fetch_documents() if str(document.get("label", "")).strip().lower() != "unlabeled"]
    if len(documents) < 2:
        return json_error("Add at least two labeled documents before training.")

    try:
        training_result = train_model(documents)
    except ValueError as exc:
        return json_error(str(exc))

    return jsonify({"success": True, "message": "Model trained successfully.", "training": training_result, "state": dashboard_context()})


@app.post("/api/classify")
@login_required
def api_classify():
    payload = request.get_json(silent=True) or request.form
    text = str(payload.get("text", "")).strip()
    upload = request.files.get("file")

    if not text and upload is not None and upload.filename:
        extracted_text, _ = extract_text_from_upload(upload)
        text = extracted_text

    if not text:
        return json_error("Text to classify is required.")

    try:
        classification = classify_text(text)
    except (RuntimeError, ValueError) as exc:
        return json_error(str(exc), 400)

    return jsonify({"success": True, "classification": classification})


@app.post("/api/documents/<int:document_id>/relabel")
@login_required
def api_relabel(document_id: int):
    payload = request.get_json(silent=True) or request.form
    label = normalize_label(payload.get("label"))

    documents = fetch_documents()
    document = next((item for item in documents if int(item["id"]) == document_id), None)
    if document is None:
        return json_error("Document not found.", 404)

    update_document_label(document_id, label)

    return jsonify({"success": True, "message": "Document relabeled.", "state": dashboard_context()})


@app.errorhandler(413)
def file_too_large(_error):
    return json_error("The uploaded file is too large.", 413)


if __name__ == "__main__":
    app.run(debug=True)