from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "documents.db"
DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_PASSWORD = "admin123"


def get_connection() -> sqlite3.Connection:
    DATA_DIR.mkdir(exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def ensure_column(connection: sqlite3.Connection, table_name: str, column_name: str, column_type: str) -> None:
    existing_columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()}
    if column_name not in existing_columns:
        connection.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")


def ensure_documents_schema(connection: sqlite3.Connection) -> None:
    ensure_column(connection, "documents", "label", "TEXT NOT NULL DEFAULT 'unlabeled'")
    ensure_column(connection, "documents", "source", "TEXT NOT NULL DEFAULT 'manual'")
    ensure_column(connection, "documents", "filename", "TEXT")
    ensure_column(connection, "documents", "mime_type", "TEXT")
    ensure_column(connection, "documents", "file_path", "TEXT")


def recreate_documents_search_index(connection: sqlite3.Connection) -> None:
    connection.execute("DROP TRIGGER IF EXISTS documents_ai")
    connection.execute("DROP TRIGGER IF EXISTS documents_ad")
    connection.execute("DROP TRIGGER IF EXISTS documents_au")
    connection.execute("DROP TABLE IF EXISTS documents_fts")

    connection.execute(
        """
        CREATE VIRTUAL TABLE documents_fts
        USING fts5(title, content, label, source, filename, content='documents', content_rowid='id')
        """
    )
    connection.execute(
        """
        CREATE TRIGGER documents_ai AFTER INSERT ON documents BEGIN
            INSERT INTO documents_fts(rowid, title, content, label, source, filename)
            VALUES (new.id, new.title, new.content, new.label, new.source, COALESCE(new.filename, ''));
        END;
        """
    )
    connection.execute(
        """
        CREATE TRIGGER documents_ad AFTER DELETE ON documents BEGIN
            INSERT INTO documents_fts(documents_fts, rowid, title, content, label, source, filename)
            VALUES ('delete', old.id, old.title, old.content, old.label, old.source, COALESCE(old.filename, ''));
        END;
        """
    )
    connection.execute(
        """
        CREATE TRIGGER documents_au AFTER UPDATE ON documents BEGIN
            INSERT INTO documents_fts(documents_fts, rowid, title, content, label, source, filename)
            VALUES ('delete', old.id, old.title, old.content, old.label, old.source, COALESCE(old.filename, ''));
            INSERT INTO documents_fts(rowid, title, content, label, source, filename)
            VALUES (new.id, new.title, new.content, new.label, new.source, COALESCE(new.filename, ''));
        END;
        """
    )

    connection.execute(
        """
        INSERT INTO documents_fts(documents_fts)
        VALUES ('rebuild')
        """
    )


def initialize_database() -> None:
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                label TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'manual',
                filename TEXT,
                mime_type TEXT,
                file_path TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        ensure_documents_schema(connection)
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'admin',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        recreate_documents_search_index(connection)
        connection.commit()
    ensure_default_admin()


def ensure_default_admin() -> None:
    with get_connection() as connection:
        existing = connection.execute(
            "SELECT id FROM users WHERE username = ?",
            (DEFAULT_ADMIN_USERNAME,),
        ).fetchone()
        if existing is not None:
            return
        connection.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'admin')",
            (DEFAULT_ADMIN_USERNAME, generate_password_hash(DEFAULT_ADMIN_PASSWORD)),
        )
        connection.commit()


def register_user(username: str, password: str) -> dict[str, Any] | None:
    """Register a new user. Returns user dict if successful, None if username already exists."""
    username_clean = str(username).strip().lower()
    password_clean = str(password).strip()
    
    if len(username_clean) < 3:
        return None
    if len(password_clean) < 6:
        return None
    
    with get_connection() as connection:
        existing = connection.execute(
            "SELECT id FROM users WHERE username = ?",
            (username_clean,),
        ).fetchone()
        if existing is not None:
            return None
        
        cursor = connection.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'user')",
            (username_clean, generate_password_hash(password_clean)),
        )
        connection.commit()
        
        row = connection.execute(
            "SELECT id, username, role, created_at FROM users WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
    
    return dict(row) if row is not None else None


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, username, password_hash, role, created_at FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    if row is None or not check_password_hash(row["password_hash"], password):
        return None
    user = dict(row)
    user.pop("password_hash", None)
    return user


def fetch_user_by_username(username: str) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, username, role, created_at FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    return dict(row) if row is not None else None


def fetch_dashboard_stats() -> dict[str, Any]:
    with get_connection() as connection:
        document_total = connection.execute("SELECT COUNT(*) AS total FROM documents").fetchone()["total"]
        source_counts = connection.execute(
            "SELECT source, COUNT(*) AS count FROM documents GROUP BY source ORDER BY count DESC, source ASC"
        ).fetchall()
        label_counts = connection.execute(
            "SELECT label, COUNT(*) AS count FROM documents GROUP BY label ORDER BY count DESC, label ASC"
        ).fetchall()
        latest_document = connection.execute(
            "SELECT id, title, label, source, filename, created_at FROM documents ORDER BY created_at DESC, id DESC LIMIT 1"
        ).fetchone()

    return {
        "document_total": document_total,
        "source_counts": [dict(row) for row in source_counts],
        "label_counts": [dict(row) for row in label_counts],
        "latest_document": dict(latest_document) if latest_document else None,
    }


def fetch_documents(limit: int | None = None) -> list[dict[str, Any]]:
    with get_connection() as connection:
        query = "SELECT id, title, content, label, source, filename, mime_type, file_path, created_at FROM documents ORDER BY created_at DESC, id DESC"
        if limit is not None:
            query += " LIMIT ?"
            rows = connection.execute(query, (limit,)).fetchall()
        else:
            rows = connection.execute(query).fetchall()
    return [dict(row) for row in rows]


def save_document(
    title: str,
    content: str,
    label: str,
    *,
    source: str = "manual",
    filename: str | None = None,
    mime_type: str | None = None,
    file_path: str | None = None,
) -> dict[str, Any]:
    with get_connection() as connection:
        cursor = connection.execute(
            "INSERT INTO documents (title, content, label, source, filename, mime_type, file_path) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (title, content, label, source, filename, mime_type, file_path),
        )
        connection.commit()
        row = connection.execute(
            "SELECT id, title, content, label, source, filename, mime_type, file_path, created_at FROM documents WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
    return dict(row)


def search_documents(query: str, limit: int = 20) -> list[dict[str, Any]]:
    clean_query = query.strip()
    if not clean_query:
        return []

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT documents.id, documents.title, documents.content, documents.label, documents.source,
                   documents.filename, documents.mime_type, documents.file_path, documents.created_at,
                   bm25(documents_fts) AS rank
            FROM documents_fts
            JOIN documents ON documents.id = documents_fts.rowid
            WHERE documents_fts MATCH ?
            ORDER BY rank, documents.created_at DESC, documents.id DESC
            LIMIT ?
            """,
            (clean_query, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def replace_document_content(document_id: int, content: str, *, source: str = "manual") -> None:
    with get_connection() as connection:
        connection.execute(
            "UPDATE documents SET content = ?, source = ? WHERE id = ?",
            (content, source, document_id),
        )
        connection.commit()


def update_document_label(document_id: int, label: str) -> None:
    with get_connection() as connection:
        connection.execute(
            "UPDATE documents SET label = ? WHERE id = ?",
            (label, document_id),
        )
        connection.commit()
