"""SQLite persistence layer (WAL mode) for projects, shots, characters, assets, jobs, audio, exports."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from backend.app.config import DB_PATH

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    aspect_ratio TEXT DEFAULT '16:9',
    target_fps INTEGER DEFAULT 24,
    style_prompt TEXT DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS characters (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    appearance_prompt TEXT DEFAULT '',
    outfit_prompt TEXT DEFAULT '',
    style_prompt TEXT DEFAULT '',
    primary_asset_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS character_refs (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL,
    label TEXT DEFAULT 'reference',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS scenes (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    description TEXT DEFAULT '',
    order_index INTEGER DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS shots (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    scene_id TEXT NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    prompt TEXT DEFAULT '',
    motion_prompt TEXT DEFAULT '',
    negative_prompt TEXT DEFAULT '',
    camera_control TEXT DEFAULT '',
    duration_s REAL DEFAULT 2.0,
    order_index INTEGER DEFAULT 0,
    character_ids_json TEXT DEFAULT '[]',
    style_ref_asset_id TEXT,
    keyframe_asset_id TEXT,
    last_frame_asset_id TEXT,
    video_asset_id TEXT,
    status TEXT DEFAULT 'draft',
    params_json TEXT DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
    kind TEXT NOT NULL,
    filename TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    width INTEGER DEFAULT 0,
    height INTEGER DEFAULT 0,
    duration_s REAL DEFAULT 0.0,
    fps REAL DEFAULT 0.0,
    num_frames INTEGER DEFAULT 0,
    size_bytes INTEGER DEFAULT 0,
    model_id TEXT DEFAULT '',
    prompt TEXT DEFAULT '',
    negative_prompt TEXT DEFAULT '',
    seed INTEGER,
    preset TEXT DEFAULT '',
    tags_json TEXT DEFAULT '[]',
    params_json TEXT DEFAULT '{}',
    metrics_json TEXT DEFAULT '{}',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
    job_type TEXT NOT NULL,
    model_id TEXT DEFAULT '',
    priority INTEGER DEFAULT 5,
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL DEFAULT 0.0,
    current_step INTEGER DEFAULT 0,
    total_steps INTEGER DEFAULT 0,
    stage TEXT DEFAULT 'queued',
    payload_json TEXT NOT NULL,
    result_json TEXT DEFAULT '{}',
    error TEXT DEFAULT '',
    retry_count INTEGER DEFAULT 0,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL
);

CREATE TABLE IF NOT EXISTS audio_tracks (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    duration_s REAL DEFAULT 0.0,
    sample_rate INTEGER DEFAULT 0,
    bpm REAL DEFAULT 0.0,
    beats_json TEXT DEFAULT '[]',
    transitions_json TEXT DEFAULT '[]',
    waveform_json TEXT DEFAULT '[]',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS timeline_clips (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    shot_id TEXT REFERENCES shots(id) ON DELETE SET NULL,
    asset_id TEXT NOT NULL,
    track_index INTEGER DEFAULT 0,
    start_s REAL NOT NULL,
    duration_s REAL NOT NULL,
    trim_start_s REAL DEFAULT 0.0,
    label TEXT DEFAULT '',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS exports (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
    audio_track_id TEXT,
    rel_path TEXT DEFAULT '',
    settings_json TEXT DEFAULT '{}',
    status TEXT DEFAULT 'queued',
    size_bytes INTEGER DEFAULT 0,
    duration_s REAL DEFAULT 0.0,
    error TEXT DEFAULT '',
    created_at REAL NOT NULL,
    finished_at REAL
);

CREATE TABLE IF NOT EXISTS lyrics_sections (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    audio_track_id TEXT,
    title TEXT NOT NULL,
    lyrics_text TEXT DEFAULT '',
    start_s REAL DEFAULT 0.0,
    end_s REAL DEFAULT 4.0,
    order_index INTEGER DEFAULT 0,
    scene_id TEXT,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_priority ON jobs(status, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_assets_kind_created ON assets(kind, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_shots_scene_order ON shots(scene_id, order_index ASC);
"""


def new_id(prefix: str = "") -> str:
    uid = uuid.uuid4().hex[:12]
    return f"{prefix}_{uid}" if prefix else uid


def _decode_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    for k in list(d.keys()):
        if k.endswith("_json") and isinstance(d[k], str):
            base = k[:-5]
            try:
                d[base] = json.loads(d[k])
            except Exception:
                d[base] = {} if k in ("params_json", "metrics_json", "payload_json", "result_json", "settings_json") else []
            del d[k]
    return d


class Database:
    def __init__(self, path: Path = DB_PATH) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._conn = self._open_connection()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
            self._migrate()
            self._ensure_default_project()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def reopen(self) -> None:
        """Reopen the SQLite connection if it was closed on a previous lifespan shutdown."""
        with self._lock:
            if self._closed:
                self._conn = self._open_connection()
                self._closed = False

    def _migrate(self) -> None:
        """Apply idempotent schema migrations for existing SQLite databases."""
        project_cols = {
            row["name"] for row in self._conn.execute("PRAGMA table_info(projects)").fetchall()
        }
        if "style_preset" not in project_cols:
            self._conn.execute("ALTER TABLE projects ADD COLUMN style_preset TEXT DEFAULT 'none'")

        shot_cols = {
            row["name"] for row in self._conn.execute("PRAGMA table_info(shots)").fetchall()
        }
        shot_migrations = (
            ("mid_frame_asset_id", "TEXT"),
            ("start_s", "REAL DEFAULT 0.0"),
            ("lyric_line", "TEXT DEFAULT ''"),
            ("lora_path", "TEXT DEFAULT ''"),
            ("lora_scale", "REAL DEFAULT 0.8"),
        )
        for col_name, col_def in shot_migrations:
            if col_name not in shot_cols:
                self._conn.execute(f"ALTER TABLE shots ADD COLUMN {col_name} {col_def}")

        self._conn.commit()

    def _ensure_default_project(self) -> None:
        cur = self._conn.execute("SELECT COUNT(*) FROM projects")
        if cur.fetchone()[0] == 0:
            now = time.time()
            pid = "proj_default"
            self._conn.execute(
                "INSERT INTO projects (id, name, description, aspect_ratio, target_fps, style_prompt, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    pid,
                    "Default Studio Project",
                    "Local AI filmmaking workspace",
                    "16:9",
                    24,
                    "cinematic 35mm film grain, moody volumetric lighting, rich color grading",
                    now,
                    now,
                ),
            )
            self._conn.execute(
                "INSERT INTO scenes (id, project_id, title, description, order_index, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                ("scene_default", pid, "Scene 1 — Opening", "Opening sequence", 0, now),
            )
            self._conn.commit()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return _decode_row(cur.fetchone())

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return [_decode_row(r) for r in cur.fetchall() if r is not None]

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self.tx() as conn:
            cur = conn.execute(sql, params)
            return cur.rowcount

    def recover_interrupted_jobs(self) -> int:
        """Mark any jobs left in 'running' state after a crash as 'interrupted'."""
        return self.execute(
            "UPDATE jobs SET status='interrupted', stage='interrupted_by_restart', "
            "error='Server restarted while job was running. Click Retry to resume.', finished_at=? "
            "WHERE status='running'",
            (time.time(),),
        )

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True
