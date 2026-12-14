"""DriftLedger's HTTP API and SQLite storage."""

import json
import os
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from itertools import pairwise
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat, StringConstraints, field_validator

from metrics import histogram, js_distance

Key = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]


class Baseline(BaseModel):
    edges: list[FiniteFloat] = Field(min_length=1, max_length=64)
    values: list[FiniteFloat] = Field(min_length=20, max_length=10000)
    threshold: FiniteFloat = Field(default=0.2, gt=0, le=1)
    min_window: int = Field(default=20, ge=2, le=10000)

    @field_validator("edges")
    @classmethod
    def increasing(cls, edges: list[float]) -> list[float]:
        if any(a >= b for a, b in pairwise(edges)):
            raise ValueError("edges must be strictly increasing")
        return edges


class Window(BaseModel):
    values: list[FiniteFloat] = Field(min_length=1, max_length=10000)


@contextmanager
def connect(path: Path):
    database = sqlite3.connect(path, timeout=5)
    try:
        database.row_factory = sqlite3.Row
        database.execute("PRAGMA foreign_keys=ON")
        with database:
            yield database
    finally:
        database.close()


def create_app(path: str | Path | None = None) -> FastAPI:
    db_path = Path(path if path is not None else os.environ.get("DRIFT_DB", "drift.db"))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        with connect(db_path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS baselines (
                    feature TEXT PRIMARY KEY, edges TEXT NOT NULL, counts TEXT NOT NULL,
                    threshold REAL NOT NULL, min_window INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS windows (
                    feature TEXT NOT NULL REFERENCES baselines(feature),
                    window_id TEXT NOT NULL, counts TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (feature, window_id)
                );
            """)
        yield

    api = FastAPI(title="DriftLedger", lifespan=lifespan, version="0.1.0")

    def baseline_for(db: sqlite3.Connection, feature: str) -> sqlite3.Row:
        row = db.execute(
            "SELECT * FROM baselines WHERE feature=?", (feature,)
        ).fetchone()
        if row is None:
            raise HTTPException(404, "baseline not found")
        return row

    @api.post("/features/{feature}/baseline", status_code=201)
    def set_baseline(feature: Key, body: Baseline):
        counts = histogram(body.edges, body.values)
        try:
            with connect(db_path) as db:
                db.execute(
                    "INSERT INTO baselines VALUES (?, ?, ?, ?, ?)",
                    (
                        feature,
                        json.dumps(body.edges),
                        json.dumps(counts),
                        body.threshold,
                        body.min_window,
                    ),
                )
        except sqlite3.IntegrityError as error:
            raise HTTPException(
                409, "baseline already exists; use a new feature key to rebaseline"
            ) from error
        return {
            "feature": feature,
            "baseline_samples": len(body.values),
            "counts": counts,
        }

    @api.post("/features/{feature}/windows/{window_id}", status_code=201)
    def record_window(feature: Key, window_id: Key, body: Window):
        try:
            with connect(db_path) as db:
                reference = baseline_for(db, feature)
                counts = histogram(json.loads(reference["edges"]), body.values)
                db.execute(
                    "INSERT INTO windows (feature, window_id, counts) VALUES (?, ?, ?)",
                    (feature, window_id, json.dumps(counts)),
                )
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "window already exists") from error
        return {
            "feature": feature,
            "window_id": window_id,
            "window_samples": len(body.values),
        }

    @api.delete("/features/{feature}", status_code=204)
    def delete_feature(feature: Key):
        """Remove a feature, its baseline and every window recorded for it.

        The baseline endpoint refuses to overwrite an existing key, so without
        this the only way to rebaseline a feature is to invent a new name.
        """
        with connect(db_path) as db:
            baseline_for(db, feature)
            db.execute("DELETE FROM windows WHERE feature=?", (feature,))
            db.execute("DELETE FROM baselines WHERE feature=?", (feature,))

    @api.get("/features/{feature}/windows/{window_id}")
    def report(feature: Key, window_id: Key):
        with connect(db_path) as db:
            reference = baseline_for(db, feature)
            row = db.execute(
                "SELECT counts, created_at FROM windows WHERE feature=? AND window_id=?",
                (feature, window_id),
            ).fetchone()
        if row is None:
            raise HTTPException(404, "window not found")
        baseline_counts, window_counts = (
            json.loads(reference["counts"]),
            json.loads(row["counts"]),
        )
        samples = sum(window_counts)
        threshold = reference["threshold"]
        score = (
            None
            if samples < reference["min_window"]
            else js_distance(baseline_counts, window_counts)
        )
        status = (
            "insufficient_data"
            if score is None
            else ("drift" if score >= threshold else "stable")
        )
        return {
            "feature": feature,
            "window_id": window_id,
            "created_at_utc": row["created_at"],
            "edges": json.loads(reference["edges"]),
            "baseline_counts": baseline_counts,
            "window_counts": window_counts,
            "baseline_samples": sum(baseline_counts),
            "window_samples": samples,
            "min_window": reference["min_window"],
            "threshold": threshold,
            "distance": score,
            "status": status,
        }

    return api


app = create_app()
