"""Canonical unified research project/task store with migration and evidence gates.

This module replaces two disconnected project namespaces with one persistent
typed research execution architecture.  Legacy tables are preserved as
read-only source records and migrated idempotently into ``unified_*`` tables.
Existing APIs remain available as compatibility adapters.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sqlite3
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from phy_unified_tasks import (
    EVIDENCE_CLASSES, INDEPENDENT_OBSERVATION_CLASSES, SPECS, TASK_STATUSES,
    TaskValidationError, evaluate_task_completion, evidence_gate,
    evidence_is_independent_experimental, get_spec, normalise_evidence_class,
    validate_task_input,
)

SCHEMA_VERSION = "001_unified_research_core"
MIGRATION_VERSION = "002_legacy_project_task_migration"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _raw(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _sha256(value: Any) -> str:
    payload = value if isinstance(value, (bytes, bytearray)) else str(value).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonical_hash(value: Any) -> str:
    return _sha256(_raw(value))


class UnifiedStoreError(RuntimeError):
    pass


class TaskNotFound(UnifiedStoreError):
    pass


class ProjectNotFound(UnifiedStoreError):
    pass


class DependencyError(UnifiedStoreError):
    pass


class ResourceLimitError(UnifiedStoreError):
    pass


class CancelledTask(UnifiedStoreError):
    pass


class UnifiedStore:
    """SQLite-backed canonical store for projects, typed tasks, evidence and reproducibility."""

    def __init__(self, path_or_repository="phy_research.sqlite3"):
        if hasattr(path_or_repository, "connect") and hasattr(path_or_repository, "path"):
            self.repository = path_or_repository
            self.path = path_or_repository.path
        else:
            from phy_research import ResearchRepository
            self.path = ":memory:" if str(path_or_repository) == ":memory:" else str(
                Path(path_or_repository).expanduser())
            self.repository = ResearchRepository(self.path)
        self._ensure_schema()

    @classmethod
    def from_path(cls, path="phy_research.sqlite3"):
        return cls(path)

    @contextmanager
    def connect(self):
        # Reuse the shared-memory aware connection implementation of the
        # existing repository so every subsystem sees the same database.
        with self.repository.connect() as db:
            yield db

    # ------------------------------------------------------------------
    # Schema and migration bookkeeping
    # ------------------------------------------------------------------

    def _ensure_schema(self):
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS unified_projects (
                    project_id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    field TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    analysis_json TEXT NOT NULL DEFAULT '{}',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    memory_json TEXT NOT NULL DEFAULT '{}',
                    conclusion_json TEXT NOT NULL DEFAULT '{}',
                    report_json TEXT NOT NULL DEFAULT '{}',
                    progress_json TEXT NOT NULL DEFAULT '{}',
                    source_namespace TEXT NOT NULL DEFAULT 'unified',
                    legacy_ids_json TEXT NOT NULL DEFAULT '[]',
                    duplicate_of TEXT,
                    legacy_payload_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS unified_tasks (
                    task_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES unified_projects(project_id) ON DELETE CASCADE,
                    task_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    question TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT 'required',
                    status TEXT NOT NULL DEFAULT 'queued',
                    priority REAL NOT NULL DEFAULT 0.5,
                    priority_explanation_json TEXT NOT NULL DEFAULT '{}',
                    dedupe_key TEXT NOT NULL,
                    ordinal INTEGER NOT NULL DEFAULT 1,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 2,
                    timeout_seconds REAL NOT NULL DEFAULT 120,
                    parameters_json TEXT NOT NULL DEFAULT '{}',
                    input_json TEXT NOT NULL DEFAULT '{}',
                    output_json TEXT NOT NULL DEFAULT '{}',
                    completion_json TEXT NOT NULL DEFAULT '{}',
                    provenance_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT,
                    failure_class TEXT,
                    lease_owner TEXT,
                    lease_expires_at TEXT,
                    heartbeat_at TEXT,
                    cancellation_requested INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    UNIQUE (project_id, dedupe_key)
                );
                CREATE TABLE IF NOT EXISTS unified_task_dependencies (
                    task_id TEXT NOT NULL REFERENCES unified_tasks(task_id) ON DELETE CASCADE,
                    depends_on_task_id TEXT NOT NULL REFERENCES unified_tasks(task_id) ON DELETE CASCADE,
                    PRIMARY KEY (task_id, depends_on_task_id)
                );
                CREATE TABLE IF NOT EXISTS unified_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL REFERENCES unified_projects(project_id) ON DELETE CASCADE,
                    task_id TEXT,
                    at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    detail_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS unified_evidence (
                    evidence_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES unified_projects(project_id) ON DELETE CASCADE,
                    task_id TEXT,
                    identity_key TEXT NOT NULL,
                    evidence_class TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    stale INTEGER NOT NULL DEFAULT 0,
                    stale_reason TEXT,
                    UNIQUE (project_id, identity_key)
                );
                CREATE TABLE IF NOT EXISTS unified_reproducibility (
                    record_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES unified_projects(project_id) ON DELETE CASCADE,
                    task_id TEXT,
                    input_hash TEXT NOT NULL,
                    output_hash TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS unified_checkpoints (
                    task_id TEXT NOT NULL REFERENCES unified_tasks(task_id) ON DELETE CASCADE,
                    project_id TEXT NOT NULL REFERENCES unified_projects(project_id) ON DELETE CASCADE,
                    checkpoint_key TEXT NOT NULL,
                    checkpoint_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (task_id, checkpoint_key)
                );
                CREATE TABLE IF NOT EXISTS unified_memory (
                    memory_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES unified_projects(project_id) ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (project_id, kind, key)
                );
                CREATE TABLE IF NOT EXISTS unified_conclusions (
                    conclusion_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES unified_projects(project_id) ON DELETE CASCADE,
                    task_id TEXT,
                    claim TEXT NOT NULL,
                    scientific_status TEXT NOT NULL,
                    depends_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    stale INTEGER NOT NULL DEFAULT 0,
                    stale_reason TEXT
                );
                CREATE TABLE IF NOT EXISTS unified_fingerprints (
                    project_id TEXT NOT NULL REFERENCES unified_projects(project_id) ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, kind, key)
                );
                CREATE TABLE IF NOT EXISTS legacy_id_map (
                    source_namespace TEXT NOT NULL,
                    legacy_kind TEXT NOT NULL,
                    legacy_id TEXT NOT NULL,
                    canonical_kind TEXT NOT NULL,
                    canonical_id TEXT NOT NULL,
                    migrated_at TEXT NOT NULL,
                    PRIMARY KEY (source_namespace, legacy_kind, legacy_id)
                );
                CREATE TABLE IF NOT EXISTS migration_runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    status TEXT NOT NULL,
                    backup_path TEXT,
                    report_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS migration_items (
                    run_id TEXT NOT NULL REFERENCES migration_runs(run_id) ON DELETE CASCADE,
                    source_namespace TEXT NOT NULL,
                    legacy_kind TEXT NOT NULL,
                    legacy_id TEXT NOT NULL,
                    canonical_id TEXT,
                    status TEXT NOT NULL,
                    issue_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (run_id, source_namespace, legacy_kind, legacy_id)
                );
                CREATE INDEX IF NOT EXISTS idx_unified_tasks_project_status
                    ON unified_tasks(project_id, status, ordinal);
                CREATE INDEX IF NOT EXISTS idx_unified_events_project
                    ON unified_events(project_id, event_id);
                CREATE INDEX IF NOT EXISTS idx_unified_evidence_project
                    ON unified_evidence(project_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_unified_memory_kind
                    ON unified_memory(kind, key);
                CREATE INDEX IF NOT EXISTS idx_unified_conclusions_project
                    ON unified_conclusions(project_id, stale);
            """)
            db.execute(
                "INSERT OR IGNORE INTO schema_migrations(version,description,applied_at) VALUES (?,?,?)",
                (SCHEMA_VERSION, "Canonical unified research project/task/evidence schema", _utc_now()),
            )

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def _event(self, db, project_id, task_id, kind, detail=None):
        db.execute(
            "INSERT INTO unified_events(project_id,task_id,at,kind,detail_json) VALUES (?,?,?,?,?)",
            (project_id, task_id, _utc_now(), kind, _raw(detail or {})),
        )

    def events(self, project_id, limit=300):
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM unified_events WHERE project_id=? ORDER BY event_id DESC LIMIT ?",
                (project_id, int(limit)),
            ).fetchall()
        result = []
        for row in reversed(rows):
            item = dict(row)
            item["detail"] = json.loads(item.pop("detail_json") or "{}")
            result.append(item)
        return result

    # ------------------------------------------------------------------
    # Migration from both legacy namespaces
    # ------------------------------------------------------------------

    @staticmethod
    def _tables(db):
        return {row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}

    def _legacy_rows(self, db, table, order="rowid"):
        if table not in self._tables(db):
            return []
        return [dict(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY {order}")]

    def _map_id(self, db, source_ns, kind, legacy_id, canonical_kind, existing_ids):
        row = db.execute(
            "SELECT canonical_id FROM legacy_id_map WHERE source_namespace=? AND legacy_kind=? AND legacy_id=?",
            (source_ns, kind, str(legacy_id)),
        ).fetchone()
        if row is not None:
            return row["canonical_id"], False
        candidate = str(legacy_id)
        if candidate in existing_ids:
            candidate = f"u_{canonical_kind}_{hashlib.sha256((source_ns + ':' + kind + ':' + str(legacy_id)).encode()).hexdigest()[:12]}"
        existing_ids.add(candidate)
        return candidate, True

    def migrate_legacy(self, *, backup=True, dry_run=False, namespace=None):
        """Migrate both legacy project namespaces into canonical unified tables.

        The operation is idempotent, records stable ID mappings, preserves all
        legacy rows, detects cross-namespace duplicates without merging them,
        and resumes safely after an interrupted run.  A file backup is made
        before work starts when any legacy records remain unmigrated.
        """
        now = _utc_now()
        backup_path = None
        with self.connect() as db:
            tables = self._tables(db)
            has_research = "research_projects" in tables or "research_tasks" in tables
            has_workflow = "workflow_projects" in tables or "workflow_tasks" in tables
            if not has_research and not has_workflow:
                return {"status": "no_legacy_tables", "migrated_projects": 0,
                        "migrated_tasks": 0, "issues": [], "backup_path": None,
                        "ambiguities": []}
            # Start or resume a migration run. Previous in-progress runs are
            # marked interrupted but their completed mapping rows remain valid.
            interrupted = db.execute(
                "SELECT run_id FROM migration_runs WHERE status='in_progress'"
            ).fetchall()
            for old_run in interrupted:
                db.execute(
                    "UPDATE migration_runs SET status='interrupted', finished_at=? WHERE run_id=?",
                    (now, old_run["run_id"]),
                )
            run_id = "mig_" + uuid.uuid4().hex[:16]
            db.execute(
                "INSERT INTO migration_runs(run_id,started_at,status,report_json) VALUES (?,?,?,?)",
                (run_id, now, "in_progress", "{}"),
            )
            # Determine whether there is real remaining work before backup.
            existing_pairs = {
                (r["source_namespace"], r["legacy_kind"], r["legacy_id"])
                for r in db.execute("SELECT source_namespace,legacy_kind,legacy_id FROM legacy_id_map")
            }
            pending = []
            for ns, project_table in (("research", "research_projects"), ("workflow", "workflow_projects")):
                if namespace and ns != namespace:
                    continue
                for row in self._legacy_rows(db, project_table):
                    if (ns, "project", str(row.get("project_id"))) not in existing_pairs:
                        pending.append((ns, "project", row.get("project_id")))
                task_table = "research_tasks" if ns == "research" else "workflow_tasks"
                for row in self._legacy_rows(db, task_table):
                    if (ns, "task", str(row.get("task_id"))) not in existing_pairs:
                        pending.append((ns, "task", row.get("task_id")))
            if not pending:
                db.execute(
                    "UPDATE migration_runs SET status='already_migrated',finished_at=?,report_json=? WHERE run_id=?",
                    (now, _raw({"migrated_projects": 0, "migrated_tasks": 0, "issues": [],
                                "note": "All legacy records already have stable canonical mappings."}), run_id),
                )
                return {"status": "already_migrated", "run_id": run_id, "migrated_projects": 0,
                        "migrated_tasks": 0, "issues": [], "ambiguities": [], "backup_path": None}
            if dry_run:
                db.execute("DELETE FROM migration_runs WHERE run_id=?", (run_id,))
                return {"status": "dry_run", "pending": len(pending),
                        "tables": sorted(t for t in tables if t.startswith(("research_", "workflow_")))}
            if backup and self.path != ":memory:" and Path(self.path).is_file():
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup_path = str(Path(self.path).with_name(Path(self.path).name + f".backup-{stamp}"))
                shutil.copy2(self.path, backup_path)
                db.execute("UPDATE migration_runs SET backup_path=? WHERE run_id=?", (backup_path, run_id))

            issues, ambiguities = [], []
            mapped_projects, mapped_tasks = {}, {}
            migrated_projects = migrated_tasks = 0

            project_rows = []
            for ns, pt in (("research", "research_projects"), ("workflow", "workflow_projects")):
                if namespace and ns != namespace:
                    continue
                for row in self._legacy_rows(db, pt):
                    project_rows.append((ns, row))

            existing_project_ids = {r["project_id"] for r in db.execute("SELECT project_id FROM unified_projects")}
            seen_questions = {}
            for ns, row in project_rows:
                legacy_id = str(row.get("project_id"))
                key = (ns, "project", legacy_id)
                previous = db.execute(
                    "SELECT canonical_id FROM legacy_id_map WHERE source_namespace=? AND legacy_kind='project' AND legacy_id=?",
                    (ns, legacy_id),
                ).fetchone()
                if previous:
                    canonical_id = previous["canonical_id"]
                    mapped_projects[(ns, legacy_id)] = canonical_id
                    db.execute(
                        "INSERT OR IGNORE INTO migration_items(run_id,source_namespace,legacy_kind,legacy_id,canonical_id,status) VALUES (?,?,?,?,?,?)",
                        (run_id, ns, "project", legacy_id, canonical_id, "already_mapped"),
                    )
                    continue
                canonical_id, _ = self._map_id(db, ns, "project", legacy_id, "project", existing_project_ids)
                mapped_projects[(ns, legacy_id)] = canonical_id
                question = str(row.get("question") or "")
                field = str(row.get("field") or "general")
                norm_key = " ".join(question.lower().split()) + "|" + field.lower()
                duplicate_of = None
                if norm_key in seen_questions and seen_questions[norm_key][0] != ns:
                    duplicate_of = seen_questions[norm_key][1]
                    issue = {"type": "possible_cross_namespace_duplicate",
                             "legacy": {"namespace": ns, "project_id": legacy_id},
                             "other": {"namespace": seen_questions[norm_key][0],
                                       "project_id": seen_questions[norm_key][1]},
                             "action": "preserved both projects; not merged automatically"}
                    ambiguities.append(issue)
                    issues.append(issue)
                if ns == "workflow":
                    status = str(row.get("status") or "queued")
                    analysis = json.loads(row.get("analysis_json") or "{}")
                    metadata = json.loads(row.get("metadata_json") or "{}")
                    report = json.loads(row.get("report_json") or "{}")
                    conclusion = {}
                else:
                    status = str(row.get("status") or "queued")
                    analysis = json.loads(row.get("analysis_json") or "{}")
                    metadata = {"concepts": json.loads(row.get("concepts_json") or "[]"),
                                "assumptions": json.loads(row.get("assumptions_json") or "[]"),
                                "known": json.loads(row.get("known_json") or "[]"),
                                "unknown": json.loads(row.get("unknown_json") or "[]"),
                                "budget": json.loads(row.get("budget_json") or "{}")}
                    report = {"results": json.loads(row.get("results_json") or "{}"),
                              "conclusion": json.loads(row.get("conclusion_json") or "{}"),
                              "sources": json.loads(row.get("sources_json") or "[]")}
                    conclusion = json.loads(row.get("conclusion_json") or "{}")
                existing = db.execute(
                    "SELECT project_id FROM unified_projects WHERE project_id=?", (canonical_id,)
                ).fetchone()
                if existing is None:
                    db.execute(
                        """INSERT INTO unified_projects(project_id,question,field,status,created_at,updated_at,
                           analysis_json,metadata_json,report_json,conclusion_json,source_namespace,
                           legacy_ids_json,duplicate_of,legacy_payload_json)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (canonical_id, question, field, status,
                         str(row.get("created_at") or now), str(row.get("updated_at") or now),
                         _raw(analysis), _raw(metadata), _raw(report), _raw(conclusion),
                         f"legacy_{ns}", _raw([f"{ns}:{legacy_id}"]), duplicate_of, _raw(row)),
                    )
                    migrated_projects += 1
                    db.execute(
                        "INSERT INTO legacy_id_map(source_namespace,legacy_kind,legacy_id,canonical_kind,canonical_id,migrated_at) VALUES (?,?,?,?,?,?)",
                        (ns, "project", legacy_id, "project", canonical_id, now),
                    )
                    db.execute(
                        "INSERT OR IGNORE INTO migration_items(run_id,source_namespace,legacy_kind,legacy_id,canonical_id,status,issue_json) VALUES (?,?,?,?,?,?,?)",
                        (run_id, ns, "project", legacy_id, canonical_id, "migrated", _raw({"duplicate_of": duplicate_of})),
                    )
                else:
                    db.execute("UPDATE legacy_id_map SET canonical_id=? WHERE source_namespace=? AND legacy_kind='project' AND legacy_id=?",
                               (canonical_id, ns, legacy_id)) if False else None
                    db.execute(
                        "INSERT OR IGNORE INTO migration_items(run_id,source_namespace,legacy_kind,legacy_id,canonical_id,status) VALUES (?,?,?,?,?,?)",
                        (run_id, ns, "project", legacy_id, canonical_id, "existing_preserved"),
                    )
                seen_questions.setdefault(norm_key, (ns, legacy_id))
                db.execute(
                    "INSERT OR IGNORE INTO unified_fingerprints(project_id,kind,key,value_json,updated_at) VALUES (?,?,?,?,?)",
                    (canonical_id, "project_question", "question", _raw({"question": question, "field": field}), now),
                )

            # Tasks and dependencies
            existing_task_ids = {r["task_id"] for r in db.execute("SELECT task_id FROM unified_tasks")}
            task_rows = []
            for ns, tt in (("research", "research_tasks"), ("workflow", "workflow_tasks")):
                if namespace and ns != namespace:
                    continue
                for row in self._legacy_rows(db, tt):
                    task_rows.append((ns, row))
            for ns, row in task_rows:
                legacy_id = str(row.get("task_id"))
                previous = db.execute(
                    "SELECT canonical_id FROM legacy_id_map WHERE source_namespace=? AND legacy_kind='task' AND legacy_id=?",
                    (ns, legacy_id),
                ).fetchone()
                if previous:
                    mapped_tasks[(ns, legacy_id)] = previous["canonical_id"]
                    db.execute(
                        "INSERT OR IGNORE INTO migration_items(run_id,source_namespace,legacy_kind,legacy_id,canonical_id,status) VALUES (?,?,?,?,?,?)",
                        (run_id, ns, "task", legacy_id, previous["canonical_id"], "already_mapped"),
                    )
                    continue
                if ns == "workflow":
                    legacy_project = str(row.get("project_id"))
                    canonical_project = mapped_projects.get((ns, legacy_project)) or self._find_canonical(
                        db, ns, "project", legacy_project)
                    if canonical_project is None:
                        issues.append({"type": "orphan_legacy_task", "namespace": ns,
                                       "task_id": legacy_id, "project_id": legacy_project})
                        db.execute(
                            "INSERT OR IGNORE INTO migration_items(run_id,source_namespace,legacy_kind,legacy_id,status,issue_json) VALUES (?,?,?,?,?,?)",
                            (run_id, ns, "task", legacy_id, "unmapped", _raw({"type": "orphan_legacy_task"})),
                        )
                        continue
                    canonical_id, _ = self._map_id(db, ns, "task", legacy_id, "task", existing_task_ids)
                    mapped_tasks[(ns, legacy_id)] = canonical_id
                    legacy_type = str(row.get("task_type") or "research")
                    typed = f"legacy_{legacy_type}"
                    if typed not in SPECS:
                        typed = "legacy_research"
                    status = str(row.get("status") or "queued")
                    if status == "running":
                        status = "interrupted"
                    output = json.loads(row.get("outcome_json") or "{}")
                    completion = json.loads(row.get("completion_json") or "{}")
                    input_json = json.loads(row.get("parameters_json") or "{}")
                    provenance = {"migration_source": "legacy_workflow", "legacy_task_id": legacy_id,
                                  "legacy_task_type": legacy_type}
                    error = row.get("error")
                    db.execute(
                        """INSERT INTO unified_tasks(task_id,project_id,task_type,title,description,question,
                           category,status,priority,dedupe_key,ordinal,attempts,max_attempts,timeout_seconds,
                           parameters_json,input_json,output_json,completion_json,provenance_json,error,
                           created_at,updated_at,started_at,finished_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (canonical_id, canonical_project, typed, str(row.get("title") or legacy_type),
                         str(row.get("description") or ""), str(row.get("question") or ""),
                         SPECS[typed].category, status, float(row.get("priority") or 0.5),
                         str(row.get("dedupe_key") or f"legacy:{legacy_id}"),
                         int(row.get("ordinal") or 1), int(row.get("attempts") or 0),
                         int(row.get("max_attempts") or 1), 120.0,
                         _raw(input_json), _raw(input_json), _raw(output), _raw(completion),
                         _raw(provenance), error,
                         str(row.get("created_at") or now), str(row.get("updated_at") or now),
                         row.get("started_at"), row.get("finished_at")),
                    )
                    migrated_tasks += 1
                else:
                    legacy_project = str(row.get("project_id"))
                    canonical_project = mapped_projects.get((ns, legacy_project)) or self._find_canonical(
                        db, ns, "project", legacy_project)
                    if canonical_project is None:
                        issues.append({"type": "orphan_legacy_task", "namespace": ns,
                                       "task_id": legacy_id, "project_id": legacy_project})
                        continue
                    canonical_id, _ = self._map_id(db, ns, "task", legacy_id, "task", existing_task_ids)
                    mapped_tasks[(ns, legacy_id)] = canonical_id
                    legacy_type = str(row.get("task_type") or "research")
                    typed = f"legacy_{legacy_type}"
                    if typed not in SPECS:
                        typed = "legacy_research"
                    status = str(row.get("status") or "queued")
                    if status == "running":
                        status = "interrupted"
                    output = json.loads(row.get("result_json") or "{}")
                    completion = {"satisfied_assertions": json.loads(row.get("satisfied_assertions_json") or "{}"),
                                  "required_assertions": json.loads(row.get("required_assertions_json") or "[]")}
                    provenance = {"migration_source": "legacy_project", "legacy_task_id": legacy_id,
                                  "legacy_task_type": legacy_type,
                                  "attempts": json.loads(row.get("attempts_json") or "[]"),
                                  "execution_request": json.loads(row.get("execution_request_json") or "{}")}
                    db.execute(
                        """INSERT INTO unified_tasks(task_id,project_id,task_type,title,description,question,
                           category,status,priority,dedupe_key,ordinal,attempts,max_attempts,timeout_seconds,
                           parameters_json,input_json,output_json,completion_json,provenance_json,error,
                           created_at,updated_at,started_at,finished_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (canonical_id, canonical_project, typed, str(row.get("title") or legacy_type),
                         str(row.get("description") or ""), str(row.get("description") or ""),
                         SPECS[typed].category, status, float(row.get("priority") or 100) / 100.0,
                         f"legacy:{legacy_id}", 1, len(json.loads(row.get("attempts_json") or "[]")),
                         1, 120.0, _raw({}), _raw({}), _raw(output), _raw(completion), _raw(provenance),
                         row.get("failure_reason"),
                         str(row.get("created_at") or now), str(row.get("updated_at") or now),
                         None, row.get("updated_at")),
                    )
                    migrated_tasks += 1
                db.execute(
                    "INSERT OR IGNORE INTO legacy_id_map(source_namespace,legacy_kind,legacy_id,canonical_kind,canonical_id,migrated_at) VALUES (?,?,?,?,?,?)",
                    (ns, "task", legacy_id, "task", canonical_id, now),
                )
                db.execute(
                    "INSERT OR IGNORE INTO migration_items(run_id,source_namespace,legacy_kind,legacy_id,canonical_id,status) VALUES (?,?,?,?,?,?)",
                    (run_id, ns, "task", legacy_id, canonical_id, "migrated"),
                )

            # Dependencies
            for ns, dep_table, task_col, dep_col in (
                ("research", "research_task_dependencies", "task_id", "dependency_task_id"),
                ("workflow", "workflow_task_dependencies", "task_id", "depends_on_task_id"),
            ):
                if namespace and ns != namespace:
                    continue
                if dep_table not in self._tables(db):
                    continue
                for row in self._legacy_rows(db, dep_table):
                    task_id = str(row.get(task_col))
                    dep_id = str(row.get(dep_col))
                    canonical_task = mapped_tasks.get((ns, task_id)) or self._find_canonical(db, ns, "task", task_id)
                    canonical_dep = mapped_tasks.get((ns, dep_id)) or self._find_canonical(db, ns, "task", dep_id)
                    if not canonical_task or not canonical_dep:
                        issues.append({"type": "unmapped_dependency", "namespace": ns,
                                       "task_id": task_id, "dependency_id": dep_id})
                        continue
                    db.execute(
                        "INSERT OR IGNORE INTO unified_task_dependencies(task_id,depends_on_task_id) VALUES (?,?)",
                        (canonical_task, canonical_dep),
                    )

            # Evidence records from both legacy systems (preserve identity; no upgrade)
            for ns in ("research", "workflow"):
                if namespace and ns != namespace:
                    continue
                self._migrate_legacy_evidence(db, ns, mapped_projects, run_id, issues)

            # Migration validation
            validation = self._validate_migration(db)
            report = {
                "run_id": run_id, "status": "completed",
                "migrated_projects": migrated_projects, "migrated_tasks": migrated_tasks,
                "issues": issues, "ambiguities": ambiguities,
                "backup_path": backup_path, "validation": validation,
                "legacy_tables_preserved": True,
                "note": "Legacy tables were preserved and not deleted. Ambiguous duplicates were kept separate.",
            }
            db.execute(
                "UPDATE migration_runs SET status=?,finished_at=?,report_json=? WHERE run_id=?",
                ("completed_with_issues" if issues else "completed", _utc_now(), _raw(report), run_id),
            )
            db.execute(
                "INSERT OR IGNORE INTO schema_migrations(version,description,applied_at) VALUES (?,?,?)",
                (MIGRATION_VERSION, "Legacy research/workflow namespaces migrated idempotently", _utc_now()),
            )
            db.execute(
                "INSERT OR IGNORE INTO migration_items(run_id,source_namespace,legacy_kind,legacy_id,status) VALUES (?,?,?,?,?)",
                (run_id, "system", "validation", "foreign_key_check", "ok" if validation.get("ok") else "issues"),
            )
            return report

    @staticmethod
    def _find_canonical(db, ns, kind, legacy_id):
        row = db.execute(
            "SELECT canonical_id FROM legacy_id_map WHERE source_namespace=? AND legacy_kind=? AND legacy_id=?",
            (ns, kind, str(legacy_id)),
        ).fetchone()
        return row["canonical_id"] if row else None

    def _migrate_legacy_evidence(self, db, ns, mapped_projects, run_id, issues):
        tables = self._tables(db)
        records = []
        if ns == "research" and "research_project_evidence" in tables:
            for row in self._legacy_rows(db, "research_project_evidence"):
                record = json.loads(row.get("record_json") or "{}")
                canonical = mapped_projects.get((ns, str(row.get("project_id")))) or self._find_canonical(
                    db, ns, "project", row.get("project_id"))
                if canonical:
                    records.append((canonical, None, record))
        elif ns == "workflow":
            for row in self._legacy_rows(db, "workflow_tasks"):
                canonical_task = self._find_canonical(db, ns, "task", row.get("task_id"))
                canonical_project = mapped_projects.get((ns, str(row.get("project_id")))) or self._find_canonical(
                    db, ns, "project", row.get("project_id"))
                if not canonical_project:
                    continue
                try:
                    outcome = json.loads(row.get("outcome_json") or "{}")
                except ValueError:
                    continue
                for item in outcome.get("evidence") or []:
                    if isinstance(item, dict):
                        records.append((canonical_project, canonical_task, item))
        for canonical_project, canonical_task, record in records:
            try:
                inserted = self._insert_evidence(
                    db, canonical_project, canonical_task, record, migration=True)
                if inserted:
                    db.execute(
                        "INSERT OR IGNORE INTO migration_items(run_id,source_namespace,legacy_kind,legacy_id,canonical_id,status) VALUES (?,?,?,?,?,?)",
                        (run_id, ns, "evidence", inserted["evidence_id"], canonical_project, "migrated"),
                    )
            except Exception as exc:
                issues.append({"type": "evidence_migration_issue", "namespace": ns, "error": str(exc)})

    def _validate_migration(self, db):
        fk = [tuple(row) for row in db.execute("PRAGMA foreign_key_check")]
        orphan_tasks = db.execute(
            """SELECT COUNT(*) AS c FROM unified_tasks t LEFT JOIN unified_projects p
               ON t.project_id=p.project_id WHERE p.project_id IS NULL""").fetchone()["c"]
        unresolved_deps = db.execute(
            """SELECT COUNT(*) AS c FROM unified_task_dependencies d
               LEFT JOIN unified_tasks t ON d.task_id=t.task_id
               LEFT JOIN unified_tasks p ON d.depends_on_task_id=p.task_id
               WHERE t.task_id IS NULL OR p.task_id IS NULL""").fetchone()["c"]
        mapped_legacy = db.execute("SELECT COUNT(*) AS c FROM legacy_id_map").fetchone()["c"]
        issues = []
        if fk:
            issues.append({"type": "foreign_key_violations", "details": fk[:20]})
        if orphan_tasks:
            issues.append({"type": "orphan_tasks", "count": orphan_tasks})
        if unresolved_deps:
            issues.append({"type": "orphan_dependencies", "count": unresolved_deps})
        return {"ok": not issues, "foreign_key_violations": fk[:20],
                "orphan_tasks": orphan_tasks, "orphan_dependencies": unresolved_deps,
                "mapped_legacy_ids": mapped_legacy, "issues": issues}

    def migration_report(self, run_id=None):
        with self.connect() as db:
            if run_id:
                row = db.execute("SELECT * FROM migration_runs WHERE run_id=?", (run_id,)).fetchone()
                if not row:
                    return None
                item = dict(row)
                item["report"] = json.loads(item.pop("report_json") or "{}")
                return item
            rows = db.execute("SELECT * FROM migration_runs ORDER BY started_at DESC LIMIT 20").fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["report"] = json.loads(item.pop("report_json") or "{}")
            result.append(item)
        return result

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------

    def create_project(self, question, field="general", *, analysis=None, metadata=None,
                       project_id=None, source_namespace="unified", legacy_ids=None,
                       status="queued"):
        if not str(question or "").strip():
            raise ValueError("question must not be empty")
        project_id = project_id or ("uproj_" + uuid.uuid4().hex[:12])
        now = _utc_now()
        with self.connect() as db:
            db.execute(
                """INSERT INTO unified_projects(project_id,question,field,status,created_at,updated_at,
                   analysis_json,metadata_json,source_namespace,legacy_ids_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (project_id, str(question), str(field or "general"), status, now, now,
                 _raw(analysis or {}), _raw(metadata or {}), source_namespace, _raw(legacy_ids or [])),
            )
            self._event(db, project_id, None, "project_created",
                        {"question": question, "field": field, "source_namespace": source_namespace})
            db.execute(
                "INSERT OR REPLACE INTO unified_fingerprints(project_id,kind,key,value_json,updated_at) VALUES (?,?,?,?,?)",
                (project_id, "project_question", "question", _raw({"question": question, "field": field}), now),
            )
        return self.get_project(project_id)

    def _project_from_row(self, row):
        if row is None:
            return None
        data = dict(row)
        for src, dst in (("analysis_json", "analysis"), ("metadata_json", "metadata"),
                         ("memory_json", "memory"), ("conclusion_json", "conclusion"),
                         ("report_json", "report"), ("progress_json", "progress"),
                         ("legacy_ids_json", "legacy_ids"), ("legacy_payload_json", "legacy_payload")):
            data[dst] = json.loads(data.pop(src) or "{}")
        return data

    def get_project(self, project_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM unified_projects WHERE project_id=?", (str(project_id),)).fetchone()
            if row is None:
                # Allow looking up a legacy ID through the stable mapping.
                mapped = db.execute(
                    "SELECT canonical_id FROM legacy_id_map WHERE legacy_kind='project' AND legacy_id=?",
                    (str(project_id),),
                ).fetchone()
                if mapped:
                    row = db.execute("SELECT * FROM unified_projects WHERE project_id=?",
                                     (mapped["canonical_id"],)).fetchone()
        return self._project_from_row(row)

    def list_projects(self, limit=100, include_legacy_unmigrated=False):
        if include_legacy_unmigrated:
            self.migrate_legacy(backup=False)
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM unified_projects ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (max(1, min(int(limit), 500)),),
            ).fetchall()
        result = []
        for row in rows:
            item = self._project_from_row(row)
            item["task_counts"] = self._task_counts(item["project_id"])
            result.append(item)
        return result

    def _task_counts(self, project_id):
        with self.connect() as db:
            rows = db.execute(
                "SELECT status, COUNT(*) AS c FROM unified_tasks WHERE project_id=? GROUP BY status",
                (project_id,),
            ).fetchall()
        return {row["status"]: row["c"] for row in rows}

    def update_project(self, project_id, **fields):
        allowed = {"status", "analysis", "metadata", "memory", "conclusion", "report", "progress", "duplicate_of"}
        updates, params = [], []
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"Unknown project field: {key}")
            updates.append(f"{key}_json=?")
            params.append(_raw(value))
        if not updates:
            return self.get_project(project_id)
        updates.append("updated_at=?")
        params.extend([_utc_now(), str(project_id)])
        with self.connect() as db:
            cursor = db.execute(f"UPDATE unified_projects SET {','.join(updates)} WHERE project_id=?", params)
            if cursor.rowcount == 0:
                raise ProjectNotFound(f"Research project not found: {project_id}")
        return self.get_project(project_id)

    def _refresh_project_status(self, db, project_id):
        rows = db.execute("SELECT status FROM unified_tasks WHERE project_id=?", (project_id,)).fetchall()
        statuses = [row["status"] for row in rows]
        if not statuses:
            status = "queued"
        elif any(s == "running" for s in statuses):
            status = "running"
        elif any(s == "queued" for s in statuses):
            status = "queued"
        elif all(s in ("completed", "skipped") for s in statuses):
            status = "completed"
        elif any(s == "cancelled" for s in statuses) and all(s == "cancelled" for s in statuses):
            status = "cancelled"
        elif any(s == "failed" for s in statuses):
            status = "failed"
        elif any(s in ("blocked", "inconclusive", "interrupted") for s in statuses):
            # Computational work may finish while the project remains
            # scientifically inconclusive because independent evidence is missing.
            status = "inconclusive"
        else:
            status = "inconclusive"
        progress = {
            "total": len(statuses),
            "completed": statuses.count("completed"),
            "running": statuses.count("running"),
            "queued": statuses.count("queued"),
            "blocked": statuses.count("blocked"),
            "failed": statuses.count("failed"),
            "inconclusive": statuses.count("inconclusive"),
            "cancelled": statuses.count("cancelled"),
            "interrupted": statuses.count("interrupted"),
        }
        db.execute(
            "UPDATE unified_projects SET status=?,progress_json=?,updated_at=? WHERE project_id=?",
            (status, _raw(progress), _utc_now(), project_id),
        )
        return status

    # ------------------------------------------------------------------
    # Typed tasks, dependency graph and scheduling
    # ------------------------------------------------------------------

    def _task_from_row(self, db, row):
        if row is None:
            return None
        data = dict(row)
        for src, dst in (("priority_explanation_json", "priority_explanation"),
                         ("parameters_json", "parameters"), ("input_json", "input"),
                         ("output_json", "output"), ("completion_json", "completion"),
                         ("provenance_json", "provenance")):
            data[dst] = json.loads(data.pop(src) or "{}")
        data["cancellation_requested"] = bool(data.get("cancellation_requested"))
        deps = db.execute(
            "SELECT depends_on_task_id FROM unified_task_dependencies WHERE task_id=? ORDER BY depends_on_task_id",
            (data["task_id"],),
        ).fetchall()
        data["depends_on"] = [r["depends_on_task_id"] for r in deps]
        return data

    def get_task(self, task_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM unified_tasks WHERE task_id=?", (str(task_id),)).fetchone()
            if row is None:
                mapped = db.execute(
                    "SELECT canonical_id FROM legacy_id_map WHERE legacy_kind='task' AND legacy_id=?",
                    (str(task_id),),
                ).fetchone()
                if mapped:
                    row = db.execute("SELECT * FROM unified_tasks WHERE task_id=?",
                                     (mapped["canonical_id"],)).fetchone()
            return self._task_from_row(db, row)

    def list_tasks(self, project_id):
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM unified_tasks WHERE project_id=? ORDER BY ordinal, created_at",
                (str(project_id),),
            ).fetchall()
            return [self._task_from_row(db, row) for row in rows]

    def _priority_value(self, scientific_value=0.5, feasibility=0.5, uncertainty=0.5, cost=0.5):
        """Transparent heuristic priority; not an objective measure of importance."""
        scientific_value = min(1.0, max(0.0, float(scientific_value)))
        feasibility = min(1.0, max(0.0, float(feasibility)))
        uncertainty = min(1.0, max(0.0, float(uncertainty)))
        cost = min(1.0, max(0.0, float(cost)))
        score = round(0.40 * scientific_value + 0.30 * feasibility + 0.20 * uncertainty - 0.10 * cost, 4)
        return score, {
            "formula": "0.40*scientific_value + 0.30*feasibility + 0.20*uncertainty - 0.10*cost",
            "scientific_value": scientific_value, "feasibility": feasibility,
            "uncertainty": uncertainty, "cost": cost, "score": score,
            "note": "Heuristic scheduling priority, not an objective scientific-importance score.",
        }

    def add_task(self, project_id, task_type, *, title=None, description="", question="",
                 inputs=None, parameters=None, depends_on=None, dedupe_key=None,
                 priority=None, priority_factors=None, max_attempts=None,
                 timeout_seconds=None, category=None, status="queued", ordinal=None):
        spec = get_spec(task_type)
        project = self.get_project(project_id)
        if project is None:
            raise ProjectNotFound(f"Research project not found: {project_id}")
        project_id = project["project_id"]
        input_payload = dict(inputs if inputs is not None else (parameters or {}))
        if not input_payload and "project_id" in spec.input_required:
            input_payload["project_id"] = project_id
        # question is a positional/context input supplied by the planner, not a
        # stored typed input for every task; missing required fields still fail.
        missing = validate_task_input(task_type, input_payload)
        if missing and "question" in missing and question:
            input_payload["question"] = question
            missing = validate_task_input(task_type, input_payload)
        if missing:
            raise TaskValidationError(f"{task_type}: " + "; ".join(missing))
        depends = list(dict.fromkeys(str(d) for d in (depends_on or []) if d))
        if dedupe_key is None:
            dedupe_key = f"{task_type}:{_canonical_hash({'question': question or project['question'], 'inputs': input_payload})[:16]}"
        if priority is None:
            priority, explanation = self._priority_value(**(priority_factors or {
                "scientific_value": 0.8 if spec.category in ("required", "validation") else 0.6,
                "feasibility": 0.7, "uncertainty": 0.6,
                "cost": 0.2 if spec.category == "required" else 0.5,
            }))
        else:
            explanation = {"score": float(priority), "note": "Explicit caller priority."}
        now = _utc_now()
        with self.connect() as db:
            existing = db.execute(
                "SELECT task_id FROM unified_tasks WHERE project_id=? AND dedupe_key=?",
                (project_id, dedupe_key),
            ).fetchone()
            if existing:
                return existing["task_id"]
            if ordinal is None:
                row = db.execute(
                    "SELECT COALESCE(MAX(ordinal), 0) + 1 AS next FROM unified_tasks WHERE project_id=?",
                    (project_id,),
                ).fetchone()
                ordinal = int(row["next"])
            task_id = "utask_" + uuid.uuid4().hex[:12]
            for dep in depends:
                row = db.execute("SELECT project_id FROM unified_tasks WHERE task_id=?", (dep,)).fetchone()
                if row is None or row["project_id"] != project_id:
                    raise DependencyError(f"Dependency task not found in this project: {dep}")
                if dep == task_id:
                    raise DependencyError("A task cannot depend on itself")
            # Reject cycles before inserting the task.
            if depends:
                placeholders = ",".join("?" for _ in depends)
                stack = list(depends)
                seen = set()
                while stack:
                    current = stack.pop()
                    if current in seen:
                        continue
                    seen.add(current)
                    for row in db.execute(
                        "SELECT depends_on_task_id FROM unified_task_dependencies WHERE task_id=?",
                        (current,),
                    ).fetchall():
                        stack.append(row["depends_on_task_id"])
                if task_id in seen:
                    raise DependencyError("Dependency cycle detected")
            db.execute(
                """INSERT INTO unified_tasks(task_id,project_id,task_type,title,description,question,
                   category,status,priority,priority_explanation_json,dedupe_key,ordinal,attempts,
                   max_attempts,timeout_seconds,parameters_json,input_json,created_at,updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (task_id, project_id, task_type, title or f"{spec.description}: {project['question'][:70]}",
                 description or spec.description, question or project["question"],
                 category or spec.category, status, float(priority), _raw(explanation), dedupe_key,
                 int(ordinal), 0, int(max_attempts or spec.resource_defaults.get("max_attempts", 2)),
                 float(timeout_seconds or spec.resource_defaults.get("timeout_seconds", 120)),
                 _raw(parameters or {}), _raw(input_payload), now, now),
            )
            for dep in depends:
                db.execute(
                    "INSERT OR IGNORE INTO unified_task_dependencies(task_id,depends_on_task_id) VALUES (?,?)",
                    (task_id, dep),
                )
            self._event(db, project_id, task_id, "task_added", {
                "task_type": task_type, "category": spec.category, "priority": float(priority),
                "priority_explanation": explanation, "depends_on": depends,
            })
            self._refresh_project_status(db, project_id)
        return task_id

    def add_dependency(self, task_id, depends_on_task_id):
        task = self.get_task(task_id)
        dep = self.get_task(depends_on_task_id)
        if not task or not dep:
            raise TaskNotFound("Task not found")
        if task["project_id"] != dep["project_id"]:
            raise DependencyError("Tasks must belong to the same project")
        if task_id == depends_on_task_id:
            raise DependencyError("A task cannot depend on itself")
        with self.connect() as db:
            stack, seen = [depends_on_task_id], set()
            while stack:
                current = stack.pop()
                if current == task_id:
                    raise DependencyError("Dependency cycle detected")
                if current in seen:
                    continue
                seen.add(current)
                for row in db.execute(
                    "SELECT depends_on_task_id FROM unified_task_dependencies WHERE task_id=?",
                    (current,),
                ).fetchall():
                    stack.append(row["depends_on_task_id"])
            db.execute(
                "INSERT OR IGNORE INTO unified_task_dependencies(task_id,depends_on_task_id) VALUES (?,?)",
                (task_id, depends_on_task_id),
            )
            self._event(db, task["project_id"], task_id, "dependency_added",
                        {"depends_on": depends_on_task_id})

    def validate_task_graph(self, project_id):
        tasks = self.list_tasks(project_id)
        by_id = {t["task_id"]: t for t in tasks}
        missing_deps = []
        cycles = []
        for task in tasks:
            for dep in task["depends_on"]:
                if dep not in by_id:
                    missing_deps.append({"task_id": task["task_id"], "missing_dependency": dep})
        # DFS cycle detection
        state, stack = {}, []
        def visit(node):
            state[node] = 1
            stack.append(node)
            for dep in by_id.get(node, {}).get("depends_on", []):
                if dep not in by_id:
                    continue
                if state.get(dep) == 1:
                    cycles.append(list(stack[stack.index(dep):]) + [dep])
                elif state.get(dep, 0) == 0:
                    visit(dep)
            stack.pop()
            state[node] = 2
        for node in by_id:
            if state.get(node, 0) == 0:
                visit(node)
        isolated = [t["task_id"] for t in tasks if not t["depends_on"] and not any(
            t["task_id"] in other["depends_on"] for other in tasks)]
        return {"valid": not missing_deps and not cycles, "cycles": cycles,
                "missing_dependencies": missing_deps, "isolated_tasks": isolated,
                "task_count": len(tasks)}

    def schedule(self, project_id, executors=None, include_blocked=True):
        """Return an explainable dependency-aware schedule for a project."""
        project = self.get_project(project_id)
        if project is None:
            raise ProjectNotFound(f"Research project not found: {project_id}")
        tasks = self.list_tasks(project_id)
        by_id = {t["task_id"]: t for t in tasks}
        ready, waiting, blocked, permanently_impossible = [], [], [], []
        for task in tasks:
            if task["status"] == "completed":
                continue
            soft_terminal = task["task_type"] in ("evidence_synthesis", "report_generation",
                                                   "follow_up_question_generation")
            allowed_dep = ("completed",) + (("blocked", "failed", "cancelled",
                                              "inconclusive", "interrupted", "skipped")
                                             if soft_terminal else ())
            unmet = [d for d in task["depends_on"]
                     if by_id.get(d, {}).get("status") not in allowed_dep]
            if task["status"] == "queued":
                reason = ("All dependencies completed; eligible for scheduling." if not unmet
                          else f"Delayed: waiting on dependencies {unmet}.")
                entry = {"task_id": task["task_id"], "task_type": task["task_type"],
                         "category": task["category"], "priority": task["priority"],
                         "priority_explanation": task["priority_explanation"], "reason": reason}
                if unmet:
                    waiting.append({**entry, "unmet_dependencies": unmet})
                elif executors is not None and task["task_type"] not in executors:
                    blocked.append({**entry, "reason": "No executor registered for this task type."})
                else:
                    ready.append(entry)
            elif task["status"] == "blocked":
                reason = task.get("error") or "Blocked by missing prerequisites or evidence."
                entry = {"task_id": task["task_id"], "task_type": task["task_type"],
                         "category": task["category"], "priority": task["priority"],
                         "priority_explanation": task["priority_explanation"], "reason": reason}
                # Missing dataset/facility/licence prerequisites are impossible
                # for the software until supplied by the user.
                if task["task_type"] in ("independent_evidence_assessment",) or task["category"] == "experimental":
                    permanently_impossible.append(entry)
                else:
                    blocked.append(entry)
            elif task["status"] in ("failed", "cancelled", "interrupted", "inconclusive"):
                reason = (f"Task is {task['status']}; use resume/replan/cancel commands to change it.")
                blocked.append({"task_id": task["task_id"], "task_type": task["task_type"],
                                "category": task["category"], "priority": task["priority"],
                                "reason": reason, "status": task["status"]})
        ready.sort(key=lambda item: (-item["priority"], item["task_id"]))
        return {"project_id": project_id, "project_status": project["status"],
                "ready": ready, "waiting": waiting, "blocked": blocked,
                "impossible_without_external_input": permanently_impossible,
                "tasks": tasks, "note": "Ordering uses heuristic priority; it does not measure scientific importance."}

    # ------------------------------------------------------------------
    # Task lifecycle, claims, leases, cancellation and recovery
    # ------------------------------------------------------------------

    def claim_task(self, task_id, owner="worker", lease_seconds=300):
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat(timespec="seconds")
        expires = (now_dt + timedelta(seconds=float(lease_seconds))).isoformat(timespec="seconds")
        with self.connect() as db:
            row = db.execute("SELECT * FROM unified_tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None:
                return None
            task = self._task_from_row(db, row)
            if task["status"] != "queued":
                return None
            if task["cancellation_requested"]:
                db.execute("UPDATE unified_tasks SET status='cancelled',finished_at=?,updated_at=? WHERE task_id=?",
                           (now, now, task_id))
                return None
            deps = task["depends_on"]
            if deps:
                allowed_statuses = ("completed",)
                if task["task_type"] in ("evidence_synthesis", "report_generation",
                                         "follow_up_question_generation"):
                    allowed_statuses = ("completed", "blocked", "failed", "cancelled",
                                        "inconclusive", "interrupted", "skipped")
                placeholders = ",".join("?" for _ in deps)
                allowed_placeholders = ",".join("?" for _ in allowed_statuses)
                incomplete = db.execute(
                    f"SELECT task_id FROM unified_tasks WHERE task_id IN ({placeholders}) AND status NOT IN ({allowed_placeholders})",
                    deps + list(allowed_statuses),
                ).fetchall()
                if incomplete:
                    return None
            cursor = db.execute(
                """UPDATE unified_tasks SET status='running',attempts=attempts+1,started_at=?,
                   updated_at=?,lease_owner=?,lease_expires_at=?,heartbeat_at=?,error=NULL
                   WHERE task_id=? AND status='queued'""",
                (now, now, owner, expires, now, task_id),
            )
            if cursor.rowcount == 0:
                return None
            self._event(db, task["project_id"], task_id, "task_claimed",
                        {"owner": owner, "lease_expires_at": expires, "attempt": task["attempts"] + 1})
            self._refresh_project_status(db, task["project_id"])
            return self._task_from_row(
                db, db.execute("SELECT * FROM unified_tasks WHERE task_id=?", (task_id,)).fetchone())

    def heartbeat(self, task_id, owner=None, lease_seconds=300):
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat(timespec="seconds")
        expires = (now_dt + timedelta(seconds=float(lease_seconds))).isoformat(timespec="seconds")
        with self.connect() as db:
            cursor = db.execute(
                """UPDATE unified_tasks SET heartbeat_at=?,lease_expires_at=?,updated_at=?
                   WHERE task_id=? AND status='running' AND (? IS NULL OR lease_owner=?)""",
                (now, expires, now, task_id, owner, owner),
            )
            return cursor.rowcount > 0

    def is_cancelled(self, task_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT cancellation_requested,status FROM unified_tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            return bool(row and (row["cancellation_requested"] or row["status"] == "cancelled"))

    def cancel_task(self, task_id, reason="Cancelled by user"):
        now = _utc_now()
        with self.connect() as db:
            row = db.execute("SELECT * FROM unified_tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None:
                return None
            project_id = row["project_id"]
            if row["status"] == "running":
                db.execute(
                    "UPDATE unified_tasks SET cancellation_requested=1,error=?,updated_at=? WHERE task_id=?",
                    (reason, now, task_id),
                )
                status = "cancellation_requested"
                self._event(db, project_id, task_id, "cancellation_requested", {"reason": reason})
            elif row["status"] in ("queued", "blocked", "interrupted"):
                db.execute(
                    "UPDATE unified_tasks SET status='cancelled',cancellation_requested=1,error=?,updated_at=?,finished_at=? WHERE task_id=?",
                    (reason, now, now, task_id),
                )
                status = "cancelled"
                self._event(db, project_id, task_id, "task_cancelled", {"reason": reason})
            else:
                status = row["status"]
            self._refresh_project_status(db, project_id)
        return {"task_id": task_id, "status": status, "project_status": self.get_project(project_id)["status"]}

    def recover_project(self, project_id, *, force=False, now=None):
        """Recover abandoned running tasks and return explicit diagnostics."""
        now_dt = now or datetime.now(timezone.utc)
        now_iso = now_dt.isoformat(timespec="seconds") if isinstance(now_dt, datetime) else str(now_dt)
        recovered, restart, resumable, human = [], [], [], []
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM unified_tasks WHERE project_id=? AND status='running'", (project_id,)
            ).fetchall()
            for row in rows:
                lease = row["lease_expires_at"]
                expired = force or not lease or lease <= now_iso
                if not expired:
                    continue
                spec = SPECS.get(row["task_type"])
                has_cp = db.execute(
                    "SELECT 1 FROM unified_checkpoints WHERE task_id=? LIMIT 1", (row["task_id"],)
                ).fetchone() is not None
                db.execute(
                    "UPDATE unified_tasks SET status='interrupted',lease_owner=NULL,lease_expires_at=NULL,"
                    "updated_at=?,error=? WHERE task_id=? AND status='running'",
                    (now_iso, "Task lease expired or execution was interrupted", row["task_id"]),
                )
                recovered.append(row["task_id"])
                if spec and spec.resumable and has_cp:
                    resumable.append(row["task_id"])
                else:
                    restart.append(row["task_id"])
                self._event(db, project_id, row["task_id"], "task_interrupted_recovered", {
                    "can_resume": bool(spec and spec.resumable and has_cp),
                    "checkpoint_present": has_cp,
                    "owner": row["lease_owner"],
                })
            failed = db.execute(
                "SELECT task_id,error FROM unified_tasks WHERE project_id=? AND status='failed'", (project_id,)
            ).fetchall()
            for row in failed:
                if row["error"] and "human" in str(row["error"]).lower():
                    human.append({"task_id": row["task_id"], "reason": row["error"]})
            self._refresh_project_status(db, project_id)
        project = self.get_project(project_id)
        tasks = self.list_tasks(project_id)
        return {
            "project_id": project_id, "project_status": project["status"] if project else None,
            "recovered_task_ids": recovered,
            "can_resume": resumable,
            "must_restart": restart,
            "completed_task_ids": [t["task_id"] for t in tasks if t["status"] == "completed"],
            "interrupted_task_ids": [t["task_id"] for t in tasks if t["status"] == "interrupted"],
            "queued_task_ids": [t["task_id"] for t in tasks if t["status"] == "queued"],
            "blocked_or_inconclusive": [t["task_id"] for t in tasks if t["status"] in ("blocked", "inconclusive")],
            "needs_human_input": human + [
                {"task_id": t["task_id"], "reason": t.get("error") or "Missing external evidence or parameters."}
                for t in tasks if t["status"] == "blocked" and t["task_type"] in (
                    "independent_evidence_assessment", "dataset_retrieval")
            ],
            "note": "Completed tasks are preserved. Interrupted tasks are requeued by resume.",
        }

    def resume_project(self, project_id, *, force_recover=True):
        diagnostics = self.recover_project(project_id, force=force_recover)
        requeued = []
        now = _utc_now()
        with self.connect() as db:
            rows = db.execute(
                "SELECT task_id,attempts,max_attempts FROM unified_tasks WHERE project_id=? AND status='interrupted'",
                (project_id,),
            ).fetchall()
            for row in rows:
                db.execute(
                    "UPDATE unified_tasks SET status='queued',error=NULL,lease_owner=NULL,lease_expires_at=NULL,updated_at=? WHERE task_id=?",
                    (now, row["task_id"]),
                )
                requeued.append(row["task_id"])
            if requeued:
                self._event(db, project_id, None, "project_resumed", {"requeued_task_ids": requeued})
            self._refresh_project_status(db, project_id)
        diagnostics["requeued_task_ids"] = requeued
        diagnostics["project_status"] = self.get_project(project_id)["status"]
        return diagnostics

    def classify_failure(self, exc):
        text = f"{type(exc).__name__}: {exc}".lower()
        if isinstance(exc, CancelledTask):
            return "cancelled", False
        if isinstance(exc, (TimeoutError, ResourceLimitError)) or "budget" in text or "timeout" in text:
            return "resource", True
        if any(word in text for word in ("urlerror", "timed out", "temporar", "connection", "503", "429", "network")):
            return "provider", True
        if any(word in text for word in ("validation", "valueerror", "typeerror", "missing", "unsupported")):
            return "permanent", False
        return "transient", True

    def save_checkpoint(self, task_id, checkpoint, key="default"):
        task = self.get_task(task_id)
        if task is None:
            raise TaskNotFound(task_id)
        now = _utc_now()
        with self.connect() as db:
            db.execute(
                """INSERT INTO unified_checkpoints(task_id,project_id,checkpoint_key,checkpoint_json,created_at,updated_at)
                   VALUES (?,?,?,?,?,?)
                   ON CONFLICT(task_id,checkpoint_key) DO UPDATE SET checkpoint_json=excluded.checkpoint_json,updated_at=excluded.updated_at""",
                (task_id, task["project_id"], key, _raw(checkpoint), now, now),
            )
            self._event(db, task["project_id"], task_id, "checkpoint_saved", {"key": key})
        return {"task_id": task_id, "key": key, "saved_at": now}

    def get_checkpoint(self, task_id, key="default"):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM unified_checkpoints WHERE task_id=? AND checkpoint_key=?", (task_id, key)
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["checkpoint"] = json.loads(item.pop("checkpoint_json") or "{}")
        return item

    # ------------------------------------------------------------------
    # Execution, result persistence and science gates
    # ------------------------------------------------------------------

    def _task_status_from_output(self, output):
        status = str(output.get("task_status") or output.get("status") or "complete").lower()
        if status in ("failed", "error"):
            return "failed"
        if status in ("needs_information", "no_supported_model", "construction_failed",
                      "unsupported", "provider_unavailable", "blocked", "requires_human_input"):
            return "blocked"
        return "completed"

    def _store_task_result(self, task, status, output, completion, error=None, failure_class=None):
        now = _utc_now()
        project_id = task["project_id"]
        task_id = task["task_id"]
        with self.connect() as db:
            db.execute(
                """UPDATE unified_tasks SET status=?,output_json=?,completion_json=?,error=?,failure_class=?,
                   updated_at=?,finished_at=?,lease_owner=NULL,lease_expires_at=NULL
                   WHERE task_id=?""",
                (status, _raw(output or {}), _raw(completion or {}), error, failure_class,
                 now, now if status in TASK_STATUSES and status != "running" else None, task_id),
            )
            self._event(db, project_id, task_id, "task_" + status, {
                "completion_met": bool((completion or {}).get("met")),
                "failed_criteria": (completion or {}).get("failed_criteria", []),
                "failure_class": failure_class,
            })
            self._refresh_project_status(db, project_id)
        return self.get_task(task_id)

    def execute_claimed_task(self, task_id, executor, *, context=None, deadline=None):
        """Execute an already-claimed task; enforces completion gate and evidence rules."""
        task = self.get_task(task_id)
        if task is None:
            raise TaskNotFound(task_id)
        if task["status"] != "running":
            return None
        project_id = task["project_id"]
        if self.is_cancelled(task_id):
            result = self._store_task_result(task, "cancelled", task["output"],
                                             {"met": False, "failed_criteria": ["cancelled"]},
                                             error="Cancelled at safe boundary", failure_class="cancelled")
            return {"task_id": task_id, "status": "cancelled", "task": result}
        spec = get_spec(task["task_type"])
        context = dict(context or {})
        context.setdefault("store", self)
        context.setdefault("project_id", project_id)
        context.setdefault("task_id", task_id)
        context["deadline"] = deadline
        context["is_cancelled"] = lambda: self.is_cancelled(task_id)
        context["checkpoint"] = lambda key="default": self.get_checkpoint(task_id, key)
        context["save_checkpoint"] = lambda data, key="default": self.save_checkpoint(task_id, data, key)
        started = time.monotonic()
        try:
            output = executor(task, context)
            if output is None:
                output = {}
            if not isinstance(output, dict):
                raise TaskValidationError("executor must return a dict")
        except CancelledTask as exc:
            result = self._store_task_result(task, "cancelled", {}, {"met": False, "failed_criteria": ["cancelled"]},
                                             error=str(exc), failure_class="cancelled")
            return {"task_id": task_id, "status": "cancelled", "task": result}
        except Exception as exc:  # classify and retry/fail explicitly
            failure_class, retryable = self.classify_failure(exc)
            error = f"{type(exc).__name__}: {exc}"
            task_now = self.get_task(task_id)
            attempts = int(task_now.get("attempts") or 0)
            max_attempts = int(task_now.get("max_attempts") or 1)
            if failure_class not in ("permanent", "cancelled") and spec.retryable and retryable and attempts < max_attempts:
                now = _utc_now()
                with self.connect() as db:
                    db.execute(
                        "UPDATE unified_tasks SET status='queued',error=?,failure_class=?,updated_at=?,"
                        "lease_owner=NULL,lease_expires_at=NULL,finished_at=NULL WHERE task_id=?",
                        (error, failure_class, now, task_id),
                    )
                    self._event(db, project_id, task_id, "task_requeued", {
                        "reason": error, "failure_class": failure_class, "attempt": attempts,
                        "max_attempts": max_attempts,
                    })
                    self._refresh_project_status(db, project_id)
                return {"task_id": task_id, "status": "queued", "error": error,
                        "failure_class": failure_class, "retry": True}
            result = self._store_task_result(task, "failed", {}, {"met": False, "failed_criteria": [error]},
                                             error=error, failure_class=failure_class)
            return {"task_id": task_id, "status": "failed", "error": error,
                    "failure_class": failure_class, "task": result}

        # Validate allowed evidence classes before persisting.
        evidence_items = output.get("evidence") if isinstance(output.get("evidence"), list) else []
        if evidence_items and spec.allowed_evidence_classes:
            allowed = set(spec.allowed_evidence_classes)
            bad = []
            for item in evidence_items:
                cls = normalise_evidence_class(item)
                if cls not in allowed:
                    bad.append(cls)
            if bad:
                error = (f"Task {task['task_type']} is not allowed to produce evidence class(es) "
                         f"{sorted(set(bad))}; allowed: {sorted(allowed)}")
                result = self._store_task_result(task, "failed", output,
                                                 {"met": False, "failed_criteria": [error], "evidence_rejected": bad},
                                                 error=error, failure_class="permanent")
                return {"task_id": task_id, "status": "failed", "error": error, "task": result}

        met, reasons = evaluate_task_completion(task["task_type"], output)
        completion = {"met": met, "criteria": spec.output_required,
                      "failed_criteria": reasons if not met else [],
                      "category": spec.category,
                      "note": "Software completion criteria only; not a scientific conclusion."}
        if not met:
            result = self._store_task_result(task, "blocked", output, completion,
                                             error="Completion criteria not met: " + "; ".join(reasons),
                                             failure_class="validation")
            return {"task_id": task_id, "status": "blocked", "completion": completion, "task": result}
        status = self._task_status_from_output(output)
        error = output.get("error") if status in ("failed", "blocked") else None
        provenance = {
            "task_id": task_id, "project_id": project_id, "task_type": task["task_type"],
            "generated_at": _utc_now(), "execution_started": task.get("started_at"),
            "attempt": task.get("attempts"), "executor_duration_seconds": round(time.monotonic() - started, 6),
            "input_fingerprint": _canonical_hash(task["input"]),
            "source": "unified_research_execution",
        }
        with self.connect() as db:
            db.execute("UPDATE unified_tasks SET provenance_json=? WHERE task_id=?",
                       (_raw(provenance), task_id))
        # Persist output first; evidence insertion is idempotent and transactional
        # with conclusion invalidation below.
        result = self._store_task_result(task, status, output, completion, error=error,
                                         failure_class=output.get("failure_class"))
        for item in evidence_items:
            record = dict(item)
            record.setdefault("outcome", output.get("outcome"))
            record.setdefault("hypothesis_id", output.get("hypothesis_id"))
            record.setdefault("task_type", task["task_type"])
            try:
                self.add_evidence(project_id, task_id, record)
            except TaskValidationError as exc:
                self._event(project_id, task_id, "evidence_rejected", {"error": str(exc)})
        for kind, key, value in self._extract_fingerprints(output):
            self.record_fingerprint(project_id, kind, key, value)
        if "reproducibility" in output or task["task_type"] in (
            "numerical_computation", "simulation", "parameter_estimation", "sensitivity_analysis"
        ):
            self.add_reproducibility(project_id, task_id, output.get("reproducibility") or {}, output)
        return {"task_id": task_id, "status": status, "completion": completion,
                "output": output, "task": result}

    def _extract_fingerprints(self, output):
        result = []
        if isinstance(output, dict):
            for dataset in output.get("datasets") or []:
                if isinstance(dataset, dict) and dataset.get("content_sha256"):
                    result.append(("dataset", str(dataset.get("dataset_id") or dataset.get("url") or "dataset"),
                                   {"sha256": dataset["content_sha256"]}))
            if output.get("model_id") and output.get("model"):
                result.append(("model", str(output["model_id"]),
                               {"model_fingerprint": _canonical_hash(output["model"])}))
        return result

    def record_fingerprint(self, project_id, kind, key, value):
        """Record an input fingerprint; changes invalidate dependent conclusions."""
        now = _utc_now()
        changed = False
        with self.connect() as db:
            existing = db.execute(
                "SELECT value_json FROM unified_fingerprints WHERE project_id=? AND kind=? AND key=?",
                (project_id, kind, key),
            ).fetchone()
            if existing is not None and existing["value_json"] != _raw(value):
                changed = True
                self._invalidate_conclusions_in_db(
                    db, project_id,
                    f"{kind}:{key} changed from {existing['value_json']} to {_raw(value)}",
                )
                self._event(db, project_id, None, "input_fingerprint_changed",
                            {"kind": kind, "key": key, "old": json.loads(existing["value_json"]),
                             "new": value})
            db.execute(
                """INSERT INTO unified_fingerprints(project_id,kind,key,value_json,updated_at) VALUES (?,?,?,?,?)
                   ON CONFLICT(project_id,kind,key) DO UPDATE SET value_json=excluded.value_json,updated_at=excluded.updated_at""",
                (project_id, kind, key, _raw(value), now),
            )
        return {"changed": changed, "kind": kind, "key": key}

    def _invalidate_conclusions_in_db(self, db, project_id, reason):
        now = _utc_now()
        rows = db.execute(
            "SELECT conclusion_id FROM unified_conclusions WHERE project_id=? AND stale=0", (project_id,)
        ).fetchall()
        for row in rows:
            db.execute(
                "UPDATE unified_conclusions SET stale=1,stale_reason=?,updated_at=? WHERE conclusion_id=?",
                (reason, now, row["conclusion_id"]),
            )
        if rows:
            self._event(db, project_id, None, "conclusions_invalidated",
                        {"conclusion_ids": [r["conclusion_id"] for r in rows], "reason": reason})
        return [row["conclusion_id"] for row in rows]

    def store_conclusion(self, project_id, task_id, claim, scientific_status, depends=None):
        if scientific_status not in (
            "supported", "contradicted", "inconclusive", "insufficient_independent_evidence",
            "not_testable", "computationally_validated_only", "requires_experimental_validation",
        ):
            raise ValueError(f"Unknown scientific status: {scientific_status}")
        conclusion_id = "ucon_" + uuid.uuid4().hex[:12]
        now = _utc_now()
        with self.connect() as db:
            db.execute(
                """INSERT INTO unified_conclusions(conclusion_id,project_id,task_id,claim,scientific_status,
                   depends_json,created_at,updated_at,stale,stale_reason) VALUES (?,?,?,?,?,?,?,?,0,NULL)""",
                (conclusion_id, project_id, task_id, claim, scientific_status,
                 _raw(depends or {}), now, now),
            )
            self._event(db, project_id, task_id, "conclusion_recorded",
                        {"conclusion_id": conclusion_id, "scientific_status": scientific_status})
        return self.get_conclusion(conclusion_id)

    def get_conclusion(self, conclusion_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM unified_conclusions WHERE conclusion_id=?", (conclusion_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["depends"] = json.loads(item.pop("depends_json") or "{}")
        item["stale"] = bool(item["stale"])
        return item

    def list_conclusions(self, project_id, include_stale=True):
        with self.connect() as db:
            sql = "SELECT * FROM unified_conclusions WHERE project_id=?"
            params = [project_id]
            if not include_stale:
                sql += " AND stale=0"
            rows = db.execute(sql + " ORDER BY created_at, rowid", params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["depends"] = json.loads(item.pop("depends_json") or "{}")
            item["stale"] = bool(item["stale"])
            result.append(item)
        return result

    def check_stale_conclusions(self, project_id):
        """Detect conclusions whose evidence or input fingerprints changed."""
        invalidated = []
        with self.connect() as db:
            conclusions = db.execute(
                "SELECT * FROM unified_conclusions WHERE project_id=? AND stale=0", (project_id,)
            ).fetchall()
            for row in conclusions:
                depends = json.loads(row["depends_json"] or "{}")
                reason = None
                for evidence_id in depends.get("evidence_ids") or []:
                    erow = db.execute(
                        "SELECT stale,record_json FROM unified_evidence WHERE evidence_id=? AND project_id=?",
                        (evidence_id, project_id),
                    ).fetchone()
                    if erow is None:
                        reason = f"dependent evidence {evidence_id} is missing"
                    elif erow["stale"]:
                        reason = f"dependent evidence {evidence_id} is stale"
                    elif "record_sha256" in depends and evidence_id in (depends.get("evidence_hashes") or {}):
                        current_hash = _canonical_hash(json.loads(erow["record_json"] or "{}"))
                        if current_hash != depends["evidence_hashes"][evidence_id]:
                            reason = f"dependent evidence {evidence_id} changed"
                for kind, key, expected in (depends.get("fingerprints") or []):
                    frow = db.execute(
                        "SELECT value_json FROM unified_fingerprints WHERE project_id=? AND kind=? AND key=?",
                        (project_id, kind, key),
                    ).fetchone()
                    if frow is None or json.loads(frow["value_json"]) != expected:
                        reason = f"fingerprint {kind}:{key} changed or is missing"
                        break
                if reason:
                    db.execute(
                        "UPDATE unified_conclusions SET stale=1,stale_reason=?,updated_at=? WHERE conclusion_id=?",
                        (reason, _utc_now(), row["conclusion_id"]),
                    )
                    invalidated.append(row["conclusion_id"])
            if invalidated:
                self._event(db, project_id, None, "stale_conclusions_invalidated",
                            {"conclusion_ids": invalidated})
        return {"invalidated": invalidated,
                "active": self.list_conclusions(project_id, include_stale=False),
                "note": "Stale conclusions stay stored for audit but are not current."}

    def invalidate_evidence(self, project_id, evidence_id, reason):
        with self.connect() as db:
            cursor = db.execute(
                "UPDATE unified_evidence SET stale=1,stale_reason=? WHERE project_id=? AND evidence_id=?",
                (reason, project_id, evidence_id),
            )
            if cursor.rowcount:
                self._event(db, project_id, None, "evidence_invalidated",
                            {"evidence_id": evidence_id, "reason": reason})
        return self.check_stale_conclusions(project_id)

    # ------------------------------------------------------------------
    # Evidence and reproducibility
    # ------------------------------------------------------------------

    def _evidence_identity(self, record):
        try:
            from phy_evidence import evidence_identity
            return evidence_identity(record)
        except Exception:
            return _canonical_hash({
                k: record.get(k) for k in (
                    "label", "source_url", "url", "dataset", "dataset_id", "content_sha256",
                    "evidence_class", "data_kind", "outcome", "hypothesis_id")
                if record.get(k) is not None
            })

    def _insert_evidence(self, db, project_id, task_id, record, migration=False):
        record = dict(record or {})
        cls = normalise_evidence_class(record)
        record.setdefault("evidence_class", cls)
        identity = self._evidence_identity(record)
        evidence_id = record.get("evidence_id") or ("uev_" + hashlib.sha256(
            (str(project_id) + ":" + identity).encode()).hexdigest()[:16])
        existing = db.execute(
            "SELECT evidence_id FROM unified_evidence WHERE project_id=? AND identity_key=?",
            (project_id, identity),
        ).fetchone()
        if existing:
            return None
        record["evidence_id"] = evidence_id
        record["evidence_class"] = cls
        record["independence_assessment"] = record.get("independence_assessment") or (
            {"status": "independent", "reason": "Explicit independent value supplied."}
            if cls in INDEPENDENT_OBSERVATION_CLASSES
            and record.get("independent_validation") is True
            and record.get("derived_from_model") is not True
            else {"status": "unknown", "reason": "Independence was not established."}
        )
        db.execute(
            """INSERT INTO unified_evidence(evidence_id,project_id,task_id,identity_key,evidence_class,
               record_json,created_at) VALUES (?,?,?,?,?,?,?)""",
            (evidence_id, project_id, task_id, identity, cls, _raw(record), _utc_now()),
        )
        self._event(db, project_id, task_id, "evidence_added", {
            "evidence_id": evidence_id, "evidence_class": cls, "identity_key": identity,
            "migrated": migration,
        })
        return record

    def add_evidence(self, project_id, task_id, record):
        record = dict(record or {})
        cls = normalise_evidence_class(record)
        if task_id:
            task = self.get_task(task_id)
            if task is None:
                raise TaskNotFound(task_id)
            spec = get_spec(task["task_type"])
            if spec.allowed_evidence_classes and cls not in spec.allowed_evidence_classes:
                raise TaskValidationError(
                    f"Task type {task['task_type']} cannot produce evidence class {cls!r}; "
                    f"allowed: {list(spec.allowed_evidence_classes)}"
                )
        with self.connect() as db:
            inserted = self._insert_evidence(db, project_id, task_id, record)
            if inserted is None:
                return {"inserted": False, "note": "Duplicate evidence identity ignored; no duplicate record created."}
            self._event(db, project_id, task_id, "evidence_linked", {
                "evidence_id": inserted["evidence_id"], "evidence_class": inserted["evidence_class"],
            })
        self.check_stale_conclusions(project_id)
        return {"inserted": True, "evidence": inserted}

    def list_evidence(self, project_id, include_stale=True):
        with self.connect() as db:
            sql = "SELECT * FROM unified_evidence WHERE project_id=?"
            if not include_stale:
                sql += " AND stale=0"
            rows = db.execute(sql + " ORDER BY created_at, evidence_id", (project_id,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["record"] = json.loads(item.pop("record_json") or "{}")
            item["stale"] = bool(item["stale"])
            result.append(item)
        return result

    def add_reproducibility(self, project_id, task_id, record, output=None):
        record = dict(record or {})
        output = output if isinstance(output, dict) else {}
        now = _utc_now()
        # Build a deterministic record from actual execution output; do not
        # claim bitwise reproducibility when the solver does not guarantee it.
        input_payload = {}
        if task_id:
            task = self.get_task(task_id)
            if task:
                input_payload = {"task_type": task["task_type"], "input": task["input"],
                                 "parameters": task["parameters"]}
        model = output.get("model") if isinstance(output.get("model"), dict) else {}
        record.setdefault("model_id", output.get("model_id"))
        record.setdefault("model_definition", model)
        record.setdefault("parameters", output.get("parameters"))
        record.setdefault("units", output.get("units") or {})
        record.setdefault("initial_and_boundary_conditions", {
            "initial": (model.get("initial_conditions") if model else None),
            "boundary": (model.get("boundary_conditions") if model else None),
        })
        record.setdefault("solver", output.get("solver"))
        record.setdefault("validation", output.get("validation"))
        record.setdefault("dataset_hashes", [
            d.get("content_sha256") for d in (output.get("datasets") or [])
            if isinstance(d, dict) and d.get("content_sha256")
        ])
        record.setdefault("source_provenance", {
            "task_id": task_id, "project_id": project_id,
            "source": "unified execution provenance",
        })
        record.setdefault("environment", {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": _numpy_version(),
            "software": "phy-discover",
        })
        record.setdefault("warnings_and_limitations", list(output.get("limitations") or []))
        try:
            with self.connect() as fp_db:
                fp_rows = fp_db.execute(
                    "SELECT kind,key,value_json FROM unified_fingerprints WHERE project_id=?",
                    (project_id,),
                ).fetchall()
            record.setdefault("input_fingerprints", [
                [row["kind"], row["key"], json.loads(row["value_json"])] for row in fp_rows
            ])
        except Exception:
            record.setdefault("input_fingerprints", [])
        record.setdefault("reproducibility_limit", (
            "Deterministic replay is expected only with identical inputs, seeds and solver settings. "
            "Bitwise reproducibility is not guaranteed for adaptive numerical methods or environment changes."
        ))
        record["input_hash"] = record.get("input_hash") or _canonical_hash(input_payload)
        record["output_hash"] = record.get("output_hash") or _canonical_hash(output)
        record["recorded_at"] = record.get("recorded_at") or now
        record_id = record.get("record_id") or ("urep_" + uuid.uuid4().hex[:12])
        record["record_id"] = record_id
        with self.connect() as db:
            db.execute(
                """INSERT INTO unified_reproducibility(record_id,project_id,task_id,input_hash,output_hash,
                   record_json,created_at) VALUES (?,?,?,?,?,?,?)""",
                (record_id, project_id, task_id, record["input_hash"], record["output_hash"],
                 _raw(record), now),
            )
            self._event(db, project_id, task_id, "reproducibility_recorded",
                        {"record_id": record_id, "input_hash": record["input_hash"],
                         "output_hash": record["output_hash"]})
        return self.get_reproducibility(record_id)

    def get_reproducibility(self, record_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM unified_reproducibility WHERE record_id=?", (record_id,)
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["record"] = json.loads(item.pop("record_json") or "{}")
        return item

    def list_reproducibility(self, project_id=None, task_id=None):
        with self.connect() as db:
            if project_id:
                rows = db.execute(
                    "SELECT * FROM unified_reproducibility WHERE project_id=? ORDER BY created_at DESC",
                    (project_id,),
                ).fetchall()
            elif task_id:
                rows = db.execute(
                    "SELECT * FROM unified_reproducibility WHERE task_id=? ORDER BY created_at DESC",
                    (task_id,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM unified_reproducibility ORDER BY created_at DESC LIMIT 200"
                ).fetchall()
        return [dict(row) for row in rows]

    def compare_reproducibility(self, original_id, rerun_record):
        original = self.get_reproducibility(original_id)
        if original is None:
            raise UnifiedStoreError(f"Reproducibility record not found: {original_id}")
        rerun = rerun_record if isinstance(rerun_record, dict) else {}
        if "record" in rerun and isinstance(rerun["record"], dict):
            rerun = rerun["record"]
        orig = original["record"]
        differences = []
        for field in ("model_id", "parameters", "units", "solver", "dataset_hashes",
                      "source_provenance", "environment"):
            a, b = orig.get(field), rerun.get(field)
            if field in ("solver", "parameters", "source_provenance"):
                # compare canonical values but tolerate absent fields in sparse reruns
                if b is not None and _canonical_hash(a) != _canonical_hash(b):
                    differences.append(field)
            elif b is not None and _canonical_hash(a) != _canonical_hash(b):
                differences.append(field)
        input_hash = rerun.get("input_hash") or original["input_hash"]
        output_hash = rerun.get("output_hash") or _canonical_hash(rerun.get("output", rerun))
        return {
            "original_record_id": original_id,
            "changed_fields": differences,
            "input_hash_original": original["input_hash"],
            "input_hash_rerun": input_hash,
            "output_hash_original": original["output_hash"],
            "output_hash_rerun": output_hash,
            "inputs_changed": input_hash != original["input_hash"],
            "outputs_identical": output_hash == original["output_hash"],
            "reproducible": not differences and input_hash == original["input_hash"]
                            and output_hash == original["output_hash"],
            "note": "Matching output hashes indicate identical serialized results, not bitwise reproducibility of intermediate numerics.",
        }

    def check_reproducible(self, project_id):
        """Report whether stored executions still match current input fingerprints."""
        with self.connect() as db:
            fingerprints = [dict(row) for row in db.execute(
                "SELECT kind,key,value_json,updated_at FROM unified_fingerprints WHERE project_id=?",
                (project_id,),
            ).fetchall()]
            records = [dict(row) for row in db.execute(
                "SELECT record_id,task_id,input_hash,output_hash,record_json FROM unified_reproducibility WHERE project_id=?",
                (project_id,),
            ).fetchall()]
            changed = []
            for record in records:
                data = json.loads(record.pop("record_json") or "{}")
                for field in ("inputs_changed",):
                    pass
                changed_inputs = []
                # model fingerprints are recorded for outputs; verify current fingerprints
                # match those embedded in the record where present.
                for kind, key, expected in data.get("input_fingerprints") or []:
                    row = db.execute(
                        "SELECT value_json FROM unified_fingerprints WHERE project_id=? AND kind=? AND key=?",
                        (project_id, kind, key),
                    ).fetchone()
                    if row is None or json.loads(row["value_json"]) != expected:
                        changed_inputs.append(f"{kind}:{key}")
                if changed_inputs:
                    changed.append({"record_id": record["record_id"],
                                    "changed_inputs": changed_inputs})
        return {"project_id": project_id, "records_checked": len(records),
                "not_reproducible": changed, "fingerprints": fingerprints,
                "note": "Changed fingerprints or external inputs mean an execution can no longer be reproduced from stored provenance."}

    # ------------------------------------------------------------------
    # Project memory and cross-project reuse
    # ------------------------------------------------------------------

    _MEMORY_KINDS = (
        "attempted_hypothesis", "model", "parameter_range", "dataset", "failed_approach",
        "contradiction", "unresolved_assumption", "evidence_gap", "reproducibility",
        "follow_up_question", "rejection_reason", "conclusion",
    )

    def remember(self, project_id, kind, key, value, provenance=None):
        if self.get_project(project_id) is None:
            raise ProjectNotFound(project_id)
        if kind not in self._MEMORY_KINDS:
            raise ValueError(f"Unknown memory kind: {kind}")
        now = _utc_now()
        memory_id = "umem_" + hashlib.sha256(f"{project_id}:{kind}:{key}".encode()).hexdigest()[:16]
        with self.connect() as db:
            existing = db.execute(
                "SELECT value_json FROM unified_memory WHERE project_id=? AND kind=? AND key=?",
                (project_id, kind, str(key)),
            ).fetchone()
            db.execute(
                """INSERT INTO unified_memory(memory_id,project_id,kind,key,value_json,provenance_json,created_at,updated_at)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(project_id,kind,key) DO UPDATE SET value_json=excluded.value_json,
                   provenance_json=excluded.provenance_json,updated_at=excluded.updated_at""",
                (memory_id, project_id, kind, str(key), _raw(value), _raw(provenance or {}), now, now),
            )
            self._event(db, project_id, None, "memory_recorded",
                        {"kind": kind, "key": str(key), "changed": existing is not None})
        return {"memory_id": memory_id, "project_id": project_id, "kind": kind, "key": str(key),
                "changed": existing is not None}

    def memory(self, project_id, kind=None, limit=200):
        with self.connect() as db:
            sql = "SELECT * FROM unified_memory WHERE project_id=?"
            params = [project_id]
            if kind:
                sql += " AND kind=?"
                params.append(kind)
            rows = db.execute(sql + " ORDER BY updated_at DESC LIMIT ?", params + [int(limit)]).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["value"] = json.loads(item.pop("value_json") or "null")
            item["provenance"] = json.loads(item.pop("provenance_json") or "{}")
            result.append(item)
        return result

    def reuse_memory(self, query, exclude_project_id=None, limit=20):
        """Find relevant memory from other projects without transferring conclusions as facts."""
        tokens = {t for t in str(query or "").lower().replace("-", " ").split() if len(t) > 2}
        results = []
        with self.connect() as db:
            rows = db.execute(
                "SELECT m.*, p.question, p.field FROM unified_memory m JOIN unified_projects p ON p.project_id=m.project_id"
            ).fetchall()
        for row in rows:
            if exclude_project_id and row["project_id"] == exclude_project_id:
                continue
            haystack = f"{row['key']} {row['value_json']} {row['question']} {row['field']}".lower()
            score = sum(1 for token in tokens if token in haystack)
            if tokens and score == 0:
                continue
            item = dict(row)
            item["value"] = json.loads(item.pop("value_json") or "null")
            item["provenance"] = json.loads(item.pop("provenance_json") or "{}")
            item["relevance_score"] = score
            item["reuse_note"] = ("Cross-project memory is context only, not established truth. "
                                  "Validate with the new project's own evidence and provenance.")
            results.append(item)
        results.sort(key=lambda item: (-item["relevance_score"], item["updated_at"]))
        return results[:max(1, int(limit))]

    # ------------------------------------------------------------------
    # Diagnostics and reporting
    # ------------------------------------------------------------------

    def doctor(self):
        with self.connect() as db:
            tables = self._tables(db)
            migrations = [dict(r) for r in db.execute(
                "SELECT * FROM schema_migrations ORDER BY applied_at").fetchall()]
            fk = [tuple(r) for r in db.execute("PRAGMA foreign_key_check")]
            counts = {}
            for table in ("unified_projects", "unified_tasks", "unified_evidence",
                          "unified_reproducibility", "unified_conclusions", "unified_memory"):
                counts[table] = db.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()["c"]
            stale_leases = db.execute(
                "SELECT COUNT(*) AS c FROM unified_tasks WHERE status='running' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?",
                (_utc_now(),),
            ).fetchone()["c"]
            legacy_tables = sorted(t for t in tables if t.startswith(("research_", "workflow_")))
            legacy_unmigrated = 0
            for table, id_col, ns, kind in (
                ("research_projects", "project_id", "research", "project"),
                ("research_tasks", "task_id", "research", "task"),
                ("workflow_projects", "project_id", "workflow", "project"),
                ("workflow_tasks", "task_id", "workflow", "task"),
            ):
                if table in tables:
                    rows = db.execute(f"SELECT {id_col} FROM {table}").fetchall()
                    for row in rows:
                        mapped = db.execute(
                            "SELECT 1 FROM legacy_id_map WHERE source_namespace=? AND legacy_kind=? AND legacy_id=?",
                            (ns, kind, str(row[0])),
                        ).fetchone()
                        if not mapped:
                            legacy_unmigrated += 1
            latest_migration = db.execute(
                "SELECT run_id,status,finished_at FROM migration_runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        healthy = not fk
        return {
            "healthy": healthy, "schema_versions": migrations,
            "legacy_tables_present": legacy_tables,
            "legacy_records_unmigrated": legacy_unmigrated,
            "latest_migration": dict(latest_migration) if latest_migration else None,
            "foreign_key_violations": fk[:20], "counts": counts,
            "expired_running_leases": stale_leases,
            "project_statuses": self._project_status_counts(),
            "note": "A migration is needed when legacy records are unmigrated; run `project migrate`.",
        }

    def _project_status_counts(self):
        with self.connect() as db:
            rows = db.execute(
                "SELECT status,COUNT(*) AS c FROM unified_projects GROUP BY status"
            ).fetchall()
        return {row["status"]: row["c"] for row in rows}

    def project_state(self, project_id):
        project = self.get_project(project_id)
        if project is None:
            return None
        project_id = project["project_id"]
        tasks = self.list_tasks(project_id)
        schedule = self.schedule(project_id)
        return {
            **project,
            "tasks": tasks,
            "events": self.events(project_id),
            "evidence": self.list_evidence(project_id),
            "conclusions": self.list_conclusions(project_id),
            "reproducibility": self.list_reproducibility(project_id),
            "memory": self.memory(project_id),
            "schedule": schedule,
            "graph_validation": self.validate_task_graph(project_id),
            "migration": {
                "source_namespace": project["source_namespace"],
                "legacy_ids": project["legacy_ids"],
                "duplicate_of": project.get("duplicate_of"),
            },
        }


def _numpy_version():
    try:
        import numpy
        return numpy.__version__
    except Exception:
        return None
