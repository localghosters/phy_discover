"""Local-first physics knowledge and reproducible research workflows.

Scientific reference retrieval retains explicit metadata, abstract, and full-text
status: a search result is not treated as evidence for a physical claim until a
person reviews its source.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import phy_discover as engine
import phy_datasets as datasets
from phy_literature import (
    analyze_literature,
    inspect_paper,
    retrieve_arxiv_source,
    search_literature,
)
from phy_knowledge import check_equation, identify_knowledge_gaps


class RuntimeBudgetExhausted(RuntimeError):
    """Raised when a bounded research invocation reaches its time limit."""


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise RuntimeBudgetExhausted("Research time budget exhausted")


_DEFAULT_LAWS = (
    {
        "id": "newton-second-law",
        "field": "classical mechanics",
        "title": "Newton's second law",
        "equation": "F = m a",
        "variables": {
            "F": {"meaning": "net force", "unit": "N"},
            "m": {"meaning": "inertial mass", "unit": "kg"},
            "a": {"meaning": "acceleration", "unit": "m/s^2"},
        },
        "assumptions": ["classical mechanics", "inertial reference frame", "constant mass"],
        "conditions": "Net force and acceleration are evaluated in an inertial frame.",
        "source_title": "OpenStax University Physics Volume 1, Newton's Second Law",
        "source_url": "https://openstax.org/books/university-physics-volume-1/pages/5-3-newtons-second-law",
        "relation": {"lhs": {"F": 1}, "rhs": [{"coefficient": 1, "powers": {"m": 1, "a": 1}}]},
    },
    {
        "id": "kepler-third-law",
        "field": "astrophysics",
        "title": "Newtonian two-body form of Kepler's third law",
        "equation": "P^2 = 4 pi^2 a^3 / (G (M + m))",
        "variables": {
            "P": {"meaning": "orbital period", "unit": "s"},
            "a": {"meaning": "semi-major axis", "unit": "m"},
            "M": {"meaning": "primary mass", "unit": "kg"},
            "m": {"meaning": "orbiting-body mass", "unit": "kg"},
            "G": {"meaning": "Newtonian gravitational constant", "unit": "m^3 kg^-1 s^-2"},
        },
        "assumptions": ["Newtonian gravity", "isolated two-body system"],
        "conditions": "For a negligible secondary mass, M + m is approximated by M.",
        "source_title": "OpenStax University Physics Volume 1, Kepler's Laws of Planetary Motion",
        "source_url": "https://openstax.org/books/university-physics-volume-1/pages/13-4-keplers-laws-of-planetary-motion",
        "relation": {"lhs": {"P": 2}, "rhs": [{"coefficient": 4 * math.pi ** 2,
                                                     "powers": {"a": 3, "G": -1, "M": -1}}]},
    },
    {
        "id": "ideal-gas-law",
        "field": "thermodynamics",
        "title": "Ideal gas law",
        "equation": "P V = n R T",
        "variables": {
            "P": {"meaning": "absolute pressure", "unit": "Pa"},
            "V": {"meaning": "volume", "unit": "m^3"},
            "n": {"meaning": "amount of substance", "unit": "mol"},
            "R": {"meaning": "molar gas constant", "unit": "J mol^-1 K^-1"},
            "T": {"meaning": "absolute temperature", "unit": "K"},
        },
        "assumptions": ["ideal-gas approximation", "thermodynamic equilibrium"],
        "conditions": "A useful approximation for sufficiently dilute gases away from condensation.",
        "source_title": "OpenStax University Physics Volume 2, The Ideal Gas Law",
        "source_url": "https://openstax.org/books/university-physics-volume-2/pages/2-3-relating-pressure-temperature-volume-and-amount-of-a-gas-the-ideal-gas-law",
        "relation": {"lhs": {"P": 1, "V": 1},
                     "rhs": [{"coefficient": 8.314462618, "powers": {"n": 1, "T": 1}}]},
    },
    {
        "id": "ohms-law",
        "field": "electromagnetism",
        "title": "Ohm's law",
        "equation": "V = I R",
        "variables": {
            "V": {"meaning": "potential difference", "unit": "V"},
            "I": {"meaning": "electric current", "unit": "A"},
            "R": {"meaning": "resistance", "unit": "ohm"},
        },
        "assumptions": ["ohmic material or component"],
        "conditions": "The proportional relation applies to an ohmic component under the stated conditions.",
        "source_title": "OpenStax University Physics Volume 2, Ohm's Law",
        "source_url": "https://openstax.org/books/university-physics-volume-2/pages/10-2-ohms-law",
        "relation": {"lhs": {"V": 1}, "rhs": [{"coefficient": 1, "powers": {"I": 1, "R": 1}}]},
    },
    {
        "id": "wave-speed",
        "field": "waves and oscillations",
        "title": "Periodic-wave speed",
        "equation": "v = f lambda",
        "variables": {
            "v": {"meaning": "wave propagation speed", "unit": "m/s"},
            "f": {"meaning": "frequency", "unit": "Hz"},
            "lambda": {"meaning": "wavelength", "unit": "m"},
        },
        "assumptions": ["periodic wave"],
        "conditions": "For a periodic wave, speed equals frequency times wavelength.",
        "source_title": "OpenStax University Physics Volume 1, Traveling Waves",
        "source_url": "https://openstax.org/books/university-physics-volume-1/pages/16-1-traveling-waves",
        "relation": {"lhs": {"v": 1}, "rhs": [{"coefficient": 1, "powers": {"f": 1, "lambda": 1}}]},
    },
    {
        "id": "simple-harmonic-period",
        "field": "classical mechanics",
        "title": "Mass-spring simple harmonic oscillator period",
        "equation": "T = 2 pi sqrt(m / k)",
        "variables": {
            "T": {"meaning": "oscillation period", "unit": "s"},
            "m": {"meaning": "oscillating mass", "unit": "kg"},
            "k": {"meaning": "spring constant", "unit": "N/m"},
        },
        "assumptions": ["linear spring", "small oscillations", "negligible damping"],
        "conditions": "For an ideal mass attached to a linear spring.",
        "source_title": "OpenStax University Physics Volume 1, Simple Harmonic Motion",
        "source_url": "https://openstax.org/books/university-physics-volume-1/pages/15-1-simple-harmonic-motion",
        "relation": {"lhs": {"T": 1}, "rhs": [{"coefficient": 2 * math.pi,
                                                     "powers": {"m": 0.5, "k": -0.5}}]},
    },
    {
        "id": "coulomb-law",
        "field": "electromagnetism",
        "title": "Coulomb's law for point charges in vacuum",
        "equation": "F = k_e q_1 q_2 / r^2",
        "variables": {
            "F": {"meaning": "electrostatic force magnitude", "unit": "N"},
            "q1": {"meaning": "first point charge", "unit": "C"},
            "q2": {"meaning": "second point charge", "unit": "C"},
            "r": {"meaning": "separation", "unit": "m"},
            "k_e": {"meaning": "Coulomb constant", "unit": "N m^2/C^2"},
        },
        "assumptions": ["point charges", "vacuum"],
        "conditions": "The vector force direction depends on the signs of the charges.",
        "source_title": "OpenStax University Physics Volume 2, Electric Charge and Coulomb's Law",
        "source_url": "https://openstax.org/details/books/university-physics-volume-2",
        "relation": {"lhs": {"F": 1},
                     "rhs": [{"coefficient": 1,
                              "powers": {"k_e": 1, "q1": 1, "q2": 1, "r": -2}}]},
    },
    {
        "id": "snells-law",
        "field": "optics",
        "title": "Snell's law of refraction",
        "equation": "n_1 sin(theta_1) = n_2 sin(theta_2)",
        "variables": {
            "n1": {"meaning": "refractive index of incident medium", "unit": "1"},
            "theta1": {"meaning": "incidence angle from the normal", "unit": "rad"},
            "n2": {"meaning": "refractive index of transmitted medium", "unit": "1"},
            "theta2": {"meaning": "refraction angle from the normal", "unit": "rad"},
        },
        "assumptions": ["isotropic media", "planar interface", "geometrical-optics regime"],
        "conditions": "Angles are measured from the interface normal.",
        "source_title": "OpenStax University Physics Volume 3",
        "source_url": "https://openstax.org/details/books/university-physics-volume-3",
        "relation": None,
    },
    {
        "id": "planck-energy-frequency",
        "field": "quantum physics",
        "title": "Photon energy-frequency relation",
        "equation": "E = h f",
        "variables": {
            "E": {"meaning": "photon energy", "unit": "J"},
            "h": {"meaning": "Planck constant", "unit": "J s"},
            "f": {"meaning": "frequency", "unit": "Hz"},
        },
        "assumptions": ["single photon"],
        "conditions": "Photon energy is proportional to frequency.",
        "source_title": "OpenStax University Physics Volume 3",
        "source_url": "https://openstax.org/details/books/university-physics-volume-3",
        "relation": {"lhs": {"E": 1},
                     "rhs": [{"coefficient": 6.62607015e-34, "powers": {"f": 1}}]},
    },
    {
        "id": "mass-energy-equivalence",
        "field": "relativity",
        "title": "Rest-mass energy",
        "equation": "E_0 = m c^2",
        "variables": {
            "E0": {"meaning": "rest energy", "unit": "J"},
            "m": {"meaning": "invariant mass", "unit": "kg"},
            "c": {"meaning": "speed of light in vacuum", "unit": "m/s"},
        },
        "assumptions": ["special relativity", "object at rest in the stated frame"],
        "conditions": "This is the rest-energy relation, not the general energy-momentum relation.",
        "source_title": "OpenStax University Physics Volume 3",
        "source_url": "https://openstax.org/details/books/university-physics-volume-3",
        "relation": {"lhs": {"E0": 1},
                     "rhs": [{"coefficient": 1, "powers": {"m": 1, "c": 2}}]},
    },
    {
        "id": "four-momentum-invariant-mass",
        "field": "particle physics",
        "title": "Invariant mass from the total four-momentum",
        "equation": "M^2 = E^2 - p_x^2 - p_y^2 - p_z^2",
        "variables": {
            "M2": {"meaning": "invariant mass squared", "unit": "GeV^2"},
            "E2": {"meaning": "squared total energy", "unit": "GeV^2"},
            "px2": {"meaning": "squared total x-momentum", "unit": "GeV^2"},
            "py2": {"meaning": "squared total y-momentum", "unit": "GeV^2"},
            "pz2": {"meaning": "squared total z-momentum", "unit": "GeV^2"},
        },
        "assumptions": [
            "special relativity", "metric signature (+,-,-,-)",
            "all four-momentum components use the same energy unit",
        ],
        "conditions": "For a timelike total four-momentum; M2 is the square of the invariant mass.",
        "source_title": "University of Padua MAPD2021 Lecture 2, Dimuon invariant mass",
        "source_url": (
            "https://github.com/Mmiglio/MAPD2021/blob/"
            "df42c4f61b89e358e3033f355a96ca5c02f4838e/notebooks/Lecture2.ipynb"
        ),
        "source_organization": "University of Padua",
        "source_type": "course notebook",
        "relation": {
            "lhs": {"M2": 1},
            "rhs": [
                {"coefficient": 1, "powers": {"E2": 1}},
                {"coefficient": -1, "powers": {"px2": 1}},
                {"coefficient": -1, "powers": {"py2": 1}},
                {"coefficient": -1, "powers": {"pz2": 1}},
            ],
        },
    },
    {
        "id": "radioactive-decay",
        "field": "nuclear physics",
        "title": "Exponential radioactive decay",
        "equation": "N(t) = N_0 exp(-lambda t)",
        "variables": {
            "N": {"meaning": "number of undecayed nuclei", "unit": "1"},
            "N0": {"meaning": "initial number of nuclei", "unit": "1"},
            "lambda": {"meaning": "decay constant", "unit": "s^-1"},
            "t": {"meaning": "elapsed time", "unit": "s"},
        },
        "assumptions": ["independent nuclei", "constant decay probability per unit time"],
        "conditions": "Describes statistical decay of a sufficiently large ensemble.",
        "source_title": "OpenStax University Physics Volume 3",
        "source_url": "https://openstax.org/details/books/university-physics-volume-3",
        "relation": None,
    },
    {
        "id": "hydrostatic-pressure",
        "field": "fluid mechanics",
        "title": "Hydrostatic pressure variation",
        "equation": "p = p_0 + rho g h",
        "variables": {
            "p": {"meaning": "pressure at depth", "unit": "Pa"},
            "p0": {"meaning": "reference pressure", "unit": "Pa"},
            "rho": {"meaning": "fluid density", "unit": "kg/m^3"},
            "g": {"meaning": "gravitational acceleration magnitude", "unit": "m/s^2"},
            "h": {"meaning": "depth below reference point", "unit": "m"},
        },
        "assumptions": ["static fluid", "uniform density", "uniform gravitational field"],
        "conditions": "Depth h is positive downwards from the reference level.",
        "source_title": "OpenStax University Physics Volume 1",
        "source_url": "https://openstax.org/details/books/university-physics-volume-1",
        "relation": {"lhs": {"p": 1}, "rhs": [
            {"coefficient": 1, "powers": {"p0": 1}},
            {"coefficient": 1, "powers": {"rho": 1, "g": 1, "h": 1}},
        ]},
    },
    {
        "id": "linear-elasticity",
        "field": "materials and condensed matter physics",
        "title": "Linear elastic stress-strain relation",
        "equation": "stress = Young's modulus * strain",
        "variables": {
            "stress": {"meaning": "uniaxial stress", "unit": "Pa"},
            "Y": {"meaning": "Young's modulus", "unit": "Pa"},
            "strain": {"meaning": "small longitudinal strain", "unit": "1"},
        },
        "assumptions": ["linear elastic regime", "small strain", "uniaxial loading"],
        "conditions": "The proportionality ceases to apply beyond the material's linear elastic range.",
        "source_title": "OpenStax University Physics Volume 1",
        "source_url": "https://openstax.org/details/books/university-physics-volume-1",
        "relation": {"lhs": {"stress": 1},
                     "rhs": [{"coefficient": 1, "powers": {"Y": 1, "strain": 1}}]},
    },
)

_KNOWLEDGE_SCHEMA = "phy-discover-knowledge/v1"


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class ResearchRepository:
    """SQLite-backed equations, source metadata, investigations, and hypotheses."""

    def __init__(self, path="phy_research.sqlite3"):
        self.path = ":memory:" if str(path) == ":memory:" else str(Path(path).expanduser())
        self._uri = self.path == ":memory:"
        self._sqlite_target = (f"file:phy-research-{uuid.uuid4()}?mode=memory&cache=shared"
                               if self._uri else self.path)
        self._memory_anchor = sqlite3.connect(self._sqlite_target, uri=True) if self._uri else None
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()
        self.seed_builtin_knowledge()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self._sqlite_target, timeout=15, uri=self._uri)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _initialize(self):
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sources (
                    source_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL UNIQUE,
                    organization TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS claims (
                    claim_id TEXT PRIMARY KEY,
                    field TEXT NOT NULL,
                    title TEXT NOT NULL,
                    equation TEXT NOT NULL,
                    variables_json TEXT NOT NULL,
                    assumptions_json TEXT NOT NULL,
                    conditions TEXT NOT NULL,
                    relation_json TEXT NOT NULL,
                    source_id TEXT NOT NULL REFERENCES sources(source_id),
                    review_status TEXT NOT NULL DEFAULT 'curated'
                );
                CREATE TABLE IF NOT EXISTS claim_versions (
                    claim_id TEXT NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
                    version_sha256 TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    PRIMARY KEY (claim_id, version_sha256)
                );
                CREATE TABLE IF NOT EXISTS concepts (
                    concept_id TEXT PRIMARY KEY,
                    field TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    source_id TEXT NOT NULL REFERENCES sources(source_id)
                );
                CREATE TABLE IF NOT EXISTS concept_versions (
                    concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
                    version_sha256 TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    PRIMARY KEY (concept_id, version_sha256)
                );
                CREATE TABLE IF NOT EXISTS concept_relations (
                    source_concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
                    target_concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
                    relation_type TEXT NOT NULL,
                    source_id TEXT NOT NULL REFERENCES sources(source_id),
                    PRIMARY KEY (source_concept_id, target_concept_id, relation_type, source_id)
                );
                CREATE TABLE IF NOT EXISTS autonomous_runs (
                    autonomous_run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    field TEXT NOT NULL,
                    status TEXT NOT NULL,
                    budget_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS autonomous_tasks (
                    task_id TEXT PRIMARY KEY,
                    autonomous_run_id TEXT NOT NULL
                        REFERENCES autonomous_runs(autonomous_run_id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    field TEXT NOT NULL,
                    claim_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    status TEXT NOT NULL,
                    selection_json TEXT NOT NULL DEFAULT '{}',
                    investigation_id TEXT,
                    detail TEXT,
                    task_kind TEXT NOT NULL DEFAULT 'catalog_check',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    outcome_json TEXT NOT NULL DEFAULT '{}',
                    parent_investigation_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (autonomous_run_id, ordinal)
                );
                CREATE TABLE IF NOT EXISTS investigations (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    field TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dataset_source TEXT,
                    dataset_sha256 TEXT,
                    parent_run_id TEXT REFERENCES investigations(run_id),
                    report_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hypotheses (
                    run_id TEXT NOT NULL REFERENCES investigations(run_id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    relation TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    validation_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, ordinal)
                );
                CREATE TABLE IF NOT EXISTS events (
                    run_id TEXT NOT NULL REFERENCES investigations(run_id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    PRIMARY KEY (run_id, ordinal)
                );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(investigations)")}
            if "parent_run_id" not in columns:
                db.execute(
                    "ALTER TABLE investigations ADD COLUMN parent_run_id "
                    "TEXT REFERENCES investigations(run_id)"
                )
            claim_columns = {row["name"] for row in db.execute("PRAGMA table_info(claims)")}
            if "review_status" not in claim_columns:
                db.execute(
                    "ALTER TABLE claims ADD COLUMN review_status "
                    "TEXT NOT NULL DEFAULT 'curated'"
                )
            task_columns = {row["name"] for row in db.execute("PRAGMA table_info(autonomous_tasks)")}
            for name, definition in (
                ("task_kind", "TEXT NOT NULL DEFAULT 'catalog_check'"),
                ("attempts", "INTEGER NOT NULL DEFAULT 0"),
                ("outcome_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("parent_investigation_id", "TEXT"),
            ):
                if name not in task_columns:
                    db.execute(f"ALTER TABLE autonomous_tasks ADD COLUMN {name} {definition}")

    def seed_builtin_knowledge(self):
        with self.connect() as db:
            for item in _DEFAULT_LAWS:
                existing_source = db.execute(
                    "SELECT source_id FROM sources WHERE url=?", (item["source_url"],)
                ).fetchone()
                src_id = (existing_source["source_id"] if existing_source else
                          "openstax:" + hashlib.sha256(
                              item["source_url"].encode("utf-8")
                          ).hexdigest()[:20])
                db.execute(
                    """INSERT INTO sources
                       (source_id,title,url,organization,source_type,metadata_json)
                       VALUES (?,?,?,?,?,?)
                       ON CONFLICT(source_id) DO UPDATE SET
                         title=excluded.title,url=excluded.url,organization=excluded.organization,
                         source_type=excluded.source_type,metadata_json=excluded.metadata_json""",
                    (src_id, item["source_title"], item["source_url"],
                     item.get("source_organization", "OpenStax"),
                     item.get("source_type", "textbook"),
                     json.dumps({"access": "curated reference; not fetched at runtime"})),
                )
                db.execute(
                    """INSERT INTO claims
                       (claim_id,field,title,equation,variables_json,assumptions_json,
                        conditions,relation_json,source_id,review_status)
                       VALUES (?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(claim_id) DO UPDATE SET
                         field=excluded.field,title=excluded.title,equation=excluded.equation,
                         variables_json=excluded.variables_json,
                         assumptions_json=excluded.assumptions_json,conditions=excluded.conditions,
                         relation_json=excluded.relation_json,source_id=excluded.source_id,
                         review_status=excluded.review_status""",
                    (item["id"], item["field"], item["title"], item["equation"],
                     json.dumps(item["variables"], sort_keys=True),
                     json.dumps(item["assumptions"]), item["conditions"],
                     json.dumps(item["relation"], sort_keys=True), src_id, "curated"),
                )
                record = json.dumps(item, sort_keys=True, separators=(",", ":"))
                version = hashlib.sha256(record.encode("utf-8")).hexdigest()
                db.execute(
                    "INSERT OR IGNORE INTO claim_versions VALUES (?,?,?,?)",
                    (item["id"], version, _utc_now(), record),
                )

    @staticmethod
    def _validate_knowledge_document(document):
        if not isinstance(document, dict) or document.get("schema") != _KNOWLEDGE_SCHEMA:
            raise ValueError(f"Knowledge import must use schema {_KNOWLEDGE_SCHEMA!r}")
        sources = document.get("sources", [])
        claims = document.get("claims", [])
        concepts = document.get("concepts", [])
        relations = document.get("concept_relations", [])
        if not all(isinstance(items, list) for items in (sources, claims, concepts, relations)):
            raise ValueError("sources, claims, concepts, and concept_relations must be arrays")
        source_ids = set()
        source_urls = set()
        for source in sources:
            if not isinstance(source, dict):
                raise ValueError("Each source must be an object")
            for key in ("id", "title", "url", "organization", "type"):
                if not isinstance(source.get(key), str) or not source[key].strip():
                    raise ValueError(f"Each source requires a non-empty {key}")
            parsed_url = urllib.parse.urlparse(source["url"])
            if parsed_url.scheme != "https" or not parsed_url.netloc:
                raise ValueError("Scientific source URLs must use HTTPS")
            if not isinstance(source.get("metadata", {}), dict):
                raise ValueError(f"Metadata for source {source['id']!r} must be an object")
            if source["url"] in source_urls:
                raise ValueError(f"Duplicate source URL: {source['url']}")
            source_urls.add(source["url"])
            if source["id"] in source_ids:
                raise ValueError(f"Duplicate source id: {source['id']}")
            source_ids.add(source["id"])

        concept_ids = set()
        for concept in concepts:
            if not isinstance(concept, dict):
                raise ValueError("Each concept must be an object")
            for key in ("id", "field", "title", "description", "source_id"):
                if not isinstance(concept.get(key), str) or not concept[key].strip():
                    raise ValueError(f"Each concept requires a non-empty {key}")
            if concept["id"] in concept_ids:
                raise ValueError(f"Duplicate concept id: {concept['id']}")
            if concept["source_id"] not in source_ids:
                raise ValueError(f"Unknown source for concept {concept['id']!r}")
            concept_ids.add(concept["id"])
            metadata = concept.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError(f"Concept metadata for {concept['id']!r} must be an object")

        claim_ids = set()
        for claim in claims:
            if not isinstance(claim, dict):
                raise ValueError("Each claim must be an object")
            for key in (
                "id", "field", "title", "equation", "variables", "assumptions",
                "conditions", "source_id",
            ):
                if key not in claim:
                    raise ValueError(f"Each claim requires {key}")
            if any(not isinstance(claim[key], str) or not claim[key].strip()
                   for key in ("id", "field", "title", "equation", "conditions", "source_id")):
                raise ValueError("Claim identifiers, descriptions, equation, and source must be non-empty strings")
            if claim["id"] in claim_ids:
                raise ValueError(f"Duplicate claim id: {claim['id']}")
            if claim.get("review_status", "unreviewed") not in ("reviewed", "unreviewed"):
                raise ValueError(
                    f"Claim {claim['id']!r} review_status must be 'reviewed' or 'unreviewed'"
                )
            if claim["source_id"] not in source_ids:
                raise ValueError(f"Unknown source for claim {claim['id']!r}")
            if not isinstance(claim["variables"], dict) or not claim["variables"]:
                raise ValueError(f"Claim {claim['id']!r} requires variable definitions")
            for variable, definition in claim["variables"].items():
                if (not isinstance(variable, str) or not variable
                        or not isinstance(definition, dict)
                        or not isinstance(definition.get("meaning"), str)
                        or not isinstance(definition.get("unit"), str)):
                    raise ValueError(f"Invalid variable definition in claim {claim['id']!r}")
            if not isinstance(claim["assumptions"], list) or not all(
                isinstance(item, str) for item in claim["assumptions"]
            ):
                raise ValueError(f"Claim assumptions for {claim['id']!r} must be strings")
            relation = claim.get("relation")
            if relation is not None:
                if (not isinstance(relation, dict)
                        or not isinstance(relation.get("lhs"), dict)
                        or not isinstance(relation.get("rhs"), list)
                        or not relation["lhs"] or not relation["rhs"]):
                    raise ValueError(f"Invalid relation structure for claim {claim['id']!r}")
                terms = [*relation["lhs"].values()]
                for term in relation["rhs"]:
                    if not isinstance(term, dict) or not isinstance(term.get("powers"), dict):
                        raise ValueError(f"Invalid right-hand term in claim {claim['id']!r}")
                    terms.append(term.get("coefficient"))
                    terms.extend(term["powers"].values())
                if any(not isinstance(value, (int, float)) or not math.isfinite(value)
                       for value in terms):
                    raise ValueError(f"Relation values for {claim['id']!r} must be finite numbers")
                variables = set(claim["variables"])
                if not set(relation["lhs"]) <= variables or any(
                    not set(term["powers"]) <= variables for term in relation["rhs"]
                ):
                    raise ValueError(f"Relation variables for {claim['id']!r} must be documented")
            claim_ids.add(claim["id"])

        for relation in relations:
            if not isinstance(relation, dict):
                raise ValueError("Each concept relation must be an object")
            for key in ("from", "to", "type", "source_id"):
                if not isinstance(relation.get(key), str) or not relation[key].strip():
                    raise ValueError(f"Concept relations require a non-empty {key}")
            if relation["from"] not in concept_ids or relation["to"] not in concept_ids:
                raise ValueError("Concept relation endpoints must be present in the imported concepts")
            if relation["source_id"] not in source_ids:
                raise ValueError("Concept relation must cite a source in the import")
        return document

    def import_knowledge(self, document, imported_from=None, payload_sha256=None):
        """Validate and atomically import source-attributed claims/concepts."""
        self._validate_knowledge_document(document)
        imported_at = _utc_now()
        source_rows = []
        for item in document.get("sources", []):
            metadata = dict(item.get("metadata", {}))
            metadata["imported_at"] = imported_at
            metadata["imported_from"] = imported_from
            metadata["payload_sha256"] = payload_sha256
            metadata["scientific_content_reviewed"] = False
            source_rows.append((item, metadata))
        with self.connect() as db:
            for item, metadata in source_rows:
                db.execute(
                    """INSERT INTO sources
                       (source_id,title,url,organization,source_type,metadata_json)
                       VALUES (?,?,?,?,?,?)
                       ON CONFLICT(source_id) DO UPDATE SET
                         title=excluded.title,url=excluded.url,
                         organization=excluded.organization,source_type=excluded.source_type,
                         metadata_json=excluded.metadata_json""",
                    (item["id"], item["title"], item["url"], item["organization"],
                     item["type"], json.dumps(metadata, sort_keys=True)),
                )
            for item in document.get("concepts", []):
                db.execute(
                    """INSERT INTO concepts
                       (concept_id,field,title,description,metadata_json,source_id)
                       VALUES (?,?,?,?,?,?)
                       ON CONFLICT(concept_id) DO UPDATE SET
                         field=excluded.field,title=excluded.title,
                         description=excluded.description,metadata_json=excluded.metadata_json,
                         source_id=excluded.source_id""",
                    (item["id"], item["field"], item["title"], item["description"],
                     json.dumps(item.get("metadata", {}), sort_keys=True), item["source_id"]),
                )
                record = json.dumps(item, sort_keys=True, separators=(",", ":"))
                version = hashlib.sha256(record.encode("utf-8")).hexdigest()
                db.execute(
                    "INSERT OR IGNORE INTO concept_versions VALUES (?,?,?,?)",
                    (item["id"], version, imported_at, record),
                )
            for item in document.get("claims", []):
                source_id = item["source_id"]
                db.execute(
                    """INSERT INTO claims
                       (claim_id,field,title,equation,variables_json,assumptions_json,
                        conditions,relation_json,source_id,review_status)
                       VALUES (?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(claim_id) DO UPDATE SET
                         field=excluded.field,title=excluded.title,equation=excluded.equation,
                         variables_json=excluded.variables_json,
                         assumptions_json=excluded.assumptions_json,conditions=excluded.conditions,
                         relation_json=excluded.relation_json,source_id=excluded.source_id,
                         review_status=excluded.review_status""",
                    (item["id"], item["field"], item["title"], item["equation"],
                     json.dumps(item["variables"], sort_keys=True),
                     json.dumps(item["assumptions"]), item["conditions"],
                     json.dumps(item.get("relation"), sort_keys=True), source_id,
                     item.get("review_status", "unreviewed")),
                )
                record = json.dumps(item, sort_keys=True, separators=(",", ":"))
                version = hashlib.sha256(record.encode("utf-8")).hexdigest()
                db.execute(
                    "INSERT OR IGNORE INTO claim_versions VALUES (?,?,?,?)",
                    (item["id"], version, imported_at, record),
                )
            for item in document.get("concept_relations", []):
                db.execute(
                    """INSERT OR IGNORE INTO concept_relations
                       (source_concept_id,target_concept_id,relation_type,source_id)
                       VALUES (?,?,?,?)""",
                    (item["from"], item["to"], item["type"], item["source_id"]),
                )
        return {
            "sources": len(source_rows),
            "claims": len(document.get("claims", [])),
            "concepts": len(document.get("concepts", [])),
            "concept_relations": len(document.get("concept_relations", [])),
            "imported_at": imported_at,
            "payload_sha256": payload_sha256,
        }

    def export_knowledge(self):
        with self.connect() as db:
            sources = db.execute(
                "SELECT * FROM sources ORDER BY source_id"
            ).fetchall()
            claims = db.execute(
                "SELECT * FROM claims ORDER BY claim_id"
            ).fetchall()
            concepts = db.execute(
                "SELECT * FROM concepts ORDER BY concept_id"
            ).fetchall()
            relations = db.execute(
                "SELECT * FROM concept_relations ORDER BY source_concept_id,target_concept_id"
            ).fetchall()
        return {
            "schema": _KNOWLEDGE_SCHEMA,
            "sources": [{
                "id": item["source_id"], "title": item["title"], "url": item["url"],
                "organization": item["organization"], "type": item["source_type"],
                "metadata": json.loads(item["metadata_json"]),
            } for item in sources],
            "claims": [{
                "id": item["claim_id"], "field": item["field"], "title": item["title"],
                "equation": item["equation"], "variables": json.loads(item["variables_json"]),
                "assumptions": json.loads(item["assumptions_json"]),
                "conditions": item["conditions"],
                "relation": json.loads(item["relation_json"]), "source_id": item["source_id"],
                "review_status": (
                    "reviewed" if item["review_status"] == "curated"
                    else item["review_status"]
                ),
            } for item in claims],
            "concepts": [{
                "id": item["concept_id"], "field": item["field"], "title": item["title"],
                "description": item["description"], "metadata": json.loads(item["metadata_json"]),
                "source_id": item["source_id"],
            } for item in concepts],
            "concept_relations": [{
                "from": item["source_concept_id"], "to": item["target_concept_id"],
                "type": item["relation_type"], "source_id": item["source_id"],
            } for item in relations],
        }

    def search(self, query="", field=None, limit=30):
        query = query.strip().casefold()
        clauses, args = [], []
        if field and field.casefold() not in ("all", "general"):
            clauses.append("lower(c.field)=?")
            args.append(field.casefold())
        if query:
            clauses.append(
                "(lower(c.title) LIKE ? OR lower(c.equation) LIKE ? OR "
                "lower(c.field) LIKE ? OR lower(c.conditions) LIKE ? OR "
                "lower(c.variables_json) LIKE ? OR lower(c.assumptions_json) LIKE ?)"
            )
            args.extend([f"%{query}%"] * 6)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        sql = """SELECT c.*,s.title AS source_title,s.url AS source_url,
                        s.organization,s.source_type,s.metadata_json AS source_metadata_json
                 FROM claims c JOIN sources s ON s.source_id=c.source_id""" + where + \
            " ORDER BY c.field,c.title LIMIT ?"
        with self.connect() as db:
            rows = db.execute(sql, (*args, int(limit))).fetchall()
        return [self._claim_dict(row) for row in rows]

    def get_claim(self, claim_id):
        sql = """SELECT c.*,s.title AS source_title,s.url AS source_url,
                        s.organization,s.source_type,s.metadata_json AS source_metadata_json
                 FROM claims c JOIN sources s ON s.source_id=c.source_id
                 WHERE c.claim_id=?"""
        with self.connect() as db:
            row = db.execute(sql, (claim_id,)).fetchone()
        return self._claim_dict(row) if row else None

    def search_concepts(self, query="", field=None, limit=30):
        query = query.strip().casefold()
        clauses, args = [], []
        if field and field.casefold() not in ("all", "general"):
            clauses.append("lower(c.field)=?")
            args.append(field.casefold())
        if query:
            clauses.append(
                "(lower(c.title) LIKE ? OR lower(c.description) LIKE ? OR "
                "lower(c.field) LIKE ? OR lower(c.metadata_json) LIKE ?)"
            )
            args.extend([f"%{query}%"] * 4)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        sql = """SELECT c.*,s.title AS source_title,s.url AS source_url,
                        s.organization,s.source_type,s.metadata_json AS source_metadata_json
                 FROM concepts c JOIN sources s ON s.source_id=c.source_id""" + where + \
            " ORDER BY c.field,c.title LIMIT ?"
        with self.connect() as db:
            rows = db.execute(sql, (*args, int(limit))).fetchall()
        return [{
            "id": row["concept_id"], "field": row["field"], "title": row["title"],
            "description": row["description"], "metadata": json.loads(row["metadata_json"]),
            "source": {"title": row["source_title"], "url": row["source_url"],
                       "organization": row["organization"], "type": row["source_type"],
                       "metadata": json.loads(row["source_metadata_json"])},
        } for row in rows]

    def concept_relations(self, concept_id):
        with self.connect() as db:
            rows = db.execute(
                """SELECT r.relation_type,r.source_id,s.title AS source_title,s.url AS source_url,
                          target.concept_id AS target_id,target.title AS target_title
                   FROM concept_relations r
                   JOIN concepts target ON target.concept_id=r.target_concept_id
                   JOIN sources s ON s.source_id=r.source_id
                   WHERE r.source_concept_id=?
                   ORDER BY target.field,target.title,r.relation_type""",
                (concept_id,),
            ).fetchall()
        return [{
            "type": row["relation_type"],
            "target": {"id": row["target_id"], "title": row["target_title"]},
            "source": {"id": row["source_id"], "title": row["source_title"],
                       "url": row["source_url"]},
        } for row in rows]

    def create_autonomous_run(self, run_id, field, budget, tasks):
        created_at = _utc_now()
        budget = dict(budget)
        budget.setdefault("created_at", created_at)
        with self.connect() as db:
            db.execute(
                "INSERT INTO autonomous_runs VALUES (?,?,?,?,?,?)",
                (run_id, created_at, field, "queued",
                 json.dumps(_json_safe(budget), sort_keys=True), "{}"),
            )
            for ordinal, item in enumerate(tasks):
                db.execute(
                    """INSERT INTO autonomous_tasks
                       (task_id,autonomous_run_id,ordinal,field,claim_id,question,status,
                        selection_json,task_kind,parent_investigation_id,created_at,updated_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (str(uuid.uuid4()), run_id, ordinal, field, item["claim_id"],
                     item["question"], "queued", "{}",
                     item.get("task_kind", "catalog_check"),
                     item.get("parent_investigation_id"), created_at, created_at),
                )

    def add_autonomous_task(self, run_id, field, claim_id, question,
                            task_kind="follow_up", parent_investigation_id=None):
        """Append one queued task; returns its ordinal or None for a duplicate."""
        with self.connect() as db:
            duplicate = db.execute(
                """SELECT 1 FROM autonomous_tasks
                   WHERE autonomous_run_id=? AND claim_id=? AND task_kind=?
                     AND (question=? OR (parent_investigation_id IS NOT NULL
                                         AND parent_investigation_id=?))""",
                (run_id, claim_id, task_kind, question, parent_investigation_id),
            ).fetchone()
            if duplicate:
                return None
            row = db.execute(
                "SELECT COALESCE(MAX(ordinal), -1) + 1 FROM autonomous_tasks "
                "WHERE autonomous_run_id=?", (run_id,),
            ).fetchone()
            ordinal = int(row[0])
            now = _utc_now()
            db.execute(
                """INSERT INTO autonomous_tasks
                   (task_id,autonomous_run_id,ordinal,field,claim_id,question,status,
                    selection_json,task_kind,parent_investigation_id,created_at,updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (str(uuid.uuid4()), run_id, ordinal, field, claim_id, question,
                 "queued", "{}", task_kind, parent_investigation_id, now, now),
            )
        return ordinal

    def update_autonomous_run(self, run_id, status, summary):
        with self.connect() as db:
            db.execute(
                "UPDATE autonomous_runs SET status=?,summary_json=? WHERE autonomous_run_id=?",
                (status, json.dumps(_json_safe(summary), sort_keys=True, allow_nan=False), run_id),
            )

    def update_autonomous_budget(self, run_id, budget):
        with self.connect() as db:
            db.execute(
                "UPDATE autonomous_runs SET budget_json=? WHERE autonomous_run_id=?",
                (json.dumps(_json_safe(budget), sort_keys=True), run_id),
            )

    def claim_autonomous_task(self, run_id, ordinal):
        """Atomically move one queued task to running; False if another worker has it."""
        with self.connect() as db:
            cursor = db.execute(
                """UPDATE autonomous_tasks
                   SET status='running', attempts=attempts+1, updated_at=?
                   WHERE autonomous_run_id=? AND ordinal=? AND status='queued'""",
                (_utc_now(), run_id, ordinal),
            )
            return cursor.rowcount == 1

    def update_autonomous_task(self, run_id, ordinal, status=None, selection=None,
                               investigation_id=None, detail=None, outcome=None,
                               attempts=None, increment_attempts=False):
        """Update the given task fields; None leaves a field unchanged."""
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM autonomous_tasks WHERE autonomous_run_id=? AND ordinal=?",
                (run_id, ordinal),
            ).fetchone()
            if row is None:
                return
            new_status = row["status"] if status is None else status
            new_selection = (row["selection_json"] if selection is None else
                             json.dumps(_json_safe(selection), sort_keys=True))
            new_investigation = (row["investigation_id"] if investigation_id is None
                                 else investigation_id)
            new_detail = row["detail"] if detail is None else detail
            new_outcome = (row["outcome_json"] if outcome is None else
                           json.dumps(_json_safe(outcome), sort_keys=True))
            new_attempts = (int(row["attempts"]) + (1 if increment_attempts else 0)
                            if attempts is None else int(attempts))
            db.execute(
                """UPDATE autonomous_tasks
                   SET status=?,selection_json=?,investigation_id=?,detail=?,outcome_json=?,
                       attempts=?,updated_at=?
                   WHERE autonomous_run_id=? AND ordinal=?""",
                (new_status, new_selection, new_investigation, new_detail, new_outcome,
                 new_attempts, _utc_now(), run_id, ordinal),
            )

    def get_autonomous_run(self, run_id):
        with self.connect() as db:
            run = db.execute(
                "SELECT * FROM autonomous_runs WHERE autonomous_run_id=?", (run_id,)
            ).fetchone()
            if run is None:
                return None
            tasks = db.execute(
                "SELECT * FROM autonomous_tasks WHERE autonomous_run_id=? ORDER BY ordinal",
                (run_id,),
            ).fetchall()
        result = dict(run)
        result["budget"] = json.loads(result.pop("budget_json"))
        result["summary"] = json.loads(result.pop("summary_json"))
        result["tasks"] = [{
            **dict(task),
            "selection": json.loads(task["selection_json"] or "{}"),
            "outcome": json.loads(task["outcome_json"] or "{}"),
        } for task in tasks]
        for task in result["tasks"]:
            task.pop("selection_json", None)
            task.pop("outcome_json", None)
        return result

    def autonomous_attempts(self, field, claim_id, exclude_run_id=None):
        with self.connect() as db:
            if exclude_run_id:
                rows = db.execute(
                    """SELECT t.status FROM autonomous_tasks t
                       WHERE lower(t.field)=lower(?) AND t.claim_id=?
                         AND t.autonomous_run_id<>?""",
                    (field, claim_id, exclude_run_id),
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT t.status FROM autonomous_tasks t
                       WHERE lower(t.field)=lower(?) AND t.claim_id=?""",
                    (field, claim_id),
                ).fetchall()
        failed_or_inconclusive = sum(
            1 for row in rows if row["status"] in ("failed", "inconclusive")
        )
        return len(rows), any(row["status"] == "completed" for row in rows), \
            any(row["status"] in ("queued", "running") for row in rows), \
            failed_or_inconclusive

    @staticmethod
    def _claim_dict(row):
        return {
            "id": row["claim_id"], "field": row["field"], "title": row["title"],
            "equation": row["equation"], "variables": json.loads(row["variables_json"]),
            "assumptions": json.loads(row["assumptions_json"]), "conditions": row["conditions"],
            "relation": json.loads(row["relation_json"]),
            "review_status": row["review_status"],
            "source": {"title": row["source_title"], "url": row["source_url"],
                       "organization": row["organization"], "type": row["source_type"],
                       "metadata": json.loads(row["source_metadata_json"])},
        }

    @staticmethod
    def relation_for(claim):
        if claim.get("review_status") == "unreviewed":
            return None
        rel = claim["relation"]
        if rel is None:
            return None
        return engine.Relation(
            engine.Feature.mono(rel["lhs"]),
            [(float(term["coefficient"]), engine.Feature.mono(term["powers"]))
             for term in rel["rhs"]],
        )

    def save_investigation(self, report):
        report = _json_safe(report)
        run_id = report["id"]
        with self.connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO investigations
                   (run_id,created_at,question,field,status,dataset_source,dataset_sha256,
                    parent_run_id,report_json)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (run_id, report["created_at"], report["question"], report["field"],
                 report["status"], report.get("dataset", {}).get("source"),
                 report.get("dataset", {}).get("sha256"),
                 report.get("parent_run_id"),
                 json.dumps(report, sort_keys=True, allow_nan=False)),
            )
            db.execute("DELETE FROM hypotheses WHERE run_id=?", (run_id,))
            db.execute("DELETE FROM events WHERE run_id=?", (run_id,))
            for ordinal, h in enumerate(report.get("hypotheses", [])):
                db.execute(
                    "INSERT INTO hypotheses VALUES (?,?,?,?,?)",
                    (run_id, ordinal, h["relation"], h["classification"],
                     json.dumps(h.get("validation", {}), sort_keys=True)),
                )
            for ordinal, event in enumerate(report.get("events", [])):
                db.execute(
                    "INSERT INTO events VALUES (?,?,?,?,?)",
                    (run_id, ordinal, event["stage"], event["status"], event["detail"]),
                )

    def history(self, limit=20):
        with self.connect() as db:
            rows = db.execute(
                "SELECT run_id,created_at,question,field,status,parent_run_id FROM investigations "
                "ORDER BY created_at DESC LIMIT ?", (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def search_investigations(self, query="", field=None, limit=20):
        query = query.strip().casefold()
        clauses, args = [], []
        if field and field.casefold() not in ("all", "general"):
            clauses.append("lower(i.field)=?")
            args.append(field.casefold())
        if query:
            clauses.append(
                "(instr(lower(i.question),?)>0 OR instr(lower(i.field),?)>0 OR "
                "instr(lower(i.status),?)>0 OR EXISTS ("
                "SELECT 1 FROM hypotheses h WHERE h.run_id=i.run_id AND "
                "(instr(lower(h.relation),?)>0 OR instr(lower(h.classification),?)>0)))"
            )
            args.extend([query] * 5)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        sql = (
            "SELECT DISTINCT i.run_id,i.created_at,i.question,i.field,i.status,i.parent_run_id "
            "FROM investigations i" + where + " ORDER BY i.created_at DESC LIMIT ?"
        )
        args.append(max(1, min(int(limit), 100)))
        with self.connect() as db:
            rows = db.execute(sql, args).fetchall()
        return [dict(row) for row in rows]

    def get_investigation(self, run_id):
        with self.connect() as db:
            row = db.execute("SELECT report_json FROM investigations WHERE run_id=?",
                             (run_id,)).fetchone()
        return json.loads(row["report_json"]) if row else None

    def latest_cached_dataset(self, source_type):
        source_markers = {
            "nasa_exoplanet_archive": "NASA Exoplanet Archive",
        }
        source_marker = source_markers.get(source_type)
        if source_marker is None:
            return None
        with self.connect() as db:
            rows = db.execute(
                "SELECT report_json FROM investigations WHERE dataset_source LIKE ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 100",
                (f"%{source_marker}%",),
            ).fetchall()
        for row in rows:
            report = json.loads(row["report_json"])
            dataset = report.get("dataset", {})
            provenance = dataset.get("provenance", {})
            snapshot = dataset.get("snapshot")
            if provenance.get("source_type") == source_type and snapshot:
                return report
        return None


class ArxivSearch:
    """Optional arXiv Atom API client; results are references, never extracted claims."""

    endpoint = "https://export.arxiv.org/api/query"

    def search(self, query, max_results=10, timeout=12):
        params = urllib.parse.urlencode({
            "search_query": f"all:{query}", "start": 0,
            "max_results": max(1, min(int(max_results), 50)),
        })
        url = f"{self.endpoint}?{params}"
        request = urllib.request.Request(url, headers={"User-Agent": "phy-discover/0.2"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read(2_000_000)
        root = ET.fromstring(payload)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        papers = []
        for item in root.findall("atom:entry", ns):
            papers.append({
                "title": " ".join((item.findtext("atom:title", default="", namespaces=ns)).split()),
                "summary": " ".join((item.findtext("atom:summary", default="", namespaces=ns)).split()),
                "published": item.findtext("atom:published", default="", namespaces=ns),
                "url": item.findtext("atom:id", default="", namespaces=ns),
                "authors": [a.findtext("atom:name", default="", namespaces=ns)
                            for a in item.findall("atom:author", ns)],
                "source": "arXiv API metadata; paper contents not reviewed",
            })
        return {"query": query, "retrieved_at": _utc_now(), "endpoint": url, "papers": papers}


class NasaExoplanetArchive:
    """Fetches tabular planet parameters from NASA Exoplanet Archive TAP."""

    endpoint = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    query = (
        "select pl_name,pl_orbper,pl_orbpererr1,pl_orbpererr2,"
        "pl_orbsmax,pl_orbsmaxerr1,pl_orbsmaxerr2,"
        "st_mass,st_masserr1,st_masserr2 from pscomppars "
        "where pl_orbper>0 and pl_orbsmax>0 and st_mass>0"
    )

    def fetch(self, limit=5000, timeout=20):
        query = f"{self.query} order by pl_name"
        url = self.endpoint + "?" + urllib.parse.urlencode(
            {"query": query, "format": "csv", "maxrec": max(1, min(int(limit), 50000))}
        )
        req = urllib.request.Request(url, headers={"User-Agent": "phy-discover/0.2"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = response.read(12_000_000).decode("utf-8-sig")
        rows = list(csv.DictReader(payload.splitlines()))
        selected = []
        for row in rows:
            try:
                period, semimajor, mass = (float(row[k]) for k in
                                           ("pl_orbper", "pl_orbsmax", "st_mass"))
            except (TypeError, ValueError, KeyError):
                continue
            if all(math.isfinite(x) and x > 0 for x in (period, semimajor, mass)):
                errors = {}
                for variable, columns in (
                    ("P", ("pl_orbpererr1", "pl_orbpererr2")),
                    ("a", ("pl_orbsmaxerr1", "pl_orbsmaxerr2")),
                    ("M", ("st_masserr1", "st_masserr2")),
                ):
                    pair = []
                    for column in columns:
                        try:
                            value = float(row.get(column, ""))
                            pair.append(abs(value) if math.isfinite(value) and abs(value) < 900 else None)
                        except (TypeError, ValueError):
                            pair.append(None)
                    errors[variable] = {"upper": pair[0], "lower": pair[1]}
                selected.append((row.get("pl_name", ""), period, semimajor, mass, errors))
        if len(selected) < 15:
            raise ValueError(f"NASA TAP returned only {len(selected)} usable rows; at least 15 are required")
        data = {
            "P": np.asarray([r[1] for r in selected]),
            "a": np.asarray([r[2] for r in selected]),
            "M": np.asarray([r[3] for r in selected]),
        }
        return data, {
            "source": "NASA Exoplanet Archive, Planetary Systems Composite Parameters",
            "source_type": "nasa_exoplanet_archive",
            "url": url, "retrieved_at": _utc_now(), "rows": len(selected),
            "columns": {"P": "pl_orbper (day)", "a": "pl_orbsmax (AU)",
                        "M": "st_mass (solar mass)"},
            "records": [r[0] for r in selected],
            "reported_uncertainties": {variable: [r[4][variable] for r in selected]
                                       for variable in ("P", "a", "M")},
            "uncertainties_used_in_fit": False,
            "limitations": [
                "Catalogued parameters are not raw observations; uncertainties are not used in fitting or candidate acceptance.",
                "The single-system mass approximation neglects the planet mass.",
                "Semi-major axes may be derived from period and stellar mass using Kepler's law; this catalog cannot independently validate that relationship.",
                "Archive catalog updates can change row counts and fit results.",
            ],
            "independent_validation": False,
        }


def _file_set_digest(paths):
    digest = hashlib.sha256()
    for item in paths:
        path = Path(item).expanduser()
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path, text):
    """Write text through a temporary file so a crash cannot leave a partial report."""
    path = Path(path)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, path)
    finally:
        if temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass


def _default_dataset_cache_dir(database):
    database = os.fspath(database)
    if database == ":memory:":
        return None
    path = Path(database).expanduser()
    return str(path.with_name(f"{path.stem}.dataset_cache").absolute())


def default_dataset_registry(cache_dir=None):
    """Built-in dataset discovery providers. Patch in tests to stay offline."""
    return datasets.default_registry(cache_dir=cache_dir)


def _default_memory_path(database, field):
    database = os.fspath(database)
    if database == ":memory:":
        return None
    path = Path(database).expanduser()
    slug = re.sub(r"[^a-z0-9]+", "-", str(field).casefold()).strip("-") or "general"
    return str(path.with_name(f"{path.stem}.{slug}.memory.json").absolute())


def _dataset_digest(result, original_input=None):
    if isinstance(original_input, (str, os.PathLike)):
        paths = [original_input]
    elif isinstance(original_input, (list, tuple)) and original_input and all(
        isinstance(item, (str, os.PathLike)) for item in original_input
    ):
        paths = list(original_input)
    else:
        paths = []
    if paths:
        return _file_set_digest(paths), "raw local file bytes (file names and contents)"
    mappings = None
    if isinstance(original_input, dict):
        mappings = [original_input]
    elif (isinstance(original_input, (list, tuple)) and original_input
          and all(isinstance(item, dict) for item in original_input)):
        mappings = list(original_input)
    if mappings is not None:
        digest = hashlib.sha256()
        for index, columns in enumerate(mappings):
            digest.update(f"experiment:{index}\0".encode("utf-8"))
            for name in sorted(columns):
                values = np.asarray(columns[name])
                digest.update(str(name).encode("utf-8") + b"\0")
                if values.dtype.kind in "biuf":
                    digest.update(values.astype("<f8", copy=False).tobytes())
                else:
                    digest.update(json.dumps(_json_safe(values.tolist()), sort_keys=True,
                                             separators=(",", ":"), allow_nan=False).encode("utf-8"))
        return digest.hexdigest(), "raw in-memory columns (numeric values canonicalized to float64)"
    digest = hashlib.sha256()
    bundle = result.bundle
    for name in sorted(bundle.full.cols):
        arr = np.asarray(bundle.full.cols[name], dtype="<f8")
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(arr.tobytes())
    return digest.hexdigest(), "analyzed finite numeric arrays after input cleaning"


def _column_snapshot(dataset, units=None, limit=10000):
    items = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    if not items:
        return None
    experiment_columns = []
    total_rows = 0
    for item in items:
        if isinstance(item, (str, os.PathLike)):
            table = engine._read_csv_table(os.fspath(item))
        elif isinstance(item, dict) or (
            hasattr(item, "to_dict") and hasattr(item, "columns")
        ):
            table = engine._table_from(item)
        else:
            return None
        columns = {str(name): np.asarray(values).tolist() for name, values in table.items()}
        lengths = {len(values) for values in columns.values() if isinstance(values, list)}
        if len(lengths) != 1:
            return None
        total_rows += next(iter(lengths), 0)
        if total_rows > limit:
            return None
        experiment_columns.append(columns)

    def clean(value):
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    if len(experiment_columns) == 1:
        return {
            "columns": {
                name: clean(values) for name, values in experiment_columns[0].items()
            },
            "units": dict(units or {}),
        }
    return {
        "experiments": [
            {"columns": {name: clean(values) for name, values in columns.items()}}
            for columns in experiment_columns
        ],
        "units": dict(units or {}),
    }


def _restore_snapshot(snapshot):
    def restore_columns(columns):
        restored = {}
        for name, values in columns.items():
            if isinstance(values, list) and all(
                value is None or isinstance(value, (int, float, bool)) for value in values
            ):
                restored[name] = np.asarray(
                    [np.nan if value is None else float(value) for value in values], dtype=float
                )
            else:
                restored[name] = np.asarray(values)
        return restored

    if "experiments" in snapshot:
        return [restore_columns(item["columns"]) for item in snapshot["experiments"]]
    return restore_columns(snapshot.get("columns", {}))


def _measurement_uncertainty_diagnostic(dataset, source_info):
    reported = (source_info or {}).get("reported_uncertainties")
    if not reported:
        return {"status": "unavailable", "reason": "No per-observation uncertainty metadata was supplied.",
                "used_for_fit_or_acceptance": False}
    try:
        p, a, mass = (np.asarray(dataset[key], float) for key in ("P", "a", "M"))
        errors = {
            key: [
                (float(item["upper"]) + float(item["lower"])) / 2
                if item.get("upper") is not None and item.get("lower") is not None else np.nan
                for item in reported[key]
            ]
            for key in ("P", "a", "M")
        }
        sp, sa, sm = (np.asarray(errors[key], float) for key in ("P", "a", "M"))
    except (AttributeError, KeyError, TypeError, ValueError):
        return {"status": "unavailable", "reason": "Uncertainty columns are missing or malformed.",
                "used_for_fit_or_acceptance": False}
    lengths = {len(x) for x in (p, a, mass, sp, sa, sm)}
    if len(lengths) != 1:
        return {"status": "unavailable", "reason": "Uncertainty metadata does not align with catalog rows.",
                "used_for_fit_or_acceptance": False}
    valid = (np.isfinite(p) & np.isfinite(a) & np.isfinite(mass)
             & np.isfinite(sp) & np.isfinite(sa) & np.isfinite(sm)
             & (p > 0) & (a > 0) & (mass > 0) & (sp >= 0) & (sa >= 0) & (sm >= 0))
    if valid.sum() < 3:
        return {"status": "unavailable",
                "reason": "Fewer than three rows have complete nonnegative uncertainty estimates.",
                "rows_with_uncertainties": int(valid.sum()), "used_for_fit_or_acceptance": False}
    predicted = 365.2568983 * a[valid] ** 1.5 / np.sqrt(mass[valid])
    residual = np.log(p[valid] / predicted)
    fractional_sigma = np.sqrt(
        (sp[valid] / p[valid]) ** 2
        + (1.5 * sa[valid] / a[valid]) ** 2
        + (0.5 * sm[valid] / mass[valid]) ** 2
    )
    usable = fractional_sigma > 0
    if usable.sum() < 3:
        return {"status": "unavailable", "reason": "Uncertainty estimates are zero or degenerate.",
                "rows_with_uncertainties": int(usable.sum()), "used_for_fit_or_acceptance": False}
    standardized = np.abs(residual[usable]) / fractional_sigma[usable]
    return {
        "status": "diagnostic_only",
        "method": "first-order log-space propagation using the mean of upper/lower errors",
        "rows_with_uncertainties": int(usable.sum()),
        "median_absolute_standardized_residual": float(np.median(standardized)),
        "fraction_within_one_sigma": float(np.mean(standardized <= 1)),
        "fraction_within_two_sigma": float(np.mean(standardized <= 2)),
        "used_for_fit_or_acceptance": False,
        "limitations": [
            "Assumes independent input errors and linearized propagation.",
            "Averages the reported asymmetric upper/lower errors.",
            "Does not account for catalog parameter covariances or model-derived semi-major axes.",
            "This is not independent validation or a calibrated goodness-of-fit probability.",
        ],
    }


def _align_measurement_uncertainties(dataset, uncertainty_columns):
    if uncertainty_columns is None:
        return None, None
    if not isinstance(uncertainty_columns, dict) or not uncertainty_columns:
        raise ValueError("measurement_uncertainties must be a non-empty object of 1-sigma arrays")
    if isinstance(dataset, (list, tuple)) and len(dataset) == 1:
        dataset = dataset[0]
    if dataset is None or isinstance(dataset, (list, tuple)):
        raise ValueError(
            "measurement_uncertainties currently require one CSV file or one in-memory dataset"
        )
    if isinstance(dataset, (str, os.PathLike)):
        table = engine._read_csv_table(os.fspath(dataset))
    else:
        table = engine._table_from(dataset)
    numeric = {
        name: np.asarray(values, dtype=float)
        for name, values in table.items()
        if np.asarray(values).dtype != object
    }
    if not numeric:
        raise ValueError("measurement_uncertainties need numeric dataset columns")
    lengths = {len(values) for values in numeric.values()}
    if len(lengths) != 1 or any(values.ndim != 1 for values in numeric.values()):
        raise ValueError("measurement_uncertainties require equal-length 1D dataset columns")
    rows = next(iter(lengths))
    coverage = {name: float(np.isfinite(values).mean()) for name, values in numeric.items()}
    retained = {name: values for name, values in numeric.items() if coverage[name] > 0.5}
    if not retained:
        raise ValueError("No numeric dataset columns are sufficiently complete for alignment")
    keep_rows = np.ones(rows, dtype=bool)
    for values in retained.values():
        keep_rows &= np.isfinite(values)

    aligned, raw = {}, {}
    for variable, raw_values in uncertainty_columns.items():
        if variable not in retained:
            raise ValueError(
                f"uncertainty variable {variable!r} must match a retained numeric dataset column"
            )
        try:
            values = np.asarray(raw_values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"uncertainty values for {variable!r} must be numeric") from exc
        if values.ndim != 1 or len(values) != rows:
            raise ValueError(
                f"uncertainty values for {variable!r} must align with the raw dataset rows"
            )
        if np.any(np.isinf(values)) or np.any(values[np.isfinite(values)] <= 0):
            raise ValueError(
                f"uncertainty values for {variable!r} must be positive and finite or missing"
            )
        raw[variable] = [
            float(value) if np.isfinite(value) else None for value in values
        ]
        aligned[variable] = [
            float(value) if np.isfinite(value) else None for value in values[keep_rows]
        ]
    return aligned, raw


def _uncertainty_digest(uncertainties):
    if uncertainties is None:
        return None
    payload = json.dumps(uncertainties, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _generic_measurement_uncertainty_diagnostic(entries, bundle, uncertainties):
    if not uncertainties:
        return {
            "status": "unavailable",
            "reason": "No per-observation response uncertainties were supplied.",
            "used_for_fit_or_acceptance": False,
        }
    diagnostics = []
    for entry in entries:
        response = entry.rel.lhs_var()
        if response not in uncertainties:
            continue
        if (entry.rel.lhs.kind != "m" or entry.rel.lhs.exps != {response: 1.0}):
            diagnostics.append({
                "relation": entry.rel.text(),
                "response_variable": response,
                "status": "unavailable",
                "reason": "Only a directly measured response variable is supported.",
            })
            continue
        sigma = np.asarray(uncertainties[response], dtype=float)
        observed = entry.rel.lhs.eval(bundle.full.cols)
        predicted = entry.rel.rhs_value(bundle.full.cols)
        usable = np.isfinite(observed) & np.isfinite(predicted) & np.isfinite(sigma) & (sigma > 0)
        if usable.sum() < 3:
            diagnostics.append({
                "relation": entry.rel.text(),
                "response_variable": response,
                "status": "unavailable",
                "rows_with_uncertainties": int(usable.sum()),
                "reason": "Fewer than three rows have positive, finite response uncertainties.",
            })
            continue
        standardized = np.abs(observed[usable] - predicted[usable]) / sigma[usable]
        diagnostics.append({
            "relation": entry.rel.text(),
            "response_variable": response,
            "status": "diagnostic_only",
            "rows_with_uncertainties": int(usable.sum()),
            "median_absolute_standardized_residual": float(np.median(standardized)),
            "fraction_within_one_sigma": float(np.mean(standardized <= 1)),
            "fraction_within_two_sigma": float(np.mean(standardized <= 2)),
        })
    if not any(item["status"] == "diagnostic_only" for item in diagnostics):
        return {
            "status": "unavailable",
            "reason": "No candidate had a usable uncertainty array for its response variable.",
            "hypotheses": diagnostics,
            "used_for_fit_or_acceptance": False,
        }
    return {
        "status": "diagnostic_only",
        "method": "absolute full-dataset response residual divided by supplied 1-sigma uncertainty",
        "hypotheses": diagnostics,
        "used_for_fit_or_acceptance": False,
        "limitations": [
            "The diagnostic uses the full dataset, including observations used for fitting; it is not independent validation.",
            "Only response uncertainty is used; predictor uncertainty and covariances are not propagated.",
            "No distributional calibration or goodness-of-fit probability is inferred.",
        ],
    }


def _candidate_classification(entry, threshold):
    if entry.stats["test"] > threshold:
        return "rejected"
    if entry.dim.startswith("INCONSISTENT"):
        return "rejected"
    if entry.cls == "KNOWN":
        return "rediscovered_relationship" if entry.source != "memory" else "known_relationship"
    if entry.stats["test"] >= threshold * 0.8:
        return "promising_hypothesis"
    return "supported_candidate"


def _hypothesis_dict(entry, threshold):
    st = entry.stats
    return {
        "relation": entry.rel.text(),
        "relation_model": engine.relation_to_dict(entry.rel),
        "implicit_form": entry.rel.implicit_text(),
        "classification": _candidate_classification(entry, threshold),
        "confidence": {
            "level": "low",
            "basis": "Uncalibrated assessment from this dataset's held-out fit and local catalog only.",
        },
        "discovery_method": entry.source,
        "variables": sorted(entry.rel.variables()),
        "physical_interpretation": "Empirical relationship among the measured variables; causality is not established.",
        "assumptions": ["Applicable only over the observed input ranges and experimental conditions."],
        "validation": {
            "train_median_relative_error": float(st["train"]),
            "validation_median_relative_error": float(st["val"]),
            "held_out_median_relative_error": float(st["test"]),
            "worst_validation_experiment_error": float(st["max_exp"]),
            "strategy": None,
            "final_holdout_used_for_selection": False,
            "dimensions": entry.dim,
            "residual_outlier_count": int(st["residual_outliers"]),
        },
        "competing_explanations": [],
        "limitations": list(entry.warn),
        "known_law_match": entry.cls == "KNOWN",
    }


def _recheck_prior_hypotheses(prior_hypotheses, bundle, current_digest,
                              parent_digest, dataset_provenance, threshold):
    if prior_hypotheses is None:
        return None
    same_dataset = bool(parent_digest and current_digest == parent_digest)
    declared_independence = dataset_provenance.get("independent_validation")
    results = []
    for hypothesis in prior_hypotheses:
        item = {
            "relation": hypothesis.get("relation", "unavailable"),
            "parent_classification": hypothesis.get("classification"),
            "coefficients_refit": False,
            "validation_strategy": bundle.validation_strategy,
        }
        model = hypothesis.get("relation_model")
        if not isinstance(model, dict):
            item.update(
                status="unavailable",
                reason="The prior report has no serialized equation for fixed-model testing.",
            )
            results.append(item)
            continue
        relation = engine.relation_from_dict(model)
        missing = sorted(relation.variables() - set(bundle.full.cols))
        if missing:
            item.update(
                status="unavailable",
                missing_variables=missing,
                reason="The continuation evidence does not contain every variable in this equation.",
            )
            results.append(item)
            continue
        stats = engine.evaluate_relation(relation, bundle)
        dimensions = engine.dim_status(relation, bundle)
        test_error = stats["test"]
        dimensionally_inconsistent = dimensions.startswith("INCONSISTENT")
        passes_screen = math.isfinite(test_error) and test_error <= threshold
        item.update(
            status=(
                "dimensionally_inconsistent" if dimensionally_inconsistent else
                "held_out_screen_pass" if passes_screen else "held_out_screen_fail"
            ),
            held_out_median_relative_error=test_error,
            maximum_validation_experiment_error=stats["max_exp"],
            comparison_threshold=threshold,
            dimensions=dimensions,
            passes_screen=bool(passes_screen and not dimensionally_inconsistent),
        )
        results.append(item)
    return {
        "status": "completed" if results else "no_prior_hypotheses",
        "parent_dataset_sha256": parent_digest,
        "continuation_dataset_sha256": current_digest,
        "same_dataset_digest": same_dataset,
        "independence_status": (
            "same_dataset_reused" if same_dataset else
            "caller_declared_independent" if declared_independence is True else
            "caller_declared_dependent" if declared_independence is False else
            "not_established"
        ),
        "independence_reason": dataset_provenance.get("independence_reason"),
        "interpretation": (
            "Prior equations were evaluated with saved coefficients unchanged on the continuation "
            "run's final holdout. A passing screen is not confirmation of a new physical law."
        ),
        "hypotheses": results,
    }


def _prediction_visualizations(entries, bundle, run_id, units=None, max_models=3, max_points=500):
    units = units or {}
    visualizations = []
    for index, entry in enumerate(entries[:max_models], start=1):
        observed = np.asarray(entry.rel.lhs.eval(bundle.test.cols), dtype=float)
        predicted = np.asarray(entry.rel.rhs_value(bundle.test.cols), dtype=float)
        valid = np.isfinite(observed) & np.isfinite(predicted)
        rows = np.flatnonzero(valid)
        if not rows.size:
            continue
        if rows.size > max_points:
            rows = rows[np.linspace(0, rows.size - 1, max_points, dtype=int)]
        lhs_variable = entry.rel.lhs_var() if entry.rel.is_explicit() else None
        axis_unit = units.get(lhs_variable) if lhs_variable else None
        unit_suffix = f" ({axis_unit})" if axis_unit else ""
        visualizations.append({
            "type": "observed_vs_predicted",
            "title": f"Observed vs predicted: {entry.rel.text()}",
            "file": f"phy_research_{run_id}_prediction_{index}.svg",
            "relation": entry.rel.text(),
            "description": (
                "Observed left-hand-side values and predictions from unchanged fitted "
                "coefficients on the final holdout; the diagonal indicates equality."
            ),
            "x_axis": f"Observed {entry.rel.lhs.text()}{unit_suffix}",
            "y_axis": f"Predicted right-hand side{unit_suffix}",
            "holdout_rows": int(bundle.test.n),
            "plotted_points": int(rows.size),
            "points": [
                {"observed": float(observed[row]), "predicted": float(predicted[row])}
                for row in rows
            ],
        })
    return visualizations


def render_prediction_svg(visualization, width=720, height=640):
    points = visualization.get("points", [])
    if not points:
        raise ValueError("An observed-versus-predicted plot needs finite data points")
    try:
        observed = np.asarray([point["observed"] for point in points], dtype=float)
        predicted = np.asarray([point["predicted"] for point in points], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Plot points must contain numeric observed and predicted values") from exc
    if (observed.ndim != 1 or predicted.ndim != 1 or len(observed) != len(predicted)
            or not np.all(np.isfinite(observed)) or not np.all(np.isfinite(predicted))):
        raise ValueError("Plot coordinates must be finite one-dimensional values")

    left, right, top, bottom = 82, 24, 58, 72
    plot_width = plot_height = min(width - left - right, height - top - bottom)
    low = float(min(np.min(observed), np.min(predicted)))
    high = float(max(np.max(observed), np.max(predicted)))
    span = high - low
    padding = 0.06 * span if span > 0 else max(abs(low) * 0.06, 1.0)
    low, high = low - padding, high + padding

    def x_pixel(value):
        return left + (value - low) / (high - low) * plot_width

    def y_pixel(value):
        return top + plot_height - (value - low) / (high - low) * plot_height

    grid = []
    for index in range(6):
        value = low + (high - low) * index / 5
        x, y = x_pixel(value), y_pixel(value)
        label = f"{value:.3g}"
        grid.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" '
            f'y2="{y:.2f}" stroke="#d8dee8"/>'
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" '
            f'y2="{top + plot_height}" stroke="#edf0f4"/>'
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-size="12">{label}</text>'
            f'<text x="{x:.2f}" y="{top + plot_height + 20}" text-anchor="middle" '
            f'font-size="12">{label}</text>'
        )
    circles = [
        f'<circle cx="{x_pixel(x):.2f}" cy="{y_pixel(y):.2f}" r="3.5" '
        'fill="#2878b5" fill-opacity="0.72"/>'
        for x, y in zip(observed, predicted)
    ]
    title = html.escape(str(visualization.get("title", "Observed vs predicted")))
    x_label = html.escape(str(visualization.get("x_axis", "Observed")))
    y_label = html.escape(str(visualization.get("y_axis", "Predicted")))
    diagonal = (
        f'<line x1="{x_pixel(low):.2f}" y1="{y_pixel(low):.2f}" '
        f'x2="{x_pixel(high):.2f}" y2="{y_pixel(high):.2f}" '
        'stroke="#b33b3b" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{title}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<text x="{width / 2:.2f}" y="28" text-anchor="middle" font-size="16">{title}</text>'
        + "".join(grid)
        + diagonal
        + "".join(circles)
        + f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" '
        f'y2="{top + plot_height}" stroke="#222"/>'
        + f'<text x="{left + plot_width / 2:.2f}" y="{height - 20}" '
        f'text-anchor="middle" font-size="14">{x_label}</text>'
        + f'<text x="20" y="{top + plot_height / 2:.2f}" '
        f'transform="rotate(-90 20 {top + plot_height / 2:.2f})" '
        f'text-anchor="middle" font-size="14">{y_label}</text>'
        '</svg>'
    )


def _write_visualization_files(report, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(report.get("id", ""))) or "report"
    written = []
    for index, visualization in enumerate(report.get("visualizations", []), start=1):
        if visualization.get("type") != "observed_vs_predicted":
            continue
        filename = f"phy_research_{safe_id}_prediction_{index}.svg"
        visualization["file"] = filename
        path = directory / filename
        path.write_text(render_prediction_svg(visualization), encoding="utf-8")
        written.append(path)
    return written


def _average_ranks(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranks


def _residual_association_screen(relation, bundle, min_rows=10, min_abs_rho=0.5):
    """Find unadjusted rank-association leads using only training observations."""
    train = bundle.train
    with np.errstate(all="ignore"):
        residual = np.asarray(relation.residual(train.cols), dtype=float)
    leads = []
    for variable in sorted(set(train.cols) - relation.variables()):
        values = np.asarray(train.cols[variable], dtype=float)
        valid = np.isfinite(residual) & np.isfinite(values)
        x, y = values[valid], residual[valid]
        if len(x) < min_rows or np.ptp(x) <= 1e-12 * max(1.0, float(np.max(np.abs(x)))):
            continue
        rho = float(np.corrcoef(_average_ranks(x), _average_ranks(y))[0, 1])
        if math.isfinite(rho) and abs(rho) >= min_abs_rho:
            leads.append({
                "variable": variable,
                "spearman_rho": rho,
                "rows": int(len(x)),
                "screen": "unadjusted rank association on training observations only",
                "interpretation": (
                    "exploratory lead only; confounding, multiple testing, and causality "
                    "were not assessed"
                ),
            })
    return sorted(leads, key=lambda item: abs(item["spearman_rho"]), reverse=True)


def _experiment_plan(entries, bundle, threshold):
    entries = [e for e in entries
               if _candidate_classification(e, threshold) != "rejected"]
    groups = {}
    for entry in entries:
        if entry.rel.is_explicit():
            groups.setdefault(entry.rel.lhs_var(), []).append(entry)
    if not groups:
        return {
            "status": "not_generated",
            "reason": "No explicit validated relation is available to design a targeted follow-up.",
            "performed": False,
        }
    target, models = max(groups.items(), key=lambda pair: len(pair[1]))
    models = models[:5]
    controls = sorted(set.union(*(e.rel.variables() for e in models)) - {target})
    if not controls:
        return {"status": "not_generated", "reason": "No controllable inputs are identified.",
                "performed": False}
    ranges = {}
    for variable in controls:
        vals = np.asarray(bundle.full.cols[variable], float)
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            continue
        scale = max(1.0, float(np.max(np.abs(vals))))
        if float(np.max(vals) - np.min(vals)) > 1e-12 * scale:
            ranges[variable] = vals
    controls = sorted(ranges)
    if not controls:
        return {
            "status": "not_generated",
            "reason": "No finite, varying control inputs are available in the observed data.",
            "performed": False,
        }
    settings = []
    for variable in controls:
        vals = ranges[variable]
        if np.all(vals > 0):
            points = np.exp(np.linspace(np.log(np.quantile(vals, .1)),
                                        np.log(np.quantile(vals, .9)), 3))
        else:
            points = np.linspace(np.quantile(vals, .1), np.quantile(vals, .9), 3)
        for value in np.unique(points):
            point = {}
            for other in controls:
                arr = ranges[other]
                point[other] = np.full(1, float(np.median(arr)))
            point[variable] = np.full(1, float(value))
            predictions = {}
            for model in models:
                try:
                    pred = float(np.asarray(model.rel.rhs_value(point)).reshape(-1)[0])
                except (KeyError, ValueError, FloatingPointError, OverflowError):
                    pred = None
                predictions[model.rel.text()] = pred if pred is not None and math.isfinite(pred) else None
            finite_predictions = np.asarray(
                [value for value in predictions.values() if value is not None], dtype=float
            )
            relative_spread = None
            if len(finite_predictions) >= 2:
                scale = float(np.median(np.abs(finite_predictions)))
                if scale > 1e-12:
                    relative_spread = float(
                        (np.max(finite_predictions) - np.min(finite_predictions)) / scale
                    )
            settings.append({"set": {k: float(v[0]) for k, v in point.items()},
                             "predictions": predictions,
                             "relative_prediction_spread": relative_spread,
                             "measurement_performed": False})
    has_competitors = len(models) > 1
    spread_threshold = 0.05
    if has_competitors:
        settings.sort(
            key=lambda item: (
                item["relative_prediction_spread"] is not None,
                item["relative_prediction_spread"] or 0.0,
            ),
            reverse=True,
        )
        best_spread = next(
            (s["relative_prediction_spread"] for s in settings
             if s["relative_prediction_spread"] is not None),
            None,
        )
        discrimination_status = (
            "candidate_models_separated_at_screened_settings"
            if best_spread is not None and best_spread >= spread_threshold
            else "no_material_disagreement_at_screened_settings"
        )
        design_objective = (
            "Rank observed-range settings by relative spread among point predictions; "
            "this screening score does not account for measurement uncertainty or cost."
        )
    else:
        best_spread = None
        discrimination_status = "no_competing_hypotheses"
        design_objective = (
            "Collect replicated measurements across the observed range; "
            "no competing candidate was available."
        )
    return {
        "status": "proposed",
        "target_to_measure": target,
        "controls_to_set": controls,
        "settings": settings,
        "controls": [
            "Replicate measurements at each proposed setting and record instrument uncertainty.",
            "Randomize measurement order and hold unlisted conditions fixed.",
            "These are proposals, not observations; no measurements were fabricated.",
            "Review instrument precision, safety, and experimental constraints before use.",
        ],
        "design_objective": design_objective,
        "discrimination_status": discrimination_status,
        "best_relative_prediction_spread": best_spread,
        "relative_spread_threshold": spread_threshold,
        "screening_range": "10th–90th percentiles of observed control values; no extrapolation",
        "limitations": [
            "Prediction spread is a heuristic based on fitted point predictions, not a power calculation.",
            "Measurement uncertainty, instrument limits, safety, cost, and unmeasured confounders are not modeled.",
        ],
        "performed": False,
    }


def run_investigation(question, field="general", dataset=None, units=None, source=None,
                      database="phy_research.sqlite3", memory=None, seed=42,
                      accept_err=0.02, arxiv_query=None, progress=None,
                      parent_run_id=None, inherited_provenance=None, outputs=None,
                      dataset_provenance=None, measurement_uncertainties=None,
                      prior_hypotheses=None, parent_dataset_sha256=None,
                      deadline=None):
    """Execute a bounded evidence → discovery → validation → report workflow.

    `deadline` is a `time.monotonic()` value; when reached, the run raises
    RuntimeBudgetExhausted instead of saving a partial report.
    """
    if not 0 < accept_err < 1:
        raise ValueError("accept_err must be between 0 and 1")
    if outputs is not None:
        if (isinstance(outputs, str) or not isinstance(outputs, (list, tuple))
                or not outputs or any(not isinstance(output, str) or not output for output in outputs)):
            raise ValueError("outputs must be a non-empty list of variable names")
        if len(set(outputs)) != len(outputs):
            raise ValueError("outputs must not contain duplicate variable names")
        outputs = list(outputs)
    if source == "nasa-exoplanets" and outputs is not None and outputs != ["P"]:
        raise ValueError("The NASA exoplanet source currently supports output variable P only")
    if dataset_provenance is not None and not isinstance(dataset_provenance, dict):
        raise ValueError("dataset_provenance must be a JSON object")
    dataset_provenance = dict(dataset_provenance or {})
    if ("independent_validation" in dataset_provenance
            and not isinstance(dataset_provenance["independent_validation"], bool)):
        raise ValueError("dataset_provenance.independent_validation must be boolean")
    if ("independence_reason" in dataset_provenance
            and not isinstance(dataset_provenance["independence_reason"], str)):
        raise ValueError("dataset_provenance.independence_reason must be a string")
    data_kind = dataset_provenance.get("data_kind")
    if data_kind is not None and data_kind not in (
        "observed", "observational", "experimental", "published",
        "published_observational", "published_experimental", "catalogue",
        "simulated", "user_provided_unclassified",
    ):
        raise ValueError(
            "dataset_provenance.data_kind must be an observed, experimental, published, "
            "catalogue, simulated, or user_provided_unclassified classification"
        )
    if measurement_uncertainties is not None and source is not None:
        raise ValueError("measurement_uncertainties are supported for local datasets, not external sources")
    measurement_uncertainties, uncertainty_input = _align_measurement_uncertainties(
        dataset, measurement_uncertainties
    )
    uncertainty_digest = _uncertainty_digest(uncertainty_input)
    memory_disabled = memory is False
    if memory_disabled:
        memory = None
    elif memory is None:
        memory = _default_memory_path(database, field)
    memory_path = (
        memory.path if isinstance(memory, engine.Memory)
        else os.fspath(memory) if memory is not None else None
    )
    def notify(stage, detail):
        if progress is not None:
            progress(stage, detail)

    _check_deadline(deadline)
    repo = ResearchRepository(database)
    run_id = str(uuid.uuid4())
    events = []
    if parent_run_id:
        events.append({"stage": "continuation", "status": "started",
                       "detail": f"Continuing investigation {parent_run_id}."})
    references = repo.search(query="", field=field, limit=100)
    background_concepts = _concept_context(repo, question, field)
    events.append({"stage": "knowledge", "status": "complete",
                   "detail": (
                       f"Loaded {len(references)} sourced local equation records and "
                       f"{len(background_concepts)} relevant sourced concepts."
                   )})
    notify(
        "knowledge",
        f"loaded {len(references)} local equation records and "
        f"{len(background_concepts)} relevant concepts",
    )

    source_info = None
    notes = []
    _check_deadline(deadline)
    if source == "nasa-exoplanets":
        notify("evidence", "querying NASA Exoplanet Archive TAP")
        try:
            dataset, source_info = NasaExoplanetArchive().fetch()
            events.append({"stage": "evidence_retrieval", "status": "complete",
                           "detail": f"Retrieved {source_info['rows']} records from {source_info['source']}."})
            notify("evidence", f"retrieved {source_info['rows']} catalog records")
        except (urllib.error.URLError, TimeoutError, ValueError, csv.Error) as exc:
            notes.append(f"NASA Exoplanet Archive retrieval unavailable: {exc}")
            events.append({"stage": "evidence_retrieval", "status": "unavailable",
                           "detail": notes[-1]})
            cached = repo.latest_cached_dataset("nasa_exoplanet_archive")
            if cached:
                cached_dataset = _restore_snapshot(cached.get("dataset", {}).get("snapshot", {}))
                if cached_dataset:
                    dataset = cached_dataset
                    source_info = dict(cached["dataset"].get("provenance", {}))
                    original_source = source_info.get(
                        "original_source", source_info.get("source", "NASA archive")
                    )
                    source_info["original_source"] = original_source
                    source_info["source"] = f"cached snapshot: {original_source}"
                    source_info["cache_fallback"] = True
                    source_info["cache_used_at"] = _utc_now()
                    source_info.setdefault("cached_from_investigation", cached["id"])
                    source_info["cache_reused_from_investigation"] = cached["id"]
                    fallback_note = (
                        f"Using cached NASA data originally retrieved in investigation "
                        f"{source_info['cached_from_investigation']} via saved snapshot "
                        f"{cached['id']} "
                        f"(retrieved {source_info.get('retrieved_at', 'at an unknown time')}); "
                        "the archive was not refreshed."
                    )
                    notes.append(fallback_note)
                    events[-1]["status"] = "cached_fallback"
                    events[-1]["detail"] = f"{notes[0]} {fallback_note}"
                    notify("evidence", events[-1]["detail"])
                else:
                    notify("evidence", notes[-1])
            else:
                notify("evidence", notes[-1])
    elif source:
        raise ValueError(f"Unsupported evidence source: {source}")
    if dataset is not None and source_info is None and inherited_provenance:
        source_info = dict(inherited_provenance)
        source_info["source"] = f"reused snapshot from {source_info.get('source', 'prior dataset')}"
        source_info["reused_from_investigation"] = parent_run_id
    if source_info is not None and dataset_provenance:
        source_info["external_provenance"] = _json_safe(dataset_provenance)

    literature = None
    _check_deadline(deadline)
    if arxiv_query:
        notify("literature", "retrieving arXiv metadata; papers will not be treated as reviewed claims")
        try:
            literature = ArxivSearch().search(arxiv_query)
            events.append({"stage": "literature_metadata", "status": "complete",
                           "detail": f"Retrieved {len(literature['papers'])} arXiv metadata records; paper claims were not reviewed."})
            notify("literature", f"retrieved {len(literature['papers'])} metadata records")
        except (urllib.error.URLError, TimeoutError, ET.ParseError) as exc:
            notes.append(f"arXiv metadata retrieval unavailable: {exc}")
            events.append({"stage": "literature_metadata", "status": "unavailable",
                           "detail": notes[-1]})
            notify("literature", notes[-1])

    if dataset is None:
        report = {
            "schema_version": 1, "id": run_id, "parent_run_id": parent_run_id,
            "created_at": _utc_now(),
            "question": question, "field": field, "status": "inconclusive",
            "background": references, "background_concepts": background_concepts, "gap": {
                "status": "not_assessed",
                "summary": "No empirical dataset was available; absence of data is not evidence of a research gap.",
                "known": [r["title"] for r in references],
                "unexplained": None,
                "evidence": [],
                "why_it_matters": None,
                "confidence": {"level": "none", "basis": "No empirical observations were analyzed."},
                "missing_evidence": [
                    "A traceable dataset with measurement units, experimental conditions, and independent observations."
                ],
            },
            "hypotheses": [],
            "validation": {
                "status": "not_run",
                "measurement_uncertainty": {"status": "not_run"},
                **({
                    "prior_hypothesis_rechecks": {
                        "status": "unavailable",
                        "reason": "No continuation dataset was available to test the prior equations.",
                    },
                } if prior_hypotheses is not None else {}),
            },
            "experiment_plan": {"status": "blocked",
                                "reason": "A candidate model and empirical ranges are required.",
                                "performed": False},
            "dataset": {"source": None, "data_kind": "none", "rows": 0, "sha256": None},
            "literature_metadata": literature, "notes": notes, "events": events,
            "reproducibility": {"seed": seed, "accept_err": accept_err,
                                "input_configuration": {"question": question, "field": field,
                                                        "units": units, "outputs": outputs,
                                                        "dataset_provenance": dataset_provenance,
                                                        "memory_path": memory_path,
                                                        "memory_enabled": not memory_disabled}},
            "research_memory": {
                "path": memory_path,
                "updated": False,
                "reason": (
                    "Persistent discovery memory was disabled for this run."
                    if memory_disabled else
                    "No empirical dataset was available."
                ),
            },
            "limitations": ["No data were analyzed; no research gap or physical finding is asserted."],
        }
        report = _json_safe(report)
        repo.save_investigation(report)
        notify("complete", "investigation is inconclusive; no empirical evidence was available")
        return report

    known = []
    known_claims = []
    nasa_data = bool(source_info and source_info.get("source_type") == "nasa_exoplanet_archive")
    non_independent_data = nasa_data or dataset_provenance.get("independent_validation") is False
    kepler_claim = next((r for r in references if r["id"] == "kepler-third-law"), None)
    if nasa_data and kepler_claim:
        # The archive's period, semi-major axis, and stellar mass are reported in
        # days, AU, and solar masses. Compare only the explicitly documented
        # negligible-planet-mass approximation in those units.
        relation = engine.Relation(
            engine.Feature.mono({"P": 1}),
            [(365.2568983, engine.Feature.mono({"a": 1.5, "M": -0.5}))],
        )
        known.append(relation)
        known_claims.append((kepler_claim, relation))
    elif units:
        variables = set(units)
        for record in references:
            relation = repo.relation_for(record)
            if relation is None:
                continue
            symbols = set(relation.variables())
            expected_units = {k: v["unit"] for k, v in record["variables"].items()}
            if symbols <= variables and all(units.get(k) == expected_units[k] for k in symbols):
                known.append(relation)
                known_claims.append((record, relation))
    dims = {}
    if nasa_data:
        dims = {"P": (0, 0, 1), "a": (0, 1, 0), "M": (1, 0, 0)}
    elif units:
        for variable, unit in units.items():
            dimension = engine.parse_units(unit)
            if dimension is not None:
                dims[variable] = dimension
    if len(dims) < 2:
        dims = None
    base_dims = engine.BASE_UNITS if dims else None
    if nasa_data:
        engine_outputs = ["P"]
    else:
        engine_outputs = outputs
    engine_data = dataset
    if isinstance(dataset, os.PathLike):
        engine_data = os.fspath(dataset)
    elif isinstance(dataset, (list, tuple)):
        engine_data = [os.fspath(item) if isinstance(item, os.PathLike) else item
                       for item in dataset]
    notify("analysis", "running candidate search with an untouched final holdout")
    _check_deadline(deadline)
    if deadline is not None:
        engine.set_deadline(max(0.0, deadline - time.monotonic()))
    try:
        result = engine.discover(
            engine_data, outputs=engine_outputs, dims=dims, base_dims=base_dims, known=known,
            seed=seed, verbose=False, priors=False, memory=memory, name=question[:80],
            domain=field, commit=not non_independent_data, accept_err=accept_err,
        )
    except engine.DiscoveryCancelled as exc:
        raise RuntimeBudgetExhausted("Discovery engine time budget exhausted") from exc
    finally:
        if deadline is not None:
            engine.clear_deadline()
    digest, digest_scope = _dataset_digest(result, dataset)
    prior_hypothesis_rechecks = _recheck_prior_hypotheses(
        prior_hypotheses, result.bundle, digest, parent_dataset_sha256,
        dataset_provenance, accept_err,
    )
    same_parent_dataset = bool(parent_dataset_sha256 and digest == parent_dataset_sha256)
    if nasa_data or same_parent_dataset:
        independent_validation = False
        independence_basis = (
            "The continuation reuses the parent dataset digest."
            if same_parent_dataset else
            "NASA catalog parameters are not treated as independent measurements."
        )
    elif "independent_validation" in dataset_provenance:
        independent_validation = dataset_provenance["independent_validation"]
        independence_basis = "Caller-supplied provenance metadata."
    else:
        independent_validation = None
        independence_basis = "Independence was not established from the supplied metadata."
    data_variables = set(result.bundle.variables)
    catalog_models = []
    for claim, relation in known_claims:
        if not relation.variables() <= data_variables:
            continue
        stats = engine.evaluate_relation(relation, result.bundle)
        dimensions = engine.dim_status(relation, result.bundle)
        if dimensions.startswith("INCONSISTENT"):
            classification = "rejected_dimensional_inconsistency"
        elif not engine.accept(stats, result.engine.cfg):
            classification = "rejected_development_validation"
        elif stats["test"] > accept_err:
            classification = "rejected_final_holdout"
        else:
            classification = "known_relationship_supported_on_dataset"
        if non_independent_data and classification == "known_relationship_supported_on_dataset":
            classification = "known_relationship_consistency_only"
        catalog_models.append({
            "id": claim["id"], "title": claim["title"], "equation": claim["equation"],
            "relation": relation.text(), "target": relation.lhs_var(),
            "classification": classification,
            "source": claim["source"],
            "train_error": float(stats["train"]), "validation_error": float(stats["val"]),
            "held_out_error": float(stats["test"]),
            "worst_validation_experiment_error": float(stats["max_exp"]),
            "dimensions": dimensions,
            "validation_strategy": result.bundle.validation_strategy,
            "independent_dataset_validation": dataset_provenance.get(
                "independent_validation", False if nasa_data else None
            ),
            "residual_association_leads": _residual_association_screen(relation, result.bundle),
            "residual_association_screen_settings": {
                "method": "Spearman rank association, unadjusted, training split only",
                "minimum_complete_rows": 10,
                "minimum_absolute_spearman_rho": 0.5,
            },
        })
    if measurement_uncertainties is None:
        uncertainty_diagnostic = _measurement_uncertainty_diagnostic(
            dataset, source_info if nasa_data else None
        )
    else:
        uncertainty_diagnostic = _generic_measurement_uncertainty_diagnostic(
            result.entries, result.bundle, measurement_uncertainties
        )
    hypotheses = [_hypothesis_dict(e, accept_err) for e in result.entries]
    for i, h in enumerate(hypotheses):
        h["validation"]["strategy"] = result.bundle.validation_strategy
        if nasa_data:
            h["validation"]["data_independence"] = (
                "not independent: catalog parameters may be derived from the relationship"
            )
        elif dataset_provenance.get("independent_validation") is False:
            reason = dataset_provenance.get(
                "independence_reason", "the supplied data are not independent of the tested relation"
            )
            h["validation"]["data_independence"] = f"not independent: {reason}"
        else:
            h["validation"]["data_independence"] = (
                "not established beyond the internal holdout split"
            )
        if nasa_data:
            if h["classification"] == "rediscovered_relationship":
                h["classification"] = "known_relationship"
            elif h["classification"] == "supported_candidate":
                h["classification"] = "promising_hypothesis"
            h["confidence"] = {
                "level": "low",
                "basis": "Catalog parameters may be mathematically derived from the tested relationship.",
            }
            h["limitations"].append(
                "NASA catalog consistency is not independent experimental validation; semi-major-axis values may use Kepler's law."
            )
        elif (dataset_provenance.get("independent_validation") is False
              and h["classification"] == "supported_candidate"):
            h["classification"] = "promising_hypothesis"
            h["confidence"] = {
                "level": "low",
                "basis": "The supplied provenance marks the tested quantities as non-independent.",
            }
            h["limitations"].append(
                "This candidate is not supported as an empirical relationship because the supplied data are not independent of the tested inputs."
            )
        matched = []
        if h["known_law_match"]:
            if nasa_data and any(r["id"] == "kepler-third-law" for r in references):
                matched = [r for r in references if r["id"] == "kepler-third-law"]
            else:
                for claim in references:
                    relation = repo.relation_for(claim)
                    if relation is not None and engine.terms_match(
                        result.entries[i].rel.terms(), relation.terms()
                    ):
                        matched.append(claim)
        h["known_law_matches"] = [
            {"id": claim["id"], "title": claim["title"], "source": claim["source"]}
            for claim in matched
        ]
        if matched and dataset_provenance.get("independent_validation") is False:
            h["classification"] = "known_relationship"
            h["confidence"] = {
                "level": "low",
                "basis": "The supplied provenance marks the tested quantities as non-independent.",
            }
            h["limitations"].append(
                "This known-equation match is a consistency check because the supplied data are not independent of the tested relationship."
            )
        h["competing_explanations"] = [
            other.rel.text() for j, other in enumerate(result.entries)
            if j != i and other.rel.lhs_var() == result.entries[i].rel.lhs_var()
        ] if result.entries[i].rel.is_explicit() else []
        # A local equation match is not a comprehensive literature search.
        h["limitations"].append("Known-equation comparison is limited to the local curated knowledge base.")
    if source_info:
        source_info["sha256"] = digest
        source_info["digest_scope"] = digest_scope
    elif (isinstance(dataset, (str, os.PathLike))
          or (isinstance(dataset, (list, tuple)) and dataset
              and all(isinstance(item, (str, os.PathLike)) for item in dataset))):
        paths = [dataset] if isinstance(dataset, (str, os.PathLike)) else list(dataset)
        source_info = {
            "source": "user-provided local dataset",
            "files": [str(Path(p).resolve()) for p in paths],
            "sha256": digest, "digest_scope": digest_scope,
            "source_file_sha256": digest,
        }
    else:
        source_info = {"source": "user-provided in-memory dataset", "sha256": digest,
                       "digest_scope": digest_scope}
    if dataset_provenance:
        source_info["external_provenance"] = _json_safe(dataset_provenance)
        if dataset_provenance.get("source_label"):
            source_info["source"] = str(dataset_provenance["source_label"])
    if data_kind:
        source_info["data_kind"] = data_kind
    elif nasa_data:
        source_info["data_kind"] = "catalogue"
    else:
        source_info.setdefault("data_kind", "user_provided_unclassified")

    known_matches = [h for h in hypotheses
                     if h["classification"] in ("rediscovered_relationship", "known_relationship")]
    known_matches += [
        {"relation": model["relation"], "classification": model["classification"],
         "known_law_match": True}
        for model in catalog_models
        if model["classification"] in (
            "known_relationship_supported_on_dataset", "known_relationship_consistency_only"
        )
    ]
    candidate = [h for h in hypotheses
                 if h["classification"] in ("supported_candidate", "promising_hypothesis")]
    rejected = [h for h in hypotheses if h["classification"] == "rejected"]
    known_baselines = [model for model in catalog_models
                       if math.isfinite(model["held_out_error"])]
    known_model_failures = [model for model in known_baselines
                            if model["held_out_error"] > accept_err]
    model_failure_leads = sorted({
        lead["variable"]
        for model in known_model_failures
        for lead in model["residual_association_leads"]
    })
    model_discrepancies = []
    for entry, hypothesis in zip(result.entries, hypotheses):
        if (hypothesis["classification"] != "supported_candidate"
                or not entry.rel.is_explicit()):
            continue
        for baseline in known_baselines:
            if baseline["target"] != entry.rel.lhs_var():
                continue
            known_error = float(baseline["held_out_error"])
            candidate_error = float(entry.stats["test"])
            if (known_error > accept_err and candidate_error <= accept_err
                    and known_error - candidate_error >= max(0.005, accept_err * 0.25)
                    and known_error >= 2 * max(candidate_error, 1e-9)):
                model_discrepancies.append({
                    "known_model": baseline["relation"],
                    "candidate_model": entry.rel.text(),
                    "known_model_held_out_error": known_error,
                    "candidate_held_out_error": candidate_error,
                    "residual_association_leads": baseline["residual_association_leads"],
                })
    if non_independent_data and known_matches:
        gap = {
            "status": "known_relation_consistency_only",
            "summary": (
                "Catalog parameters are consistent with a locally known relationship, but this "
                "source may derive semi-major axis from period and stellar mass; independent "
                "validation is not established."
                if nasa_data else
                "The supplied provenance marks the tested quantities as non-independent of this "
                "relationship; the match is only a consistency check, not empirical validation."
            ),
            "known": [r["title"] for r in references],
            "unexplained": [h["relation"] for h in candidate],
            "evidence": [h["relation"] for h in known_matches],
            "why_it_matters": None,
            "confidence": {
                "level": "low",
                "basis": "Catalog parameter consistency can be circular and is not an independent experiment.",
            },
            "missing_evidence": [
                "Raw orbital observations with independently determined period, semi-major axis, and stellar mass.",
            ],
        }
    elif model_discrepancies and not non_independent_data:
        discrepancy_leads = sorted({
            lead["variable"]
            for item in model_discrepancies
            for lead in item["residual_association_leads"]
        })
        lead_clause = (
            f" and residual co-variation with {', '.join(discrepancy_leads)}"
            if discrepancy_leads else ""
        )
        gap = {
            "status": "candidate_model_discrepancy",
            "summary": "A supported candidate substantially improves held-out error over a locally catalogued model; this is a model-discrepancy signal, not a discovery or literature-gap claim.",
            "known": [r["title"] for r in references],
            "unexplained": [item["candidate_model"] for item in model_discrepancies],
            "evidence": model_discrepancies,
            "why_it_matters": "The established model may omit variables or conditions relevant to this dataset.",
            "testable_question": (
                f"Does the improvement{lead_clause} persist in a separately collected "
                "experiment under controlled conditions?"
            ),
            "confidence": {
                "level": "low",
                "basis": "Heuristic error comparison on one dataset; not calibrated and not a literature search.",
            },
            "missing_evidence": [
                "Independent replication with measurement uncertainties and explicit controls.",
                "Literature review beyond the bundled equation catalog.",
            ],
        }
    elif known_model_failures and not non_independent_data:
        gap = {
            "status": "known_model_mismatch_requires_investigation",
            "summary": "A sourced catalog model exceeds the configured held-out error threshold. This may indicate missing conditions, measurement/systematic effects, or model inadequacy; it is not evidence of new physics.",
            "known": [r["title"] for r in references],
            "unexplained": [model["equation"] for model in known_model_failures],
            "evidence": [
                {"equation": model["equation"],
                 "held_out_error": model["held_out_error"],
                 "validation_error": model["validation_error"],
                 "dimensions": model["dimensions"],
                 "training_residual_association_leads": model["residual_association_leads"]}
                for model in known_model_failures
            ],
            "why_it_matters": "The data may lie outside the equation's assumptions or expose an unmodeled effect.",
            "testable_question": (
                "After checking the model assumptions and calibration, do residuals from the "
                f"known equation co-vary with {', '.join(model_failure_leads)} in a controlled, "
                "independently collected repeat?"
                if model_failure_leads else
                "Do residuals persist in a controlled, independently collected repeat after "
                "checking model assumptions and calibration?"
            ),
            "confidence": {
                "level": "low",
                "basis": "A single dataset's held-out residuals do not identify their physical cause.",
            },
            "missing_evidence": [
                "Independent replication with measurement uncertainties and explicit applicability conditions.",
                "Review of instrument calibration and data-processing provenance.",
            ],
        }
    elif candidate:
        gap = {
            "status": ("catalog_pattern_requires_independent_data" if non_independent_data
                       else "candidate_requires_literature_review"),
            "summary": ("A candidate relationship remains in data marked non-independent of the tested relationship."
                        if non_independent_data else
                        "A fitted relationship remains after local catalog comparison, but no supported discrepancy against a relevant known model was established. This is not evidence of a research gap."),
            "known": [r["title"] for r in references],
            "unexplained": [h["relation"] for h in candidate],
            "evidence": [
                {"relation": h["relation"],
                 "held_out_error": h["validation"]["held_out_median_relative_error"],
                 "dimensions": h["validation"]["dimensions"]}
                for h in candidate
            ],
            "why_it_matters": "The candidate may summarize the measured response within this dataset's conditions and range.",
            "confidence": {"level": "low",
                           "basis": "Candidate selection uses this dataset and the bundled catalog only; not a literature-gap probability."},
            "missing_evidence": [
                "Independent replication with a separately collected dataset.",
                "Literature review beyond the bundled equation catalog.",
            ],
        }
    elif known_matches:
        gap = {
            "status": "no_gap_identified_in_available_evidence",
            "summary": "The measured relationships match locally catalogued physics; no unexplained residual pattern was established.",
            "known": [r["title"] for r in references],
            "unexplained": [], "evidence": [h["relation"] for h in known_matches],
            "why_it_matters": None,
            "confidence": {
                "level": "low",
                "basis": "A catalog match is not independent confirmation or a complete literature search.",
            },
            "missing_evidence": ["Broader literature comparison is still required to claim completeness."],
        }
    else:
        gap = {
            "status": "inconclusive",
            "summary": "No validated candidate was established from the available observations.",
            "known": [r["title"] for r in references], "unexplained": [],
            "evidence": [{"rejected_candidates": len(rejected)}],
            "why_it_matters": None,
            "confidence": {
                "level": "none",
                "basis": "No relationship passed the available validation protocol.",
            },
            "missing_evidence": ["More informative or independent observations may be needed."],
        }
    if non_independent_data:
        plan = {
            "status": "blocked",
            "reason": (
                "The supplied evidence is not independent of the tested relationship; "
                "a follow-up design based on it would be circular."
            ),
            "performed": False,
        }
    else:
        plan = _experiment_plan(result.entries, result.bundle, accept_err)
    notify("validation", f"evaluated {len(hypotheses)} candidates; final holdout was not used for selection")
    status = "analysis_complete" if hypotheses else "inconclusive"
    snapshot_units = units or (source_info.get("columns", {}) if source_info else {})
    input_snapshot = _column_snapshot(dataset, snapshot_units)
    visualizations = _prediction_visualizations(
        result.entries, result.bundle, run_id, snapshot_units
    )
    report = {
        "schema_version": 1, "id": run_id, "parent_run_id": parent_run_id,
        "created_at": _utc_now(),
        "question": question, "field": field, "status": status,
        "background": references, "background_concepts": background_concepts,
        "gap": gap, "hypotheses": hypotheses,
        "visualizations": visualizations,
        "validation": {
            "status": "completed" if hypotheses else "no_candidates",
            "strategy": result.bundle.validation_strategy,
            "final_holdout_used_for_selection": False,
            "independent_dataset_validation": independent_validation,
            "independence_basis": independence_basis,
            "measurement_uncertainty": uncertainty_diagnostic,
            "prior_hypothesis_rechecks": prior_hypothesis_rechecks,
            "catalog_model_comparisons": catalog_models,
            "acceptance_error_threshold": accept_err,
            "rows": int(result.bundle.full.n),
            "experiments": int(result.bundle.full.n_exp),
            "result_summary": result.summary(),
            "counts": result.counts(),
        },
        "experiment_plan": plan,
        "dataset": {"source": source_info["source"], "data_kind": source_info["data_kind"],
                    "provenance": source_info,
                    "units": snapshot_units,
                    "rows": int(result.bundle.full.n), "experiments": int(result.bundle.full.n_exp),
                    "sha256": digest, "digest_scope": digest_scope,
                    "snapshot": input_snapshot,
                    "snapshot_status": (
                        "available" if input_snapshot is not None
                        else "omitted_above_row_limit_or_unsupported"
                    ),
                    "measurement_uncertainties": uncertainty_input,
                    "measurement_uncertainties_sha256": uncertainty_digest},
        "literature_metadata": literature, "notes": notes, "events": events + [
            {"stage": "hypothesis_generation", "status": "complete",
             "detail": f"Discovery engine produced {len(hypotheses)} validation candidates."},
            {"stage": "validation", "status": "completed" if hypotheses else "inconclusive",
             "detail": "Train/validation selection is separate from the final holdout."},
            {"stage": "experiment_design", "status": plan["status"],
             "detail": plan.get("reason", "Proposed conditions are unperformed and not measurements.")},
        ],
        "reproducibility": {
            "seed": seed, "accept_err": accept_err, "engine": "phy_discover",
            "validation_strategy": result.bundle.validation_strategy,
            "input_configuration": {"question": question, "field": field, "source": source,
                                    "units": units, "outputs": outputs,
                                    "dataset_provenance": dataset_provenance,
                                    "memory_path": memory_path,
                                    "memory_enabled": not memory_disabled,
                                    "measurement_uncertainties_sha256": uncertainty_digest},
        },
        "research_memory": {
            "path": memory_path,
            "updated": bool(memory_path and not memory_disabled and not non_independent_data),
            "reason": (
                "Persistent discovery memory was disabled for this run."
                if memory_disabled else
                "Findings from explicitly non-independent evidence are not committed to discovery memory."
                if non_independent_data else
                "Validated discoveries and falsifications are persisted by the formula engine."
                if memory_path else
                "No persistent memory file was configured."
            ),
        },
        "limitations": [
            "Catalog claims are curated pointers; source pages and all scientific assumptions should be reviewed before use.",
            "The bundled equation catalog is small and is not a substitute for literature review.",
            "The discovery engine does not weight fits or candidate acceptance by per-observation uncertainties; supplied response uncertainties and NASA catalog uncertainties are report-only diagnostics.",
            "Residual association leads are unadjusted training-split screens without significance testing; they do not establish omitted-variable effects or causality.",
            "Catalog datasets are not necessarily raw observations and may contain selection/systematic effects.",
            "Candidate equations describe association, not causation or confirmed new physics.",
        ],
    }
    report = _json_safe(report)
    repo.save_investigation(report)
    notify("complete", f"saved investigation {run_id} ({report['status']})")
    return report


def continue_investigation(run_id, dataset=None, units=None, source=None,
                           database="phy_research.sqlite3", memory=None, seed=None,
                           accept_err=None, arxiv_query=None, progress=None, outputs=None,
                           dataset_provenance=None, measurement_uncertainties=None):
    """Continue an unresolved run with new evidence or its verified saved input."""
    repo = ResearchRepository(database)
    previous = repo.get_investigation(run_id)
    if previous is None:
        raise ValueError(f"Investigation not found: {run_id}")
    inherited = None
    if dataset is not None and source:
        raise ValueError("Choose either a new local dataset or an external source, not both")
    new_evidence_supplied = dataset is not None or source is not None
    reuse_previous = dataset is None and source is None
    if reuse_previous:
        old_data = previous.get("dataset", {})
        snapshot = old_data.get("snapshot")
        if snapshot:
            paths = old_data.get("provenance", {}).get("files", [])
            original_file_digest = old_data.get("provenance", {}).get(
                "source_file_sha256"
            )
            if (paths and original_file_digest and all(Path(path).is_file() for path in paths)
                    and _file_set_digest(paths) != original_file_digest):
                raise ValueError(
                    "A prior input file changed since the saved run; supply the intended dataset explicitly."
                )
            dataset = _restore_snapshot(snapshot)
            units = units or snapshot.get("units") or old_data.get("units")
            inherited = old_data.get("provenance")
        else:
            paths = old_data.get("provenance", {}).get("files", [])
            if not paths:
                raise ValueError(
                    "This run has no saved input snapshot. Supply --dataset or --source to continue."
                )
            if not all(Path(path).is_file() for path in paths):
                raise ValueError("A prior input file is missing; supply the dataset explicitly.")
            if _file_set_digest(paths) != old_data.get("sha256"):
                raise ValueError("A prior input file changed since the saved run; supply the intended dataset explicitly.")
            dataset = paths
            units = units or old_data.get("units")
            inherited = old_data.get("provenance")
    elif units is None:
        units = previous.get("dataset", {}).get("units")

    configuration = previous.get("reproducibility", {})
    validation = previous.get("validation", {})
    if memory is None:
        input_configuration = configuration.get("input_configuration", {})
        if input_configuration.get("memory_enabled") is False:
            memory = False
        else:
            memory = input_configuration.get("memory_path")
    if outputs is None:
        outputs = configuration.get("input_configuration", {}).get("outputs")
    if measurement_uncertainties is None and reuse_previous:
        measurement_uncertainties = previous.get("dataset", {}).get(
            "measurement_uncertainties"
        )
    if (dataset_provenance is None and reuse_previous and inherited
            and inherited.get("external_provenance")):
        dataset_provenance = inherited["external_provenance"]
    return run_investigation(
        previous["question"], field=previous.get("field", "general"),
        dataset=dataset, units=units, source=source, database=database,
        memory=memory, seed=seed if seed is not None else configuration.get("seed", 42),
        accept_err=(accept_err if accept_err is not None else
                    validation.get("acceptance_error_threshold", 0.02)),
        arxiv_query=arxiv_query, progress=progress,
        outputs=outputs,
        dataset_provenance=dataset_provenance,
        measurement_uncertainties=measurement_uncertainties,
        prior_hypotheses=(
            previous.get("hypotheses", []) if new_evidence_supplied else None
        ),
        parent_dataset_sha256=previous.get("dataset", {}).get("sha256"),
        parent_run_id=run_id, inherited_provenance=inherited,
    )


def _header_schema(columns, required, expected_units):
    """Return the (variable, unit) schema when headers match the claim exactly."""
    names, units, duplicate = {}, {}, False
    for header in columns:
        variable, unit = engine.split_header(header)
        if variable in names:
            duplicate = True
            break
        names[variable] = header
        units[variable] = unit
    if duplicate or not required <= set(names):
        return None
    if any(units.get(variable) != expected_units[variable] for variable in required):
        return None
    return tuple(sorted((name, units[name]) for name in names))


def _find_local_dataset_for_claim(claim, directory, recursive=False, max_files=200,
                                  exclude_digests=None, exclude_paths=None,
                                  deadline=None):
    relation = ResearchRepository.relation_for(claim)
    if relation is None:
        return None
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        return None
    paths = root.rglob("*.csv") if recursive else root.glob("*.csv")
    required = relation.variables()
    expected_units = {
        variable: claim["variables"].get(variable, {}).get("unit")
        for variable in required
    }
    if any(not unit for unit in expected_units.values()):
        return None
    excluded_paths = {str(Path(item).expanduser().resolve()) for item in (exclude_paths or ())}
    groups = {}
    for path in sorted(paths)[:max_files]:
        _check_deadline(deadline)
        try:
            resolved = str(path.resolve())
            if (path.name.startswith("phy_") or path.is_symlink()
                    or resolved in excluded_paths or path.stat().st_size > 20_000_000):
                continue
            with path.open(newline="", encoding="utf-8-sig") as stream:
                raw_headers = [item.strip() for item in next(csv.reader(stream), [])]
            if not raw_headers or len(raw_headers) != len(set(raw_headers)):
                continue
            columns = engine._read_csv_table(os.fspath(path))
        except (OSError, ValueError, UnicodeDecodeError, csv.Error):
            continue
        signature = _header_schema(columns, required, expected_units)
        if signature is None:
            continue
        groups.setdefault(signature, []).append(resolved)
    if not groups:
        return None
    excluded = set(exclude_digests or ())
    candidates = []
    for signature, dataset_paths in groups.items():
        try:
            digest = _file_set_digest(dataset_paths)
            file_digests = {path: _sha256_file(path) for path in dataset_paths}
        except OSError:
            continue
        if digest in excluded or any(value in excluded for value in file_digests.values()):
            continue
        candidates.append((signature, dataset_paths, digest, file_digests))
    if not candidates:
        return None
    signature, dataset_paths, digest, file_digests = min(
        candidates, key=lambda item: (-len(item[1]), item[0])
    )
    return {
        "kind": "local_csv",
        "dataset_paths": dataset_paths,
        "file_digests": file_digests,
        "units": {variable: expected_units[variable] for variable in required},
        "outputs": [relation.lhs_var()] if relation.is_explicit() else None,
        "matched_schema": list(signature),
        "candidate_sha256": digest,
    }


def _load_local_unit_dataset(paths):
    """Load unit-header CSVs with plain variable names, one experiment per file."""
    tables = []
    for path in paths:
        raw = engine._read_csv_table(os.fspath(path))
        table = {}
        for header, values in raw.items():
            name, _ = engine.split_header(header)
            table[name] = values
        tables.append(table)
    return tables


def _simulate_claim_data(claim, seed, experiments=3, rows_per_experiment=72,
                         relative_noise=0.01):
    relation = ResearchRepository.relation_for(claim)
    if relation is None or not relation.is_explicit():
        return None
    target = relation.lhs_var()
    inputs = sorted(relation.variables() - {target})
    if not inputs:
        return None
    generated = []
    for experiment_index in range(experiments):
        rng = np.random.default_rng(seed + experiment_index)
        lower = 0.25 * (2 ** experiment_index)
        upper = lower * 4
        columns = {
            variable: np.exp(rng.uniform(np.log(lower), np.log(upper), rows_per_experiment))
            for variable in inputs
        }
        expected = np.asarray(relation.rhs_value(columns), dtype=float)
        scale = max(float(np.median(np.abs(expected))), 1e-12)
        columns[target] = expected + rng.normal(
            0, relative_noise * scale, rows_per_experiment
        )
        generated.append(columns)
    return generated


def _fetch_remote_csv(url, timeout=15, limit=20_000_000):
    """Fetch one user-supplied HTTPS CSV with size and header checks."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("remote dataset URL must be HTTPS")
    request = urllib.request.Request(url, headers={"User-Agent": "phy-discover/0.2"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("remote dataset exceeds the 20 MB size limit")
    if not raw.strip():
        raise ValueError("remote dataset is empty")
    text = raw.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    fieldnames = [name.strip() for name in (reader.fieldnames or []) if name is not None]
    if not fieldnames:
        raise ValueError("remote dataset has no header row")
    if len(fieldnames) != len(set(fieldnames)):
        raise ValueError("remote dataset has duplicate header names")
    rows = list(reader)
    if not rows:
        raise ValueError("remote dataset has no data rows")
    columns = {}
    for name in fieldnames:
        values = [(row.get(name) or "").strip() for row in rows]
        parsed_values, bad = [], 0
        for value in values:
            try:
                parsed_values.append(float(value) if value else np.nan)
            except ValueError:
                parsed_values.append(np.nan)
                bad += 1
        filled = sum(1 for value in values if value)
        if filled and bad <= 0.2 * filled:
            columns[name] = np.asarray(parsed_values, dtype=float)
        else:
            columns[name] = np.asarray(values, dtype=object)
    return columns, hashlib.sha256(raw).hexdigest()


def _find_remote_dataset_for_claim(claim, urls, exclude_urls=None, exclude_digests=None,
                                   deadline=None):
    """Try user-supplied HTTPS CSV URLs for unit-compatible columns."""
    relation = ResearchRepository.relation_for(claim)
    if relation is None or not urls:
        return None, [], False
    required = relation.variables()
    expected_units = {
        variable: claim["variables"].get(variable, {}).get("unit")
        for variable in required
    }
    if any(not unit for unit in expected_units.values()):
        return None, [], False
    excluded_urls = set(exclude_urls or ())
    excluded = set(exclude_digests or ())
    errors, transient = [], False
    for url in urls:
        _check_deadline(deadline)
        if url in excluded_urls:
            continue
        try:
            columns, content_sha256 = _fetch_remote_csv(url)
        except urllib.error.HTTPError as exc:
            errors.append(f"{url}: HTTP error {exc.code}")
            transient = True
            continue
        except (urllib.error.URLError, TimeoutError) as exc:
            errors.append(f"{url}: network error: {exc}")
            transient = True
            continue
        except (OSError, ValueError, UnicodeDecodeError, csv.Error) as exc:
            errors.append(f"{url}: {exc}")
            continue
        signature = _header_schema(columns, required, expected_units)
        if signature is None:
            errors.append(
                f"{url}: headers or units do not match required variables {sorted(required)}"
            )
            continue
        if content_sha256 in excluded:
            continue
        return {
            "kind": "remote_csv",
            "url": url,
            "retrieved_at": _utc_now(),
            "content_sha256": content_sha256,
            "dataset": columns,
            "units": {variable: expected_units[variable] for variable in required},
            "outputs": [relation.lhs_var()] if relation.is_explicit() else None,
            "matched_schema": [name for name, _ in signature],
        }, errors, transient
    return None, errors, transient


def _dataset_query_for_claim(claim, question):
    relation = ResearchRepository.relation_for(claim)
    variables = {}
    if relation is not None:
        for variable in relation.variables():
            variables[variable] = claim["variables"].get(variable, {}).get("unit")
    keywords = [claim.get("title"), claim.get("field"), question]
    for definition in claim.get("variables", {}).values():
        if definition.get("meaning"):
            keywords.append(definition["meaning"])
    return datasets.DatasetQuery(
        question=question or claim.get("title", ""),
        field=claim.get("field", "general"),
        keywords=[str(item) for item in keywords if item],
        variables=variables,
        metadata={"claim_id": claim.get("id")},
    )


def _discover_claim_dataset(claim, question, task_kind, registry, cache_dir,
                            exclude_digests=None, exclude_urls=None,
                            exclude_dataset_ids=None, deadline=None):
    """Search registered providers, assess candidates, fetch the best usable match."""
    query = _dataset_query_for_claim(claim, question)
    log = {
        "query": {
            "question": query.question, "field": query.field,
            "keywords": query.keywords, "variables": query.variables,
        },
        "candidates": [], "errors": [], "selected": None,
        "providers_queried": [],
        "note": "Relevance scores are transparent heuristics, not scientific validation.",
    }
    if registry is None:
        log["errors"].append({"provider_id": None, "error": "no dataset registry configured"})
        return None, log, False
    _check_deadline(deadline)
    result = registry.search(query)
    log["errors"] = list(result.get("errors", []))
    log["providers_queried"] = sorted({
        *(error.get("provider_id") for error in log["errors"] if error.get("provider_id")),
        *(item["candidate"]["provider_id"] for item in result.get("candidates", [])),
    })
    transient = any(error.get("transient") for error in log["errors"])
    excluded_ids = set(exclude_dataset_ids or ())
    excluded_urls = set(exclude_urls or ())
    excluded = set(exclude_digests or ())
    relation = ResearchRepository.relation_for(claim)
    for item in result.get("candidates", []):
        candidate = item["candidate"]
        assessment = item["assessment"]
        entry = {
            "provider_id": candidate["provider_id"],
            "dataset_id": candidate["dataset_id"],
            "title": candidate["title"],
            "measurement_type": candidate.get("measurement_type"),
            "decision": assessment["decision"],
            "score": assessment["score"],
            "reasons": list(assessment["reasons"]),
            "warnings": list(assessment["warnings"]),
            "missing_requirements": list(assessment["missing_requirements"]),
        }
        log["candidates"].append(entry)
        if assessment["decision"] != "accepted":
            continue
        dataset_key = f"{candidate['provider_id']}:{candidate['dataset_id']}"
        if dataset_key in excluded_ids or candidate["url"] in excluded_urls:
            entry["decision"] = "rejected"
            entry["missing_requirements"].append(
                "dataset was already used by the parent investigation"
            )
            continue
        _check_deadline(deadline)
        try:
            payload = registry.fetch(candidate, cache_dir=cache_dir)
        except (datasets.DatasetSourceError, OSError, urllib.error.URLError,
                TimeoutError, ValueError) as exc:
            entry["decision"] = "rejected"
            entry["missing_requirements"].append(f"retrieval failed: {exc}")
            log["errors"].append({
                "provider_id": candidate["provider_id"], "error": str(exc),
                "transient": True,
            })
            transient = True
            continue
        validation = datasets.validate_payload(payload)
        entry["structural_validation"] = validation
        if not validation["ok"]:
            entry["decision"] = "rejected"
            entry["missing_requirements"].append(
                "structural validation failed: " + "; ".join(validation["issues"])
            )
            continue
        if payload.content_sha256 in excluded:
            entry["decision"] = "rejected"
            entry["missing_requirements"].append(
                "content digest matches the parent dataset"
            )
            continue
        lhs = relation.lhs_var() if relation is not None else None
        outputs = [lhs] if relation is not None and relation.is_explicit() and lhs in payload.dataset else None
        selection = {
            "kind": "discovered_dataset",
            "provider_id": candidate["provider_id"],
            "dataset_id": candidate["dataset_id"],
            "dataset_key": dataset_key,
            "title": candidate["title"],
            "url": payload.url,
            "license": payload.license,
            "attribution": payload.attribution,
            "retrieved_at": payload.retrieved_at,
            "content_sha256": payload.content_sha256,
            "cache_hit": payload.cache_hit,
            "cache_path": payload.cache_path,
            "data_kind": payload.data_kind,
            "units": dict(payload.units),
            "outputs": outputs,
            "dataset": payload.dataset,
            "payload_limitations": list(payload.limitations),
            "payload_extra": payload.extra,
            "assessment": assessment,
            "dataset_discovery": log,
        }
        entry["decision"] = "selected"
        log["selected"] = {
            "provider_id": candidate["provider_id"],
            "dataset_id": candidate["dataset_id"],
            "dataset_key": dataset_key,
            "score": assessment["score"],
            "content_sha256": payload.content_sha256,
            "url": payload.url,
            "data_kind": payload.data_kind,
            "cache_hit": payload.cache_hit,
        }
        return selection, log, transient
    return None, log, transient


def _autonomous_selection(claim, data_directory, recursive, simulate_missing, seed,
                          task_kind="catalog_check", exclude_digests=None,
                          dataset_urls=None, exclude_urls=None, exclude_paths=None,
                          deadline=None, question=None, discover=False, registry=None,
                          cache_dir=None, exclude_dataset_ids=None):
    local = _find_local_dataset_for_claim(
        claim, data_directory, recursive, exclude_digests=exclude_digests,
        exclude_paths=exclude_paths, deadline=deadline,
    )
    if local:
        return local
    remote, remote_errors, transient = _find_remote_dataset_for_claim(
        claim, dataset_urls or (), exclude_urls=exclude_urls,
        exclude_digests=exclude_digests, deadline=deadline,
    )
    if remote:
        return remote
    if claim["id"] == "kepler-third-law" and task_kind == "catalog_check":
        selection = {"kind": "nasa-exoplanets", "source": "nasa-exoplanets", "outputs": ["P"]}
        if remote_errors:
            selection["remote_dataset_errors"] = remote_errors
        return selection
    discovery_log = None
    discovery_transient = False
    if discover:
        discovered, discovery_log, discovery_transient = _discover_claim_dataset(
            claim, question or claim["title"], task_kind, registry, cache_dir,
            exclude_digests=exclude_digests, exclude_urls=exclude_urls,
            exclude_dataset_ids=exclude_dataset_ids, deadline=deadline,
        )
        if discovered:
            return discovered
    if simulate_missing and task_kind == "catalog_check":
        synthetic = _simulate_claim_data(claim, seed)
        if synthetic is not None:
            return {
                "kind": "simulated",
                "dataset": synthetic,
                "units": {
                    variable: definition["unit"]
                    for variable, definition in claim["variables"].items()
                    if variable in claim["relation"]["lhs"]
                    or any(variable in term["powers"] for term in claim["relation"]["rhs"])
                },
                "outputs": [relation_lhs for relation_lhs in claim["relation"]["lhs"]],
                "simulation": {
                    "generator": "deterministic sampling of a reviewed catalog equation",
                    "seed": seed,
                    "experiments": 3,
                    "rows_per_experiment": 72,
                    "relative_noise_standard_deviation": 0.01,
                    "independent_experimental_evidence": False,
                    "limitations": (
                        "The synthetic response was generated from the same catalog equation "
                        "being tested; it is a software check, not physical evidence."
                    ),
                },
            }
    if task_kind == "follow_up":
        reason = (
            "No local unit-compatible dataset distinct from the parent dataset was available "
            "for this follow-up; the parent dataset is not reused as new evidence, and "
            "simulations are not used for follow-up tasks."
        )
    else:
        reason = (
            "No unit-compatible local CSV, supported remote source, or simulatable reviewed "
            "equation was available."
        )
    if remote_errors:
        reason += " Remote dataset URL checks: " + "; ".join(remote_errors)
    if discovery_log and discovery_log.get("errors"):
        reason += " Dataset provider checks: " + "; ".join(
            str(error.get("error")) for error in discovery_log["errors"]
        )
    return {
        "kind": "missing_evidence",
        "reason": reason,
        "retryable": bool(transient or discovery_transient),
        **({"remote_dataset_errors": remote_errors} if remote_errors else {}),
        **({"dataset_discovery": discovery_log} if discovery_log else {}),
    }


def _public_selection(selection):
    """Selection record without large in-memory arrays, safe to store as JSON."""
    public = dict(selection)
    dataset = public.pop("dataset", None)
    if public.get("kind") == "simulated":
        experiments = selection.get("dataset") or []
        public["simulated_experiments"] = len(experiments)
        public["simulated_rows"] = sum(
            len(next(iter(experiment.values()))) for experiment in experiments if experiment
        )
    elif public.get("kind") == "remote_csv" and dataset:
        first = next(iter(dataset.values()))
        public["remote_rows"] = int(len(first))
    elif public.get("kind") == "discovered_dataset" and dataset:
        public["rows"] = int(len(next(iter(dataset.values()))))
        public["columns"] = sorted(dataset)
    return public


def _follow_up_question(report):
    gap = report.get("gap") or {}
    candidate = gap.get("testable_question")
    if not isinstance(candidate, str) or not candidate.strip():
        missing = gap.get("missing_evidence") or []
        candidate = missing[0] if missing else None
    if not candidate:
        plan = report.get("experiment_plan") or {}
        if plan.get("status") == "proposed" and plan.get("settings"):
            candidate = (
                "Measure the proposed settings and check whether the outcome supports or "
                "falsifies the candidate model."
            )
    if not candidate:
        return None
    candidate = str(candidate).strip()
    if report.get("dataset", {}).get("data_kind") == "simulated":
        return (
            "Obtain independent non-simulated evidence for this follow-up: " + candidate
        )
    return candidate


def _autonomous_outcome(claim, task, report, selection):
    validation = report.get("validation", {})
    gap = report.get("gap", {})
    return {
        "claim_id": claim["id"],
        "claim_title": claim["title"],
        "question": task["question"],
        "task_kind": task.get("task_kind", "catalog_check"),
        "status": "completed" if report["status"] == "analysis_complete" else "inconclusive",
        "investigation_id": report["id"],
        "investigation_status": report["status"],
        "data_kind": report.get("dataset", {}).get("data_kind", "none"),
        "gap_status": gap.get("status"),
        "conclusion": gap.get("summary"),
        "independent_dataset_validation": validation.get("independent_dataset_validation"),
        "independence_basis": validation.get("independence_basis"),
        "experiment_plan_status": report.get("experiment_plan", {}).get("status"),
        "measurement_uncertainty_status": validation.get(
            "measurement_uncertainty", {}
        ).get("status"),
        "hypotheses": [
            {
                "relation": hypothesis.get("relation"),
                "classification": hypothesis.get("classification"),
                "held_out_median_relative_error": hypothesis.get("validation", {}).get(
                    "held_out_median_relative_error"
                ),
                "dimensions": hypothesis.get("validation", {}).get("dimensions"),
            }
            for hypothesis in report.get("hypotheses", [])[:5]
        ],
        "catalog_models": [
            {
                "id": model.get("id"),
                "title": model.get("title"),
                "classification": model.get("classification"),
                "held_out_error": model.get("held_out_error"),
                "dimensions": model.get("dimensions"),
            }
            for model in validation.get("catalog_model_comparisons", [])
        ],
        "simulation": (
            selection.get("simulation") if selection.get("kind") == "simulated" else None
        ),
        "selection_kind": selection.get("kind"),
        "dataset_provider": selection.get("provider_id"),
        "dataset_discovery": selection.get("dataset_discovery"),
    }


def _autonomous_task_summary(task):
    outcome = task.get("outcome") or {}
    selection = task.get("selection") or {}
    return {
        "ordinal": task["ordinal"],
        "claim_id": task["claim_id"],
        "claim_title": outcome.get("claim_title", task["claim_id"]),
        "question": task["question"],
        "task_kind": task.get("task_kind", "catalog_check"),
        "status": task["status"],
        "attempts": int(task.get("attempts", 0)),
        "investigation_id": task.get("investigation_id"),
        "investigation_status": outcome.get("investigation_status"),
        "data_kind": outcome.get("data_kind"),
        "gap_status": outcome.get("gap_status"),
        "conclusion": outcome.get("conclusion"),
        "follow_up_question": outcome.get("follow_up_question"),
        "follow_up_queued": outcome.get("follow_up_queued", False),
        "parent_investigation_id": task.get("parent_investigation_id"),
        "selection_kind": selection.get("kind") or outcome.get("selection_kind"),
        "detail": task.get("detail"),
        "error": outcome.get("error"),
        "retryable": outcome.get("retryable", False),
        "independent_dataset_validation": outcome.get("independent_dataset_validation"),
        "experiment_plan_status": outcome.get("experiment_plan_status"),
        "measurement_uncertainty_status": outcome.get("measurement_uncertainty_status"),
        "simulation": outcome.get("simulation"),
        "dataset_provider": outcome.get("dataset_provider"),
        "dataset_discovery": outcome.get("dataset_discovery"),
        "hypotheses": outcome.get("hypotheses", []),
        "catalog_models": outcome.get("catalog_models", []),
    }


def _write_autonomous_reports(summary, repository, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(summary["autonomous_run_id"])) or "run"
    written_reports = []
    seen = set()
    for task in summary["tasks"]:
        investigation_id = task.get("investigation_id")
        if not investigation_id or investigation_id in seen:
            continue
        seen.add(investigation_id)
        report = repository.get_investigation(investigation_id)
        if report is None:
            continue
        _write_visualization_files(report, out)
        safe_inv = re.sub(r"[^A-Za-z0-9_-]", "", str(investigation_id)) or "report"
        md_path = out / f"phy_research_{safe_inv}.md"
        json_path = out / f"phy_research_{safe_inv}.json"
        _atomic_write_text(md_path, render_markdown(report))
        _atomic_write_text(
            json_path, json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        )
        written_reports.append({
            "investigation_id": investigation_id,
            "markdown": str(md_path),
            "json": str(json_path),
        })
    md_path = out / f"autonomous_{safe_id}.md"
    json_path = out / f"autonomous_{safe_id}.json"
    summary["outputs"] = {
        "summary_markdown": str(md_path),
        "summary_json": str(json_path),
        "investigation_reports": written_reports,
    }
    _atomic_write_text(md_path, render_autonomous_markdown(summary))
    _atomic_write_text(
        json_path,
        json.dumps(_json_safe(summary), indent=2, sort_keys=True, allow_nan=False),
    )
    return summary["outputs"]


def run_autonomous_research(field="all", max_cycles=3, runtime_seconds=180,
                            data_directory=None, recursive=None, simulate_missing=None,
                            database="phy_research.sqlite3", memory=None, seed=42,
                            progress=None, resume_run_id=None, question=None,
                            out_dir=None, max_follow_ups=3, dataset_urls=None,
                            discover_datasets=None, dataset_cache_dir=None,
                            dataset_registry=None):
    """Run a bounded, persistent queue of sourced-model investigations.

    Each invocation runs at most `max_cycles` tasks within `runtime_seconds`. Tasks,
    attempts, outcomes and follow-ups are stored in SQLite so a later invocation can
    resume. Simulation is off unless `simulate_missing` is true, and simulated evidence
    is always labelled as such.
    """
    if not 1 <= int(max_cycles) <= 20:
        raise ValueError("max_cycles must be between 1 and 20")
    if not 1 <= float(runtime_seconds) <= 3600:
        raise ValueError("runtime_seconds must be between 1 and 3600")
    if not 0 <= int(max_follow_ups) <= 10:
        raise ValueError("max_follow_ups must be between 0 and 10")
    urls = []
    for url in (dataset_urls or ()):
        if not isinstance(url, str) or not url.strip():
            raise ValueError("dataset URLs must be non-empty HTTPS URLs")
        url = url.strip()
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"dataset URL must be HTTPS: {url}")
        if url not in urls:
            urls.append(url)
    if len(urls) > 20:
        raise ValueError("dataset URLs are limited to 20 per run")
    repository = ResearchRepository(database)

    if resume_run_id:
        run = repository.get_autonomous_run(resume_run_id)
        if run is None:
            raise ValueError(f"Autonomous research run not found: {resume_run_id}")
        run_id = resume_run_id
        field = run["field"]
        budget = dict(run["budget"])
        budget["max_cycles_per_invocation"] = int(max_cycles)
        budget["runtime_seconds_per_invocation"] = float(runtime_seconds)
        if data_directory is not None:
            budget["data_directory"] = str(Path(data_directory).expanduser().resolve())
        if recursive is not None:
            budget["recursive"] = bool(recursive)
        if simulate_missing is not None:
            budget["simulate_missing"] = bool(simulate_missing)
        if seed is not None and int(seed) != 42:
            budget["seed"] = int(seed)
        if question is not None:
            budget["question"] = question
        if max_follow_ups is not None and int(max_follow_ups) != 3:
            budget["max_follow_ups"] = int(max_follow_ups)
        if urls:
            budget["dataset_urls"] = list(dict.fromkeys([
                *(budget.get("dataset_urls") or []), *urls
            ]))
        if discover_datasets is not None:
            budget["discover_datasets"] = bool(discover_datasets)
        budget.setdefault("discover_datasets", True)
        if dataset_cache_dir is not None:
            budget["dataset_cache_dir"] = (
                str(Path(dataset_cache_dir).expanduser().resolve())
                if str(dataset_cache_dir) else None
            )
        budget.setdefault("dataset_cache_dir", _default_dataset_cache_dir(database))
        repository.update_autonomous_budget(run_id, budget)
        previous_summary = run.get("summary") or {}
        invocations = int(previous_summary.get("invocations", 0)) + 1
        for task in run["tasks"]:
            if task["status"] == "running":
                repository.update_autonomous_task(
                    run_id, task["ordinal"], "queued",
                    detail="Recovered an interrupted task; it returned to the queue.",
                )
            elif (task["status"] in ("failed", "inconclusive")
                  and (task.get("outcome") or {}).get("retryable")
                  and int(task.get("attempts", 0)) < 2):
                repository.update_autonomous_task(
                    run_id, task["ordinal"], "queued",
                    detail="Requeued a transient retrieval failure for its bounded retry.",
                )
    else:
        invocations = 1
        run_id = str(uuid.uuid4())
        budget = {
            "max_cycles_per_invocation": int(max_cycles),
            "runtime_seconds_per_invocation": float(runtime_seconds),
            "data_directory": str(Path(data_directory or ".").expanduser().resolve()),
            "recursive": bool(recursive),
            "simulate_missing": bool(simulate_missing),
            "seed": int(seed),
            "question": question,
            "max_follow_ups": int(max_follow_ups),
            "dataset_urls": urls,
            "discover_datasets": bool(discover_datasets) if discover_datasets is not None else True,
            "dataset_cache_dir": (
                str(Path(dataset_cache_dir).expanduser().resolve())
                if dataset_cache_dir else _default_dataset_cache_dir(database)
            ),
        }
        claims = repository.search(question or "", field=field, limit=100)
        if question and not claims:
            claims = repository.search("", field=field, limit=100)
        queue = []
        for claim in claims:
            if claim.get("review_status") not in ("curated", "reviewed"):
                continue
            if repository.relation_for(claim) is None:
                continue
            total, completed, active, failed = repository.autonomous_attempts(
                claim["field"], claim["id"]
            )
            if active or completed or failed >= 3:
                continue
            queue.append({
                "claim_id": claim["id"],
                "question": (
                    f"Evaluate the sourced model {claim['title']!r} in {claim['field']} "
                    "using available evidence; distinguish simulation from measurement."
                ),
                "task_kind": "catalog_check",
            })
        repository.create_autonomous_run(run_id, field, budget, queue)

    deadline = time.monotonic() + float(budget["runtime_seconds_per_invocation"])
    max_tasks = int(budget["max_cycles_per_invocation"])
    cache_dir = budget.get("dataset_cache_dir")
    registry = None
    if budget.get("discover_datasets", True):
        registry = (
            dataset_registry if dataset_registry is not None
            else default_dataset_registry(cache_dir)
        )
    summary = {
        "autonomous_run_id": run_id,
        "field": field,
        "question": budget.get("question"),
        "status": "running",
        "budget": budget,
        "invocations": invocations,
        "tasks": [],
        "follow_up_queue": [],
        "stopping_condition": None,
        "data_provenance_categories": {},
        "investigation_reports": [],
        "limitations": [
            "Automatic retrieval uses unit-matched local CSVs, user-supplied HTTPS CSV URLs, "
            "the built-in dataset discovery providers (USGS NWIS observed hydrology series and "
            "the NASA Exoplanet Archive catalogue), and — only when enabled — clearly labelled "
            "simulations. Provider coverage is limited to those registered adapters.",
            "Dataset discovery relevance scores are transparent heuristics followed by structural "
            "checks after download; they are not scientific validation or proof of independence.",
            "Simulated data are generated from the very catalog equation being assessed. They "
            "are software checks, not independent evidence for physical laws, and are disabled "
            "unless simulation is explicitly enabled.",
            "Source and knowledge selection is bounded to the local reviewed catalog and does "
            "not claim to have searched the full scientific literature.",
            "Follow-up tasks are queued with the parent claim; they need new unit-compatible "
            "evidence and never reuse the parent dataset as independent confirmation.",
        ],
    }

    def current_run():
        return repository.get_autonomous_run(run_id)

    def refresh_summary(status="running"):
        tasks = current_run()["tasks"]
        summary["tasks"] = [_autonomous_task_summary(task) for task in tasks]
        summary["follow_up_queue"] = [{
            "ordinal": task["ordinal"],
            "claim_id": task["claim_id"],
            "claim_title": task["outcome"].get("claim_title", task["claim_id"]),
            "question": task["question"],
            "parent_investigation_id": task.get("parent_investigation_id"),
        } for task in tasks
            if task.get("task_kind") == "follow_up" and task["status"] == "queued"]
        categories = {}
        for task in tasks:
            kind = task["outcome"].get("data_kind")
            if kind:
                categories[kind] = categories.get(kind, 0) + 1
        summary["data_provenance_categories"] = categories
        summary["investigation_reports"] = [{
            "investigation_id": task["investigation_id"],
            "claim_id": task["claim_id"],
            "data_kind": task["outcome"].get("data_kind"),
            "investigation_status": task["outcome"].get("investigation_status"),
            "gap_status": task["outcome"].get("gap_status"),
        } for task in tasks if task.get("investigation_id")]
        summary["status"] = status
        summary["updated_at"] = _utc_now()
        repository.update_autonomous_run(run_id, status, summary)

    refresh_summary("running")
    cycles = 0
    stopping = None
    while True:
        if cycles >= max_tasks:
            stopping = "maximum cycles reached"
            break
        if time.monotonic() >= deadline:
            stopping = "runtime budget exhausted"
            break
        queued = [task for task in current_run()["tasks"] if task["status"] == "queued"]
        if not queued:
            stopping = "no eligible queued tasks remain"
            break
        task = queued[0]
        ordinal = task["ordinal"]
        task_kind = task.get("task_kind", "catalog_check")
        claim = repository.get_claim(task["claim_id"])
        if claim is None:
            repository.update_autonomous_task(
                run_id, ordinal, "failed",
                outcome={
                    "claim_id": task["claim_id"],
                    "question": task["question"],
                    "task_kind": task_kind,
                    "error": "Catalog claim disappeared.",
                    "retryable": False,
                },
                detail="Catalog claim disappeared.",
            )
            cycles += 1
            refresh_summary("running")
            continue
        if not repository.claim_autonomous_task(run_id, ordinal):
            refresh_summary("running")
            continue
        try:
            parent_report = (
                repository.get_investigation(task["parent_investigation_id"])
                if task.get("parent_investigation_id") else None
            )
            exclude_digests, exclude_paths, exclude_urls = set(), set(), set()
            exclude_dataset_ids = set()
            if parent_report:
                parent_dataset = parent_report.get("dataset", {})
                if parent_dataset.get("sha256"):
                    exclude_digests.add(parent_dataset["sha256"])
                external = parent_dataset.get("provenance", {}).get("external_provenance", {})
                if external.get("source_files_sha256"):
                    exclude_digests.add(external["source_files_sha256"])
                if external.get("content_sha256"):
                    exclude_digests.add(external["content_sha256"])
                if external.get("url"):
                    exclude_urls.add(external["url"])
                if external.get("dataset_key"):
                    exclude_dataset_ids.add(external["dataset_key"])
                for path in external.get("source_files") or []:
                    if path:
                        exclude_paths.add(str(path))
                for value in (external.get("source_file_digests") or {}).values():
                    if value:
                        exclude_digests.add(value)
            selection_seed = int(budget["seed"]) + int(ordinal)
            selection = _autonomous_selection(
                claim, budget["data_directory"], budget.get("recursive", False),
                budget.get("simulate_missing", False), selection_seed,
                task_kind=task_kind, exclude_digests=exclude_digests,
                dataset_urls=budget.get("dataset_urls") or (),
                exclude_urls=exclude_urls, exclude_paths=exclude_paths,
                deadline=deadline, question=task["question"],
                discover=bool(budget.get("discover_datasets", True)),
                registry=registry, cache_dir=cache_dir,
                exclude_dataset_ids=exclude_dataset_ids,
            )
            stored_selection = _public_selection(selection)
        except RuntimeBudgetExhausted as exc:
            repository.update_autonomous_task(
                run_id, ordinal, "queued",
                detail="Time budget exhausted during evidence selection; it returned to the queue.",
            )
            stopping = "runtime budget exhausted"
            if progress:
                progress("budget", str(exc))
            break
        except Exception as exc:
            retryable = isinstance(exc, (urllib.error.URLError, TimeoutError))
            repository.update_autonomous_task(
                run_id, ordinal, "failed",
                outcome={
                    "claim_id": claim["id"], "claim_title": claim["title"],
                    "question": task["question"], "task_kind": task_kind,
                    "status": "failed", "selection_kind": "selection_error",
                    "error": str(exc), "error_type": type(exc).__name__,
                    "retryable": retryable,
                },
                detail=f"Evidence selection failed: {exc}",
            )
            cycles += 1
            refresh_summary("running")
            if progress:
                progress("task", f"{claim['title']}: evidence selection failed ({exc})")
            continue
        repository.update_autonomous_task(run_id, ordinal, "running", selection=stored_selection)
        if progress:
            progress(
                "selection",
                f"{claim['title']}: selected evidence kind {selection['kind']}",
            )
        dataset = selection.get("dataset")
        source = selection.get("source")
        provenance = None
        units = selection.get("units")
        outputs = selection.get("outputs")
        if selection["kind"] == "simulated":
            provenance = {
                "citation": (
                    f"Simulated software test generated from the reviewed local claim "
                    f"{claim['id']}; not observed or published measurements."
                ),
                "independent_validation": False,
                "independence_reason": (
                    "The synthetic response was generated directly from the same equation "
                    "being tested; this only tests software recovery."
                ),
                "data_kind": "simulated",
                "source_label": (
                    "simulated dataset generated from a reviewed catalog equation "
                    "(not measurements)"
                ),
                "simulation": selection["simulation"],
            }
        elif selection["kind"] == "local_csv":
            try:
                dataset = _load_local_unit_dataset(selection["dataset_paths"])
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                repository.update_autonomous_task(
                    run_id, ordinal, "failed", selection=stored_selection,
                    outcome={
                        "claim_id": claim["id"], "claim_title": claim["title"],
                        "question": task["question"], "task_kind": task_kind,
                        "status": "failed", "selection_kind": "local_csv",
                        "error": f"Selected local dataset could not be read: {exc}",
                        "error_type": type(exc).__name__, "retryable": False,
                    },
                    detail=f"Selected local dataset could not be read: {exc}",
                )
                cycles += 1
                refresh_summary("running")
                continue
            provenance = {
                "citation": (
                    "Local CSV selected automatically by exact variable and unit headers: "
                    + ", ".join(selection["dataset_paths"])
                ),
                "data_kind": "user_provided_unclassified",
                "source_label": "local CSV files: " + ", ".join(selection["dataset_paths"]),
                "source_files": list(selection["dataset_paths"]),
                "source_files_sha256": selection.get("candidate_sha256"),
                "source_file_digests": dict(selection.get("file_digests") or {}),
            }
        elif selection["kind"] == "remote_csv":
            provenance = {
                "citation": (
                    "Remote CSV retrieved from a user-supplied HTTPS URL; the data are "
                    "user-provided and not independently classified: " + selection["url"]
                ),
                "data_kind": "user_provided_unclassified",
                "source_label": f"remote CSV from {selection['url']}",
                "url": selection["url"],
                "retrieved_at": selection["retrieved_at"],
                "source_files_sha256": selection["content_sha256"],
                "content_sha256": selection["content_sha256"],
            }
        elif selection["kind"] == "discovered_dataset":
            provenance = {
                "citation": (
                    f"Discovered dataset from {selection['provider_id']} "
                    f"({selection['dataset_id']}): {selection['title']}"
                ),
                "data_kind": selection.get("data_kind", "user_provided_unclassified"),
                "source_label": (
                    f"{selection['provider_id']} dataset {selection['dataset_id']}"
                ),
                "url": selection["url"],
                "retrieved_at": selection["retrieved_at"],
                "source_files_sha256": selection["content_sha256"],
                "content_sha256": selection["content_sha256"],
                "dataset_key": selection["dataset_key"],
                "provider_id": selection["provider_id"],
                "dataset_id": selection["dataset_id"],
                "license": selection.get("license"),
                "attribution": selection.get("attribution"),
                "limitations": list(selection.get("payload_limitations") or []),
                "relevance_assessment": selection.get("assessment"),
            }
            if selection.get("data_kind") == "catalogue":
                provenance["independent_validation"] = False
                provenance["independence_reason"] = (
                    "Catalogue values are not independent measurements."
                )
        elif selection["kind"] == "missing_evidence":
            dataset = None
        try:
            arxiv_query = claim["title"] if (task_kind == "catalog_check" and cycles == 0) else None
            report = run_investigation(
                task["question"], field=claim["field"], dataset=dataset, units=units,
                source=source, database=database, memory=memory,
                seed=selection_seed, outputs=outputs,
                dataset_provenance=provenance, arxiv_query=arxiv_query,
                parent_run_id=None,
                progress=(
                    (lambda stage, detail: progress(stage, detail))
                    if progress else None
                ),
                deadline=deadline,
            )
        except RuntimeBudgetExhausted as exc:
            repository.update_autonomous_task(
                run_id, ordinal, "queued",
                detail="Time budget exhausted during the task; it returned to the queue.",
            )
            stopping = "runtime budget exhausted"
            if progress:
                progress("budget", str(exc))
            break
        except (ValueError, sqlite3.Error, OSError, urllib.error.URLError, TimeoutError) as exc:
            retryable = isinstance(exc, (urllib.error.URLError, TimeoutError))
            repository.update_autonomous_task(
                run_id, ordinal, "failed", selection=stored_selection,
                outcome={
                    "claim_id": claim["id"], "claim_title": claim["title"],
                    "question": task["question"], "task_kind": task_kind,
                    "status": "failed", "selection_kind": selection.get("kind"),
                    "error": str(exc), "error_type": type(exc).__name__,
                    "retryable": retryable,
                },
                detail=str(exc),
            )
            cycles += 1
            refresh_summary("running")
            if progress:
                progress("task", f"{claim['title']}: failed ({exc})")
            continue
        except Exception as exc:
            repository.update_autonomous_task(
                run_id, ordinal, "failed", selection=stored_selection,
                outcome={
                    "claim_id": claim["id"], "claim_title": claim["title"],
                    "question": task["question"], "task_kind": task_kind,
                    "status": "failed", "selection_kind": selection.get("kind"),
                    "error": str(exc), "error_type": type(exc).__name__,
                    "retryable": False,
                },
                detail=str(exc),
            )
            cycles += 1
            refresh_summary("running")
            if progress:
                progress("task", f"{claim['title']}: failed ({exc})")
            continue
        task_status = "completed" if report["status"] == "analysis_complete" else "inconclusive"
        detail = (
            "Analysis completed; scientific classification remains subject to report limitations."
            if task_status == "completed" else
            selection.get("reason", "No usable evidence produced a validated analysis.")
        )
        outcome = _autonomous_outcome(claim, task, report, stored_selection)
        retrieval_unavailable = (
            report.get("dataset", {}).get("data_kind") == "none"
            and any(
                event.get("stage") == "evidence_retrieval"
                and event.get("status") == "unavailable"
                for event in report.get("events", [])
            )
        )
        outcome["retryable"] = bool(
            stored_selection.get("retryable") or retrieval_unavailable
        )
        follow_up = _follow_up_question(report)
        outcome["follow_up_question"] = follow_up
        existing_follow_ups = sum(
            1 for item in current_run()["tasks"] if item.get("task_kind") == "follow_up"
        )
        follow_up_ordinal = None
        if (follow_up and task_kind == "catalog_check"
                and existing_follow_ups < int(budget.get("max_follow_ups", 3))):
            follow_up_ordinal = repository.add_autonomous_task(
                run_id, claim["field"], claim["id"], follow_up,
                task_kind="follow_up", parent_investigation_id=report["id"],
            )
        outcome["follow_up_queued"] = follow_up_ordinal is not None
        outcome["follow_up_ordinal"] = follow_up_ordinal
        repository.update_autonomous_task(
            run_id, ordinal, task_status, selection=stored_selection,
            investigation_id=report["id"], detail=detail, outcome=outcome,
        )
        cycles += 1
        refresh_summary("running")
        if progress:
            progress(
                "task",
                f"saved investigation {report['id']} ({report['status']}; "
                f"{report.get('dataset', {}).get('data_kind', 'none')} evidence)",
            )

    tasks = current_run()["tasks"]
    remaining = [task for task in tasks if task["status"] in ("queued", "running")]
    if remaining:
        status = "paused"
        stopping = stopping or "bounded invocation ended with queued work"
    else:
        statuses = [task["status"] for task in tasks]
        if not statuses:
            status = "completed"
            stopping = stopping or (
                "no eligible reviewed, machine-readable knowledge claims were queued"
            )
        elif any(item == "completed" for item in statuses):
            status = "completed"
            stopping = stopping or "all queued tasks finished"
        elif any(item == "inconclusive" for item in statuses):
            status = "inconclusive"
            stopping = stopping or "no task established usable evidence"
        else:
            status = "failed"
            stopping = stopping or "all queued tasks failed"
    summary["stopping_condition"] = stopping
    refresh_summary(status)
    if out_dir:
        summary["outputs"] = _write_autonomous_reports(summary, repository, out_dir)
        repository.update_autonomous_run(run_id, status, summary)
    return summary


def render_autonomous_markdown(summary):
    lines = [
        f"# Autonomous research run {summary['autonomous_run_id']}",
        "",
        f"- Field: `{summary['field']}`",
    ]
    if summary.get("question"):
        lines.append(f"- Research focus: {summary['question']}")
    lines += [
        f"- Status: `{summary['status']}`",
        f"- Stopping condition: {summary['stopping_condition']}",
        f"- Invocation: {summary.get('invocations', 1)}",
        f"- Budget: `{json.dumps(summary['budget'], sort_keys=True)}`",
        "",
    ]
    categories = summary.get("data_provenance_categories") or {}
    lines += ["## Evidence provenance categories", ""]
    if categories:
        for kind, count in sorted(categories.items()):
            lines.append(f"- `{kind}`: {count} task outcome(s)")
    else:
        lines.append("No investigation produced a dataset.")
    lines += ["", "## Task outcomes", ""]
    if not summary["tasks"]:
        lines.append("No eligible reviewed, machine-readable knowledge claims were queued.")
    for task in summary["tasks"]:
        lines += [
            f"### {task.get('ordinal', 0) + 1}. {task.get('claim_title', task['claim_id'])}",
            "",
            f"- Task kind: `{task.get('task_kind', 'catalog_check')}`",
            f"- Question: {task['question']}",
            f"- Task status: `{task['status']}` (attempts: {task.get('attempts', 0)})",
            f"- Selected evidence kind: `{task.get('selection_kind') or 'not selected'}`",
            f"- Data provenance category: `{task.get('data_kind') or 'not available'}`",
        ]
        if task.get("parent_investigation_id"):
            lines.append(f"- Parent investigation: `{task['parent_investigation_id']}`")
        if task.get("investigation_id"):
            lines.append(f"- Investigation: `{task['investigation_id']}`")
        if task.get("independent_dataset_validation") is not None:
            lines.append(
                "- Independent dataset validation: "
                f"`{str(task['independent_dataset_validation']).lower()}`"
            )
        if task.get("measurement_uncertainty_status"):
            lines.append(
                f"- Measurement-uncertainty diagnostic: `{task['measurement_uncertainty_status']}`"
            )
        if task.get("experiment_plan_status"):
            lines.append(f"- Experiment plan: `{task['experiment_plan_status']}`")
        if task.get("conclusion"):
            lines.append(f"- Report conclusion: {task['conclusion']}")
        if task.get("detail"):
            lines.append(f"- Detail: {task['detail']}")
        if task.get("error"):
            retry_note = " (marked retryable)" if task.get("retryable") else ""
            lines.append(f"- Error{retry_note}: {task['error']}")
        discovery = task.get("dataset_discovery") or {}
        if discovery:
            candidates = discovery.get("candidates") or []
            errors = discovery.get("errors") or []
            selected = discovery.get("selected")
            if selected:
                discovery_text = (
                    f"selected `{selected.get('provider_id')}` dataset "
                    f"`{selected.get('dataset_id')}` (heuristic score {selected.get('score')})"
                )
            else:
                discovery_text = (
                    f"no candidate selected among {len(candidates)} discovered candidate(s)"
                )
            if errors:
                discovery_text += f"; {len(errors)} provider/search error(s)"
            lines.append(f"- Dataset discovery: {discovery_text}")
            for entry in candidates[:5]:
                if entry.get("decision") == "selected":
                    continue
                missing = "; ".join(entry.get("missing_requirements") or [])
                lines.append(
                    f"  - `{entry.get('provider_id')}/{entry.get('dataset_id')}`: "
                    f"{entry.get('decision')}"
                    + (f" — {missing}" if missing else "")
                )
            for error in errors[:3]:
                lines.append(
                    f"  - Provider error `{error.get('provider_id')}`: {error.get('error')}"
                )
        if task.get("simulation"):
            lines.append(
                "- Simulation metadata: `"
                + json.dumps(task["simulation"], sort_keys=True)
                + "` — simulated data, not experimental evidence."
            )
        hypotheses = task.get("hypotheses") or []
        if hypotheses:
            lines += ["", "#### Candidate relationships", "",
                      "| Relationship | Classification | Held-out error | Dimensions |",
                      "|---|---|---:|---|"]
            for item in hypotheses:
                error = item.get("held_out_median_relative_error")
                error_text = f"{error:.3%}" if isinstance(error, (int, float)) else "not finite"
                lines.append(
                    f"| `{item.get('relation')}` | `{item.get('classification')}` | "
                    f"{error_text} | {item.get('dimensions')} |"
                )
        catalog_models = task.get("catalog_models") or []
        if catalog_models:
            lines += ["", "#### Catalog model comparison", "",
                      "| Model | Classification | Held-out error | Dimensions |",
                      "|---|---|---:|---|"]
            for model in catalog_models:
                error = model.get("held_out_error")
                error_text = f"{error:.3%}" if isinstance(error, (int, float)) else "not finite"
                lines.append(
                    f"| {model.get('title') or model.get('id')} | "
                    f"`{model.get('classification')}` | {error_text} | "
                    f"{model.get('dimensions')} |"
                )
        if task.get("follow_up_question"):
            queued = "queued" if task.get("follow_up_queued") else "not queued"
            lines.append(f"- Follow-up question ({queued}): {task['follow_up_question']}")
        lines.append("")
    lines += ["## Follow-up queue", ""]
    if summary.get("follow_up_queue"):
        for item in summary["follow_up_queue"]:
            lines.append(
                f"- `{item['claim_id']}` ({item['claim_title']}): {item['question']} "
                f"(parent investigation `{item.get('parent_investigation_id')}`)"
            )
    else:
        lines.append("No follow-up tasks are queued.")
    if summary.get("outputs"):
        lines += ["", "## Output files", ""]
        lines.append(f"- Markdown summary: `{summary['outputs']['summary_markdown']}`")
        lines.append(f"- JSON summary: `{summary['outputs']['summary_json']}`")
        for item in summary["outputs"].get("investigation_reports", []):
            lines.append(
                f"- Investigation `{item['investigation_id']}`: "
                f"`{item['markdown']}`, `{item['json']}`"
            )
    lines += ["", "## Limits and scientific integrity", ""]
    lines.extend(f"- {item}" for item in summary["limitations"])
    return "\n".join(lines)


def render_markdown(report):
    confidence = report["gap"].get("confidence", "not assessed")
    if isinstance(confidence, dict):
        confidence = f"{confidence.get('level', 'not assessed')} — {confidence.get('basis', '')}"
    def format_percent(value):
        return f"{value:.3%}" if isinstance(value, (int, float)) else "not finite"
    lines = [
        f"# Research investigation: {report['question']}", "",
        f"- **ID:** `{report['id']}`",
        f"- **Field:** {report['field']}",
        f"- **Status:** {report['status']}",
        f"- **Created:** {report['created_at']}", "",
        "## Background and sourced knowledge", "",
    ]
    for claim in report.get("background", []):
        lines += [
            f"- **{claim['title']}** (`{claim['equation']}`), {claim['field']}. "
            f"Review status: `{claim.get('review_status', 'unknown')}`. "
            f"Assumptions: {'; '.join(claim['assumptions'])}. "
            f"Source: [{claim['source']['title']}]({claim['source']['url']}).",
        ]
    if report.get("background_concepts"):
        lines += ["", "### Relevant concepts", ""]
        for concept in report["background_concepts"]:
            lines.append(
                f"- **{concept['title']}** ({concept['field']}): {concept['description']} "
                f"Source: [{concept['source']['title']}]({concept['source']['url']})."
            )
            for relation in concept.get("relations", []):
                lines.append(
                    f"  - {relation['type']}: {relation['target']['title']} "
                    f"([source]({relation['source']['url']}))."
                )
    gap = report["gap"]
    lines += ["", "## Research gap assessment", "",
              f"**{gap['status']}** — {gap['summary']}",
              f"**Confidence:** {confidence}", ""]
    if gap.get("evidence"):
        lines += ["Evidence:"] + [f"- `{item}`" if isinstance(item, str) else
                                  f"- `{item.get('relation', item)}` — {item}"
                                  for item in gap["evidence"]]
    lines += ["", "## Dataset and conditions", ""]
    dataset = report.get("dataset", {})
    lines += [
        f"- Source: {dataset.get('source') or 'none'}",
        f"- Evidence class: `{dataset.get('data_kind', 'not specified')}`",
        f"- Rows / experiments: {dataset.get('rows', 0)} / {dataset.get('experiments', 0)}",
        f"- SHA-256: `{dataset.get('sha256')}`",
        f"- Digest scope: {dataset.get('digest_scope', 'not available')}",
        f"- Units: `{dataset.get('units', {})}`",
        f"- Saved input snapshot: `{dataset.get('snapshot_status', 'not available')}`",
    ]
    provenance = dataset.get("provenance", {}) or {}
    external = provenance.get("external_provenance", {}) or {}
    if provenance.get("url"):
        lines.append(f"- Retrieved from: {provenance['url']}")
    if external.get("citation"):
        lines.append(f"- Provenance: {external['citation']}")
    if external.get("url"):
        lines.append(f"- Source URL: {external['url']}")
    if external.get("retrieved_at"):
        lines.append(f"- Retrieved at: {external['retrieved_at']}")
    if external.get("source_files_sha256"):
        lines.append(f"- Raw source SHA-256: `{external['source_files_sha256']}`")
    if "independent_validation" in external:
        declared = str(bool(external["independent_validation"])).lower()
        lines.append(f"- Caller-declared independent validation: `{declared}`")
    if external.get("independence_reason"):
        lines.append(f"- Independence note: {external['independence_reason']}")
    if dataset.get("data_kind") == "simulated":
        lines.append(
            "- **Simulated data, not experimental evidence.** The synthetic response was "
            "generated from the catalog equation being tested; this run is a software check."
        )
    if dataset.get("snapshot_status") == "omitted_above_row_limit_or_unsupported":
        lines.append(
            "- Snapshot unavailable; re-running requires access to the unchanged original input file(s)."
        )
    lines += ["", "## Competing hypotheses and validation", ""]
    if report.get("hypotheses"):
        lines += ["| Relationship | Classification | Held-out error | Dimensions |",
                  "|---|---|---:|---|"]
        for h in report["hypotheses"]:
            val = h["validation"]
            lines.append(f"| `{h['relation']}` | `{h['classification']}` | "
                         f"{format_percent(val['held_out_median_relative_error'])} | {val['dimensions']} |")
    else:
        lines.append("No hypotheses were generated; the workflow did not fabricate evidence.")
    prediction_plots = [
        item for item in report.get("visualizations", [])
        if item.get("type") == "observed_vs_predicted"
    ]
    if prediction_plots:
        lines += ["", "## Final-holdout prediction plots", ""]
        for plot in prediction_plots:
            title = str(plot.get("title", "Observed vs predicted"))
            filename = Path(str(plot.get("file", ""))).name
            lines += [
                f"### {title}", "",
                f"![{title}]({filename})", "",
                plot.get("description", ""),
                f"Plotted {plot['plotted_points']} of {plot['holdout_rows']} final-holdout rows.",
                "",
            ]
    validation = report.get("validation", {})
    lines += ["", "## Validation protocol", "",
              f"- Strategy: {validation.get('strategy', 'not run')}",
              "- The final holdout was not used for candidate selection.",
              f"- Independent dataset validation: `{validation.get('independent_dataset_validation')}` "
              f"({validation.get('independence_basis', 'not established')})",
              "- Relationships are not claimed as new physical laws.", "",
              "## Measurement uncertainty", ""]
    uncertainty = report.get("validation", {}).get("measurement_uncertainty", {})
    if uncertainty.get("status") == "diagnostic_only":
        if "hypotheses" in uncertainty:
            lines += [
                f"- Method: {uncertainty.get('method', 'diagnostic only')}",
                "- Full-dataset residual diagnostic; not used in fitting or candidate acceptance.",
                "",
                "| Relationship | Rows | Median | Within 1σ | Within 2σ |",
                "|---|---:|---:|---:|---:|",
            ]
            for item in uncertainty["hypotheses"]:
                if item.get("status") == "diagnostic_only":
                    lines.append(
                        f"| `{item['relation']}` | {item['rows_with_uncertainties']} | "
                        f"{item['median_absolute_standardized_residual']:.3g} | "
                        f"{item['fraction_within_one_sigma']:.3g} | "
                        f"{item['fraction_within_two_sigma']:.3g} |"
                    )
                else:
                    lines.append(
                        f"| `{item['relation']}` | — | unavailable | — | — |"
                    )
            lines.extend(
                f"- {limitation}" for limitation in uncertainty.get("limitations", [])
            )
        else:
            lines += [
                f"- Median absolute standardized residual: "
                f"{uncertainty['median_absolute_standardized_residual']:.3g}",
                f"- Rows with reported uncertainties: {uncertainty['rows_with_uncertainties']}",
                "- First-order diagnostic only; not used in fitting or candidate acceptance.",
            ]
    else:
        lines.append(
            f"- {uncertainty.get('reason', 'Per-observation uncertainties were unavailable.')}"
        )
    rechecks = report.get("validation", {}).get("prior_hypothesis_rechecks")
    if rechecks:
        lines += [
            "", "## Prior hypotheses tested on continuation evidence", "",
            f"- Evidence independence: `{rechecks.get('independence_status', 'not established')}`.",
            f"- Same dataset digest as parent: `{rechecks.get('same_dataset_digest', 'not available')}`.",
        ]
        if rechecks.get("hypotheses"):
            lines += [
                "- Prior equation coefficients were not refit; this is a held-out screen, not confirmation.",
                "",
                "| Prior relationship | Result | Held-out error | Threshold |",
                "|---|---|---:|---:|",
            ]
            for item in rechecks["hypotheses"]:
                lines.append(
                    f"| `{item['relation']}` | `{item['status']}` | "
                    f"{format_percent(item.get('held_out_median_relative_error'))} | "
                    f"{format_percent(item.get('comparison_threshold'))} |"
                )
        else:
            lines.append(
                f"- {rechecks.get('reason', 'No prior hypotheses were available for rechecking.')}"
            )
        if rechecks.get("independence_reason"):
            lines.append(f"- Independence note: {rechecks['independence_reason']}")
        if rechecks.get("interpretation"):
            lines.append(f"- {rechecks['interpretation']}")
    lines += ["", "## Proposed next experiment", "",
              f"- Status: {report['experiment_plan']['status']}",
              f"- Target: {report['experiment_plan'].get('target_to_measure', 'not specified')}",
              f"- Design: {report['experiment_plan'].get('design_objective', report['experiment_plan'].get('reason', 'not available'))}",
              "- Proposed settings are not measurements and have not been performed.", "",
              ]
    plan = report["experiment_plan"]
    if plan.get("discrimination_status"):
        lines.append(f"- Candidate separation: `{plan['discrimination_status']}`.")
    for setting in plan.get("settings", []):
        spread = setting.get("relative_prediction_spread")
        spread_text = f"{spread:.3g}" if isinstance(spread, (int, float)) else "not available"
        lines.append(
            f"- Set `{json.dumps(setting['set'], sort_keys=True)}`; predictions "
            f"`{json.dumps(setting['predictions'], sort_keys=True)}`; relative spread "
            f"`{spread_text}`."
        )
    lines += ["", "## Limitations", ""]
    lines += [f"- {limitation}" for limitation in report.get("limitations", [])]
    research_memory = report.get("research_memory", {})
    lines += ["", "## Persistent research memory", ""]
    lines.append(
        f"- Storage: `{research_memory.get('path') or 'no persistent file'}`"
    )
    lines.append(f"- Updated: `{str(bool(research_memory.get('updated'))).lower()}`")
    if research_memory.get("reason"):
        lines.append(f"- {research_memory['reason']}")
    lines += ["", "## Reproducibility", "",
              "```json", json.dumps(report.get("reproducibility", {}), indent=2), "```", ""]
    return "\n".join(lines)


def _print_claim(claim):
    print(f"{claim['title']} [{claim['field']}; {claim['review_status']}]")
    print(f"  {claim['equation']}")
    print(f"  Assumptions: {'; '.join(claim['assumptions'])}")
    print(f"  Source: {claim['source']['title']} — {claim['source']['url']}")


def _print_concept(concept, relations=()):
    print(f"{concept['title']} [{concept['field']}]")
    print(f"  {concept['description']}")
    print(f"  Source: {concept['source']['title']} — {concept['source']['url']}")
    for relation in relations:
        print(
            f"  {relation['type']}: {relation['target']['title']} "
            f"(source: {relation['source']['url']})"
        )


def _concept_context(repository, question, field, limit=8):
    terms = list(dict.fromkeys(
        word.casefold() for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", question)
    ))
    found = {}
    for term in terms:
        for concept in repository.search_concepts(term, field=field, limit=limit):
            concept["relations"] = repository.concept_relations(concept["id"])
            found.setdefault(concept["id"], concept)
            if len(found) >= limit:
                return list(found.values())
    return list(found.values())


def _read_knowledge_payload(path=None, url=None, limit=5_000_000):
    if path:
        with Path(path).open("rb") as stream:
            payload = stream.read(limit + 1)
        imported_from = Path(path).name
    elif url:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("Remote knowledge imports require an HTTPS URL")
        request = urllib.request.Request(
            url, headers={"User-Agent": "phy-discover/0.2"}
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = response.read(limit + 1)
            imported_from = response.geturl()
        if urllib.parse.urlparse(imported_from).scheme != "https":
            raise ValueError("Remote knowledge import redirected away from HTTPS")
    else:
        raise ValueError("Provide a local knowledge file or HTTPS URL")
    if len(payload) > limit:
        raise ValueError(f"Knowledge import exceeds the {limit}-byte limit")
    try:
        document = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Knowledge import must be valid UTF-8 JSON") from exc
    return document, imported_from, hashlib.sha256(payload).hexdigest()


def run_dataset_command(args):
    """CLI for provider listing, question-driven dataset search, and investigation."""
    cache_dir = getattr(args, "cache_dir", None)
    registry = default_dataset_registry(cache_dir=cache_dir)
    if args.dataset_action == "providers":
        print("Dataset providers (search and download use the public network):")
        for item in registry.providers():
            print(
                f"- `{item['provider_id']}`: {item['label']} "
                f"(minimum request interval {item['min_interval_seconds']} s)"
            )
        return 0
    metadata = {}
    if getattr(args, "state", None):
        metadata["state_cd"] = args.state
    query = datasets.DatasetQuery(
        question=args.question, field=args.field, max_results=args.limit,
        metadata=metadata,
    )
    result = registry.search(
        query, providers=args.provider, limit=args.limit, require_variables=False
    )
    if args.json and args.dataset_action == "search":
        print(json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False))
        return 0
    print(f"Dataset discovery for question: {args.question}")
    queried = sorted({
        *(error.get("provider_id") for error in result["errors"] if error.get("provider_id")),
        *(item["candidate"]["provider_id"] for item in result["candidates"]),
    })
    print(f"Field: {args.field}; providers queried: {', '.join(queried) or 'none'}")
    print("Relevance scores are transparent heuristics, not scientific validation.")
    if not result["candidates"]:
        print("No dataset candidates were returned.")
    for item in result["candidates"]:
        candidate = item["candidate"]
        assessment = item["assessment"]
        site = f"{candidate['provider_id']} / {candidate['dataset_id']}"
        print(f"\n- {site}: {candidate['title']}")
        print(
            f"  Decision: {assessment['decision']} "
            f"(heuristic score {assessment['score']})"
        )
        variables = ", ".join(
            f"{name} [{definition.get('unit')}]"
            for name, definition in candidate["variables"].items()
        )
        print(f"  Variables: {variables}")
        print(
            f"  Measurement type: {candidate['measurement_type']}; "
            f"reliability: {candidate['reliability']}; "
            f"uncertainties: {candidate['has_uncertainties']}"
        )
        print(f"  Attribution: {candidate['attribution']}")
        print(f"  Licence: {candidate['license']}")
        print(f"  URL: {candidate['url']}")
        for reason in assessment["reasons"]:
            print(f"  + {reason}")
        for warning in assessment["warnings"]:
            print(f"  ! {warning}")
        for missing in assessment["missing_requirements"]:
            print(f"  - {missing}")
    for error in result["errors"]:
        print(f"Provider error ({error.get('provider_id')}): {error.get('error')}")
    if args.dataset_action == "search":
        return 0 if result["candidates"] else 2
    accepted = [
        item for item in result["candidates"]
        if item["assessment"]["decision"] == "accepted"
    ]
    if not accepted:
        print("\nNo suitable dataset was selected; no investigation was started.")
        return 2
    chosen = accepted[0]
    candidate = chosen["candidate"]
    try:
        payload = registry.fetch(candidate, cache_dir=args.cache_dir)
    except datasets.DatasetSourceError as exc:
        print(f"\nDataset retrieval failed: {exc}")
        return 2
    validation = datasets.validate_payload(payload)
    print(f"\nSelected dataset: {candidate['provider_id']} / {candidate['dataset_id']}")
    print(f"Downloaded content SHA-256: {payload.content_sha256}")
    print(
        f"Retrieved at: {payload.retrieved_at}; cache hit: "
        f"{str(payload.cache_hit).lower()}"
    )
    print(
        f"Structural validation: {'ok' if validation['ok'] else 'failed'} "
        f"(rows: {validation.get('rows')}, numeric columns: {validation.get('numeric_columns')})"
    )
    if not validation["ok"]:
        for issue in validation["issues"]:
            print(f"- {issue}")
        print("The dataset failed structural validation; no investigation was started.")
        return 2
    provenance = {
        "citation": (
            f"Discovered dataset from {candidate['provider_id']} "
            f"({candidate['dataset_id']}): {candidate['title']}"
        ),
        "data_kind": payload.data_kind,
        "source_label": f"{candidate['provider_id']} dataset {candidate['dataset_id']}",
        "url": payload.url,
        "retrieved_at": payload.retrieved_at,
        "source_files_sha256": payload.content_sha256,
        "content_sha256": payload.content_sha256,
        "dataset_key": f"{candidate['provider_id']}:{candidate['dataset_id']}",
        "provider_id": candidate["provider_id"],
        "dataset_id": candidate["dataset_id"],
        "license": payload.license,
        "attribution": payload.attribution,
        "limitations": payload.limitations,
        "relevance_assessment": chosen["assessment"],
    }
    if payload.data_kind == "catalogue":
        provenance["independent_validation"] = False
        provenance["independence_reason"] = (
            "Catalogue values are not independent measurements."
        )
    report = run_investigation(
        args.question, field=args.field, dataset=payload.dataset, units=payload.units,
        database=args.db, memory=False if args.no_memory else None, seed=args.seed,
        accept_err=args.accept_error, dataset_provenance=provenance,
        progress=lambda stage, detail: print(f"[{stage}] {detail}", flush=True),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_visualization_files(report, out_dir)
    md_path = out_dir / f"phy_research_{report['id']}.md"
    json_path = out_dir / f"phy_research_{report['id']}.json"
    _atomic_write_text(md_path, render_markdown(report))
    _atomic_write_text(
        json_path, json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    )
    print(render_markdown(report))
    print(f"\nSaved {md_path} and {json_path}; investigation id {report['id']}")
    return 0 if report["status"] != "inconclusive" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(prog="phy-discover-research")
    sub = parser.add_subparsers(dest="command", required=True)
    knowledge = sub.add_parser("knowledge", help="search curated equations and scientific references")
    knowledge.add_argument("query", nargs="?", default="")
    knowledge.add_argument("--field", default="all")
    knowledge.add_argument("--db", default="phy_research.sqlite3")
    knowledge.add_argument("--arxiv", action="store_true", help="also retrieve arXiv metadata (network required)")
    knowledge.add_argument(
        "--providers",
        nargs="+",
        choices=["arxiv", "crossref", "openalex"],
        help="literature metadata providers to search (network required)",
    )
    knowledge.add_argument("--concepts", action="store_true",
                           help="include sourced concepts and their attributed relations")
    knowledge.add_argument("--check-equations", action="store_true",
                           help="run dimensional and unit checks on matched knowledge entries")
    knowledge.add_argument("--constraints", action="store_true",
                           help="show assumptions and applicability constraints for matched entries")
    knowledge.add_argument("--json", action="store_true",
                           help="emit machine-readable matched entries and checks")

    literature_parser = sub.add_parser(
        "literature", help="search and inspect scientific literature retrieval status",
    )
    literature_actions = literature_parser.add_subparsers(dest="literature_action", required=True)
    literature_search = literature_actions.add_parser("search", help="search metadata and abstracts")
    literature_search.add_argument("query")
    literature_search.add_argument("--providers", nargs="+",
                                   choices=["arxiv", "crossref", "openalex"],
                                   default=["arxiv", "crossref", "openalex"])
    literature_search.add_argument("--limit", type=int, default=5)
    literature_search.add_argument("--json", action="store_true")
    literature_search.add_argument("--cache-dir", default=None)
    literature_inspect = literature_actions.add_parser("inspect", help="inspect one retrieved paper")
    literature_inspect.add_argument("identifier")
    literature_inspect.add_argument("--provider", choices=["arxiv", "crossref", "openalex"],
                                    default="arxiv")
    literature_inspect.add_argument("--retrieve-arxiv-source", action="store_true")
    literature_inspect.add_argument("--json", action="store_true")
    knowledge_import = knowledge.add_mutually_exclusive_group()
    knowledge_import.add_argument("--import-json", help="import a phy-discover-knowledge/v1 JSON file")
    knowledge_import.add_argument("--import-url", help="fetch a phy-discover-knowledge/v1 JSON document over HTTPS")
    knowledge_import.add_argument("--export-json", help="export the local knowledge base to this JSON file")

    dataset_parser = sub.add_parser(
        "datasets", help="discover real scientific datasets from public providers"
    )
    dataset_actions = dataset_parser.add_subparsers(dest="dataset_action", required=True)
    dataset_actions.add_parser("providers", help="list registered dataset providers")
    dataset_search = dataset_actions.add_parser(
        "search", help="search providers and explain candidate relevance"
    )
    dataset_search.add_argument("--question", required=True)
    dataset_search.add_argument("--field", default="general")
    dataset_search.add_argument("--provider", action="append", default=None)
    dataset_search.add_argument("--limit", type=int, default=5)
    dataset_search.add_argument("--state", help="optional US state code or name for USGS site search")
    dataset_search.add_argument("--cache-dir", default="phy_dataset_cache")
    dataset_search.add_argument("--json", action="store_true")
    dataset_investigate = dataset_actions.add_parser(
        "investigate", help="search, retrieve, validate, and investigate the best dataset"
    )
    dataset_investigate.add_argument("--question", required=True)
    dataset_investigate.add_argument("--field", default="general")
    dataset_investigate.add_argument("--provider", action="append", default=None)
    dataset_investigate.add_argument("--limit", type=int, default=5)
    dataset_investigate.add_argument("--state", help="optional US state code or name for USGS site search")
    dataset_investigate.add_argument("--cache-dir", default="phy_dataset_cache")
    dataset_investigate.add_argument("--db", default="phy_research.sqlite3")
    dataset_investigate.add_argument("--out-dir", default=".")
    dataset_investigate.add_argument("--seed", type=int, default=42)
    dataset_investigate.add_argument("--accept-error", type=float, default=0.02)
    dataset_investigate.add_argument("--no-memory", action="store_true")
    dataset_investigate.add_argument("--json", action="store_true")

    research = sub.add_parser("research", help="start, inspect, export, or list investigations")
    actions = research.add_subparsers(dest="action", required=True)
    start = actions.add_parser("start", help="run knowledge → analysis → validation → report")
    start.add_argument("--question", required=True)
    start.add_argument("--field", default="general")
    start.add_argument("--dataset", nargs="+")
    start.add_argument("--units", help="JSON file mapping variable names to units; enables unit checks and exact catalog matching")
    start.add_argument("--source", choices=["nasa-exoplanets"])
    start.add_argument("--arxiv-query")
    start.add_argument("--db", default="phy_research.sqlite3")
    start_memory = start.add_mutually_exclusive_group()
    start_memory.add_argument("--memory", help="override the default field-specific memory file")
    start_memory.add_argument("--no-memory", action="store_true",
                              help="disable persistent formula-engine memory")
    start.add_argument("--out-dir", default=".")
    start.add_argument("--seed", type=int, default=42)
    start.add_argument("--accept-error", type=float, default=0.02)
    start.add_argument("--outputs", nargs="+", help="measured response variable(s) to model")
    start.add_argument("--provenance", help="JSON file describing source citation and dataset independence")
    start.add_argument("--uncertainties",
                       help="JSON mapping response variables to aligned 1-sigma uncertainty arrays")
    history = actions.add_parser("history")
    history.add_argument("--db", default="phy_research.sqlite3")
    history.add_argument("--limit", type=int, default=20)
    search = actions.add_parser("search", help="search saved questions, equations, and classifications")
    search.add_argument("query", nargs="?", default="")
    search.add_argument("--field")
    search.add_argument("--db", default="phy_research.sqlite3")
    search.add_argument("--limit", type=int, default=20)
    show = actions.add_parser("show")
    show.add_argument("run_id")
    show.add_argument("--db", default="phy_research.sqlite3")
    export = actions.add_parser("export")
    export.add_argument("run_id")
    export.add_argument("--db", default="phy_research.sqlite3")
    export.add_argument("--format", choices=["md", "json"], default="md")
    export.add_argument("--out")
    continuation = actions.add_parser("continue", help="continue a stored investigation with verified or new evidence")
    continuation.add_argument("run_id")
    continuation.add_argument("--dataset", nargs="+")
    continuation.add_argument("--units")
    continuation.add_argument("--source", choices=["nasa-exoplanets"])
    continuation.add_argument("--arxiv-query")
    continuation.add_argument("--db", default="phy_research.sqlite3")
    continuation_memory = continuation.add_mutually_exclusive_group()
    continuation_memory.add_argument("--memory", help="override the saved/default memory file")
    continuation_memory.add_argument("--no-memory", action="store_true",
                                     help="disable persistent formula-engine memory")
    continuation.add_argument("--out-dir", default=".")
    continuation.add_argument("--seed", type=int)
    continuation.add_argument("--accept-error", type=float)
    continuation.add_argument("--outputs", nargs="+", help="response variables; defaults to the prior run setting")
    continuation.add_argument("--provenance", help="JSON file describing provenance for new evidence")
    continuation.add_argument("--uncertainties",
                              help="JSON mapping response variables to aligned 1-sigma uncertainty arrays")
    autonomous = actions.add_parser(
        "autonomous",
        help="run or resume a bounded, persistent queue of sourced investigations",
    )
    autonomous.add_argument("--field", default="all", help="physics field to survey (default: all)")
    autonomous.add_argument(
        "--question",
        help="optional research focus; also filters local sourced models when it matches",
    )
    autonomous.add_argument("--resume", metavar="RUN_ID", help="resume a saved autonomous run")
    autonomous.add_argument(
        "--data-dir",
        help="directory scanned for unit-compatible CSV datasets (default: current directory)",
    )
    autonomous.add_argument(
        "--recursive", action="store_true", default=None,
        help="also scan sub-directories of --data-dir",
    )
    autonomous_simulation = autonomous.add_mutually_exclusive_group()
    autonomous_simulation.add_argument(
        "--simulate", dest="simulate", action="store_true", default=None,
        help="allow clearly labelled simulated datasets for catalog checks when no data exist",
    )
    autonomous_simulation.add_argument(
        "--no-simulate", dest="simulate", action="store_false",
        help="never generate simulated datasets (default for new runs)",
    )
    autonomous.add_argument("--max-cycles", type=int, default=3,
                            help="maximum investigations in this invocation (default: 3)")
    autonomous.add_argument(
        "--runtime-seconds", "--runtime", dest="runtime_seconds", type=float, default=180,
        help="runtime limit for this invocation in seconds (default: 180)",
    )
    autonomous.add_argument("--max-follow-ups", type=int, default=3,
                            help="maximum queued follow-up tasks per run (default: 3)")
    autonomous.add_argument("--db", default="phy_research.sqlite3")
    autonomous.add_argument(
        "--dataset-url", dest="dataset_url", action="append", default=None,
        help="HTTPS CSV URL to retrieve and match against claim units (repeatable)",
    )
    autonomous_discovery = autonomous.add_mutually_exclusive_group()
    autonomous_discovery.add_argument(
        "--discover", dest="discover", action="store_true", default=None,
        help="search registered dataset providers for evidence (default for new runs)",
    )
    autonomous_discovery.add_argument(
        "--no-discover", dest="discover", action="store_false",
        help="disable automatic dataset-provider search",
    )
    autonomous.add_argument(
        "--dataset-cache-dir",
        help="directory for hash-verified dataset downloads (default beside the database)",
    )
    autonomous_memory = autonomous.add_mutually_exclusive_group()
    autonomous_memory.add_argument("--memory", help="override the default field-specific memory file")
    autonomous_memory.add_argument("--no-memory", action="store_true",
                                   help="disable persistent formula-engine memory")
    autonomous.add_argument("--out-dir", default=".", help="directory for run and investigation reports")
    autonomous.add_argument("--seed", type=int, default=42)
    autonomous.add_argument("--verbose", action="store_true", help="print stage progress")
    question_project = actions.add_parser(
        "question",
        help="create and run a persistent, question-driven research project",
    )
    question_project.add_argument("--question")
    question_project.add_argument("--field", default="general")
    question_project.add_argument("--concept", action="append", default=None)
    question_project.add_argument("--provider", action="append", default=None)
    question_project.add_argument("--max-cycles", type=int, default=5)
    question_project.add_argument("--runtime-seconds", "--runtime", dest="runtime_seconds",
                                 type=float, default=180)
    question_project.add_argument("--out-dir", default=".")
    question_project.add_argument("--db", default="phy_research.sqlite3")
    question_project.add_argument("--dataset-cache-dir")
    question_project.add_argument("--dataset", nargs="+",
                                  help="optional local CSV dataset(s), one experiment per file")
    question_project.add_argument("--units", help="JSON file mapping variable names to units")
    question_project.add_argument("--provenance", help="JSON file describing dataset source and classification")
    question_project.add_argument("--outputs", nargs="+", help="measured response variable(s)")
    question_project.add_argument("--seed", type=int, default=42)
    question_project_discovery = question_project.add_mutually_exclusive_group()
    question_project_discovery.add_argument(
        "--discover", dest="discover", action="store_true", default=True,
    )
    question_project_discovery.add_argument(
        "--no-discover", dest="discover", action="store_false",
    )
    question_project.set_defaults(discover=True)
    question_project_literature = question_project.add_mutually_exclusive_group()
    question_project_literature.add_argument(
        "--literature", dest="literature", action="store_true", default=True,
    )
    question_project_literature.add_argument(
        "--no-literature", dest="literature", action="store_false",
    )
    question_project.set_defaults(literature=True)
    question_project.add_argument("--resume", metavar="PROJECT_ID")
    question_project.add_argument("--json", action="store_true")

    project = actions.add_parser(
        "project",
        help="create, list, inspect, resume, or report persistent research projects",
    )
    project_actions = project.add_subparsers(dest="project_action", required=True)
    project_create = project_actions.add_parser("create", help="create a project without running its tasks")
    project_create.add_argument("--question", required=True)
    project_create.add_argument("--field", default="general")
    project_create.add_argument("--db", default="phy_research.sqlite3")
    project_question = project_actions.add_parser("question", help="create and run a project")
    project_question.add_argument("--question", required=True)
    project_question.add_argument("--field", default="general")
    project_question.add_argument("--provider", action="append", default=None)
    project_question.add_argument("--max-cycles", type=int, default=5)
    project_question.add_argument("--runtime-seconds", "--runtime", dest="runtime_seconds",
                                 type=float, default=180)
    project_question.add_argument("--out-dir", default=".")
    project_question.add_argument("--db", default="phy_research.sqlite3")
    project_question.add_argument("--dataset-cache-dir")
    project_question.add_argument("--dataset", nargs="+",
                                  help="optional local CSV dataset(s), one experiment per file")
    project_question.add_argument("--units", help="JSON file mapping variable names to units")
    project_question.add_argument("--provenance", help="JSON file describing dataset source and classification")
    project_question.add_argument("--outputs", nargs="+", help="measured response variable(s)")
    project_question.add_argument("--seed", type=int, default=42)
    project_question_discovery = project_question.add_mutually_exclusive_group()
    project_question_discovery.add_argument("--discover", dest="discover", action="store_true",
                                            default=True)
    project_question_discovery.add_argument("--no-discover", dest="discover", action="store_false")
    project_question.set_defaults(discover=True)
    project_question_literature = project_question.add_mutually_exclusive_group()
    project_question_literature.add_argument(
        "--literature", dest="literature", action="store_true", default=True,
    )
    project_question_literature.add_argument(
        "--no-literature", dest="literature", action="store_false",
    )
    project_question.set_defaults(literature=True)
    project_question.add_argument("--json", action="store_true")
    project_actions.add_parser("list", help="list saved projects").add_argument(
        "--db", default="phy_research.sqlite3",
    )
    project_show = project_actions.add_parser("show", help="show a project and task graph")
    project_show.add_argument("project_id")
    project_show.add_argument("--db", default="phy_research.sqlite3")
    project_show.add_argument("--format", choices=["md", "json"], default="md")
    project_show.add_argument("--out")
    project_inference = project_actions.add_parser(
        "inference", help="inspect persisted parameter, uncertainty, model and experiment inference"
    )
    project_inference.add_argument("project_id")
    project_inference.add_argument("--db", default="phy_research.sqlite3")
    project_inference.add_argument("--limit", type=int, default=20)
    project_inference.add_argument("--json", action="store_true")
    project_resume = project_actions.add_parser("resume", help="resume a saved project")
    project_resume.add_argument("project_id")
    project_resume.add_argument("--provider", action="append", default=None)
    project_resume.add_argument("--max-cycles", type=int, default=5)
    project_resume.add_argument("--runtime-seconds", "--runtime", dest="runtime_seconds",
                                type=float, default=180)
    project_resume.add_argument("--out-dir", default=".")
    project_resume.add_argument("--db", default="phy_research.sqlite3")
    project_resume.add_argument("--dataset-cache-dir")
    project_resume.add_argument("--dataset", nargs="+",
                                help="optional local CSV dataset(s), one experiment per file")
    project_resume.add_argument("--units", help="JSON file mapping variable names to units")
    project_resume.add_argument("--provenance", help="JSON file describing dataset source and classification")
    project_resume.add_argument("--outputs", nargs="+", help="measured response variable(s)")
    project_resume.add_argument("--seed", type=int, default=42)
    project_resume_discovery = project_resume.add_mutually_exclusive_group()
    project_resume_discovery.add_argument("--discover", dest="discover", action="store_true",
                                          default=True)
    project_resume_discovery.add_argument("--no-discover", dest="discover", action="store_false")
    project_resume.set_defaults(discover=True)
    project_resume_literature = project_resume.add_mutually_exclusive_group()
    project_resume_literature.add_argument(
        "--literature", dest="literature", action="store_true", default=True,
    )
    project_resume_literature.add_argument(
        "--no-literature", dest="literature", action="store_false",
    )
    project_resume.set_defaults(literature=True)
    project_resume.add_argument("--json", action="store_true")
    project_validate = project_actions.add_parser(
        "validate",
        help="evaluate saved hypotheses unchanged against a new, explicitly sourced dataset",
    )
    project_validate.add_argument("project_id")
    project_validate.add_argument("--dataset", nargs="+", required=True,
                                  help="new local CSV file(s), one experiment per file")
    project_validate.add_argument("--units", help="JSON file mapping variable names to units")
    project_validate.add_argument(
        "--provenance", required=True,
        help="JSON file with source citation and evidence class; independence may be left unknown",
    )
    project_validate.add_argument(
        "--uncertainties",
        help="JSON mapping measured response variables to aligned 1-sigma arrays",
    )
    project_validate.add_argument("--seed", type=int, default=42)
    project_validate.add_argument("--accept-error", type=float, default=0.02)
    project_validate.add_argument("--out-dir", default=".")
    project_validate.add_argument("--db", default="phy_research.sqlite3")
    project_validate.add_argument("--json", action="store_true")
    project_delegate = project_actions.add_parser(
        "delegate-aether",
        help="attach an explicit Aether theory request to a queued computational task",
    )
    project_delegate.add_argument("project_id")
    project_delegate.add_argument("task_id")
    project_delegate.add_argument("--model", required=True, help="model name reported by Aether capabilities")
    project_delegate.add_argument("--values", nargs="+", required=True, type=float,
                                  help="Aether theory parameter values")
    project_delegate.add_argument(
        "--rerun", action="store_true",
        help="explicitly request a fresh Aether experiment for this exact input",
    )
    project_delegate.add_argument("--db", default="phy_research.sqlite3")
    graph = sub.add_parser("graph", help="search and inspect the persistent scientific knowledge graph")
    graph_actions = graph.add_subparsers(dest="graph_action", required=True)
    graph_search = graph_actions.add_parser("search")
    graph_search.add_argument("query", nargs="?", default="")
    graph_search.add_argument("--field")
    graph_search.add_argument("--type", dest="node_type")
    graph_search.add_argument("--limit", type=int, default=20)
    graph_search.add_argument("--db", default="phy_research.sqlite3")
    graph_search.add_argument("--json", action="store_true")
    for action_name in ("show", "neighbors"):
        graph_show = graph_actions.add_parser(action_name)
        graph_show.add_argument("node_id")
        graph_show.add_argument("--type", dest="node_type")
        graph_show.add_argument("--db", default="phy_research.sqlite3")
        graph_show.add_argument("--json", action="store_true")
    graph_stats = graph_actions.add_parser("stats")
    graph_stats.add_argument("--db", default="phy_research.sqlite3")
    graph_stats.add_argument("--json", action="store_true")
    graph_contradictions = graph_actions.add_parser("contradictions")
    graph_contradictions.add_argument("--field")
    graph_contradictions.add_argument("--db", default="phy_research.sqlite3")
    graph_contradictions.add_argument("--json", action="store_true")
    graph_export = graph_actions.add_parser("export")
    graph_export.add_argument("path")
    graph_export.add_argument("--limit", type=int, default=2000)
    graph_export.add_argument("--db", default="phy_research.sqlite3")

    discover = sub.add_parser(
        "discover", help="explore a scientific domain: literature, graph, contradictions, gaps, questions"
    )
    discover_actions = discover.add_subparsers(dest="discover_action", required=True)
    discover_domain = discover_actions.add_parser("domain")
    discover_domain.add_argument("--field", required=True)
    discover_domain.add_argument("--query", help="optional literature query; defaults to the field")
    discover_domain.add_argument("--live", action="store_true", help="retrieve arXiv metadata/accessible HTML text")
    discover_domain.add_argument("--max-papers", type=int, default=2)
    discover_domain.add_argument("--dataset-probe", action="store_true",
                                 help="heuristic provider search for generated questions")
    discover_domain.add_argument("--dataset-cache-dir")
    discover_domain.add_argument("--investigate", action="store_true",
                                 help="start a workflow for the top-ranked (or --question-id) question")
    discover_domain.add_argument("--question-id")
    discover_domain.add_argument("--discover-datasets", action="store_true",
                                 help="allow dataset-provider search during the started workflow")
    discover_domain.add_argument("--runtime-seconds", type=float, default=120)
    discover_domain.add_argument("--model-parameters",
                                 help="JSON object of explicit model parameters for --investigate")
    discover_domain.add_argument("--seed", type=int, default=42)
    discover_domain.add_argument("--out-dir", default=".")
    discover_domain.add_argument("--db", default="phy_research.sqlite3")
    discover_domain.add_argument("--json", action="store_true")

    models_parser = sub.add_parser("models", help="list, run, or construct reusable physical models")
    models_actions = models_parser.add_subparsers(dest="models_action", required=True)
    models_list = models_actions.add_parser("list")
    models_list.add_argument("--field")
    models_list.add_argument("--query")
    models_list.add_argument("--json", action="store_true")
    models_run = models_actions.add_parser("run")
    models_run.add_argument("model_id")
    models_run.add_argument("--params", help="JSON object of parameter values with units declared by the model")
    models_run.add_argument("--param", action="append", help="parameter assignment key=value (repeatable)")
    models_run.add_argument("--options", help="JSON object of solver/analysis options")
    models_run.add_argument("--json", action="store_true")
    models_from = models_actions.add_parser("from-question")
    models_from.add_argument("question")
    models_from.add_argument("--hypothesis")
    models_from.add_argument("--field", default="general")
    models_from.add_argument("--params", help="JSON object of parameter values")
    models_from.add_argument("--param", action="append", help="parameter assignment key=value (repeatable)")
    models_from.add_argument("--options", help="JSON object of solver/analysis options")
    models_from.add_argument("--json", action="store_true")

    workflow_parser = sub.add_parser(
        "workflow", help="run or resume the discovery workflow (research, model, simulation, evidence evaluation)"
    )
    workflow_actions = workflow_parser.add_subparsers(dest="action", required=True)
    wf_question = workflow_actions.add_parser("question", help="run the complete question-driven workflow")
    wf_question.add_argument("--question", required=True)
    wf_question.add_argument("--field", default="general")
    wf_question.add_argument("--db", default="phy_research.sqlite3")
    wf_question.add_argument("--out-dir", default=".")
    wf_question.add_argument("--live-literature", action="store_true",
                             help="retrieve arXiv metadata and accessible HTML full text")
    wf_question.add_argument("--discover-datasets", action="store_true",
                             help="search registered public dataset providers")
    wf_question.add_argument("--dataset-cache-dir")
    wf_question.add_argument("--max-papers", type=int, default=2)
    wf_question.add_argument("--dataset-limit", type=int, default=3)
    wf_question.add_argument("--max-tasks", type=int, default=10)
    wf_question.add_argument("--runtime-seconds", type=float, default=120)
    wf_question.add_argument("--seed", type=int, default=42)
    wf_question.add_argument("--accept-error", type=float, default=0.02)
    wf_question.add_argument("--no-memory", action="store_true")
    wf_question.add_argument("--model-parameters", help="JSON object of explicit model parameters")
    wf_question.add_argument("--model-options", help="JSON object of solver/analysis options")
    wf_question.add_argument("--simulation-sweep", help="JSON object mapping parameters to bounded value lists")
    wf_question.add_argument("--max-sweep-evaluations", type=int, default=8)
    wf_question.add_argument("--json", action="store_true")
    wf_resume = workflow_actions.add_parser("resume", help="resume a saved workflow project with optional new evidence")
    wf_resume.add_argument("project_id")
    wf_resume.add_argument("--db", default="phy_research.sqlite3")
    wf_resume.add_argument("--out-dir", default=".")
    wf_resume.add_argument("--new-evidence", nargs="*",
                           help="JSON file(s) with observed/published evidence records")
    wf_resume.add_argument("--max-tasks", type=int, default=10)
    wf_resume.add_argument("--runtime-seconds", type=float, default=120)
    wf_resume.add_argument("--seed", type=int, default=42)
    wf_resume.add_argument("--accept-error", type=float, default=0.02)
    wf_resume.add_argument("--json", action="store_true")
    wf_projects = workflow_actions.add_parser("projects", help="list saved workflow projects")
    wf_projects.add_argument("--db", default="phy_research.sqlite3")
    wf_projects.add_argument("--limit", type=int, default=20)
    wf_projects.add_argument("--json", action="store_true")
    wf_project = workflow_actions.add_parser("project", help="show a saved workflow project report")
    wf_project.add_argument("project_id")
    wf_project.add_argument("--db", default="phy_research.sqlite3")
    wf_project.add_argument("--format", choices=["md", "json"], default="md")
    wf_project.add_argument("--out")

    unified_project = sub.add_parser(
        "project", help="unified research projects: list, inspect, run, resume, cancel, replan, migrate, audit"
    )
    up_actions = unified_project.add_subparsers(dest="project_action", required=True)
    def _up(name, help_text):
        return up_actions.add_parser(name, help=help_text)
    up = _up("list", "list all projects from the unified store (auto-migrates legacy records)")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--limit", type=int, default=100)
    up.add_argument("--json", action="store_true")
    up = _up("show", "inspect a project, task graph, evidence, conclusions and provenance")
    up.add_argument("project_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--format", choices=["md", "json"], default="md")
    up.add_argument("--json", action="store_true")
    up.add_argument("--out")
    up = _up("graph", "view the task dependency graph and explainable schedule")
    up.add_argument("project_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--json", action="store_true")
    up = _up("tasks", "list tasks in a project")
    up.add_argument("project_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--json", action="store_true")
    up = _up("task", "show one task, dependencies, priority explanation and output")
    up.add_argument("task_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--json", action="store_true")
    up = _up("task-types", "list typed task contracts and categories")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--json", action="store_true")
    common_run = dict()
    up = _up("question", "plan and run a complete unified investigation")
    up.add_argument("--question", required=True)
    up.add_argument("--field", default="general")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--out-dir", default=".")
    up.add_argument("--params", help="JSON object of explicit model parameters")
    up.add_argument("--model-options", help="JSON object of solver options")
    up.add_argument("--sweep", help="JSON object mapping sweep parameters to bounded value lists")
    up.add_argument("--max-sweep-evaluations", type=int, default=8)
    up.add_argument("--live-literature", action="store_true")
    up.add_argument("--discover-datasets", action="store_true")
    up.add_argument("--dataset-cache-dir")
    up.add_argument("--max-papers", type=int, default=2)
    up.add_argument("--dataset-limit", type=int, default=3)
    up.add_argument("--max-tasks", type=int, default=50)
    up.add_argument("--runtime-seconds", type=float, default=300)
    up.add_argument("--seed", type=int, default=42)
    up.add_argument("--plan-only", action="store_true")
    up.add_argument("--json", action="store_true")
    up = _up("run", "run eligible tasks for an existing unified project")
    up.add_argument("project_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--out-dir", default=".")
    up.add_argument("--params", help="JSON object of explicit model parameters")
    up.add_argument("--model-options", help="JSON object of solver options")
    up.add_argument("--sweep", help="JSON object mapping sweep parameters to bounded value lists")
    up.add_argument("--live-literature", action="store_true")
    up.add_argument("--discover-datasets", action="store_true")
    up.add_argument("--dataset-cache-dir")
    up.add_argument("--max-tasks", type=int, default=50)
    up.add_argument("--runtime-seconds", type=float, default=300)
    up.add_argument("--seed", type=int, default=42)
    up.add_argument("--resume", action="store_true")
    up.add_argument("--json", action="store_true")
    up = _up("resume", "resume an interrupted or blocked unified project with optional new evidence")
    up.add_argument("project_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--out-dir", default=".")
    up.add_argument("--new-evidence", nargs="*")
    up.add_argument("--max-tasks", type=int, default=50)
    up.add_argument("--runtime-seconds", type=float, default=300)
    up.add_argument("--seed", type=int, default=42)
    up.add_argument("--json", action="store_true")
    up = _up("cancel", "cancel a task at a safe boundary")
    up.add_argument("task_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--reason", default="Cancelled by user")
    up.add_argument("--json", action="store_true")
    up = _up("replan", "replan after failure or new evidence without repeating completed work")
    up.add_argument("project_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--reason", default="manual replan")
    up.add_argument("--new-evidence", nargs="*")
    up.add_argument("--run", action="store_true")
    up.add_argument("--out-dir", default=".")
    up.add_argument("--max-tasks", type=int, default=50)
    up.add_argument("--runtime-seconds", type=float, default=300)
    up.add_argument("--seed", type=int, default=42)
    up.add_argument("--json", action="store_true")
    up = _up("evidence", "inspect evidence records, provenance and stale conclusions")
    up.add_argument("project_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--json", action="store_true")
    up = _up("provenance", "inspect project audit history, task provenance and reproducibility")
    up.add_argument("project_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--json", action="store_true")
    up = _up("reproducibility", "list reproducibility records, check changed inputs, or compare a rerun")
    up.add_argument("project_id", nargs="?")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--compare", help="original reproducibility record id")
    up.add_argument("--rerun-json", help="JSON file with rerun record or outputs")
    up.add_argument("--json", action="store_true")
    up = _up("memory", "view project research memory")
    up.add_argument("project_id")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--kind")
    up.add_argument("--json", action="store_true")
    up = _up("memory-search", "find reusable context from other projects with provenance")
    up.add_argument("query")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--exclude-project")
    up.add_argument("--limit", type=int, default=10)
    up.add_argument("--json", action="store_true")
    up = _up("migrate", "migrate both legacy project namespaces into the unified store")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--no-backup", action="store_true")
    up.add_argument("--dry-run", action="store_true")
    up.add_argument("--namespace", choices=["research", "workflow"])
    up.add_argument("--json", action="store_true")
    up = _up("doctor", "diagnose database, migration, lease and foreign-key health")
    up.add_argument("--db", default="phy_research.sqlite3")
    up.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    def project_input_options():
        dataset_paths = getattr(args, "dataset", None)
        units_path = getattr(args, "units", None)
        provenance_path = getattr(args, "provenance", None)
        if not dataset_paths:
            if units_path or provenance_path:
                parser.error("--units and --provenance require --dataset")
            return {}
        try:
            units = (
                json.loads(Path(units_path).read_text(encoding="utf-8"))
                if units_path else None
            )
            provenance = (
                json.loads(Path(provenance_path).read_text(encoding="utf-8"))
                if provenance_path else None
            )
        except (OSError, ValueError) as exc:
            parser.error(f"Could not read dataset metadata: {exc}")
        if units is not None and not isinstance(units, dict):
            parser.error("units JSON must be an object")
        if provenance is not None and not isinstance(provenance, dict):
            parser.error("provenance JSON must be an object")
        return {
            "dataset": dataset_paths,
            "units": units,
            "dataset_provenance": provenance,
            "outputs": getattr(args, "outputs", None),
        }

    if args.command == "project":
        from phy_unified_cli import run_unified_command
        return run_unified_command(args)
    if args.command == "datasets":
        return run_dataset_command(args)
    if args.command in ("graph", "discover", "models"):
        from phy_cli_extra import run_graph_command, run_discover_command, run_models_command
        if args.command == "graph":
            return run_graph_command(args)
        if args.command == "discover":
            return run_discover_command(args)
        return run_models_command(args)
    if args.command == "workflow":
        from phy_cli_extra import run_project_command
        return run_project_command(args, ResearchRepository(args.db))
    if args.command == "literature":
        if args.literature_action == "search":
            try:
                result = search_literature(
                    args.query,
                    max_results=args.limit,
                    providers=args.providers,
                    cache_dir=args.cache_dir,
                )
            except (OSError, ValueError) as exc:
                parser.error(f"Could not search literature: {exc}")
            if args.json:
                print(json.dumps(analyze_literature(result["papers"]), indent=2, sort_keys=True))
            else:
                for paper in analyze_literature(result["papers"]):
                    print(
                        f"{paper.get('title')} [{paper.get('content_status')}] "
                        f"- {paper.get('url')}"
                    )
                    if paper.get("abstract_claims"):
                        print("  abstract claims:")
                        for claim in paper["abstract_claims"][:5]:
                            print(f"    [{claim['claim_type']}] {claim['text']}")
                for error in result["errors"]:
                    print(f"{error['provider']} unavailable: {error['error']}")
            return 0

        if args.literature_action == "inspect":
            result = search_literature(
                args.identifier,
                max_results=10,
                providers=[args.provider],
            )
            paper = next(
                (
                    item for item in result["papers"]
                    if args.identifier.lower() in (
                        str(item.get("primary_id") or "").lower(),
                        str((item.get("identifiers") or {}).get("doi") or "").lower(),
                        str((item.get("identifiers") or {}).get("arxiv") or "").lower(),
                        str(item.get("title") or "").lower(),
                    )
                ),
                result["papers"][0] if result["papers"] else None,
            )
            if paper is None:
                output = {
                    "identifier": args.identifier,
                    "status": "not_found",
                    "provider_errors": result["errors"],
                }
                if args.json:
                    print(json.dumps(output, indent=2, sort_keys=True))
                else:
                    print(f"Paper not found: {args.identifier}")
                return 2
            inspected = inspect_paper(
                paper,
                retrieve_arxiv_source=args.retrieve_arxiv_source,
            )
            if args.json:
                print(json.dumps(inspected, indent=2, sort_keys=True))
            else:
                print(json.dumps(inspected, indent=2, sort_keys=True))
            return 0
    repo = ResearchRepository(args.db)

    if args.command == "research" and args.action in ("question", "project"):
        from phy_project import (
            ResearchProjectRepository,
            create_research_project,
            render_project_json,
            render_project_markdown,
            run_research_project,
            validate_project_hypotheses,
            write_project_reports,
        )

        if args.action == "question":
            if getattr(args, "resume", None):
                project_id = args.resume
            else:
                if not getattr(args, "question", None):
                    parser.error("--question is required when creating a project")
                project = create_research_project(
                    args.question,
                    field=args.field,
                    database=args.db,
                )
                project_id = project.project_id
            project = run_research_project(
                project_id,
                max_cycles=args.max_cycles,
                runtime_seconds=args.runtime_seconds,
                discover=args.discover,
                providers=args.provider,
                dataset_cache_dir=args.dataset_cache_dir,
                literature=args.literature,
                database=args.db,
                seed=args.seed,
                resume=bool(args.resume),
                **project_input_options(),
            )
            reports = write_project_reports(project, args.out_dir)
            content = (
                json.dumps(render_project_json(project), indent=2, sort_keys=True)
                if args.json else render_project_markdown(project)
            )
            print(content)
            print(f"\nSaved {reports['markdown']} and {reports['json']}; project id {project.project_id}")
            return 0 if project.status == "completed" else 2

        if args.project_action == "question":
            project = create_research_project(
                args.question,
                field=args.field,
                database=args.db,
            )
            project = run_research_project(
                project.project_id,
                max_cycles=args.max_cycles,
                runtime_seconds=args.runtime_seconds,
                discover=args.discover,
                providers=args.provider,
                dataset_cache_dir=args.dataset_cache_dir,
                literature=args.literature,
                database=args.db,
                seed=args.seed,
                **project_input_options(),
            )
            reports = write_project_reports(project, args.out_dir)
            content = (
                json.dumps(render_project_json(project), indent=2, sort_keys=True)
                if args.json else render_project_markdown(project)
            )
            print(content)
            print(f"\nSaved {reports['markdown']} and {reports['json']}; project id {project.project_id}")
            return 0 if project.status == "completed" else 2

        if args.project_action == "create":
            project = create_research_project(
                args.question,
                field=args.field,
                database=args.db,
            )
            print(json.dumps({
                "project_id": project.project_id,
                "tasks": [
                    {"task_id": task.task_id, "task_type": task.task_type, "title": task.title}
                    for task in project.tasks
                ],
            }, indent=2))
            return 0

        project_repo = ResearchProjectRepository(args.db)
        if args.project_action == "delegate-aether":
            from phy_aether import make_request

            project = project_repo.get_project(args.project_id)
            if project is None:
                parser.error(f"Research project not found: {args.project_id}")
            task = next((item for item in project.tasks if item.task_id == args.task_id), None)
            if task is None:
                parser.error(f"Research task not found in project: {args.task_id}")
            try:
                request = make_request(
                    project.question, args.model, args.values, project.project_id, task.task_id,
                    rerun=args.rerun,
                )
                project_repo.set_execution_request(project.project_id, task.task_id, request)
            except ValueError as exc:
                parser.error(str(exc))
            print(
                f"Attached Aether theory request {request['request_id']} to {task.title}. "
                f"Resume with: phy-discover research project resume {project.project_id} --db {args.db}"
            )
            return 0
        if args.project_action == "list":
            from phy_unified import UnifiedStore
            unified = UnifiedStore(project_repo)
            rows = unified.list_projects(limit=100, include_legacy_unmigrated=True)
            for row in rows:
                print(f"{row['project_id']} [{row['status']}] {row['field']}: {row['question']} "
                      f"(source={row['source_namespace']})")
            if not rows:
                print("No research projects found.")
            return 0

        if args.project_action == "validate":
            try:
                units = (
                    json.loads(Path(args.units).read_text(encoding="utf-8"))
                    if args.units else None
                )
                provenance = json.loads(
                    Path(args.provenance).read_text(encoding="utf-8")
                )
                uncertainties = (
                    json.loads(Path(args.uncertainties).read_text(encoding="utf-8"))
                    if args.uncertainties else None
                )
                if units is not None and not isinstance(units, dict):
                    raise ValueError("units JSON must be an object")
                if not isinstance(provenance, dict):
                    raise ValueError("provenance JSON must be an object")
                if uncertainties is not None and not isinstance(uncertainties, dict):
                    raise ValueError("uncertainties JSON must be an object")
                project = validate_project_hypotheses(
                    args.project_id,
                    args.dataset,
                    units=units,
                    provenance=provenance,
                    database=args.db,
                    seed=args.seed,
                    accept_err=args.accept_error,
                    measurement_uncertainties=uncertainties,
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                parser.error(f"Could not validate project hypotheses: {exc}")
            reports = write_project_reports(project, args.out_dir)
            content = (
                json.dumps(render_project_json(project), indent=2, sort_keys=True)
                if args.json else render_project_markdown(project)
            )
            print(content)
            print(
                f"\nSaved {reports['markdown']} and {reports['json']}; "
                f"project id {project.project_id}"
            )
            return 0

        if args.project_action == "inference":
            project = project_repo.get_project(args.project_id)
            if project is None:
                parser.error(f"Research project not found: {args.project_id}")
            history = project_repo.inference_history(args.project_id, args.limit)
            content = {
                "project_id": args.project_id,
                "scientific_conclusion": project.conclusion.get("scientific_conclusion", {}),
                "inference_history": history,
            }
            if args.json:
                print(json.dumps(content, indent=2, sort_keys=True))
            else:
                print(f"Scientific inference for project {args.project_id}")
                print(
                    "Conclusion: "
                    f"{content['scientific_conclusion'].get('classification', 'not_testable')}"
                )
                for item in history:
                    print(
                        f"- {item['inference_id']} [{item['inference_type']}] "
                        f"{item['record'].get('status', 'unknown')}"
                    )
                    if item["record"].get("best_by_AIC"):
                        print(f"  Best AIC model: {item['record']['best_by_AIC']}")
            return 0

        if args.project_action == "show":
            project = project_repo.get_project(args.project_id)
            if project is None:
                parser.error(f"Research project not found: {args.project_id}")
            content = (
                render_project_markdown(project) if args.format == "md"
                else json.dumps(render_project_json(project), indent=2, sort_keys=True)
            )
            if args.out:
                output = Path(args.out)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(content, encoding="utf-8")
            else:
                print(content)
            return 0

        if args.project_action == "resume":
            project = run_research_project(
                args.project_id,
                max_cycles=args.max_cycles,
                runtime_seconds=args.runtime_seconds,
                discover=args.discover,
                providers=args.provider,
                dataset_cache_dir=args.dataset_cache_dir,
                literature=args.literature,
                database=args.db,
                seed=args.seed,
                resume=True,
                **project_input_options(),
            )
            reports = write_project_reports(project, args.out_dir)
            content = (
                json.dumps(render_project_json(project), indent=2, sort_keys=True)
                if args.json else render_project_markdown(project)
            )
            print(content)
            print(f"\nSaved {reports['markdown']} and {reports['json']}; project id {project.project_id}")
            return 0 if project.status == "completed" else 2

    if args.command == "knowledge":
        if args.export_json:
            path = Path(args.export_json)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(repo.export_knowledge(), indent=2, sort_keys=True, allow_nan=False),
                encoding="utf-8",
            )
            print(f"Exported knowledge JSON to {path}")
            return 0
        if args.import_json or args.import_url:
            try:
                document, imported_from, payload_sha256 = _read_knowledge_payload(
                    path=args.import_json, url=args.import_url
                )
                result = repo.import_knowledge(
                    document, imported_from=imported_from,
                    payload_sha256=payload_sha256,
                )
            except (OSError, ValueError, sqlite3.IntegrityError,
                    urllib.error.URLError, TimeoutError) as exc:
                parser.error(f"Could not import knowledge: {exc}")
            print(
                "Imported "
                f"{result['claims']} equation claim(s), {result['concepts']} concept(s), "
                f"{result['concept_relations']} sourced relation(s); "
                f"payload SHA-256 {result['payload_sha256']}."
            )
            print("Imported claim content and source metadata have not been independently reviewed.")
            return 0
        claims = repo.search(args.query, args.field)
        for claim in claims:
            _print_claim(claim)
        if args.check_equations or args.constraints:
            for claim in claims:
                if args.check_equations:
                    check = check_equation(claim)
                    if args.json:
                        print(json.dumps(check, indent=2, sort_keys=True))
                    else:
                        print(
                            f"Constraint check {claim['id']}: {check['overall_status']}"
                        )
                        for item in check["checks"]:
                            print(f"  {item['name']}: {item['status']} — {item['detail']}")
                if args.constraints:
                    print(
                        f"Constraints {claim['id']}: "
                        f"assumptions={claim['assumptions']}; "
                        f"conditions={claim['conditions']}"
                    )
        if args.concepts:
            concepts = repo.search_concepts(args.query, args.field)
            for concept in concepts:
                _print_concept(concept, repo.concept_relations(concept["id"]))
            print(f"{len(concepts)} local concept record(s).")
        print(f"{len(claims)} local equation record(s); these are not a complete literature search.")
        if args.arxiv or args.providers:
            providers = args.providers or ["arxiv"]
            try:
                metadata = search_literature(
                    args.query or args.field,
                    max_results=10,
                    providers=providers,
                )
                for paper in metadata["papers"]:
                    identifiers = ", ".join(
                        f"{key}:{value}"
                        for key, value in paper.get("identifiers", {}).items()
                        if value
                    )
                    print(
                        f"{paper['source']} metadata: {paper['title']} — "
                        f"{paper['url']} [{identifiers or 'no identifier'}]"
                    )
                for error in metadata["errors"]:
                    print(
                        f"{error['provider']} unavailable: {error['error']}",
                        file=sys.stderr,
                    )
                print(metadata["review_note"])
            except (urllib.error.URLError, TimeoutError, ET.ParseError, OSError) as exc:
                print(f"Literature metadata unavailable: {exc}", file=sys.stderr)
                return 2
        return 0

    if args.action == "autonomous":
        progress = (
            (lambda stage, detail: print(f"[{stage}] {detail}", flush=True))
            if args.verbose else None
        )
        try:
            summary = run_autonomous_research(
                field=args.field, max_cycles=args.max_cycles,
                runtime_seconds=args.runtime_seconds, data_directory=args.data_dir,
                recursive=args.recursive, simulate_missing=args.simulate,
                database=args.db, memory=False if args.no_memory else args.memory,
                seed=args.seed, progress=progress, resume_run_id=args.resume,
                question=args.question, out_dir=args.out_dir,
                max_follow_ups=args.max_follow_ups, dataset_urls=args.dataset_url,
                discover_datasets=args.discover,
                dataset_cache_dir=args.dataset_cache_dir,
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(render_autonomous_markdown(summary))
        print(f"\nSaved autonomous run {summary['autonomous_run_id']} in {args.out_dir}")
        return 0 if summary["status"] == "completed" else 2

    if args.action == "start":
        dataset = args.dataset
        units = json.loads(Path(args.units).read_text(encoding="utf-8")) if args.units else None
        dataset_provenance = (json.loads(Path(args.provenance).read_text(encoding="utf-8"))
                              if args.provenance else None)
        measurement_uncertainties = (
            json.loads(Path(args.uncertainties).read_text(encoding="utf-8"))
            if args.uncertainties else None
        )
        report = run_investigation(
            args.question, args.field, dataset=dataset, units=units, source=args.source,
            database=args.db, memory=False if args.no_memory else args.memory, seed=args.seed,
            accept_err=args.accept_error, arxiv_query=args.arxiv_query,
            progress=lambda stage, detail: print(f"[{stage}] {detail}", flush=True),
            outputs=args.outputs,
            dataset_provenance=dataset_provenance,
            measurement_uncertainties=measurement_uncertainties,
        )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_visualization_files(report, out_dir)
        md_path = out_dir / f"phy_research_{report['id']}.md"
        json_path = out_dir / f"phy_research_{report['id']}.json"
        md_path.write_text(render_markdown(report), encoding="utf-8")
        json_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
                             encoding="utf-8")
        print(render_markdown(report))
        print(f"\nSaved {md_path} and {json_path}; investigation id {report['id']}")
        return 0 if report["status"] != "inconclusive" else 2

    if args.action == "continue":
        units = json.loads(Path(args.units).read_text(encoding="utf-8")) if args.units else None
        dataset_provenance = (json.loads(Path(args.provenance).read_text(encoding="utf-8"))
                              if args.provenance else None)
        measurement_uncertainties = (
            json.loads(Path(args.uncertainties).read_text(encoding="utf-8"))
            if args.uncertainties else None
        )
        try:
            report = continue_investigation(
                args.run_id, dataset=args.dataset, units=units, source=args.source,
                database=args.db, memory=False if args.no_memory else args.memory, seed=args.seed,
                accept_err=args.accept_error, arxiv_query=args.arxiv_query,
                progress=lambda stage, detail: print(f"[{stage}] {detail}", flush=True),
                outputs=args.outputs,
                dataset_provenance=dataset_provenance,
                measurement_uncertainties=measurement_uncertainties,
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_visualization_files(report, out_dir)
        md_path = out_dir / f"phy_research_{report['id']}.md"
        json_path = out_dir / f"phy_research_{report['id']}.json"
        md_path.write_text(render_markdown(report), encoding="utf-8")
        json_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
                             encoding="utf-8")
        print(render_markdown(report))
        print(f"\nSaved {md_path} and {json_path}; continuation id {report['id']}")
        return 0 if report["status"] != "inconclusive" else 2

    if args.action == "history":
        for row in repo.history(args.limit):
            parent = f" (continued from {row['parent_run_id']})" if row["parent_run_id"] else ""
            print(f"{row['run_id']} [{row['status']}] {row['field']}: {row['question']}{parent}")
        return 0
    if args.action == "search":
        rows = repo.search_investigations(args.query, args.field, args.limit)
        for row in rows:
            parent = f" (continued from {row['parent_run_id']})" if row["parent_run_id"] else ""
            print(f"{row['run_id']} [{row['status']}] {row['field']}: {row['question']}{parent}")
        if not rows:
            print("No saved investigations matched.")
        return 0

    report = repo.get_investigation(args.run_id)
    if report is None:
        parser.error(f"Investigation not found: {args.run_id}")
    if args.action == "show":
        print(render_markdown(report))
        return 0
    content = render_markdown(report) if args.format == "md" else json.dumps(
        report, indent=2, allow_nan=False
    )
    if args.out:
        output_path = Path(args.out)
        if args.format == "md":
            _write_visualization_files(report, output_path.parent)
            content = render_markdown(report)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
    else:
        print(content)
    return 0


if __name__ == "__main__":
    main()
