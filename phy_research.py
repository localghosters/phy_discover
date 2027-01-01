"""Local-first physics knowledge and reproducible research workflows.

Scientific reference retrieval is deliberately metadata-only: a search result is
not treated as evidence for a physical claim until a person reviews its source.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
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
        "relation": {"lhs": {"P": 1}, "rhs": [{"coefficient": 2 * math.pi / math.sqrt(6.67430e-11),
                                                     "powers": {"a": 1.5, "M": -0.5}}]},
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
                     "rhs": [{"coefficient": 8.9875517923e9,
                              "powers": {"q1": 1, "q2": 1, "r": -2}}]},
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
                     "rhs": [{"coefficient": 8.9875517873681764e16, "powers": {"m": 1}}]},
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
                    source_id TEXT NOT NULL REFERENCES sources(source_id)
                );
                CREATE TABLE IF NOT EXISTS claim_versions (
                    claim_id TEXT NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
                    version_sha256 TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    PRIMARY KEY (claim_id, version_sha256)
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
                    (src_id, item["source_title"], item["source_url"], "OpenStax",
                     "textbook", json.dumps({"access": "curated reference; not fetched at runtime"})),
                )
                db.execute(
                    """INSERT INTO claims
                       (claim_id,field,title,equation,variables_json,assumptions_json,
                        conditions,relation_json,source_id)
                       VALUES (?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(claim_id) DO UPDATE SET
                         field=excluded.field,title=excluded.title,equation=excluded.equation,
                         variables_json=excluded.variables_json,
                         assumptions_json=excluded.assumptions_json,conditions=excluded.conditions,
                         relation_json=excluded.relation_json,source_id=excluded.source_id""",
                    (item["id"], item["field"], item["title"], item["equation"],
                     json.dumps(item["variables"], sort_keys=True),
                     json.dumps(item["assumptions"]), item["conditions"],
                     json.dumps(item["relation"], sort_keys=True), src_id),
                )
                record = json.dumps(item, sort_keys=True, separators=(",", ":"))
                version = hashlib.sha256(record.encode("utf-8")).hexdigest()
                db.execute(
                    "INSERT OR IGNORE INTO claim_versions VALUES (?,?,?,?)",
                    (item["id"], version, _utc_now(), record),
                )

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
                        s.organization,s.source_type
                 FROM claims c JOIN sources s ON s.source_id=c.source_id""" + where + \
            " ORDER BY c.field,c.title LIMIT ?"
        with self.connect() as db:
            rows = db.execute(sql, (*args, int(limit))).fetchall()
        return [self._claim_dict(row) for row in rows]

    @staticmethod
    def _claim_dict(row):
        return {
            "id": row["claim_id"], "field": row["field"], "title": row["title"],
            "equation": row["equation"], "variables": json.loads(row["variables_json"]),
            "assumptions": json.loads(row["assumptions_json"]), "conditions": row["conditions"],
            "relation": json.loads(row["relation_json"]),
            "source": {"title": row["source_title"], "url": row["source_url"],
                       "organization": row["organization"], "type": row["source_type"]},
        }

    def relation_for(self, claim):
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
    if not isinstance(dataset, dict):
        return None
    columns = {str(name): np.asarray(values).tolist() for name, values in dataset.items()}
    lengths = {len(values) for values in columns.values() if isinstance(values, list)}
    if len(lengths) != 1 or (lengths and next(iter(lengths)) > limit):
        return None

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

    return {"columns": {name: clean(values) for name, values in columns.items()},
            "units": dict(units or {})}


def _restore_snapshot(snapshot):
    restored = {}
    for name, values in snapshot.get("columns", {}).items():
        if isinstance(values, list) and all(
            value is None or isinstance(value, (int, float, bool)) for value in values
        ):
            restored[name] = np.asarray(
                [np.nan if value is None else float(value) for value in values], dtype=float
            )
        else:
            restored[name] = np.asarray(values)
    return restored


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
                      parent_run_id=None, inherited_provenance=None, outputs=None):
    """Execute a bounded evidence → discovery → validation → report workflow."""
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
    def notify(stage, detail):
        if progress is not None:
            progress(stage, detail)

    repo = ResearchRepository(database)
    run_id = str(uuid.uuid4())
    events = []
    if parent_run_id:
        events.append({"stage": "continuation", "status": "started",
                       "detail": f"Continuing investigation {parent_run_id}."})
    references = repo.search(query="", field=field, limit=100)
    events.append({"stage": "knowledge", "status": "complete",
                   "detail": f"Loaded {len(references)} sourced local equation records."})
    notify("knowledge", f"loaded {len(references)} local equation records")

    source_info = None
    notes = []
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
            notify("evidence", notes[-1])
    elif source:
        raise ValueError(f"Unsupported evidence source: {source}")
    if dataset is not None and source_info is None and inherited_provenance:
        source_info = dict(inherited_provenance)
        source_info["source"] = f"reused snapshot from {source_info.get('source', 'prior dataset')}"
        source_info["reused_from_investigation"] = parent_run_id

    literature = None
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
            "background": references, "gap": {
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
            "validation": {"status": "not_run",
                           "measurement_uncertainty": {"status": "not_run"}},
            "experiment_plan": {"status": "blocked",
                                "reason": "A candidate model and empirical ranges are required.",
                                "performed": False},
            "dataset": {"source": None, "rows": 0, "sha256": None},
            "literature_metadata": literature, "notes": notes, "events": events,
            "reproducibility": {"seed": seed, "accept_err": accept_err,
                                "input_configuration": {"question": question, "field": field,
                                                        "units": units, "outputs": outputs}},
            "limitations": ["No data were analyzed; no research gap or physical finding is asserted."],
        }
        report = _json_safe(report)
        repo.save_investigation(report)
        notify("complete", "investigation is inconclusive; no empirical evidence was available")
        return report

    known = []
    known_claims = []
    nasa_data = bool(source_info and source_info.get("source_type") == "nasa_exoplanet_archive")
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
    result = engine.discover(
        engine_data, outputs=engine_outputs, dims=dims, base_dims=base_dims, known=known,
        seed=seed, verbose=False, priors=False, memory=memory, name=question[:80],
        domain=field, commit=True, accept_err=accept_err,
    )
    digest, digest_scope = _dataset_digest(result, dataset)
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
            "independent_dataset_validation": not nasa_data,
            "residual_association_leads": _residual_association_screen(relation, result.bundle),
            "residual_association_screen_settings": {
                "method": "Spearman rank association, unadjusted, training split only",
                "minimum_complete_rows": 10,
                "minimum_absolute_spearman_rho": 0.5,
            },
        })
    uncertainty_diagnostic = _measurement_uncertainty_diagnostic(
        dataset, source_info if nasa_data else None
    )
    hypotheses = [_hypothesis_dict(e, accept_err) for e in result.entries]
    for i, h in enumerate(hypotheses):
        h["validation"]["strategy"] = result.bundle.validation_strategy
        h["validation"]["data_independence"] = (
            "not independent: catalog parameters may be derived from the relationship"
            if nasa_data else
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
        h["competing_explanations"] = [
            other.rel.text() for j, other in enumerate(result.entries)
            if j != i and other.rel.lhs_var() == result.entries[i].rel.lhs_var()
        ] if result.entries[i].rel.is_explicit() else []
        # A local equation match is not a comprehensive literature search.
        h["limitations"].append("Known-equation comparison is limited to the local curated knowledge base.")
    if source_info:
        source_info["sha256"] = digest
        source_info["digest_scope"] = digest_scope
    elif isinstance(dataset, (str, os.PathLike, list, tuple)):
        paths = [dataset] if isinstance(dataset, (str, os.PathLike)) else list(dataset)
        source_info = {
            "source": "user-provided local dataset",
            "files": [str(Path(p).resolve()) for p in paths],
            "sha256": digest, "digest_scope": digest_scope,
        }
    else:
        source_info = {"source": "user-provided in-memory dataset", "sha256": digest,
                       "digest_scope": digest_scope}

    known_matches = [h for h in hypotheses
                     if h["classification"] in ("rediscovered_relationship", "known_relationship")]
    known_matches += [
        {"relation": model["relation"], "classification": model["classification"],
         "known_law_match": True}
        for model in catalog_models
        if model["classification"] == "known_relationship_supported_on_dataset"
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
    if nasa_data and known_matches:
        gap = {
            "status": "known_relation_consistency_only",
            "summary": "Catalog parameters are consistent with a locally known relationship, but this source may derive semi-major axis from period and stellar mass; independent validation is not established.",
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
    elif model_discrepancies and not nasa_data:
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
    elif known_model_failures and not nasa_data:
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
            "status": ("catalog_pattern_requires_independent_data" if nasa_data
                       else "candidate_requires_literature_review"),
            "summary": ("A candidate relationship remains in catalog data, but its parameters may be derived from the same model."
                        if nasa_data else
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
    plan = _experiment_plan(result.entries, result.bundle, accept_err)
    notify("validation", f"evaluated {len(hypotheses)} candidates; final holdout was not used for selection")
    status = "analysis_complete" if hypotheses else "inconclusive"
    snapshot_units = units or (source_info.get("columns", {}) if source_info else {})
    report = {
        "schema_version": 1, "id": run_id, "parent_run_id": parent_run_id,
        "created_at": _utc_now(),
        "question": question, "field": field, "status": status,
        "background": references, "gap": gap, "hypotheses": hypotheses,
        "validation": {
            "status": "completed" if hypotheses else "no_candidates",
            "strategy": result.bundle.validation_strategy,
            "final_holdout_used_for_selection": False,
            "independent_dataset_validation": (
                False if nasa_data else "not established from dataset metadata"
            ),
            "measurement_uncertainty": uncertainty_diagnostic,
            "catalog_model_comparisons": catalog_models,
            "acceptance_error_threshold": accept_err,
            "rows": int(result.bundle.full.n),
            "experiments": int(result.bundle.full.n_exp),
            "result_summary": result.summary(),
            "counts": result.counts(),
        },
        "experiment_plan": plan,
        "dataset": {"source": source_info["source"], "provenance": source_info,
                    "units": snapshot_units,
                    "rows": int(result.bundle.full.n), "experiments": int(result.bundle.full.n_exp),
                    "sha256": digest, "digest_scope": digest_scope,
                    "snapshot": _column_snapshot(dataset, snapshot_units)},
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
                                    "units": units, "outputs": outputs},
        },
        "limitations": [
            "Catalog claims are curated pointers; source pages and all scientific assumptions should be reviewed before use.",
            "The bundled equation catalog is small and is not a substitute for literature review.",
            "The discovery engine does not weight fits or candidate acceptance by per-observation uncertainties; only the NASA Kepler diagnostic propagates them to a first-order residual check.",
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
                           accept_err=None, arxiv_query=None, progress=None, outputs=None):
    """Continue an unresolved run with new evidence or its verified saved input."""
    repo = ResearchRepository(database)
    previous = repo.get_investigation(run_id)
    if previous is None:
        raise ValueError(f"Investigation not found: {run_id}")
    inherited = None
    if dataset is not None and source:
        raise ValueError("Choose either a new local dataset or an external source, not both")
    if dataset is None and source is None:
        old_data = previous.get("dataset", {})
        snapshot = old_data.get("snapshot")
        if snapshot:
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
    if outputs is None:
        outputs = configuration.get("input_configuration", {}).get("outputs")
    return run_investigation(
        previous["question"], field=previous.get("field", "general"),
        dataset=dataset, units=units, source=source, database=database,
        memory=memory, seed=seed if seed is not None else configuration.get("seed", 42),
        accept_err=(accept_err if accept_err is not None else
                    validation.get("acceptance_error_threshold", 0.02)),
        arxiv_query=arxiv_query, progress=progress,
        outputs=outputs,
        parent_run_id=run_id, inherited_provenance=inherited,
    )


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
            f"Assumptions: {'; '.join(claim['assumptions'])}. "
            f"Source: [{claim['source']['title']}]({claim['source']['url']}).",
        ]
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
        f"- Rows / experiments: {dataset.get('rows', 0)} / {dataset.get('experiments', 0)}",
        f"- SHA-256: `{dataset.get('sha256')}`",
        f"- Digest scope: {dataset.get('digest_scope', 'not available')}",
        f"- Units: `{dataset.get('units', {})}`",
    ]
    if dataset.get("provenance", {}).get("url"):
        lines.append(f"- Retrieved from: {dataset['provenance']['url']}")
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
    lines += ["", "## Validation protocol", "",
              f"- Strategy: {report.get('validation', {}).get('strategy', 'not run')}",
              "- The final holdout was not used for candidate selection.",
              "- Relationships are not claimed as new physical laws.", "",
              "## Measurement uncertainty", ""]
    uncertainty = report.get("validation", {}).get("measurement_uncertainty", {})
    if uncertainty.get("status") == "diagnostic_only":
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
    lines += ["", "## Reproducibility", "",
              "```json", json.dumps(report.get("reproducibility", {}), indent=2), "```", ""]
    return "\n".join(lines)


def _print_claim(claim):
    print(f"{claim['title']} [{claim['field']}]")
    print(f"  {claim['equation']}")
    print(f"  Assumptions: {'; '.join(claim['assumptions'])}")
    print(f"  Source: {claim['source']['title']} — {claim['source']['url']}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="phy-discover-research")
    sub = parser.add_subparsers(dest="command", required=True)
    knowledge = sub.add_parser("knowledge", help="search curated equations and scientific references")
    knowledge.add_argument("query", nargs="?", default="")
    knowledge.add_argument("--field", default="all")
    knowledge.add_argument("--db", default="phy_research.sqlite3")
    knowledge.add_argument("--arxiv", action="store_true", help="also retrieve arXiv metadata (network required)")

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
    start.add_argument("--memory")
    start.add_argument("--out-dir", default=".")
    start.add_argument("--seed", type=int, default=42)
    start.add_argument("--accept-error", type=float, default=0.02)
    start.add_argument("--outputs", nargs="+", help="measured response variable(s) to model")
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
    continuation.add_argument("--memory")
    continuation.add_argument("--out-dir", default=".")
    continuation.add_argument("--seed", type=int)
    continuation.add_argument("--accept-error", type=float)
    continuation.add_argument("--outputs", nargs="+", help="response variables; defaults to the prior run setting")
    args = parser.parse_args(argv)
    repo = ResearchRepository(args.db)

    if args.command == "knowledge":
        claims = repo.search(args.query, args.field)
        for claim in claims:
            _print_claim(claim)
        print(f"{len(claims)} local equation record(s); these are not a complete literature search.")
        if args.arxiv:
            try:
                metadata = ArxivSearch().search(args.query or args.field)
                for paper in metadata["papers"]:
                    print(f"arXiv metadata: {paper['title']} — {paper['url']}")
            except (urllib.error.URLError, TimeoutError, ET.ParseError) as exc:
                print(f"arXiv unavailable: {exc}", file=sys.stderr)
                return 2
        return 0

    if args.action == "start":
        dataset = args.dataset
        units = json.loads(Path(args.units).read_text(encoding="utf-8")) if args.units else None
        report = run_investigation(
            args.question, args.field, dataset=dataset, units=units, source=args.source,
            database=args.db, memory=args.memory, seed=args.seed,
            accept_err=args.accept_error, arxiv_query=args.arxiv_query,
            progress=lambda stage, detail: print(f"[{stage}] {detail}", flush=True),
            outputs=args.outputs,
        )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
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
        try:
            report = continue_investigation(
                args.run_id, dataset=args.dataset, units=units, source=args.source,
                database=args.db, memory=args.memory, seed=args.seed,
                accept_err=args.accept_error, arxiv_query=args.arxiv_query,
                progress=lambda stage, detail: print(f"[{stage}] {detail}", flush=True),
                outputs=args.outputs,
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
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
        Path(args.out).write_text(content, encoding="utf-8")
    else:
        print(content)
    return 0


if __name__ == "__main__":
    main()
