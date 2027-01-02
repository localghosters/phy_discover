"""Three end-to-end demonstrations for the unified research architecture.

A. Classical mechanics: damped oscillator with analytical/independent validation.
B. Electromagnetism: RC circuit with bounded sweep, sensitivity and reproducibility.
C. External evidence: live public dataset discovery/retrieval via USGS NWIS.
   If the provider is unavailable, this demo reports provider_unavailable and
   exits non-zero. It never substitutes synthetic data for a live result.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phy_unified import UnifiedStore
from phy_unified_runtime import create_investigation, run_project


def run_demo_a(root: Path):
    store = UnifiedStore(str(root / "a.sqlite3"))
    options = {
        "parameters": {"m": 1, "k": 4, "b": 0.2, "x0": 1, "v0": 0},
        "out_dir": str(root / "reports"), "seed": 7,
    }
    plan = create_investigation(
        store,
        "What is the motion of a damped oscillator with m=1 k=4 b=0.2 x0=1 v0=0?",
        "classical mechanics", options=options,
    )
    summary = run_project(store, plan["project"]["project_id"], options=options,
                          max_tasks=30, runtime_seconds=120)
    tasks = {task["task_type"]: task for task in summary["tasks"]}
    numerical = tasks["numerical_computation"]["output"]
    print("A: classical mechanics")
    print("  project:", summary["project_id"], summary["project_status"])
    print("  scientific status:", summary["scientific_status"])
    print("  validation:", [c["name"] + ":" + c["status"]
                            for c in numerical.get("validation", {}).get("checks", [])])
    print("  observables:", json.dumps(numerical.get("observables"), sort_keys=True))
    print("  assumptions:", tasks["model_construction"]["output"].get("assumptions"))
    print("  still required:", summary["conclusion"].get("requirements"))
    return summary


def run_demo_b(root: Path):
    store = UnifiedStore(str(root / "b.sqlite3"))
    options = {
        "parameters": {"R": 1000, "C": 1e-6, "V0": 5},
        "simulation_sweep": {"R": [500, 1000, 2000]},
        "max_sweep_evaluations": 3, "out_dir": str(root / "reports"), "seed": 3,
    }
    plan = create_investigation(
        store,
        "How does capacitor voltage evolve in an RC circuit with R=1000 C=1e-6 V0=5?",
        "electromagnetism", options=options,
    )
    project_id = plan["project"]["project_id"]
    summary = run_project(store, project_id, options=options, max_tasks=30, runtime_seconds=120)
    tasks = {task["task_type"]: task for task in summary["tasks"]}
    numerical = tasks["numerical_computation"]["output"]
    sweep = tasks["simulation"]["output"]["sweep"]
    repro = store.list_reproducibility(project_id)
    print("B: electromagnetism (RC circuit)")
    print("  project:", project_id, summary["project_status"])
    print("  scientific status:", summary["scientific_status"])
    print("  validation:", [c["name"] + ":" + c["status"]
                            for c in numerical.get("validation", {}).get("checks", [])])
    print("  sweep evaluations:", sweep.get("evaluated"), "bounded:", sweep.get("bounded"))
    print("  sensitivity parameters:", [s["parameter"] for s in tasks["sensitivity_analysis"]["output"]["sensitivities"]])
    print("  reproducibility records:", len(repro))
    return summary


def run_demo_c(root: Path):
    from phy_research import default_dataset_registry
    store = UnifiedStore(str(root / "c.sqlite3"))
    registry = default_dataset_registry(cache_dir=str(root / "dataset_cache"))
    options = {
        "discover_datasets": True, "dataset_registry": registry,
        "dataset_limit": 2, "dataset_cache_dir": str(root / "dataset_cache"),
        "out_dir": str(root / "reports"), "seed": 5,
    }
    plan = create_investigation(
        store,
        "How does stream discharge relate to gage height at USGS monitoring sites?",
        "fluid mechanics", options=options,
    )
    summary = run_project(store, plan["project"]["project_id"], options=options,
                          max_tasks=30, runtime_seconds=120)
    tasks = {task["task_type"]: task for task in summary["tasks"]}
    discovery = tasks["dataset_discovery"]["output"]
    retrieval = tasks["dataset_retrieval"]["output"]
    print("C: external evidence (live USGS NWIS provider)")
    print("  project:", summary["project_id"], summary["project_status"])
    print("  scientific status:", summary["scientific_status"])
    print("  candidates:", len(discovery.get("candidates") or []), "errors:", discovery.get("errors"))
    for dataset in retrieval.get("datasets") or []:
        print("  dataset:", dataset.get("provider_id"), dataset.get("dataset_id"),
              "sha256:", (dataset.get("content_sha256") or "")[:16],
              "class:", dataset.get("evidence_class"))
    print("  synthesis reasons:", (tasks["evidence_synthesis"]["output"] or {}).get("reasons"))
    if discovery.get("status") == "provider_unavailable" or not retrieval.get("datasets"):
        print("  PROVIDER UNAVAILABLE: no synthetic data was substituted.")
        return None
    return summary


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        a = run_demo_a(root)
        b = run_demo_b(root)
        c = run_demo_c(root)
        ok = (a["scientific_status"] == "computationally_validated_only"
              and b["scientific_status"] == "computationally_validated_only"
              and c is not None)
        print("demo_ok:", ok)
        return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
