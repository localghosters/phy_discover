"""CLI for the unified research project/task architecture."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from phy_research import _json_safe
from phy_unified import UnifiedStore
from phy_unified_runtime import (
    _render_markdown, create_investigation, replan_investigation,
    resume_investigation, run_project,
)
from phy_unified_tasks import task_catalogue


def _json_payload(text, label):
    if text is None:
        return {}
    value = json.loads(text) if isinstance(text, str) else text
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _read_evidence_files(paths):
    records = []
    for text in paths or []:
        data = json.loads(Path(text).read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("evidence"), list):
            records.extend(data["evidence"])
        elif isinstance(data, list):
            records.extend(item for item in data if isinstance(item, dict))
        elif isinstance(data, dict):
            records.append(data)
        else:
            raise ValueError(f"Evidence file must contain a JSON object or list: {text}")
    return records


def _print(payload, as_json=False):
    if as_json:
        print(json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False))
    else:
        print(payload if isinstance(payload, str) else json.dumps(_json_safe(payload), indent=2, sort_keys=True, default=str))


def _render_state(state):
    report = state.get("report") or {}
    markdown = _render_markdown(state, report)
    lines = [markdown, "", "## Task graph", ""]
    for t in state.get("tasks", []):
        deps = ", ".join(t.get("depends_on") or []) or "none"
        lines.append(f"- `{t['task_id']}` {t['task_type']} [{t['status']}] depends_on={deps}")
    lines += ["", f"Migration source: {state.get('source_namespace')} "
                  f"legacy_ids={state.get('legacy_ids')}"]
    return "\n".join(lines)


def run_unified_command(args, repo=None):
    store = UnifiedStore(repo or args.db)
    action = args.project_action
    if action == "migrate":
        report = store.migrate_legacy(backup=not args.no_backup, dry_run=args.dry_run,
                                      namespace=args.namespace)
        if args.json:
            _print(report, True)
        else:
            print(f"Migration status: {report.get('status')}")
            for key in ("migrated_projects", "migrated_tasks", "backup_path", "pending"):
                if key in report:
                    print(f"- {key.replace('_', ' ')}: {report[key]}")
            for issue in report.get("issues") or []:
                print(f"- issue: {json.dumps(issue, sort_keys=True)}")
            if report.get("validation"):
                print("- validation: " + json.dumps(report["validation"], sort_keys=True))
            if report.get("ambiguities"):
                print("- ambiguous duplicates preserved, not merged automatically.")
        return 0
    if action == "doctor":
        result = store.doctor()
        if args.json:
            _print(result, True)
        else:
            print(f"Unified store healthy: {result['healthy']}")
            print("Schema versions: " + json.dumps(result["schema_versions"], sort_keys=True))
            print("Counts: " + json.dumps(result["counts"], sort_keys=True))
            print(f"Legacy unmigrated records: {result['legacy_records_unmigrated']}")
            print(f"Legacy tables present: {', '.join(result['legacy_tables_present']) or 'none'}")
            print(f"Expired running leases: {result['expired_running_leases']}")
            print("Project statuses: " + json.dumps(result["project_statuses"], sort_keys=True))
            print(f"Foreign-key violations: {len(result['foreign_key_violations'])}")
            if result["legacy_records_unmigrated"]:
                print("Run `project migrate` to import legacy records.")
            print(result["note"])
        return 0 if result["healthy"] else 2
    if action == "task-types":
        catalogue = task_catalogue()
        _print(catalogue if args.json else
               "\n".join(f"{c['name']} [{c['category']}]: {c['description']}" for c in catalogue),
               args.json)
        return 0
    if action == "list":
        rows = store.list_projects(limit=args.limit, include_legacy_unmigrated=True)
        if args.json:
            _print(rows, True)
        else:
            for row in rows:
                print(f"{row['project_id']} [{row['status']}] {row['field']}: {row['question']} "
                      f"(source={row['source_namespace']}, scientific_status="
                      f"{(row.get('conclusion') or {}).get('scientific_status', 'not_testable')})")
            if not rows:
                print("No research projects found.")
        return 0
    if action == "show":
        state = store.project_state(args.project_id)
        if state is None:
            store.migrate_legacy(backup=False)
            state = store.project_state(args.project_id)
        if state is None:
            print(f"Research project not found: {args.project_id}", file=sys.stderr)
            return 2
        if args.json or args.format == "json":
            _print(state, True)
        else:
            content = _render_state(state)
            if args.out:
                path = Path(args.out)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
                print(f"Wrote {path}")
            else:
                print(content)
        return 0
    if action == "graph":
        store.migrate_legacy(backup=False)
        project = store.get_project(args.project_id)
        if project is None:
            print(f"Research project not found: {args.project_id}", file=sys.stderr)
            return 2
        result = {
            "project": {k: project[k] for k in ("project_id", "question", "field", "status")},
            "validation": store.validate_task_graph(project["project_id"]),
            "schedule": store.schedule(project["project_id"]),
        }
        if args.json:
            _print(result, True)
        else:
            print(f"Project {project['project_id']} [{project['status']}] task graph")
            print(f"Valid: {result['validation']['valid']}; tasks: {result['validation']['task_count']}")
            for t in result["schedule"]["tasks"]:
                deps = ", ".join(t.get("depends_on") or []) or "none"
                print(f"  {t['task_id']} {t['task_type']} [{t['status']}] priority={t['priority']} deps={deps}")
            for section in ("ready", "waiting", "blocked", "impossible_without_external_input"):
                items = result["schedule"][section]
                if items:
                    print(f"{section.replace('_', ' ').title()}:")
                    for item in items:
                        print(f"  - {item['task_id']} {item['task_type']}: {item['reason']}")
            print(result["schedule"]["note"])
        return 0
    if action == "tasks":
        store.migrate_legacy(backup=False)
        tasks = store.list_tasks(args.project_id)
        if args.json:
            _print(tasks, True)
        else:
            for t in tasks:
                print(f"{t['task_id']} [{t['status']}] {t['task_type']} priority={t['priority']} "
                      f"attempts={t['attempts']}/{t['max_attempts']} depends_on={t.get('depends_on')}")
        return 0
    if action == "task":
        task = store.get_task(args.task_id)
        if task is None:
            store.migrate_legacy(backup=False)
            task = store.get_task(args.task_id)
        if task is None:
            print(f"Task not found: {args.task_id}", file=sys.stderr)
            return 2
        _print(task if args.json else
               f"{task['task_id']} [{task['status']}] {task['task_type']}\n"
               f"priority={task['priority']} explanation={json.dumps(task['priority_explanation'], sort_keys=True)}\n"
               f"attempts={task['attempts']}/{task['max_attempts']} depends_on={task.get('depends_on')}\n"
               f"error={task.get('error')}\n"
               f"output={json.dumps(_json_safe(task.get('output')), indent=2, sort_keys=True)[:3000]}",
               args.json)
        return 0
    if action in ("question", "run"):
        if action == "question":
            params = _json_payload(args.params, "--params")
            options = {
                "out_dir": args.out_dir, "seed": args.seed, "parameters": params,
                "live_literature": args.live_literature,
                "discover_datasets": args.discover_datasets,
                "dataset_cache_dir": args.dataset_cache_dir,
                "max_papers": args.max_papers, "dataset_limit": args.dataset_limit,
                "model_options": _json_payload(args.model_options, "--model-options"),
                "simulation_sweep": _json_payload(args.sweep, "--sweep") or None,
                "max_sweep_evaluations": args.max_sweep_evaluations,
            }
            plan = create_investigation(store, args.question, args.field, options=options)
            project_id = plan["project"]["project_id"]
            if not args.plan_only:
                summary = run_project(
                    store, project_id, options=options, max_tasks=args.max_tasks,
                    runtime_seconds=args.runtime_seconds, seed=args.seed,
                )
            else:
                summary = {"project_id": project_id,
                           "project_status": plan["project"]["status"],
                           "scientific_status": "not_testable",
                           "stopped_reason": "plan_only", "executed": [],
                           "schedule": store.schedule(project_id),
                           "tasks": store.list_tasks(project_id),
                           "note": "Project planned but not executed."}
            summary["report_paths"] = _report_paths(store, project_id)
        else:
            store.migrate_legacy(backup=False)
            project = store.get_project(args.project_id)
            if project is None:
                print(f"Research project not found: {args.project_id}", file=sys.stderr)
                return 2
            options = {
                "out_dir": args.out_dir, "seed": args.seed,
                "parameters": _json_payload(args.params, "--params") or None,
                "model_options": _json_payload(args.model_options, "--model-options") or None,
                "simulation_sweep": _json_payload(args.sweep, "--sweep") or None,
                "live_literature": args.live_literature if args.live_literature else None,
                "discover_datasets": args.discover_datasets if args.discover_datasets else None,
                "dataset_cache_dir": args.dataset_cache_dir,
            }
            options = {k: v for k, v in options.items() if v is not None}
            summary = run_project(
                store, project["project_id"], options=options, max_tasks=args.max_tasks,
                runtime_seconds=args.runtime_seconds, seed=args.seed, resume=args.resume,
            )
            summary["report_paths"] = _report_paths(store, project["project_id"])
        if args.json:
            _print(summary, True)
        else:
            print(f"Project: {summary['project_id']} [{summary['project_status']}]")
            print(f"Scientific status: {summary['scientific_status']}")
            print(f"Stopped reason: {summary['stopped_reason']}")
            for item in summary.get("executed") or []:
                print(f"  - {item['task_id']}: {item['status']} {item.get('error') or ''}")
            if summary.get("conclusion"):
                print("Conclusion: " + json.dumps(summary["conclusion"], sort_keys=True))
            if summary.get("report_paths"):
                print("Reports: " + json.dumps(summary["report_paths"], sort_keys=True))
            if summary.get("reopened_task_ids"):
                print("Reopened tasks: " + ", ".join(summary["reopened_task_ids"]))
            print(summary.get("note", ""))
        return 0 if summary["project_status"] not in ("failed",) else 2
    if action == "resume":
        store.migrate_legacy(backup=False)
        evidence = _read_evidence_files(args.new_evidence)
        try:
            summary = resume_investigation(
                store, args.project_id, new_evidence=evidence or None,
                options={"out_dir": args.out_dir, "seed": args.seed},
                max_tasks=args.max_tasks, runtime_seconds=args.runtime_seconds,
            )
        except ValueError as exc:
            print(f"Resume failed: {exc}", file=sys.stderr)
            return 2
        summary["report_paths"] = _report_paths(store, summary["project_id"])
        if args.json:
            _print(summary, True)
        else:
            print(f"Resumed project {summary['project_id']} [{summary['project_status']}]")
            print(f"Scientific status: {summary['scientific_status']}")
            print("Recovery: " + json.dumps(summary.get("recovery"), sort_keys=True))
            print("New evidence: " + json.dumps(summary.get("new_evidence"), sort_keys=True))
            print("Reopened tasks: " + ", ".join(summary.get("reopened_task_ids") or []) or "none")
            print("Executed: " + ", ".join(f"{x['task_id']}:{x['status']}" for x in summary.get("executed") or []))
        return 0 if summary["project_status"] != "failed" else 2
    if action == "cancel":
        result = store.cancel_task(args.task_id, reason=args.reason)
        if result is None:
            print(f"Task not found: {args.task_id}", file=sys.stderr)
            return 2
        _print(result if not args.json else result, args.json)
        return 0
    if action == "replan":
        store.migrate_legacy(backup=False)
        evidence = _read_evidence_files(args.new_evidence)
        try:
            result = replan_investigation(store, args.project_id, reason=args.reason,
                                          new_evidence=evidence or None)
        except ValueError as exc:
            print(f"Replan failed: {exc}", file=sys.stderr)
            return 2
        if args.run:
            summary = run_project(store, result["project_id"], max_tasks=args.max_tasks,
                                  runtime_seconds=args.runtime_seconds,
                                  options={"out_dir": args.out_dir, "seed": args.seed})
            result["run_summary"] = summary
        if args.json:
            _print(result, True)
        else:
            print(f"Replanned project {result['project_id']}: {result['reason']}")
            print("Reopened: " + (", ".join(result["reopened_task_ids"]) or "none"))
            print("Requeued: " + (", ".join(result["requeued_task_ids"]) or "none"))
            print(result["note"])
        return 0
    if action in ("evidence", "provenance"):
        store.migrate_legacy(backup=False)
        state = store.project_state(args.project_id)
        if state is None:
            print(f"Research project not found: {args.project_id}", file=sys.stderr)
            return 2
        if action == "evidence":
            payload = {"project_id": state["project_id"], "evidence": state["evidence"],
                       "conclusions": state["conclusions"],
                       "note": "Evidence classes, provenance and independence assessments are preserved; stale conclusions are kept but not current."}
        else:
            payload = {
                "project_id": state["project_id"],
                "project": {k: state[k] for k in ("question", "field", "status", "source_namespace",
                                                  "legacy_ids", "duplicate_of")},
                "events": state["events"],
                "task_provenance": [
                    {"task_id": t["task_id"], "task_type": t["task_type"], "status": t["status"],
                     "provenance": t.get("provenance"), "completion": t.get("completion")}
                    for t in state["tasks"]
                ],
                "evidence": state["evidence"],
                "conclusions": state["conclusions"],
                "reproducibility": state["reproducibility"],
                "memory": state["memory"],
            }
        _print(payload, True) if args.json else print(
            json.dumps(_json_safe(payload), indent=2, sort_keys=True, default=str))
        return 0
    if action == "reproducibility":
        store.migrate_legacy(backup=False)
        if args.compare:
            if args.rerun_json:
                rerun = json.loads(Path(args.rerun_json).read_text(encoding="utf-8"))
            else:
                rerun = {}
            result = store.compare_reproducibility(args.compare, rerun)
        elif args.project_id:
            result = {"records": store.list_reproducibility(args.project_id),
                      "check": store.check_reproducible(args.project_id)}
        else:
            result = {"records": store.list_reproducibility()}
        _print(result, True) if args.json else print(
            json.dumps(_json_safe(result), indent=2, sort_keys=True, default=str))
        return 0
    if action == "memory":
        store.migrate_legacy(backup=False)
        payload = {"project_id": args.project_id, "memory": store.memory(args.project_id, args.kind)}
        _print(payload, True) if args.json else print(
            json.dumps(_json_safe(payload), indent=2, sort_keys=True, default=str))
        return 0
    if action == "memory-search":
        result = store.reuse_memory(args.query, exclude_project_id=args.exclude_project,
                                    limit=args.limit)
        _print(result, True) if args.json else print(
            json.dumps(_json_safe(result), indent=2, sort_keys=True, default=str))
        return 0
    return 2


def _report_paths(store, project_id):
    tasks = store.list_tasks(project_id)
    for task in reversed(tasks):
        if task["task_type"] == "report_generation":
            return (task.get("output") or {}).get("paths")
    project = store.get_project(project_id) or {}
    return ((project.get("report") or {}).get("paths"))
