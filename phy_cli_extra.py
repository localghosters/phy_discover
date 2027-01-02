"""CLI handlers for discovery, knowledge graph, projects, and physical models.

Kept in a separate module so the existing CLI in `phy_research.py` stays small
and can dispatch to these handlers without changing earlier command behaviour.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from phy_research import (
    ResearchRepository, _json_safe, render_markdown, default_dataset_registry,
)
import phy_workflow_project as project_module


def _load_json_mapping(text, label="JSON mapping"):
    if text is None:
        return {}
    value = json.loads(text) if isinstance(text, str) else text
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _parse_cli_parameters(pairs):
    values = {}
    for item in pairs or []:
        if "=" not in str(item):
            raise ValueError(f"Parameter must be key=value: {item}")
        key, raw = str(item).split("=", 1)
        try:
            values[key.strip()] = float(raw)
        except ValueError as exc:
            raise ValueError(f"Parameter value must be numeric: {item}") from exc
    return values


def _resolve_graph_node(graph, node_id, node_type=None):
    if node_type:
        return graph.get_node(node_type, node_id)
    for candidate_type in (
        "paper", "claim", "equation", "concept", "variable", "constant",
        "hypothesis", "experiment", "dataset", "observation", "project",
        "contradiction", "finding", "question", "model", "assumption",
        "regime", "author", "group", "domain", "method", "limitation",
    ):
        node = graph.get_node(candidate_type, node_id)
        if node:
            return node
    matches = graph.search_nodes(node_id, limit=20)
    for item in matches:
        if item["node_id"] == node_id:
            return item
    return matches[0] if len(matches) == 1 else None


def _print_graph_edges(edges, indent="  "):
    for edge in edges:
        description = " ".join(str(edge.get("explanation") or "").split())[:400]
        print(
            f"{indent}{edge['src_type']}:{edge['src_id']} --{edge['rel_type']}--> "
            f"{edge['dst_type']}:{edge['dst_id']} "
            f"[{edge.get('verification_status')}, confidence {edge.get('confidence')}]"
        )
        if description:
            print(f"{indent}  because: {description}")
        provenance = edge.get("provenance") or {}
        if provenance:
            print(f"{indent}  provenance: {json.dumps(_json_safe(provenance), sort_keys=True)}")


def run_graph_command(args):
    from phy_knowledge_graph import KnowledgeGraph

    repo = ResearchRepository(args.db)
    graph = KnowledgeGraph(repo)
    if args.graph_action == "search":
        nodes = graph.search_nodes(
            args.query, node_type=getattr(args, "node_type", None),
            field=args.field, limit=args.limit,
        )
        if args.json:
            print(json.dumps(_json_safe(nodes), indent=2, sort_keys=True, allow_nan=False))
            return 0
        for node in nodes:
            print(
                f"{node['node_type']}:{node['node_id']} | {node['label']} | field={node.get('field')} | "
                f"verification={node.get('verification_status')} | confidence={node.get('confidence')}"
            )
        print(f"{len(nodes)} knowledge-graph node(s). Extracted records are not automatically verified facts.")
        return 0
    if args.graph_action in ("show", "neighbors"):
        node = _resolve_graph_node(graph, args.node_id, getattr(args, "type", None))
        if node is None:
            print(f"Graph node not found: {args.node_id}", file=sys.stderr)
            return 2
        result = graph.neighbors(node["node_type"], node["node_id"], depth=1, limit=200)
        if args.json:
            print(json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False))
            return 0
        attrs = node.get("attributes") or {}
        print(f"{node['node_type']}:{node['node_id']} — {node['label']}")
        print(f"Field: {node.get('field')}; verification: {node.get('verification_status')}; "
              f"confidence: {node.get('confidence')}")
        if attrs:
            preview = json.dumps(_json_safe(attrs), indent=2, sort_keys=True)
            print("Attributes: " + (preview[:1600] + ("..." if len(preview) > 1600 else "")))
        print(f"Provenance: {json.dumps(_json_safe(node.get('provenance') or {}), sort_keys=True)}")
        print(f"\nConnected nodes ({len(result.get('neighbors', []))}):")
        for item in result.get("neighbors", []):
            print(f"  {item['node_type']}:{item['node_id']} | {item['label']} | "
                  f"verification={item.get('verification_status')}")
        print(f"\nRelationships ({len(result.get('edges', []))}):")
        _print_graph_edges(result.get("edges", []))
        return 0
    if args.graph_action == "stats":
        stats = graph.stats()
        if args.json:
            print(json.dumps(_json_safe(stats), indent=2, sort_keys=True, allow_nan=False))
        else:
            print(f"Knowledge graph nodes: {stats.get('node_total')} "
                  f"({json.dumps(stats.get('nodes', {}), sort_keys=True)})")
            print(f"Knowledge graph edges: {stats.get('edge_total')} "
                  f"({json.dumps(stats.get('edges', {}), sort_keys=True)})")
            print("Edge verification status: " +
                  json.dumps(stats.get("edge_verification_status", {}), sort_keys=True))
            print(stats.get("note", ""))
        return 0
    if args.graph_action == "contradictions":
        from phy_discovery import DiscoveryEngine

        engine = DiscoveryEngine(repo, graph=graph)
        contradictions = engine.detect_contradictions(field=args.field)
        if args.json:
            print(json.dumps(_json_safe({"contradictions": contradictions}),
                             indent=2, sort_keys=True, allow_nan=False))
            return 0
        if not contradictions:
            print("No contradictions detected. Absence of detected contradictions is not evidence of agreement.")
        for item in contradictions:
            print(f"[{item.get('status')}] {item.get('assessment')}: {item.get('interpretation')}")
            claim_a = item.get("claim_a", {})
            claim_b = item.get("claim_b", {})
            print(f"  Claim A: {claim_a.get('text')} (source: {claim_a.get('source')})")
            print(f"  Claim B: {claim_b.get('text')} (source: {claim_b.get('source')})")
            print(f"  Assumptions A/B: {item.get('assumptions_a')} / {item.get('assumptions_b')}")
            print(f"  Regimes/limitations A/B: {item.get('regimes_a')} / {item.get('regimes_b')}")
            print(f"  Needed observation: {item.get('needed_observation')}")
            print("  Preserved as unresolved candidate disagreement; source review is required.")
        print(f"{len(contradictions)} candidate contradiction(s) detected. Rule-based screening is not verification.")
        return 0
    if args.graph_action == "export":
        export = graph.export_graph(limit=args.limit)
        path = Path(args.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_json_safe(export), indent=2, sort_keys=True, allow_nan=False),
                        encoding="utf-8")
        print(f"Exported {len(export['nodes'])} nodes and {len(export['edges'])} edges to {path}")
        return 0
    return 2


def run_discover_command(args):
    from phy_discovery import DiscoveryEngine, render_exploration_markdown
    from phy_workflow_project import render_project_markdown
    from phy_workflow import start_investigation_from_report

    repo = ResearchRepository(args.db)
    dataset_registry = None
    if getattr(args, "dataset_probe", False):
        dataset_registry = default_dataset_registry(cache_dir=getattr(args, "dataset_cache_dir", None))
    engine = DiscoveryEngine(repo, dataset_registry=dataset_registry)
    report = engine.explore_domain(
        args.field, query=args.query, live_literature=args.live,
        max_papers=args.max_papers, dataset_probe=args.dataset_probe,
    )
    project_report = None
    if args.investigate:
        try:
            model_parameters = None
            if getattr(args, "model_parameters", None):
                model_parameters = _load_json_mapping(args.model_parameters, "--model-parameters")
            project_report = start_investigation_from_report(
                report, question_id=args.question_id, out_dir=args.out_dir,
                database=args.db, live_literature=args.live,
                discover_datasets=args.discover_datasets,
                dataset_cache_dir=args.dataset_cache_dir,
                runtime_seconds=args.runtime_seconds, seed=args.seed,
                model_parameters=model_parameters,
            )
        except (ValueError, OSError) as exc:
            print(f"Could not start investigation: {exc}", file=sys.stderr)
            return 2
        report["investigation_project"] = {
            "project_id": project_report["project"]["project_id"],
            "status": project_report["project"]["status"],
            "outputs": project_report.get("outputs"),
        }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_field = re.sub(r"[^A-Za-z0-9_-]", "_", args.field or "domain")
    md_path = out_dir / f"discovery_{safe_field}.md"
    json_path = out_dir / f"discovery_{safe_field}.json"
    report["outputs"] = {"markdown": str(md_path), "json": str(json_path)}
    safe_report = _json_safe(report)
    md_path.write_text(render_exploration_markdown(safe_report), encoding="utf-8")
    json_path.write_text(json.dumps(safe_report, indent=2, sort_keys=True, allow_nan=False),
                         encoding="utf-8")
    if args.json:
        print(json.dumps(safe_report, indent=2, sort_keys=True, allow_nan=False))
        return 0
    print(render_exploration_markdown(safe_report))
    if project_report is not None:
        print("\n\n# Investigation started from generated question\n")
        print(f"Project: {project_report['project']['project_id']} [{project_report['project']['status']}]")
        print(render_project_markdown(project_report))
    print(f"\nSaved {md_path} and {json_path}")
    return 0


def _print_model_run(result):
    print(f"Status: {result.get('status')}")
    print(f"Model: {result.get('model_id')} (analysis type: {result.get('analysis_type')})")
    if result.get("parameters"):
        print("Parameters: " + json.dumps(_json_safe(result["parameters"]), sort_keys=True))
    solver = result.get("solver") or {}
    print(f"Solver: {solver.get('method')}; tolerances/resolution: " +
          json.dumps(_json_safe({k: solver.get(k) for k in ("tolerances", "resolution")}), sort_keys=True))
    validation = result.get("validation") or {}
    checks = validation.get("checks") or []
    if checks:
        print("Validation checks:")
        for check in checks:
            extra = {k: v for k, v in check.items() if k not in ("name", "status")}
            print(f"  - [{check.get('status')}] {check.get('name')}: "
                  f"{json.dumps(_json_safe(extra), sort_keys=True)}")
    else:
        print("Validation checks: none recorded.")
    for key in ("observables", "outputs", "eigenvalues", "sensitivity"):
        if result.get(key):
            print(f"{key.replace('_', ' ').title()}: {json.dumps(_json_safe(result[key]), sort_keys=True)}")
    if result.get("error"):
        print(f"Error: {result['error']}")
    for limitation in result.get("limitations") or []:
        print(f"Limitation: {limitation}")


def run_models_command(args):
    import phy_models as models

    if args.models_action == "list":
        items = (models.search_models(args.query, args.field)
                 if (args.query or args.field) else models.list_models())
        if args.json:
            print(json.dumps(_json_safe(items), indent=2, sort_keys=True, allow_nan=False))
            return 0
        for item in items:
            print(f"{item['model_id']} [{item['domain']}; analysis={item['analysis']}] "
                  f"required: {', '.join(item['required_parameters'])}")
        print(f"{len(items)} reusable model component(s). The library covers only these limited components.")
        return 0
    parameters = {}
    if getattr(args, "params", None):
        parameters.update(_load_json_mapping(args.params, "--params"))
    parameters.update(_parse_cli_parameters(getattr(args, "param", None)))
    options = _load_json_mapping(getattr(args, "options", None), "--options")
    if args.models_action == "run":
        build = models.build_model(args.model_id, parameters)
        if build["status"] == "constructed":
            result = models.run_model_analysis(build["model"], parameters=build["parameters"], options=options)
            result.setdefault("assumptions", build.get("assumptions", []))
        else:
            result = build
    else:
        build = models.build_from_hypothesis(
            args.question, hypothesis=getattr(args, "hypothesis", None),
            field=args.field, parameters=parameters,
        )
        if build["status"] == "constructed":
            result = models.run_model_analysis(build["model"], parameters=build["parameters"], options=options)
            result.setdefault("assumptions", build.get("assumptions", []))
        else:
            result = build
    safe_result = _json_safe(result)
    if args.json:
        print(json.dumps(safe_result, indent=2, sort_keys=True, allow_nan=False))
    else:
        _print_model_run(safe_result)
        if safe_result.get("status") == "needs_information":
            print("Missing parameters: " + ", ".join(safe_result.get("missing_parameters", [])))
        if safe_result.get("status") == "no_supported_model":
            print(safe_result.get("reason", ""))
        print("Numerical results are simulated/computational evidence, not independent experimental validation.")
    return 0 if safe_result.get("status") == "analysis_complete" else 2


def _read_evidence_files(paths):
    evidence = []
    for path_text in paths or []:
        data = json.loads(Path(path_text).read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("evidence"), list):
            evidence.extend(data["evidence"])
        elif isinstance(data, dict):
            evidence.append(data)
        elif isinstance(data, list):
            evidence.extend(item for item in data if isinstance(item, dict))
        else:
            raise ValueError(f"Evidence file must contain a JSON object or list: {path_text}")
    return evidence


def run_project_command(args, repo):
    from phy_workflow import run_question_workflow

    store = project_module.ProjectStore(repo)
    if args.action == "projects":
        from phy_unified import UnifiedStore
        unified = UnifiedStore(repo)
        rows = unified.list_projects(limit=args.limit, include_legacy_unmigrated=True)
        if args.json:
            print(json.dumps(_json_safe(rows), indent=2, sort_keys=True, allow_nan=False))
            return 0
        for row in rows:
            print(f"{row['project_id']} [{row['status']}] {row['field']}: {row['question']} "
                  f"(source={row['source_namespace']})")
        if not rows:
            print("No saved research projects.")
        return 0
    if args.action == "project":
        state = store.project_state(args.project_id)
        if state is None:
            from phy_unified import UnifiedStore
            from phy_unified_cli import _render_state
            unified = UnifiedStore(repo)
            unified.migrate_legacy(backup=False)
            ust = unified.project_state(args.project_id)
            if ust is not None:
                if args.format == "json":
                    content = json.dumps(_json_safe(ust), indent=2, sort_keys=True, allow_nan=False)
                else:
                    content = _render_state(ust)
                if args.out:
                    path = Path(args.out)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content, encoding="utf-8")
                    print(f"Wrote {path}")
                else:
                    print(content)
                return 0
            print(f"Research project not found: {args.project_id}", file=sys.stderr)
            return 2
        report = state.get("report") or store.build_report(args.project_id)
        if args.format == "json":
            content = json.dumps(_json_safe(report), indent=2, sort_keys=True, allow_nan=False)
        else:
            content = project_module.render_project_markdown(report)
        if args.out:
            path = Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            print(f"Wrote {path}")
        else:
            print(content)
        return 0
    if args.action == "question":
        try:
            model_parameters = _load_json_mapping(args.model_parameters, "--model-parameters")
            model_options = _load_json_mapping(args.model_options, "--model-options")
            simulation_sweep = _load_json_mapping(args.simulation_sweep, "--simulation-sweep") or None
            report = run_question_workflow(
                args.question, field=args.field, database=args.db, out_dir=args.out_dir,
                live_literature=args.live_literature, discover_datasets=args.discover_datasets,
                dataset_cache_dir=args.dataset_cache_dir, max_tasks=args.max_tasks,
                runtime_seconds=args.runtime_seconds, max_papers=args.max_papers,
                dataset_limit=args.dataset_limit, seed=args.seed,
                accept_err=args.accept_error, memory=False if args.no_memory else None,
                model_parameters=model_parameters or None, model_options=model_options or None,
                simulation_sweep=simulation_sweep,
                max_sweep_evaluations=args.max_sweep_evaluations,
            )
        except (ValueError, OSError) as exc:
            print(f"Question workflow failed: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(_json_safe(report), indent=2, sort_keys=True, allow_nan=False))
        else:
            print(project_module.render_project_markdown(report))
            print(f"\nSaved project reports to {report['outputs']['markdown']} and {report['outputs']['json']}")
        return 0
    if args.action == "resume":
        try:
            evidence = _read_evidence_files(args.new_evidence)
            report = run_question_workflow(
                "", database=args.db, out_dir=args.out_dir,
                resume_project_id=args.project_id, max_tasks=args.max_tasks,
                runtime_seconds=args.runtime_seconds, seed=args.seed,
                accept_error=args.accept_error, new_evidence=evidence,
                live_literature=False, discover_datasets=False,
            )
        except (ValueError, OSError) as exc:
            print(f"Resume failed: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(_json_safe(report), indent=2, sort_keys=True, allow_nan=False))
        else:
            print(project_module.render_project_markdown(report))
            print(f"\nResumed project; saved reports to {report['outputs']['markdown']} and {report['outputs']['json']}")
        return 0
    return 2
