from __future__ import annotations

import ast
import json
import hashlib
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from myagent.benchmark_adapters import benchmark_adapter_status
from myagent.benchmark import compare_benchmark_results
from myagent.benchmark_corpus import (
    REPOSITORY_DIRECT_COMMIT_BASE_RULE,
    REPOSITORY_MERGE_BASE_RULE,
    REPOSITORY_SQUASH_BASE_RULE,
    _git_missing_object_count,
    _git_config_value,
    _normalized_git_remote,
    audit_review_plan,
    audit_review_workspace,
    audit_benchmark_corpus,
)
from myagent.onboarding import configuration_status
from myagent.platforms import assess_platform, probe_platform
from myagent.processes import resolve_executable, sanitized_environment
from myagent.tools import is_git_repository
from myagent.user_config import load_effective_config
from myagent.understanding_benchmark import compare_understanding_benchmark_results


READINESS_PROTOCOL = "myagent-article-readiness-v1"


# These are the article's product claims, represented as auditable source/test
# presence checks.  Presence is intentionally weaker than a release claim:
# external benchmark evidence is reported separately below.
_REQUIREMENTS: tuple[dict[str, Any], ...] = (
    {
        "id": "v0.2.task_relationship_graph",
        "phase": "V0.2",
        "claim": "Task Relationship Graph and bounded program slice",
        "sources": ("src/myagent/code_index.py", "src/myagent/understanding.py"),
        "tests": ("tests/test_code_index.py", "tests/test_understanding.py"),
        "source_symbols": {
            "src/myagent/code_index.py": ("CodeIndex",),
            "src/myagent/understanding.py": (
                "ExplorationController",
                "build_graph_coverage_report",
            ),
        },
    },
    {
        "id": "v0.2.multilanguage_tree_sitter",
        "phase": "V0.2",
        "claim": "Tree-sitter analyzers for JavaScript, TypeScript, and Vue",
        "sources": ("src/myagent/tree_sitter_support.py", "src/myagent/code_index.py"),
        "tests": ("tests/test_tree_sitter_support.py", "tests/test_code_index.py"),
        "source_symbols": {
            "src/myagent/tree_sitter_support.py": (
                "TreeSitterRuntime",
                "JavaScriptAnalyzer",
            ),
            "src/myagent/code_index.py": ("analyze_source", "LanguageAnalyzer"),
        },
    },
    {
        "id": "v0.2.task_analyzer",
        "phase": "V0.2",
        "claim": "Deterministic task type, risk, mode, and investigation-duty analysis",
        "sources": ("src/myagent/router.py",),
        "tests": ("tests/test_router.py",),
        "source_symbols": {"src/myagent/router.py": ("IntentRouter",)},
    },
    {
        "id": "v0.2.exploration_controller",
        "phase": "V0.2",
        "claim": "Checklist-driven exploration with bounded, evidence-bound read-only probes",
        "sources": ("src/myagent/understanding.py", "src/myagent/runtime.py"),
        "tests": ("tests/test_understanding.py", "tests/test_runtime.py"),
        "source_symbols": {
            "src/myagent/understanding.py": (
                "ExplorationController",
                "checkpoint",
                "_existing_plan_source_paths",
                "_covered_dependency_probe_paths",
                "_covered_history_probe_paths",
                "_next_exploration_steps",
            ),
            "src/myagent/runtime.py": (
                "_run_controller_probes",
                "_controller_probe_attempts",
            ),
        },
        "test_symbols": {
            "tests/test_understanding.py": (
                "test_dependency_probes_cover_each_current_existing_target_file",
                "test_git_history_probes_are_batched_at_eight_target_paths",
                "test_discovery_checkpoint_rejects_stale_reads_without_authorizing_scope",
            ),
            "tests/test_runtime.py": (
                "test_controller_probes_are_bounded_read_only_and_persist_failures",
                "test_controller_probe_results_are_returned_to_model_as_untrusted",
                "test_discovery_controller_runs_before_first_plan_and_bounds_probes",
            ),
        },
    },
    {
        "id": "v0.2.understanding_artifact",
        "phase": "V0.2",
        "claim": "Evidence-bound Understanding Artifact",
        "sources": ("src/myagent/understanding.py", "src/myagent/storage.py"),
        "tests": ("tests/test_understanding.py", "tests/test_storage.py"),
        "source_symbols": {
            "src/myagent/understanding.py": ("build_understanding_artifact",),
            "src/myagent/storage.py": ("TaskStore",),
        },
    },
    {
        "id": "v0.2.independent_critic",
        "phase": "V0.2",
        "claim": "Independent Understanding Critic with source/tool evidence",
        "sources": ("src/myagent/understanding.py", "src/myagent/runtime.py"),
        "tests": ("tests/test_understanding.py", "tests/test_runtime.py"),
        "source_symbols": {
            "src/myagent/understanding.py": ("UnderstandingCritic",),
            "src/myagent/runtime.py": ("AgentRuntime",),
        },
    },
    {
        "id": "v0.2.understanding_benchmark",
        "phase": "V0.2",
        "claim": "Understanding benchmark scorer and comparison gate",
        "sources": ("src/myagent/understanding_benchmark.py", "src/myagent/benchmark_corpus.py"),
        "tests": ("tests/test_understanding_benchmark.py", "tests/test_benchmark_corpus.py"),
        "source_symbols": {
            "src/myagent/understanding_benchmark.py": ("UnderstandingBenchmarkRunner",),
            "src/myagent/benchmark_corpus.py": ("audit_benchmark_corpus",),
        },
        "evidence": "understanding_corpus",
    },
    {
        "id": "v0.3.change_specification",
        "phase": "V0.3",
        "claim": "Grounded Change Specification and affected-test selection",
        "sources": ("src/myagent/change_spec.py", "src/myagent/code_index.py"),
        "tests": ("tests/test_v03.py", "tests/test_code_index.py"),
        "source_symbols": {"src/myagent/change_spec.py": ("build_change_specification",)},
    },
    {
        "id": "v0.3.behavioral_verification",
        "phase": "V0.3",
        "claim": "Behavioral scenarios including cross-layer/read-back checks",
        "sources": ("src/myagent/scenarios.py", "src/myagent/verification.py"),
        "tests": ("tests/test_verification.py", "tests/test_v03.py"),
        "source_symbols": {
            "src/myagent/scenarios.py": ("generate_behavioral_scenarios",),
            "src/myagent/verification.py": ("VerificationPipeline",),
        },
    },
    {
        "id": "v0.3.acceptance_and_failure_routing",
        "phase": "V0.3",
        "claim": "Independent acceptance review and failure classification",
        "sources": ("src/myagent/review.py", "src/myagent/failure.py", "src/myagent/runtime.py"),
        "tests": ("tests/test_review.py", "tests/test_runtime.py"),
        "source_symbols": {
            "src/myagent/review.py": ("LLMReviewer",),
            "src/myagent/failure.py": ("classify_failure",),
        },
    },
    {
        "id": "v0.3.coding_benchmark",
        "phase": "V0.3",
        "claim": "First-pass, repair, regression, and post-completion metrics",
        "sources": ("src/myagent/benchmark.py", "src/myagent/metrics.py"),
        "tests": ("tests/test_benchmark.py",),
        "source_symbols": {
            "src/myagent/benchmark.py": ("BenchmarkRunner",),
            "src/myagent/metrics.py": ("compute_coding_metrics",),
        },
        "evidence": "coding_corpus",
    },
    {
        "id": "v0.4.project_memory",
        "phase": "V0.4",
        "claim": "Freshness-bound project facts and reusable memory",
        "sources": ("src/myagent/memory.py", "src/myagent/runtime.py"),
        "tests": ("tests/test_memory.py",),
        "source_symbols": {"src/myagent/memory.py": ("ProjectFactStore",)},
    },
)


def build_readiness_report(
    project_root: str | Path,
    *,
    understanding_corpus: str | Path | None = None,
    coding_corpus: str | Path | None = None,
    repository_preflight: str | Path | Sequence[str | Path] | None = None,
    understanding_review_plan: str | Path | None = None,
    understanding_candidate_drafts: str | Path | None = None,
    understanding_review_workspace: str | Path | None = None,
    coding_review_plan: str | Path | None = None,
    coding_review_workspace: str | Path | None = None,
    understanding_comparison: str | Path | None = None,
    coding_comparison: str | Path | None = None,
) -> dict[str, Any]:
    """Build a non-mutating, machine-readable article implementation report.

    The report deliberately separates implementation presence from empirical
    evidence.  A green source/test check never upgrades an unverified corpus
    into a product superiority claim.
    """

    root = Path(project_root).resolve()
    requirements = [_requirement_status(root, item) for item in _REQUIREMENTS]
    evidence: dict[str, Any] = {}
    blockers: list[str] = []
    claim_assessment_blockers: list[str] = []
    next_actions: list[str] = []
    next_commands: list[dict[str, Any]] = []

    comparisons = {
        "understanding": _comparison_status(
            understanding_comparison, expected_benchmark="understanding"
        ),
        "coding": _comparison_status(
            coding_comparison, expected_benchmark="coding"
        ),
    }
    for name, comparison in comparisons.items():
        if comparison["status"] in {"missing", "invalid", "not_provided"}:
            blockers.append(f"{name}_comparison: {comparison['status']}")
        elif comparison.get("claim_status") != "supported":
            blockers.append(
                f"{name}_comparison: claim status is {comparison.get('claim_status', 'unknown')}"
            )

    comparison_actions = {
        name: {
            "status": value.get("status"),
            "claim_status": value.get("claim_status"),
            "reason": value.get("reason", ""),
        }
        for name, value in comparisons.items()
        if value.get("status") != "not_provided"
    }

    for key, path in (
        ("understanding_corpus", understanding_corpus),
        ("coding_corpus", coding_corpus),
    ):
        if path is None:
            evidence[key] = {"status": "not_provided"}
            claim_assessment_blockers.append(f"{key}: not provided")
            continue
        evidence[key] = _corpus_status(path)
        if evidence[key].get("status") in {"missing", "invalid"}:
            reason = evidence[key].get("reason", "unavailable")
            blockers.append(f"{key}: {reason}")
            claim_assessment_blockers.append(f"{key}: {reason}")
        elif not evidence[key].get("release_ready", False):
            blockers.append(f"{key}: release evidence is not ready")
            claim_assessment_blockers.append(f"{key}: release evidence is not ready")

    # Keep the transition from implementation to empirical validation
    # concrete.  Corpus audits already calculate exact deficits; expose them
    # in the top-level report so a CMD/CI workflow can schedule the next work
    # without parsing nested implementation details or guessing counts.
    benchmark_actions: dict[str, Any] = {}
    for key in ("understanding_corpus", "coding_corpus"):
        corpus = evidence.get(key, {})
        if isinstance(corpus, dict) and corpus.get("status") not in {None, "not_provided"}:
            benchmark_actions[key] = {
                "status": corpus.get("status"),
                "cases": corpus.get("cases", 0),
                "ready_cases": corpus.get("ready_cases", 0),
                "release_ready_cases": corpus.get("release_ready_cases", 0),
                "release_ready": bool(corpus.get("release_ready", False)),
                "claim_readiness": corpus.get("claim_readiness", {}),
                "blockers": list(corpus.get("blockers", []))
                if isinstance(corpus.get("blockers", []), list)
                else [],
            }

    review_plans = {
        "understanding_review_plan": _review_plan_status(
            understanding_review_plan, expected_kind="understanding"
        ),
        "coding_review_plan": _review_plan_status(
            coding_review_plan, expected_kind="coding"
        ),
    }
    evidence["understanding_review_workspace"] = _review_workspace_status(
        understanding_review_workspace, expected_kind="understanding"
    )
    evidence["coding_review_workspace"] = _review_workspace_status(
        coding_review_workspace, expected_kind="coding"
    )
    evidence["understanding_candidate_drafts"] = _candidate_draft_status(
        understanding_candidate_drafts
    )
    for key, status in review_plans.items():
        evidence[key] = status
        if status.get("status") not in {"not_provided", "ready"}:
            blockers.append(
                f"{key}: independent review plan is not complete"
            )
    workspace_status = evidence["understanding_review_workspace"]
    coding_workspace_status = evidence["coding_review_workspace"]
    for key, status in (
        ("understanding_review_workspace", workspace_status),
        ("coding_review_workspace", coding_workspace_status),
    ):
        if status.get("status") not in {"not_provided", "ready"}:
            blockers.append(
                key + ": " + str(status.get("reason", "review workspace is not complete"))
            )

    # Bind empirical evidence back to the requirement that needs it.  This is
    # intentionally a separate field from ``status``: source and regression
    # tests can be complete while the external product claim remains unproven.
    evidence_by_key = {
        "understanding_corpus": evidence.get("understanding_corpus", {}),
        "coding_corpus": evidence.get("coding_corpus", {}),
    }
    for requirement in requirements:
        evidence_key = requirement.get("evidence_key")
        if evidence_key is None:
            requirement["evidence_status"] = "not_required"
        else:
            requirement["evidence_status"] = str(
                evidence_by_key.get(evidence_key, {}).get("status", "not_provided")
            )

    preflight_paths = _normalize_preflight_paths(repository_preflight)
    if not preflight_paths:
        evidence["repository_preflight"] = {"status": "not_provided"}
        claim_assessment_blockers.append("repository_preflight: not provided")
    else:
        evidence["repository_preflight"] = (
            _preflight_status(preflight_paths[0])
            if len(preflight_paths) == 1
            else _aggregate_preflight_status(preflight_paths)
        )
        summary = evidence["repository_preflight"].get("summary", {})
        if evidence["repository_preflight"].get("status") != "ready":
            blockers.append("repository_preflight: repository capture is not ready")
            claim_assessment_blockers.append(
                "repository_preflight: repository capture is not ready"
            )

    adapters = {
        system: benchmark_adapter_status(system, excluded_root=root)
        for system in ("codex", "claude-code")
    }
    for system, status in adapters.items():
        if not status["ready"]:
            blockers.append(f"{system}: executable is unavailable")

    config = _safe_configuration_status()
    platform = _safe_platform_status(root)
    if not config.get("api_key_available", False):
        next_actions.append(
            f"Set the configured model key through environment variable {config.get('api_key_env', 'MYAGENT_API_KEY')}"
        )
    if evidence.get("repository_preflight", {}).get("status") != "ready":
        next_actions.append("Fetch repositories and refresh prepare-repository-plan before capture")
    if any(item.get("evidence") == "required" for item in requirements):
        next_actions.append("Complete independent review, hidden evaluators, and three-system runs")
    for key in ("understanding_corpus", "coding_corpus"):
        corpus = evidence.get(key, {})
        if (
            isinstance(corpus, dict)
            and corpus.get("release_ready")
            and isinstance(corpus.get("claim_readiness"), dict)
            and not corpus["claim_readiness"].get("eligible_for_claim_assessment", False)
        ):
            claim_readiness = corpus["claim_readiness"]
            counts = claim_readiness.get("primary_metric_case_counts", {})
            deficits = claim_readiness.get("primary_metric_case_deficits", {})
            minimum = claim_readiness.get("minimum_primary_observations", 20)
            counts = counts if isinstance(counts, dict) else {}
            deficits = deficits if isinstance(deficits, dict) else {}
            for metric, deficit in sorted(deficits.items()):
                count = counts.get(metric, 0)
                claim_assessment_blockers.append(
                    f"{key}: {metric} has {count}/{minimum} claim-eligible observations; "
                    f"{deficit} more required"
                )
                next_actions.append(
                    f"Add {deficit} claim-eligible {key.removesuffix('_corpus')} cases "
                    f"for {metric} ({count}/{minimum})"
                )
            scope_blockers = claim_readiness.get("claim_scope_blockers", [])
            if not isinstance(scope_blockers, list):
                scope_blockers = []
            for blocker in scope_blockers:
                claim_assessment_blockers.append(f"{key}: {blocker}")
                next_actions.append(f"{key}: {blocker}")
            if not deficits and not scope_blockers:
                claim_assessment_blockers.append(
                    f"{key}: corpus is not eligible for claim assessment"
                )
    for label, workspace_value in (
        ("understanding", workspace_status),
        ("coding", coding_workspace_status),
    ):
        if workspace_value.get("review_mode") == "candidate-seeded":
            next_actions.append(
                f"Prefer an evidence-blind {label} review workspace (--blind) so candidate evidence is not copied to reviewers"
            )
    if any(item["status"] != "supported" for item in comparisons.values()):
        next_actions.append("Run both understanding and coding comparison gates before claiming superiority")
    if not blockers:
        next_actions.append("Run the release comparison gate; readiness is not itself a superiority claim")

    # Keep the handoff operational.  ``next_actions`` is intentionally human
    # readable, but a reviewer should not have to reconstruct a command from
    # a long readiness JSON or accidentally point it at a different plan.  The
    # argv arrays below are read-only commands bound to the exact paths that
    # were audited in this report.  They never create evidence or mutate a
    # review plan; ``--complete`` merely makes an incomplete handoff fail
    # closed instead of looking successful.
    if understanding_review_plan is not None:
        next_commands.append(
            {
                "id": "understanding_review_progress",
                "purpose": "Show the next blocked Understanding case and checklist item",
                "read_only": True,
                "argv": [
                    "myagent",
                    "benchmark-corpus",
                    "review-progress",
                    "understanding",
                    str(Path(understanding_review_plan).resolve()),
                ],
            }
        )
    if understanding_review_workspace is not None:
        next_commands.append(
            {
                "id": "understanding_review_workspace_audit",
                "purpose": "Fail closed until the independent Understanding workspace is complete",
                "read_only": True,
                "argv": [
                    "myagent",
                    "benchmark-corpus",
                    "audit-review-workspace",
                    str(Path(understanding_review_workspace).resolve()),
                    "--complete",
                ],
            }
        )
    if coding_review_plan is not None:
        next_commands.append(
            {
                "id": "coding_review_progress",
                "purpose": "Show the next blocked Coding evaluator/review item",
                "read_only": True,
                "argv": [
                    "myagent",
                    "benchmark-corpus",
                    "review-progress",
                    "coding",
                    str(Path(coding_review_plan).resolve()),
                ],
            }
        )
    if coding_review_workspace is not None:
        next_commands.append(
            {
                "id": "coding_review_workspace_audit",
                "purpose": "Fail closed until the independent Coding workspace is complete",
                "read_only": True,
                "argv": [
                    "myagent",
                    "benchmark-corpus",
                    "audit-review-workspace",
                    str(Path(coding_review_workspace).resolve()),
                    "--complete",
                ],
            }
        )

    source_ready_count = sum(1 for item in requirements if item["source_ready"])
    tests_ready_count = sum(1 for item in requirements if item["tests_ready"])
    implementation_ready = all(item["status"] == "implemented" for item in requirements)
    understanding_review_inputs: list[bool] = []
    if understanding_review_plan is not None:
        understanding_review_inputs.append(
            review_plans["understanding_review_plan"].get("status") == "ready"
        )
    if understanding_review_workspace is not None:
        understanding_review_inputs.append(workspace_status.get("status") == "ready")
    understanding_review_ready = bool(understanding_review_inputs) and all(
        understanding_review_inputs
    )
    if understanding_corpus is None:
        understanding_review_ready = True

    coding_review_inputs: list[bool] = []
    if coding_review_plan is not None:
        coding_review_inputs.append(
            review_plans["coding_review_plan"].get("status") == "ready"
        )
    if coding_review_workspace is not None:
        coding_review_inputs.append(coding_workspace_status.get("status") == "ready")
    coding_review_ready = bool(coding_review_inputs) and all(coding_review_inputs)
    if coding_corpus is None:
        coding_review_ready = True
    elif not coding_review_inputs:
        claim_assessment_blockers.append(
            "coding: independent review inputs are not provided"
        )
    if understanding_corpus is not None and not understanding_review_inputs:
        claim_assessment_blockers.append(
            "understanding: independent review inputs are not provided"
        )

    empirical_ready = bool(
        evidence.get("understanding_corpus", {}).get("release_ready")
        and evidence.get("coding_corpus", {}).get("release_ready")
        and evidence.get("repository_preflight", {}).get("status") == "ready"
        # Any supplied review plan is part of the claimed evidence surface;
        # an omitted plan is tolerated only for the corresponding corpus that
        # was also omitted.  Never let ``not_provided`` silently satisfy a
        # release claim when both benchmark tracks are being evaluated.
        and all(
            status.get("status") == "ready"
            for status in review_plans.values()
            if status.get("status") != "not_provided"
        )
        and (
            understanding_review_workspace is None
            or workspace_status.get("status") == "ready"
        )
        and (
            coding_review_workspace is None
            or coding_workspace_status.get("status") == "ready"
        )
        and all(
            (
                evidence.get("understanding_corpus", {}).get("status") == "not_provided"
                or understanding_review_ready,
                evidence.get("coding_corpus", {}).get("status") == "not_provided"
                or coding_review_ready,
            )
        )
    )
    claim_assessment_ready = bool(
        empirical_ready
        and all(
            evidence.get(key, {}).get("claim_readiness", {}).get(
                "eligible_for_claim_assessment", False
            )
            for key in ("understanding_corpus", "coding_corpus")
        )
    )
    claim_gate_blocker_prefixes = (
        "understanding_corpus:",
        "coding_corpus:",
        "repository_preflight:",
        "understanding_review_plan:",
        "coding_review_plan:",
        "understanding_review_workspace:",
        "coding_review_workspace:",
    )
    claim_assessment_blockers.extend(
        blocker for blocker in blockers if blocker.startswith(claim_gate_blocker_prefixes)
    )
    superiority_supported = bool(
        claim_assessment_ready
        and all(item.get("claim_status") == "supported" for item in comparisons.values())
    )
    return {
        "protocol": READINESS_PROTOCOL,
        "project_root": str(root),
        "git_repository": is_git_repository(root),
        "implementation_ready": implementation_ready,
        "implementation_coverage": {
            "requirements": len(requirements),
            "source_ready": source_ready_count,
            "tests_ready": tests_ready_count,
            "fully_implemented": sum(
                1 for item in requirements if item["status"] == "implemented"
            ),
            "evidence_required": sum(
                1 for item in requirements if item["evidence_status"] != "not_required"
            ),
            "evidence_ready": sum(
                1 for item in requirements if item["evidence_status"] == "ready"
            ),
        },
        "empirical_evidence_ready": empirical_ready,
        "claim_assessment_ready": claim_assessment_ready,
        "claim_assessment_blockers": list(dict.fromkeys(claim_assessment_blockers)),
        "superiority_claim_supported": superiority_supported,
        "requirements": requirements,
        "evidence": evidence,
        "comparisons": comparisons,
        "benchmark_actions": benchmark_actions,
        "comparison_actions": comparison_actions,
        "adapters": adapters,
        "configuration": config,
        "platform": platform,
        "blockers": list(dict.fromkeys(blockers)),
        "next_actions": list(dict.fromkeys(next_actions)),
        "next_commands": next_commands,
    }


def _requirement_status(root: Path, item: dict[str, Any]) -> dict[str, Any]:
    sources = [str(path) for path in item["sources"]]
    tests = [str(path) for path in item["tests"]]
    source_state = {path: (root / path).is_file() for path in sources}
    test_state = {path: (root / path).is_file() for path in tests}
    source_symbols = item.get("source_symbols", {})
    parsed_source_definitions = {
        path: _python_file_definitions(root / path) if source_state[path] else None
        for path in sources
    }
    source_symbols_state = {
        path: {
            symbol: bool(
                isinstance(parsed_source_definitions[path], set)
                and symbol in parsed_source_definitions[path]
            )
            for symbol in tuple(source_symbols.get(path, ()))
        }
        for path in sources
    }
    parsed_test_definitions = {
        path: _python_test_definitions(root / path) if test_state[path] else None
        for path in tests
    }
    test_symbols = item.get("test_symbols", {})
    test_symbols_state = {
        path: {
            symbol: bool(
                isinstance(parsed_test_definitions.get(path), set)
                and symbol in parsed_test_definitions[path]
            )
            for symbol in tuple(test_symbols.get(path, ()))
        }
        for path in tests
    }
    source_ready = all(source_state.values()) and all(
        all(symbols.values()) for symbols in source_symbols_state.values()
    )
    tests_ready = all(test_state.values()) and all(
        isinstance(definitions, set) and bool(definitions)
        for definitions in parsed_test_definitions.values()
    ) and all(
        all(symbols.values()) for symbols in test_symbols_state.values()
    )
    if source_ready and tests_ready:
        status = "implemented"
    elif any(source_state.values()):
        status = "partial"
    else:
        status = "missing"
    result: dict[str, Any] = {
        "id": item["id"],
        "phase": item["phase"],
        "claim": item["claim"],
        "status": status,
        "source_ready": source_ready,
        "tests_ready": tests_ready,
        "sources": source_state,
        "tests": test_state,
        "source_structure": {
            path: sorted(definitions) if isinstance(definitions, set) else None
            for path, definitions in parsed_source_definitions.items()
        },
        "source_symbols": source_symbols_state,
        "test_symbols": test_symbols_state,
        "test_structure": {
            path: sorted(definitions) if isinstance(definitions, set) else None
            for path, definitions in parsed_test_definitions.items()
        },
    }
    if item.get("evidence"):
        result["evidence"] = "required"
        result["evidence_key"] = str(item["evidence"])
    else:
        result["evidence_key"] = None
    return result


def _python_file_definitions(path: Path) -> set[str] | None:
    """Return parsed class/function names; unreadable or invalid code fails closed."""

    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeError, SyntaxError):
        return None
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _python_test_definitions(path: Path) -> set[str] | None:
    definitions = _python_file_definitions(path)
    if definitions is None:
        return None
    return {name for name in definitions if name.startswith("test_")}


def _corpus_status(path_value: str | Path) -> dict[str, Any]:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        return {"status": "missing", "path": str(path), "reason": "file does not exist"}
    try:
        result = audit_benchmark_corpus(path)
    except Exception as exc:  # Keep readiness diagnostic and non-mutating.
        return {"status": "invalid", "path": str(path), "reason": str(exc)}
    claim_readiness = result.get("claim_readiness")
    if not isinstance(claim_readiness, dict):
        claim_readiness = {
            "eligible_for_claim_assessment": False,
            "primary_metric_case_counts": {},
            "primary_metric_case_deficits": {},
            "claim_scope_blockers": [
                "corpus audit did not provide claim_readiness"
            ],
        }
    return {
        "status": "ready" if result.get("release_ready") else "incomplete",
        "path": str(path),
        "cases": result.get("cases", 0),
        "ready_cases": result.get("ready_cases", 0),
        "release_ready_cases": result.get("release_ready_cases", 0),
        "release_ready": bool(result.get("release_ready")),
        "claim_readiness": claim_readiness,
        "blockers": result.get("release_blockers", []),
    }


def _review_plan_status(
    path_value: str | Path | None, *, expected_kind: str
) -> dict[str, Any]:
    """Audit an independent-review plan without applying or writing reviews."""

    if path_value is None:
        return {"status": "not_provided", "kind": expected_kind}
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        return {
            "status": "missing",
            "kind": expected_kind,
            "path": str(path),
            "reason": "file does not exist",
        }
    try:
        result = audit_review_plan(expected_kind, path)
    except Exception as exc:  # Keep readiness diagnostic and non-mutating.
        return {
            "status": "invalid",
            "kind": expected_kind,
            "path": str(path),
            "reason": str(exc),
            "mutated": False,
        }
    status = "ready" if result.get("complete") else "incomplete"
    case_blockers = [
        f"{item.get('name', 'case')}: {reason}"
        for item in result.get("case_results", [])
        if isinstance(item, dict)
        for reason in item.get("blockers", [])
    ]
    return {
        "status": status,
        "kind": expected_kind,
        "path": str(path),
        "cases": result.get("cases", 0),
        "ready_cases": result.get("ready_cases", 0),
        "blocked_cases": result.get("blocked_cases", 0),
        "complete": bool(result.get("complete")),
        "plan_blockers": result.get("plan_blockers", []),
        "blockers": [*result.get("plan_blockers", []), *case_blockers],
        "case_results": result.get("case_results", []),
        "mutated": bool(result.get("mutated", False)),
    }


def _review_workspace_status(
    path_value: str | Path | None, *, expected_kind: str
) -> dict[str, Any]:
    """Audit an exported reviewer workspace without mutating its evidence."""

    if path_value is None:
        return {"status": "not_provided", "kind": expected_kind}
    path = Path(path_value).expanduser().resolve()
    if not path.is_dir():
        return {
            "status": "missing",
            "kind": expected_kind,
            "path": str(path),
            "reason": "review workspace directory does not exist",
            "mutated": False,
        }
    try:
        result = audit_review_workspace(path)
    except Exception as exc:  # Keep readiness diagnostic and non-mutating.
        return {
            "status": "invalid",
            "kind": expected_kind,
            "path": str(path),
            "reason": str(exc),
            "mutated": False,
        }
    if result.get("kind") != expected_kind:
        return {
            "status": "invalid",
            "kind": result.get("kind", "unknown"),
            "path": str(path),
            "reason": f"review workspace kind must be {expected_kind}",
            "cases": result.get("cases", 0),
            "ready_cases": result.get("ready_cases", 0),
            "blocked_cases": result.get("blocked_cases", 0),
            "integrity_passed": bool(result.get("integrity_passed")),
            "review_mode": result.get("review_mode", "unknown"),
            "evidence_blind": bool(result.get("evidence_blind", False)),
            "complete": False,
            "edited_evidence_cases": result.get("edited_evidence_cases", []),
            "edited_fixture_cases": result.get("edited_fixture_cases", []),
            "blockers": [f"review workspace kind must be {expected_kind}"],
            "review_blockers": result.get("review_blockers", []),
            "mutated": bool(result.get("mutated", False)),
        }
    integrity_passed = bool(result.get("integrity_passed"))
    complete = bool(result.get("complete"))
    status = "ready" if complete else ("incomplete" if integrity_passed else "invalid")
    return {
        "status": status,
        "kind": result.get("kind", expected_kind),
        "path": str(path),
        "cases": result.get("cases", 0),
        "ready_cases": result.get("ready_cases", 0),
        "blocked_cases": result.get("blocked_cases", 0),
        "integrity_passed": integrity_passed,
        "review_mode": result.get("review_mode", "unknown"),
        "evidence_blind": bool(result.get("evidence_blind", False)),
        "independence_warning": (
            "candidate-seeded workspace; candidate evidence may influence reviewer decisions"
            if result.get("review_mode") == "candidate-seeded"
            else ""
        ),
        "complete": complete,
        "edited_evidence_cases": result.get("edited_evidence_cases", []),
        "edited_fixture_cases": result.get("edited_fixture_cases", []),
        "blockers": result.get("blockers", []),
        "review_blockers": result.get("review_blockers", []),
        "mutated": bool(result.get("mutated", False)),
        "reason": (
            "review workspace is complete"
            if complete
            else "review workspace is structurally valid but reviewer completion is pending"
            if integrity_passed
            else "review workspace integrity check failed"
        ),
    }


def _candidate_draft_status(path_value: str | Path | None) -> dict[str, Any]:
    """Audit reviewer-only candidate drafts without treating them as truth."""

    if path_value is None:
        return {"status": "not_provided", "kind": "understanding"}
    directory = Path(path_value).expanduser().resolve()
    if not directory.is_dir():
        return {
            "status": "missing",
            "kind": "understanding",
            "path": str(directory),
            "reason": "candidate draft directory does not exist",
        }
    files = sorted(directory.glob("*.json"), key=lambda item: item.name.casefold())
    if not files:
        return {
            "status": "incomplete",
            "kind": "understanding",
            "path": str(directory),
            "cases": 0,
            "valid_cases": 0,
            "human_verified_cases": 0,
            "blockers": ["candidate draft directory contains no JSON files"],
        }
    blockers: list[str] = []
    case_results: list[dict[str, Any]] = []
    for file in files:
        item_blockers: list[str] = []
        try:
            value = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            value = None
            item_blockers.append(f"cannot load candidate draft: {exc}")
        if not isinstance(value, dict):
            item_blockers.append("candidate draft must be a JSON object")
        else:
            if value.get("static_candidate_only") is not True:
                item_blockers.append("static_candidate_only must be true")
            if value.get("human_verified") is True:
                item_blockers.append("candidate draft must not be human verified")
            checklist = value.get("review_checklist")
            if not isinstance(checklist, list) or not checklist:
                item_blockers.append("review_checklist must be a non-empty array")
        case_results.append({
            "file": str(file),
            "valid": not item_blockers,
            "blockers": item_blockers,
        })
        blockers.extend(f"{file.name}: {reason}" for reason in item_blockers)
    valid_cases = sum(1 for item in case_results if item["valid"])
    human_verified_cases = 0
    return {
        "status": "ready" if not blockers else "invalid",
        "kind": "understanding",
        "path": str(directory),
        "cases": len(files),
        "valid_cases": valid_cases,
        "human_verified_cases": human_verified_cases,
        "blockers": blockers,
        "case_results": case_results,
        "mutated": False,
        "note": "Candidate drafts are reviewer guidance only and never contribute to empirical readiness.",
    }


def _normalize_preflight_paths(
    value: str | Path | Sequence[str | Path] | None,
) -> list[str | Path]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [value]
    return [item for item in value if isinstance(item, (str, Path))]


def _aggregate_preflight_status(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Merge independently captured batches from one candidate task plan.

    A batch preflight proves only the cases present in that file.  Aggregation
    is therefore strict: every input must validate, all inputs must bind to the
    same candidate plan, and the union of captured cases must partition that
    plan without duplicate captures.
    """

    inputs = [_preflight_status(path) for path in paths]
    result: dict[str, Any] = {
        "status": "incomplete",
        "paths": [item.get("path", str(Path(path).expanduser().resolve())) for item, path in zip(inputs, paths)],
        "inputs": inputs,
        "human_ground_truth": {
            "status": "not_part_of_preflight",
            "note": "Human ground truth is audited by the Understanding/Coding corpus, not this capture plan.",
        },
    }
    blockers: list[str] = []
    if any(
        item.get("status") in {"missing", "invalid"}
        or item.get("case_blockers")
        or item.get("reason", "").startswith("candidate source plan")
        for item in inputs
    ):
        blockers.append("one or more repository preflight batches failed validation")
    digests = {item.get("source_sha256") for item in inputs if item.get("source_sha256")}
    source_plans = {item.get("source_plan") for item in inputs if item.get("source_plan")}
    if any(not item.get("source_sha256") or not item.get("source_plan") for item in inputs):
        blockers.append("one or more repository preflight batches lack source-plan binding")
    if len(digests) > 1:
        blockers.append("repository preflight batches use different candidate source plans")
    candidate_sets = [set(item.get("candidate_task_identities", [])) for item in inputs]
    if candidate_sets and any(candidate != candidate_sets[0] for candidate in candidate_sets[1:]):
        blockers.append("repository preflight batches do not cover the same candidate task plan")
    candidate_ids = candidate_sets[0] if candidate_sets else set()
    if not candidate_ids:
        blockers.append("repository preflight batches contain no candidate task identities")
    captured: list[str] = []
    for item in inputs:
        captured.extend(item.get("case_identities", []))
    duplicate_captures = sorted({identity for identity in captured if captured.count(identity) > 1})
    if duplicate_captures:
        blockers.append("duplicate captured cases: " + ", ".join(duplicate_captures))
    captured_set = set(captured)
    if not captured_set.issubset(candidate_ids):
        blockers.append("captured cases do not match the candidate task plan")
    aggregate_unresolved = sorted(candidate_ids - captured_set)
    aggregate_summary = {
        "candidate_tasks": len(candidate_ids),
        "capture_ready_cases": len(captured_set),
        "unresolved_tasks": len(aggregate_unresolved),
        "human_verified_cases": 0,
    }
    result.update(
        {
            "summary": aggregate_summary,
            "cases": len(captured_set),
            "unresolved_tasks": len(aggregate_unresolved),
            "case_identities": sorted(captured_set),
            "unresolved_identities": aggregate_unresolved,
            "source_plan": next(iter(source_plans), None),
            "source_sha256": next(iter(digests), None),
            "case_blockers": blockers,
        }
    )
    if not blockers and candidate_ids and captured_set != candidate_ids:
        result["status"] = "incomplete"
        result["reason"] = "aggregate preflight does not cover every candidate task"
    elif not blockers:
        result["status"] = "ready"
    else:
        result["reason"] = "; ".join(blockers)
    return result


def _preflight_status(path_value: str | Path) -> dict[str, Any]:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        return {"status": "missing", "path": str(path), "reason": "file does not exist"}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "invalid", "path": str(path), "reason": str(exc)}
    if not isinstance(value, dict):
        return {"status": "invalid", "path": str(path), "reason": "top-level JSON must be an object"}
    if value.get("protocol") != "myagent-repository-task-capture-plan-v1":
        return {
            "status": "invalid",
            "path": str(path),
            "reason": "unsupported repository capture-plan protocol",
        }
    source_path = Path(str(value.get("source_plan", "")).strip()).expanduser()
    if not source_path.is_absolute():
        source_path = (path.parent / source_path).resolve()
    else:
        source_path = source_path.resolve()
    source_digest = str(value.get("source_sha256", "")).strip().lower()
    if not source_path.is_file() or not _is_sha256(source_digest):
        return {
            "status": "incomplete",
            "path": str(path),
            "reason": "candidate source plan is missing or has no valid SHA-256 binding",
        }
    if _file_sha256(source_path) != source_digest:
        return {
            "status": "incomplete",
            "path": str(path),
            "reason": "candidate source plan changed after preflight was prepared",
            "source_plan": str(source_path),
        }
    try:
        candidate = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {
            "status": "incomplete",
            "path": str(path),
            "reason": f"candidate source plan cannot be loaded: {exc}",
            "source_plan": str(source_path),
        }
    if (
        not isinstance(candidate, dict)
        or candidate.get("protocol") != "myagent-repository-task-plan-v1"
        or not isinstance(candidate.get("tasks"), list)
    ):
        return {
            "status": "incomplete",
            "path": str(path),
            "reason": "candidate source plan uses an unsupported structure",
            "source_plan": str(source_path),
        }
    summary = value.get("summary") if isinstance(value.get("summary"), dict) else {}
    cases = value.get("cases")
    unresolved = value.get("unresolved_tasks")
    counts_are_ints = all(
        isinstance(summary.get(field), int) and not isinstance(summary.get(field), bool)
        and summary.get(field) >= 0
        for field in (
            "candidate_tasks",
            "capture_ready_cases",
            "unresolved_tasks",
            "human_verified_cases",
        )
    )
    counts_match = (
        isinstance(cases, list)
        and isinstance(unresolved, list)
        and counts_are_ints
        and summary["candidate_tasks"] == summary["capture_ready_cases"] + summary["unresolved_tasks"]
        and summary["capture_ready_cases"] == len(cases)
        and summary["unresolved_tasks"] == len(unresolved)
        and summary["human_verified_cases"] == 0
        and summary["candidate_tasks"] == len(candidate["tasks"])
    )
    case_blockers = _preflight_case_blockers(
        cases if isinstance(cases, list) else [],
        unresolved if isinstance(unresolved, list) else [],
        candidate["tasks"],
        value.get("repository_root"),
    )
    identifiers = {
        str(item.get("id", "")).strip()
        for item in candidate["tasks"]
        if isinstance(item, dict) and str(item.get("id", "")).strip()
    }
    ready = bool(
        counts_match
        and summary["candidate_tasks"] > 0
        and summary["capture_ready_cases"] == summary["candidate_tasks"]
        and not case_blockers
    )
    reason = None if counts_match else "capture-plan summary does not match cases/unresolved_tasks"
    if counts_match and case_blockers:
        reason = "; ".join(case_blockers[:8])
    return {
        "status": "ready" if ready else "incomplete",
        "path": str(path),
        "summary": summary,
        "cases": len(cases) if isinstance(cases, list) else None,
        "unresolved_tasks": len(unresolved) if isinstance(unresolved, list) else None,
        "source_plan": str(source_path),
        "source_sha256": source_digest,
        "candidate_task_identities": sorted(identifiers),
        "case_identities": sorted(
            str(item.get("name", item.get("id", ""))).strip()
            for item in cases
            if isinstance(item, dict) and str(item.get("name", item.get("id", ""))).strip()
        ),
        "unresolved_identities": sorted(
            str(item.get("name", item.get("id", ""))).strip()
            for item in unresolved
            if isinstance(item, dict) and str(item.get("name", item.get("id", ""))).strip()
        ),
        "case_blockers": case_blockers,
        "human_ground_truth": {
            "status": "not_part_of_preflight",
            "note": "Human ground truth is audited by the Understanding/Coding corpus, not this capture plan.",
        },
        **({"reason": reason} if reason else {}),
    }


def _preflight_case_blockers(
    cases: list[Any],
    unresolved: list[Any],
    candidate_tasks: list[Any],
    repository_root_value: Any,
) -> list[str]:
    """Revalidate prepared task identities and pinned local Git evidence."""

    identifiers = {
        str(item.get("id", "")).strip()
        for item in candidate_tasks
        if isinstance(item, dict) and str(item.get("id", "")).strip()
    }
    if len(identifiers) != len(candidate_tasks) or any(
        not isinstance(item, dict) for item in candidate_tasks
    ):
        blockers = ["candidate source plan contains invalid or duplicate task identities"]
    names: list[str] = []
    blockers: list[str] = []
    for label, entries in (("case", cases), ("unresolved task", unresolved)):
        for item in entries:
            identity = str(item.get("name", item.get("id", ""))).strip() if isinstance(item, dict) else ""
            if not identity or identity not in identifiers:
                blockers.append(f"{label} does not match a candidate task")
                continue
            names.append(identity)
    if len(names) != len(set(names)) or set(names) != identifiers:
        blockers.append("cases and unresolved tasks do not partition the candidate task identities")
    if not cases:
        return blockers

    repository_root = Path(str(repository_root_value or "")).expanduser()
    if not str(repository_root_value or "").strip() or not repository_root.is_dir():
        return [*blockers, "repository root is missing or unavailable"]
    repository_root = repository_root.resolve()
    git = resolve_executable("git", excluded_roots=(repository_root,))
    if git is None:
        return [*blockers, "Git is unavailable outside the benchmark repository root"]
    env = sanitized_environment(extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    tasks_by_id = {
        str(item.get("id", "")).strip(): item
        for item in candidate_tasks
        if isinstance(item, dict)
    }
    for case in cases:
        if not isinstance(case, dict):
            blockers.append("prepared case is not an object")
            continue
        name = str(case.get("name", "")).strip()
        task = tasks_by_id.get(name)
        candidate_source = case.get("candidate_source")
        provenance = case.get("provenance")
        if task is None or not isinstance(candidate_source, dict) or not isinstance(provenance, dict):
            blockers.append(f"{name or '<unnamed>'}: prepared case lacks candidate identity evidence")
            continue
        repository = Path(str(case.get("repository", "")).strip()).expanduser().resolve()
        try:
            repository.relative_to(repository_root)
        except ValueError:
            blockers.append(f"{name}: repository path escapes repository root")
            continue
        if not repository.is_dir() or not (repository / ".git").exists():
            blockers.append(f"{name}: repository is missing or not a Git worktree")
            continue
        slug = str(task.get("repository", "")).strip()
        expected_repository = repository_root / slug.split("/", 1)[-1]
        if repository != expected_repository.resolve():
            blockers.append(f"{name}: repository path does not match candidate repository")
            continue
        expected_remote = f"https://github.com/{slug}.git"
        actual_remote = _git_config_value(repository, "remote.origin.url", git)
        if _normalized_git_remote(actual_remote) != _normalized_git_remote(expected_remote):
            blockers.append(f"{name}: repository origin does not match candidate repository")
            continue
        expected_query = str(task.get("query", task.get("task", ""))).strip()
        case_dimensions = case.get("dimensions")
        task_dimensions = task.get("benchmark_dimensions")
        if (
            case.get("task") != str(task.get("task", "")).strip()
            or case.get("query") != expected_query
            or not isinstance(case_dimensions, list)
            or not isinstance(task_dimensions, list)
            or case_dimensions != task_dimensions
            or provenance.get("source") != "commit"
            or candidate_source.get("human_confirmation_required") is not True
        ):
            blockers.append(f"{name}: prepared task metadata does not match candidate plan")
            continue
        expected_issue_url = f"https://github.com/{slug}/issues/{task.get('issue')}"
        base_rule = candidate_source.get("base_rule")
        base = str(case.get("base_ref", "")).strip().lower()
        fix = str(provenance.get("reference", "")).strip().lower()
        if not _is_git_sha(base) or not _is_git_sha(fix):
            blockers.append(f"{name}: base/fix reference is not a full commit SHA")
            continue
        if candidate_source.get("issue") != expected_issue_url:
            blockers.append(f"{name}: issue metadata does not match candidate task")
            continue
        fix_pr = task.get("fix_pr")
        fix_commit = str(task.get("fix_commit", "")).strip().lower()
        valid_fix_pr = isinstance(fix_pr, int) and fix_pr > 0
        valid_fix_commit = bool(re.fullmatch(r"[0-9a-f]{40}", fix_commit))
        if valid_fix_pr and valid_fix_commit or not valid_fix_pr and not valid_fix_commit:
            blockers.append(f"{name}: candidate task must declare exactly one fix source")
            continue
        if valid_fix_commit:
            expected_ref = f"refs/benchmark/commit/{fix_commit}"
            expected_url = f"https://github.com/{slug}/commit/{fix_commit}"
            refs_valid = (
                base_rule == REPOSITORY_DIRECT_COMMIT_BASE_RULE
                and candidate_source.get("commit_ref") == expected_ref
                and candidate_source.get("fix_commit") == expected_url
                and _resolve_git_commit(repository, expected_ref, git, env) == fix
                and _resolve_git_commit(repository, f"{expected_ref}^1", git, env) == base
                and _resolve_git_commit(repository, f"{expected_ref}^2", git, env) is None
            )
        else:
            expected_head_ref = f"refs/benchmark/pr/{fix_pr}/head"
            expected_merge_ref = f"refs/benchmark/pr/{fix_pr}/merge"
            expected_url = f"https://github.com/{slug}/pull/{fix_pr}"
            if (
                candidate_source.get("head_ref") != expected_head_ref
                or candidate_source.get("merge_ref") != expected_merge_ref
                or base_rule not in {REPOSITORY_MERGE_BASE_RULE, REPOSITORY_SQUASH_BASE_RULE}
                or candidate_source.get("fix_pr") != expected_url
            ):
                blockers.append(f"{name}: PR ref metadata does not match candidate task")
                continue
            merge_commit = _resolve_git_commit(repository, expected_merge_ref, git, env)
            merge_base = _resolve_git_commit(repository, f"{expected_merge_ref}^1", git, env)
            merge_head = _resolve_git_commit(repository, f"{expected_merge_ref}^2", git, env)
            head_commit = _resolve_git_commit(repository, expected_head_ref, git, env)
            if base_rule == REPOSITORY_MERGE_BASE_RULE:
                refs_valid = (
                    bool(merge_commit)
                    and head_commit == fix
                    and merge_base == base
                    and merge_head == fix
                )
            else:
                refs_valid = (
                    bool(merge_commit)
                    and merge_commit == fix
                    and merge_base == base
                    and merge_head is None
                )
        if not refs_valid:
            reference_kind = "direct commit ref" if valid_fix_commit else "PR refs"
            blockers.append(
                f"{name}: pinned base/fix commits do not match current {reference_kind}"
            )
            continue
        for label, commit in (("base", base), ("fix", fix)):
            missing, error = _git_missing_object_count(repository, commit, git)
            if error or missing:
                detail = error or f"{missing} missing reachable object(s)"
                blockers.append(f"{name}: {label} commit is incomplete ({detail})")
                break
    return blockers


def _resolve_git_commit(repository: Path, revision: str, git: str, env: dict[str, str]) -> str | None:
    try:
        completed = subprocess.run(
            [git, "-C", str(repository), "rev-parse", "--verify", f"{revision}^{{commit}}"],
            cwd=repository,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = completed.stdout.decode("ascii", errors="ignore").strip().lower()
    return value if completed.returncode == 0 and _is_git_sha(value) else None


def _is_git_sha(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{40}", value))


def _comparison_status(
    path_value: str | Path | None, *, expected_benchmark: str
) -> dict[str, Any]:
    """Read a comparison report without trusting its claim at face value.

    The comparison command is the authority for the statistical assessment;
    readiness only exposes its status and requires both tracks to be present.
    Missing or malformed reports can never produce a positive claim.
    """

    if path_value is None:
        return {"status": "not_provided", "claim_status": None}
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        return {
            "status": "missing",
            "path": str(path),
            "claim_status": None,
            "reason": "file does not exist",
        }
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "invalid", "path": str(path), "claim_status": None, "reason": str(exc)}
    if not isinstance(value, dict):
        return {
            "status": "invalid",
            "path": str(path),
            "claim_status": None,
            "reason": "top-level JSON must be an object",
        }
    benchmark = str(value.get("benchmark", "")).strip().lower()
    if benchmark != expected_benchmark:
        return {
            "status": "invalid",
            "path": str(path),
            "claim_status": None,
            "reason": (
                f"comparison benchmark is {benchmark or 'missing'}, "
                f"expected {expected_benchmark}"
            ),
        }
    claim = value.get("claim_assessment")
    if not isinstance(claim, dict):
        return {
            "status": "invalid",
            "path": str(path),
            "claim_status": None,
            "reason": "comparison is missing claim_assessment",
        }
    claim_status = str(claim.get("status", "")).strip().lower() or None
    allowed = {"supported", "not_supported", "insufficient_evidence", "no_myagent_report", "no_baseline_report"}
    if claim_status not in allowed:
        return {
            "status": "invalid",
            "path": str(path),
            "claim_status": claim_status,
            "reason": "claim_assessment.status is unsupported",
        }
    input_reports = value.get("input_reports")
    if not isinstance(input_reports, list) or len(input_reports) < 2:
        return {
            "status": "invalid",
            "path": str(path),
            "claim_status": claim_status,
            "reason": "comparison is missing input_reports binding",
        }
    for item in input_reports:
        if not isinstance(item, dict):
            return {
                "status": "invalid",
                "path": str(path),
                "claim_status": claim_status,
                "reason": "comparison input_reports contains a non-object entry",
            }
        report_path = Path(str(item.get("path", ""))).expanduser()
        if not report_path.is_absolute():
            report_path = path.parent / report_path
        report_path = report_path.resolve()
        expected_digest = str(item.get("sha256", "")).strip().lower()
        if not report_path.is_file() or not _is_sha256(expected_digest):
            return {
                "status": "invalid",
                "path": str(path),
                "claim_status": claim_status,
                "reason": "comparison input report is missing or has invalid sha256",
            }
        if _file_sha256(report_path) != expected_digest:
            return {
                "status": "invalid",
                "path": str(path),
                "claim_status": claim_status,
                "reason": f"comparison input report changed: {report_path}",
            }
    try:
        input_paths = [
            (
                Path(str(item["path"])).expanduser()
                if Path(str(item["path"])).expanduser().is_absolute()
                else path.parent / Path(str(item["path"])).expanduser()
            ).resolve()
            for item in input_reports
        ]
        recomputed = (
            compare_understanding_benchmark_results(input_paths)
            if expected_benchmark == "understanding"
            else compare_benchmark_results(input_paths)
        )
    except Exception as exc:
        return {
            "status": "invalid",
            "path": str(path),
            "claim_status": claim_status,
            "reason": f"comparison could not be recomputed: {exc}",
        }
    recomputed_claim = recomputed.get("claim_assessment")
    if not isinstance(recomputed_claim, dict):
        return {
            "status": "invalid",
            "path": str(path),
            "claim_status": claim_status,
            "reason": "comparison recomputation did not produce claim_assessment",
        }
    if str(recomputed.get("benchmark", "")).strip().lower() != expected_benchmark:
        return {
            "status": "invalid",
            "path": str(path),
            "claim_status": claim_status,
            "reason": "comparison recomputation returned the wrong benchmark track",
        }
    if recomputed_claim != claim or bool(recomputed.get("release_ready")) != bool(value.get("release_ready")):
        return {
            "status": "invalid",
            "path": str(path),
            "claim_status": claim_status,
            "reason": "comparison claim or release_ready does not match recomputed input reports",
        }
    return {
        "status": "ready" if claim_status == "supported" else "incomplete",
        "path": str(path),
        "claim_status": claim_status,
        "evidence_ready": bool(claim.get("evidence_ready")),
        "directional_support": bool(claim.get("directional_support")),
        "reason": str(claim.get("reason", "")),
        "input_reports": input_reports,
    }


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


def _safe_configuration_status() -> dict[str, Any]:
    try:
        value = configuration_status()
    except Exception as exc:
        return {"status": "unavailable", "reason": str(exc), "api_key_available": False}
    # configuration_status already omits key material; retain only stable fields
    # so readiness output can never echo a secret accidentally.
    return {
        "status": "configured" if value.get("exists") else "missing",
        "provider": value.get("provider"),
        "base_url": value.get("base_url"),
        "model": value.get("model"),
        "api_key_env": value.get("api_key_env"),
        "api_key_available": bool(value.get("api_key_available")),
    }


def _safe_platform_status(root: Path) -> dict[str, Any]:
    try:
        info = probe_platform(excluded_root=root)
        # Platform diagnostics must use the same effective model configuration
        # as the runtime.  ``AgentConfig.load`` reads only the repository's
        # ``.agent.toml``; that file intentionally leaves model credentials and
        # model names out of the project checkout, while ``myagent configure``
        # stores them in the user profile.  Reading the project-only config here
        # produced a false "Model name is not configured" warning whenever the
        # user profile was correctly configured.  Keep the project policy and
        # user-level model settings merged through the normal read-only loader.
        config = load_effective_config(root)
        return {"probe": info.to_dict(), "assessment": assess_platform(info, config, is_git_repository(root))}
    except Exception as exc:
        return {"status": "unavailable", "reason": str(exc)}
