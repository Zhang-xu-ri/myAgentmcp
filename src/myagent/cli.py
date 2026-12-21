from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from myagent import __version__
from myagent.benchmark import (
    BenchmarkManifest,
    BenchmarkRunner,
    compare_benchmark_results,
    record_post_completion_observation,
    update_benchmark_acceptance,
    write_benchmark_result,
)
from myagent.benchmark_adapters import (
    audit_understanding_artifact_batch,
    benchmark_adapter_status,
    capture_understanding_artifact_batch,
    run_benchmark_adapter,
    run_understanding_benchmark_adapter,
)
from myagent.benchmark_corpus import (
    append_corpus_case,
    append_corpus_case_batch,
    audit_benchmark_corpus,
    audit_benchmark_suite,
    audit_review_packet,
    audit_review_packet_batch,
    audit_review_markdown_bundle,
    audit_review_plan,
    audit_review_workspace,
    bind_review_plan_packets,
    capture_case_batch,
    capture_case_template,
    export_benchmark_corpus,
    export_coding_benchmark_suite,
    export_understanding_benchmark_suite,
    export_understanding_harness_suite,
    inspect_corpus_case,
    inspect_corpus_case_batch,
    load_understanding_capture_cases,
    merge_reviewed_corpus_case_batch,
    prepare_repository_task_capture_plan,
    retarget_capture_plan,
    calibrate_review_workspace_coding_evaluator,
    verify_review_workspace_coding_evaluator_fix,
    finalize_review_workspace_coding_evidence,
    record_review_workspace_coding_evaluation,
    record_review_workspace_coding_scenario,
    record_review_workspace_metadata,
    capture_review_workspace_candidate_baseline,
    capture_review_workspace_candidate_baseline_batch,
    audit_review_workspace_candidate_baseline_capture_plan,
    write_review_workspace_candidate_baseline_capture_plan,
    record_review_workspace_checklist,
    record_review_workspace_task_analysis,
    review_plan_progress,
    review_case_batch,
    review_corpus_case,
    write_review_packet_markdown,
    write_review_packet_markdown_batch,
    write_review_workspace,
    write_static_ground_truth_draft,
    write_static_ground_truth_draft_batch,
    write_case_batch,
    write_case_template,
    write_corpus_template,
    write_review_evidence_templates,
    write_review_packet,
    write_review_plan_template,
)
from myagent.benchmark_suite import (
    audit_benchmark_suite_run,
    run_coding_benchmark_suite,
    run_understanding_benchmark_suite,
)
from myagent.understanding_benchmark import (
    UnderstandingBenchmarkManifest,
    UnderstandingBenchmarkRunner,
    compare_understanding_benchmark_results,
    write_understanding_benchmark_result,
)
from myagent.code_index import CodeIndex
from myagent.config import AgentConfig, write_default_config
from myagent.domain import RuntimeState, TaskMode
from myagent.errors import AgentError, ConfigError
from myagent.exploration import (
    DETERMINISTIC_EXPLORATION_PROTOCOL,
    DETERMINISTIC_EXPLORATION_TOOLS,
    candidate_navigation_qualification,
    candidate_navigation_step_error,
    normalize_exploration_step,
)
from myagent.exploration_contracts import (
    FORWARD_PATH_RELATIONSHIP_TYPES,
    RELATIONSHIP_DIMENSION_PURPOSES,
    RELATIONSHIP_EVIDENCE_PURPOSE_TYPES,
    UPSTREAM_CALLER_RELATIONSHIP_TYPES,
)
from myagent.models import (
    OpenAICompatibleProvider,
    provider_for_config,
    reviewer_config_for,
)
from myagent.memory import ExperienceStore, ProjectFactStore
from myagent.onboarding import (
    SUPPORTED_PROVIDERS,
    configuration_status,
    configure_user_model,
    is_model_configured,
)
from myagent.patching import PatchEngine
from myagent.platforms import assess_platform, probe_platform
from myagent.protocol_gateway import GatewayConfig, serve_gateway
from myagent.readiness import build_readiness_report
from myagent.processes import resolve_executable, sanitized_environment
from myagent.runtime import AgentRuntime
from myagent.router import IntentRouter
from myagent.storage import TaskStore, ensure_safe_storage_path
from myagent.task_report import build_task_report, render_task_report_markdown
from myagent.tree_sitter_support import (
    SUPPORTED_LANGUAGES,
    install_languages,
    language_status,
)
from myagent.tools import find_git_root, is_git_repository
from myagent.trust import (
    is_project_config_trusted,
    project_trust_status,
    revoke_project_trust,
    trust_store_path,
    trust_project_config,
)
from myagent.user_config import (
    load_effective_config,
    user_config_directory,
    user_config_path,
)
from myagent.workspace import Workspace, decode_text
from myagent.understanding import (
    audit_understanding_artifact,
    build_understanding_artifact,
    refresh_task_index,
    validate_not_applicable_evidence,
    validate_root_cause_evidence,
    write_artifact,
)
from myagent.verification import VerificationPipeline


# These commands only inspect the repository or its SQLite index.  They may
# safely ignore an untrusted project policy; commands that can execute a model,
# verification program, or write a file still require explicit trust.
READ_ONLY_PROJECT_COMMANDS = frozenset({
    "index",
    "symbols",
    "impact",
    "understand",
    "explore",
    "facts",
    "usage",
    "task-report",
    "report",
})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="myagent", description="Evidence-gated coding agent")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--project", default=".", help="Project root (default: current directory)")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("init", help="Create .agent.toml in the project")
    subparsers.add_parser("doctor", help="Inspect runtime compatibility")
    gateway_parser = subparsers.add_parser(
        "gateway",
        help="Run a localhost Responses/Anthropic/Chat gateway for one upstream model",
    )
    gateway_parser.add_argument(
        "--upstream-url",
        default="https://api.deepseek.com",
        help="OpenAI Chat Completions upstream base URL",
    )
    gateway_parser.add_argument(
        "--api-key-env",
        default="DEEPSEEK_API_KEY",
        help="Environment variable containing the upstream API key",
    )
    gateway_parser.add_argument(
        "--model",
        help="Optional model ID override applied to every upstream request",
    )
    gateway_parser.add_argument("--listen", default="127.0.0.1")
    gateway_parser.add_argument("--port", type=int, default=8000)
    gateway_parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=120,
        help="Maximum upstream response-body time; also bounds idle socket reads",
    )
    gateway_parser.add_argument(
        "--allow-http",
        action="store_true",
        help="Allow an HTTP upstream (intended only for a local test server)",
    )
    readiness_parser = subparsers.add_parser(
        "readiness",
        help="Audit article implementation and empirical benchmark readiness without model calls",
    )
    readiness_parser.add_argument(
        "--understanding-corpus",
        help="Captured Understanding corpus JSON to audit",
    )
    readiness_parser.add_argument(
        "--coding-corpus",
        help="Captured Coding corpus JSON to audit",
    )
    readiness_parser.add_argument(
        "--repository-preflight",
        action="append",
        help="Repository-task prepare preflight JSON to audit",
    )
    readiness_parser.add_argument(
        "--understanding-review-plan",
        help="Independent Understanding review plan JSON to audit",
    )
    readiness_parser.add_argument(
        "--understanding-candidate-drafts",
        help="Reviewer-only candidate ground-truth draft directory to audit",
    )
    readiness_parser.add_argument(
        "--understanding-review-workspace",
        help="Exported independent Understanding reviewer workspace to audit",
    )
    readiness_parser.add_argument(
        "--coding-review-plan",
        help="Independent Coding review plan JSON to audit",
    )
    readiness_parser.add_argument(
        "--coding-review-workspace",
        help="Exported independent Coding reviewer workspace to audit",
    )
    readiness_parser.add_argument(
        "--understanding-comparison",
        help="Understanding comparison JSON containing claim_assessment",
    )
    readiness_parser.add_argument(
        "--coding-comparison",
        help="Coding comparison JSON containing claim_assessment",
    )
    readiness_bundle_parser = subparsers.add_parser(
        "readiness-bundle",
        help="Run the read-only article readiness audit from one JSON bundle",
    )
    readiness_bundle_parser.add_argument(
        "path", help="JSON file containing readiness paths and audit options"
    )
    subparsers.add_parser(
        "verify",
        aliases=["test"],
        help="Run configured project verification commands without invoking a model",
    )

    configure_parser = subparsers.add_parser(
        "configure", help="Configure the user-level model connection"
    )
    configure_parser.add_argument("--provider", choices=SUPPORTED_PROVIDERS)
    configure_parser.add_argument("--base-url")
    configure_parser.add_argument("--model")
    configure_parser.add_argument("--fast-model")
    configure_parser.add_argument("--bounded-model")
    configure_parser.add_argument("--deep-model")
    configure_parser.add_argument("--review-model")
    configure_parser.add_argument("--review-provider", choices=SUPPORTED_PROVIDERS)
    configure_parser.add_argument("--review-base-url")
    configure_parser.add_argument("--review-api-key-env")
    configure_parser.add_argument("--api-key-env")
    configure_parser.add_argument("--ca-bundle")
    configure_parser.add_argument("--timeout-seconds", type=int)
    configure_parser.add_argument(
        "--no-test", action="store_true", help="Save without calling the model endpoint"
    )
    configure_parser.add_argument(
        "--show", action="store_true", help="Show configuration without exposing the API key"
    )

    config_parser = subparsers.add_parser(
        "config", help="Inspect or update the user-level model connection"
    )
    config_actions = config_parser.add_subparsers(dest="config_action", required=True)
    config_actions.add_parser(
        "show", help="Show configuration without exposing the API key"
    )
    config_set_parser = config_actions.add_parser(
        "set", help="Update user-level model settings without entering a prompt"
    )
    config_set_parser.add_argument("--provider", choices=SUPPORTED_PROVIDERS)
    config_set_parser.add_argument("--base-url")
    config_set_parser.add_argument("--model")
    config_set_parser.add_argument("--fast-model")
    config_set_parser.add_argument("--bounded-model")
    config_set_parser.add_argument("--deep-model")
    config_set_parser.add_argument("--review-model")
    config_set_parser.add_argument("--review-provider", choices=SUPPORTED_PROVIDERS)
    config_set_parser.add_argument("--review-base-url")
    config_set_parser.add_argument("--review-api-key-env")
    config_set_parser.add_argument("--api-key-env")
    config_set_parser.add_argument("--ca-bundle")
    config_set_parser.add_argument("--timeout-seconds", type=int)
    config_set_parser.add_argument(
        "--no-test", action="store_true", help="Save without calling the model endpoint"
    )

    trust_parser = subparsers.add_parser(
        "trust", help="Trust this workspace with its current project configuration"
    )
    trust_action = trust_parser.add_mutually_exclusive_group()
    trust_action.add_argument("--status", action="store_true")
    trust_action.add_argument("--revoke", action="store_true")
    trust_parser.add_argument(
        "--yes", action="store_true", help="Approve without an interactive confirmation"
    )

    run_parser = subparsers.add_parser("run", help="Run one coding task")
    run_parser.add_argument("prompt", nargs="+", help="Task prompt")
    run_parser.add_argument(
        "--mode", choices=["auto", *[mode.value for mode in TaskMode]], default="auto"
    )
    run_parser.add_argument("--max-turns", type=int, default=40)

    resume_parser = subparsers.add_parser(
        "resume", help="Restart a blocked or stopped task with its bounded audit context"
    )
    resume_parser.add_argument("task_id", help="Task ID to resume")
    resume_parser.add_argument(
        "--mode",
        choices=["same", "auto", *[mode.value for mode in TaskMode]],
        default="same",
        help="Execution mode (same reuses the source task mode)",
    )
    resume_parser.add_argument("--max-turns", type=int, default=40)
    resume_parser.add_argument(
        "--force",
        action="store_true",
        help="Allow restarting a task that is still active",
    )
    resume_parser.add_argument(
        "--storage-root",
        help="Use the external investigation state directory created by a read-only run",
    )

    investigate_parser = subparsers.add_parser(
        "investigate",
        help="Investigate a task and emit an Understanding Artifact without editing",
    )
    investigate_parser.add_argument("prompt", nargs="+", help="Task to investigate")
    investigate_parser.add_argument(
        "--mode", choices=["auto", *[mode.value for mode in TaskMode]], default="auto"
    )
    investigate_parser.add_argument("--max-turns", type=int, default=40)
    investigate_parser.add_argument("--output", help="Write the Understanding Artifact as JSON")
    investigate_parser.add_argument(
        "--storage-root",
        help="Store read-only investigation state, index, and parser cache outside the target repository",
    )

    chat_parser = subparsers.add_parser("chat", help="Enter the interactive task shell")
    chat_parser.add_argument(
        "--mode", choices=["auto", *[mode.value for mode in TaskMode]], default="auto"
    )
    ask_parser = subparsers.add_parser(
        "ask",
        help="Send one conversational prompt without indexing or editing the project",
    )
    ask_parser.add_argument("prompt", nargs="+", help="Question or prompt")

    status_parser = subparsers.add_parser("status", help="Show a task and its recent changes")
    status_parser.add_argument("task_id")
    usage_parser = subparsers.add_parser(
        "usage", help="Show auditable model calls, token usage, and latency for a task"
    )
    usage_parser.add_argument("task_id")

    task_report_parser = subparsers.add_parser(
        "task-report",
        aliases=["report"],
        help="Export one bounded, replayable report for a task",
    )
    task_report_parser.add_argument("task_id")
    task_report_parser.add_argument(
        "--format",
        choices=["json", "markdown"],
        default="json",
        help="Output format (default: json)",
    )
    task_report_parser.add_argument(
        "--output",
        help="Write the report to a workspace-relative file instead of stdout",
    )
    task_report_parser.add_argument(
        "--include-events",
        action="store_true",
        help="Include sanitized event payloads in the replay section",
    )
    task_report_parser.add_argument(
        "--include-patches",
        action="store_true",
        help="Include patch text; output and model messages remain withheld",
    )

    context_parser = subparsers.add_parser("context", help="Show evidence collected for a task")
    context_parser.add_argument("task_id")
    graph_parser = subparsers.add_parser(
        "graph", help="Show the persisted task relationship graph"
    )
    graph_parser.add_argument("task_id")
    graph_parser.add_argument(
        "--direction",
        choices=["both", "outgoing", "incoming"],
        default="both",
        help="Select forward, upstream, or all persisted relationships",
    )
    graph_parser.add_argument(
        "--kind",
        help="Filter semantic nodes by kind (for example event, test, or config)",
    )
    graph_parser.add_argument(
        "--edge-type",
        help="Filter relationships by edge type (for example CALLS or WRITES_DB)",
    )
    scenarios_parser = subparsers.add_parser(
        "scenarios", help="Show behavioral acceptance scenarios for a task"
    )
    scenarios_parser.add_argument("task_id")
    scenarios_parser.add_argument(
        "--scenario-id", help="Record an outcome for one generated scenario"
    )
    scenarios_parser.add_argument(
        "--result", choices=["passed", "failed"], help="Outcome for --scenario-id"
    )
    scenarios_parser.add_argument("--note", default="", help="Optional outcome note")
    scenarios_parser.add_argument(
        "--evidence-ref",
        default="",
        help="Stable reference to browser/API/integration evidence for the outcome",
    )
    scenarios_parser.add_argument(
        "--finalize",
        action="store_true",
        help="Retry the independent final review after all manual scenarios pass",
    )
    defect_parser = subparsers.add_parser(
        "report-defect", help="Record a problem discovered after an agent task completed"
    )
    defect_parser.add_argument("task_id")
    defect_parser.add_argument("summary", nargs="+")
    defect_parser.add_argument(
        "--source", choices=["manual", "frontend", "api", "integration", "production"], default="manual"
    )
    defect_parser.add_argument(
        "--severity", choices=["low", "medium", "high", "critical"], default="medium"
    )
    defect_parser.add_argument("--resolved", action="store_true")
    resolve_defect_parser = subparsers.add_parser(
        "resolve-defect", help="Record the repair that resolved a post-completion defect"
    )
    resolve_defect_parser.add_argument("task_id")
    resolve_defect_parser.add_argument("defect_id")
    resolve_defect_parser.add_argument("resolution", nargs="+")

    undo_parser = subparsers.add_parser("undo", help="Undo the latest unchanged agent changeset")
    undo_parser.add_argument("task_id")

    memory_parser = subparsers.add_parser("memory", help="Search project experience")
    memory_parser.add_argument("query", nargs="*")

    facts_parser = subparsers.add_parser(
        "facts", help="Show verified, hash-bound project relationship facts"
    )
    facts_parser.add_argument("query", nargs="*")
    facts_parser.add_argument("--subject")
    facts_parser.add_argument("--predicate")
    facts_parser.add_argument("--object", dest="object_")
    facts_parser.add_argument("--limit", type=int, default=20)

    learn_parser = subparsers.add_parser("learn", help="Record a human-confirmed project lesson")
    learn_parser.add_argument("task_id")
    learn_parser.add_argument("lesson", nargs="+")

    index_parser = subparsers.add_parser("index", help="Incrementally refresh the code index")
    index_action = index_parser.add_mutually_exclusive_group()
    index_action.add_argument(
        "--install-language",
        action="append",
        choices=SUPPORTED_LANGUAGES,
        default=[],
        help="Explicitly download a Tree-sitter grammar into this project's cache",
    )
    index_action.add_argument(
        "--language-status",
        action="store_true",
        help="Show locally available Tree-sitter grammars without refreshing the index",
    )
    index_parser.add_argument(
        "--max-files",
        type=int,
        help=(
            "Bound this refresh to N files after prioritizing --priority-path; "
            "incomplete coverage remains fail-closed"
        ),
    )
    index_parser.add_argument(
        "--priority-path",
        action="append",
        default=[],
        help="Prioritize a source file or directory (repeatable)",
    )
    index_parser.add_argument(
        "--checkpoint",
        help=(
            "Persist a resumable index queue below the analysis storage root; "
            "reuse the same path and --snapshot-id to continue"
        ),
    )
    index_parser.add_argument(
        "--snapshot-id",
        help="Immutable source snapshot identity required with --checkpoint",
    )
    index_parser.add_argument(
        "--storage-root",
        help="Store the read-only index and parser cache outside the target repository",
    )
    symbol_parser = subparsers.add_parser("symbols", help="Find indexed symbols")
    symbol_parser.add_argument("query")
    symbol_parser.add_argument(
        "--storage-root",
        help="Store the read-only index and parser cache outside the target repository",
    )
    impact_parser = subparsers.add_parser("impact", help="Show indexed impact for a symbol")
    impact_parser.add_argument("symbol")
    impact_parser.add_argument(
        "--storage-root",
        help="Store the read-only index and parser cache outside the target repository",
    )
    understand_parser = subparsers.add_parser("understand", help="Build a task relationship and evidence artifact")
    understand_parser.add_argument("task", nargs="+")
    understand_parser.add_argument("--query", help="Indexed symbol or endpoint anchor")
    understand_parser.add_argument("--output", help="Write artifact JSON to this path")
    understand_parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a bounded status summary instead of the full artifact",
    )
    understand_parser.add_argument(
        "--audit",
        action="store_true",
        help="Audit the generated Understanding Artifact and include blockers",
    )
    understand_parser.add_argument(
        "--strict-audit",
        action="store_true",
        help="Run the current-source evidence audit and exit non-zero when it fails",
    )
    understand_parser.add_argument(
        "--explore",
        action="store_true",
        help=(
            "Run one bounded Exploration Controller continuation after building "
            "the artifact (requires --output)"
        ),
    )
    understand_parser.add_argument(
        "--max-probes",
        type=int,
        default=4,
        help="Maximum controller probes for --explore (1-4)",
    )
    understand_parser.add_argument(
        "--storage-root",
        help=(
            "Store the read-only understanding index and cache outside the target "
            "repository (required for non-writable repositories)"
        ),
    )
    explore_parser = subparsers.add_parser(
        "explore",
        help="Run bounded deterministic read-only probes from an Understanding Artifact",
    )
    explore_parser.add_argument("artifact", help="Understanding Artifact JSON path")
    explore_parser.add_argument("--output", help="Write the updated artifact JSON")
    explore_parser.add_argument(
        "--max-probes", type=int, default=4,
        help="Maximum number of controller probes to execute (1-4)",
    )
    explore_parser.add_argument(
        "--storage-root",
        help="Store the read-only index and parser cache outside the target repository",
    )
    artifact_audit_parser = subparsers.add_parser(
        "audit-understanding", help="Audit an Understanding Artifact JSON file"
    )
    artifact_audit_parser.add_argument("path")
    artifact_audit_parser.add_argument(
        "--strict-evidence-metadata",
        action="store_true",
        help="Require indexed provenance plus bound exploration evidence and manifest",
    )

    classify_parser = subparsers.add_parser(
        "classify",
        aliases=["analyze"],
        help="Preview deterministic task routing and investigation duties",
    )
    classify_parser.add_argument("prompt", nargs="+")

    benchmark_parser = subparsers.add_parser("benchmark", help="Run isolated benchmark cases")
    benchmark_parser.add_argument("manifest")
    benchmark_parser.add_argument("--output")
    benchmark_parser.add_argument("--validate", action="store_true", help="Validate manifest without running cases")
    benchmark_parser.add_argument(
        "--yes", action="store_true", help="Approve the displayed commands without prompting"
    )
    benchmark_parser.add_argument(
        "--allow-runner-credentials",
        action="store_true",
        help="Let an external runner inherit model and cloud credential variables",
    )
    adapter_parser = subparsers.add_parser(
        "benchmark-adapter",
        help="Run Codex or Claude Code and emit the external benchmark protocol",
    )
    adapter_parser.add_argument("system", choices=["codex", "claude-code"])
    adapter_parser.add_argument("--workspace", required=True)
    adapter_parser.add_argument("--prompt", required=True)
    adapter_parser.add_argument("--result", required=True)
    adapter_parser.add_argument("--model", required=True)
    adapter_parser.add_argument("--executable")
    adapter_parser.add_argument("--transcript")
    adapter_parser.add_argument("--timeout-seconds", type=int, default=1800)
    adapter_parser.add_argument(
        "--permission-mode",
        choices=["acceptEdits", "auto", "default", "dontAsk", "plan"],
        default="acceptEdits",
        help="Claude Code permission mode; ignored for Codex",
    )
    adapter_doctor_parser = subparsers.add_parser(
        "benchmark-adapter-doctor",
        help="Check a Codex or Claude Code benchmark adapter without invoking a model",
    )
    adapter_doctor_parser.add_argument("system", choices=["codex", "claude-code"])
    adapter_doctor_parser.add_argument("--executable")
    understanding_adapter_parser = subparsers.add_parser(
        "benchmark-understanding-adapter",
        help="Run Codex or Claude Code read-only and capture an auditable Understanding Artifact",
    )
    understanding_adapter_parser.add_argument(
        "system", choices=["codex", "claude-code"]
    )
    understanding_adapter_parser.add_argument("--workspace", required=True)
    understanding_adapter_parser.add_argument("--task", required=True)
    understanding_adapter_parser.add_argument("--query", default="")
    understanding_adapter_parser.add_argument("--result", required=True)
    understanding_adapter_parser.add_argument("--model", required=True)
    understanding_adapter_parser.add_argument("--executable")
    understanding_adapter_parser.add_argument("--transcript")
    understanding_adapter_parser.add_argument(
        "--timeout-seconds", type=int, default=1800
    )
    acceptance_parser = subparsers.add_parser(
        "benchmark-acceptance",
        help="Record delayed human acceptance or defects in a benchmark result",
    )
    acceptance_parser.add_argument("report")
    acceptance_parser.add_argument("--case", required=True)
    acceptance_parser.add_argument("--trial", required=True, type=int)
    acceptance_parser.add_argument("--scenario-id")
    acceptance_parser.add_argument("--result", choices=["passed", "failed"])
    acceptance_parser.add_argument("--note", default="")
    acceptance_parser.add_argument("--defect")
    acceptance_parser.add_argument(
        "--reviewed-by",
        default="",
        help="Identity of the person who performed the delayed acceptance check",
    )
    acceptance_parser.add_argument(
        "--evidence-ref",
        default="",
        help="Test run, screenshot, ticket, log, or acceptance record reference",
    )
    acceptance_parser.add_argument(
        "--source", choices=["manual", "frontend", "api", "integration", "production"], default="manual"
    )
    acceptance_parser.add_argument(
        "--severity", choices=["low", "medium", "high", "critical"], default="medium"
    )
    observation_parser = subparsers.add_parser(
        "benchmark-observe-completion",
        help="Record a fixed-window post-completion observation for a benchmark scenario",
    )
    observation_parser.add_argument("report")
    observation_parser.add_argument("--case", required=True)
    observation_parser.add_argument("--trial", required=True, type=int)
    observation_parser.add_argument("--scenario-id", required=True)
    observation_parser.add_argument("--reviewed-by", required=True)
    observation_parser.add_argument("--evidence-ref", required=True)
    observation_parser.add_argument(
        "--source", choices=["manual", "frontend", "api", "integration", "production"], default="manual"
    )
    comparison_parser = subparsers.add_parser(
        "benchmark-compare",
        help="Compare compatible benchmark reports without mixing tracks or suites",
    )
    comparison_parser.add_argument("reports", nargs="+")
    comparison_parser.add_argument(
        "--release", action="store_true", help="Require release-gated reports with at least 20 cases"
    )
    understanding_benchmark_parser = subparsers.add_parser(
        "benchmark-understanding",
        help="Score task understanding against manually verified ground truth",
    )
    understanding_benchmark_parser.add_argument("manifest")
    understanding_benchmark_parser.add_argument("--output")
    understanding_benchmark_parser.add_argument("--validate", action="store_true", help="Validate manifest without running cases")
    understanding_benchmark_parser.add_argument(
        "--yes", action="store_true", help="Approve temporary Git worktree creation"
    )
    understanding_benchmark_parser.add_argument(
        "--allow-runner-credentials",
        action="store_true",
        help="Let an external Understanding runner inherit model credential variables",
    )
    understanding_comparison_parser = subparsers.add_parser(
        "benchmark-understanding-compare",
        help="Compare compatible understanding benchmark reports",
    )
    understanding_comparison_parser.add_argument("reports", nargs="+")
    understanding_comparison_parser.add_argument(
        "--release", action="store_true", help="Require release-gated reports with at least 20 cases"
    )
    corpus_parser = subparsers.add_parser(
        "benchmark-corpus",
        help="Create, audit, and export evidence-backed benchmark corpora",
    )
    corpus_actions = corpus_parser.add_subparsers(dest="corpus_action", required=True)
    corpus_init = corpus_actions.add_parser("init", help="Create a corpus template")
    corpus_init.add_argument("kind", choices=["understanding", "coding"])
    corpus_init.add_argument("path")
    corpus_case = corpus_actions.add_parser(
        "init-case", help="Create one editable case file"
    )
    corpus_case.add_argument("kind", choices=["understanding", "coding"])
    corpus_case.add_argument("path")
    corpus_case.add_argument(
        "--repository",
        help="Repository path to record in the case skeleton",
    )
    corpus_case.add_argument(
        "--base-ref",
        help="Full 40-character commit SHA to record (never inferred)",
    )
    corpus_case.add_argument("--name", help="Case name")
    corpus_batch = corpus_actions.add_parser(
        "init-batch", help="Create multiple independent, unverified case skeletons from a plan"
    )
    corpus_batch.add_argument("kind", choices=["understanding", "coding"])
    corpus_batch.add_argument("plan", help="JSON plan containing a non-empty cases array")
    corpus_batch.add_argument("output_directory", help="Directory for generated case JSON files")
    corpus_capture_batch = corpus_actions.add_parser(
        "capture-batch", help="Capture multiple clean repositories into unverified cases"
    )
    corpus_capture_batch.add_argument("kind", choices=["understanding", "coding"])
    corpus_capture_batch.add_argument("plan", help="JSON plan containing repository-backed cases")
    corpus_capture_batch.add_argument("output_directory", help="Directory for captured case JSON files")
    corpus_prepare_repository_plan = corpus_actions.add_parser(
        "prepare-repository-plan",
        help="Resolve fetched benchmark PR refs into a capture plan",
    )
    corpus_prepare_repository_plan.add_argument("plan", help="Repository task candidate plan JSON")
    corpus_prepare_repository_plan.add_argument("repository_root", help="Root containing fetched repositories")
    corpus_prepare_repository_plan.add_argument("output", help="New capture plan JSON")
    corpus_prepare_repository_plan.add_argument(
        "--replace", action="store_true", help="Atomically refresh an existing preflight plan"
    )
    corpus_retarget_plan = corpus_actions.add_parser(
        "retarget-plan",
        help="Validate full repository copies and write a retargeted capture plan",
    )
    corpus_retarget_plan.add_argument("plan", help="Existing capture plan JSON")
    corpus_retarget_plan.add_argument("output", help="New retargeted capture plan JSON")
    corpus_retarget_plan.add_argument(
        "--from-root", required=True, help="Current root containing repositories in the plan"
    )
    corpus_retarget_plan.add_argument(
        "--to-root", required=True, help="Prepared full-clone root with the same relative layout"
    )
    corpus_inspect = corpus_actions.add_parser(
        "inspect-case",
        help="Build a read-only Git review packet for one captured case",
    )
    corpus_inspect.add_argument("kind", choices=["understanding", "coding"])
    corpus_inspect.add_argument("path", help="Captured case JSON path")
    corpus_inspect.add_argument(
        "--output",
        help="Write the packet JSON to a new file outside the source repository",
    )
    corpus_inspect.add_argument(
        "--max-index-files",
        type=int,
        help=(
            "Bound static indexing to this many files after prioritizing changed "
            "task files; incomplete coverage remains fail-closed"
        ),
    )
    corpus_inspect.add_argument(
        "--index-checkpoint-directory",
        help=(
            "External directory for resumable static-index checkpoints and SQLite; "
            "reusing it continues the same pinned baseline"
        ),
    )
    corpus_inspect.add_argument(
        "--temporary-directory",
        help="External directory for disposable pinned baselines (for example on a disk with more free space)",
    )
    corpus_draft = corpus_actions.add_parser(
        "draft-ground-truth",
        help="Create an explicitly unverified ground-truth draft from an inspect packet",
    )
    corpus_draft.add_argument("kind", choices=["understanding"])
    corpus_draft.add_argument("packet", help="Read-only inspect-case packet JSON")
    corpus_draft.add_argument("output", help="New ground-truth draft JSON outside the repository")
    corpus_draft_batch = corpus_actions.add_parser(
        "draft-ground-truth-batch",
        help="Create explicitly unverified ground-truth drafts for audited packets",
    )
    corpus_draft_batch.add_argument("kind", choices=["understanding"])
    corpus_draft_batch.add_argument("packet_directory")
    corpus_draft_batch.add_argument("output_directory")
    corpus_draft_batch.add_argument(
        "--additional-packet-directory",
        action="append",
        default=[],
        help="Additional packet directory to merge (repeatable)",
    )
    corpus_inspect_batch = corpus_actions.add_parser(
        "inspect-batch",
        help="Build read-only Git review packets for a case directory",
    )
    corpus_inspect_batch.add_argument("kind", choices=["understanding", "coding"])
    corpus_inspect_batch.add_argument("case_directory")
    corpus_inspect_batch.add_argument("output_directory")
    corpus_inspect_batch.add_argument(
        "--max-index-files",
        type=int,
        help=(
            "Bound static indexing per case after prioritizing changed task files; "
            "incomplete coverage remains fail-closed"
        ),
    )
    corpus_inspect_batch.add_argument(
        "--index-checkpoint-directory",
        help=(
            "External root for per-case resumable static-index checkpoints and SQLite"
        ),
    )
    corpus_inspect_batch.add_argument(
        "--temporary-directory",
        help="External directory for disposable pinned baselines, shared by the batch",
    )
    corpus_inspect_batch.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume an existing packet directory; reuse only strictly audited "
            "packets matching the current cases"
        ),
    )
    corpus_inspect_batch.add_argument(
        "--durable",
        action="store_true",
        help=(
            "Write each completed packet immediately so an interrupted initial pass "
            "can continue later with --resume; may leave a partial output directory"
        ),
    )
    review_plan_init = corpus_actions.add_parser(
        "init-review-plan",
        help="Create an incomplete independent-review plan for captured cases",
    )
    review_plan_init.add_argument("kind", choices=["understanding", "coding"])
    review_plan_init.add_argument("case_directory")
    review_plan_init.add_argument("path")
    review_plan_init.add_argument(
        "--additional-case-directory",
        action="append",
        default=[],
        help="Additional case directory to merge into the review plan (repeatable)",
    )
    review_plan_init.add_argument(
        "--ground-truth-directory",
        help="Understanding ground-truth directory referenced by the generated plan",
    )
    review_plan_init.add_argument(
        "--coding-evidence-directory",
        help="Coding evidence-manifest directory referenced by the generated plan",
    )
    review_plan_init.add_argument(
        "--review-packet-directory",
        help="Directory containing the audited packet for each case",
    )
    review_plan_init.add_argument(
        "--additional-review-packet-directory",
        action="append",
        default=[],
        help="Additional packet directory to search (repeatable)",
    )
    review_plan_init.add_argument(
        "--allow-incomplete-candidate",
        action="store_true",
        help="Allow coverage-incomplete static packets for candidate-only navigation",
    )
    review_plan_bind = corpus_actions.add_parser(
        "bind-review-plan",
        help="Copy an older review plan while binding every case to an audited packet",
    )
    review_plan_bind.add_argument("kind", choices=["understanding", "coding"])
    review_plan_bind.add_argument("path", help="Existing independent review plan JSON")
    review_plan_bind.add_argument("output", help="New packet-bound review plan JSON")
    review_plan_bind.add_argument(
        "--review-packet-directory",
        required=True,
        help="Directory containing one audited packet per case",
    )
    review_plan_bind.add_argument(
        "--additional-review-packet-directory",
        action="append",
        default=[],
        help="Additional packet directory to search (repeatable)",
    )
    review_plan_bind.add_argument(
        "--allow-incomplete-candidate",
        action="store_true",
        help="Allow coverage-incomplete static packets for candidate-only navigation",
    )
    review_evidence_init = corpus_actions.add_parser(
        "init-review-evidence",
        help="Create incomplete non-executable evidence JSON from a review plan",
    )
    review_evidence_init.add_argument("kind", choices=["understanding", "coding"])
    review_evidence_init.add_argument("path", help="Review plan JSON path")
    review_plan_audit = corpus_actions.add_parser(
        "audit-review-plan",
        help="Audit independent-review inputs without writing reviewed cases",
    )
    review_plan_audit.add_argument("kind", choices=["understanding", "coding"])
    review_plan_audit.add_argument("path")
    review_plan_audit.add_argument(
        "--complete", action="store_true", help="Fail unless every review entry is ready"
    )
    review_plan_audit.add_argument(
        "--allow-incomplete-candidate",
        action="store_true",
        help="Tolerate coverage-incomplete packets as candidate-only navigation",
    )
    review_progress = corpus_actions.add_parser(
        "review-progress",
        help="Show read-only per-case reviewer progress and next actions",
    )
    review_progress.add_argument("kind", choices=["understanding", "coding"])
    review_progress.add_argument("path", help="Independent review plan JSON path")
    review_progress.add_argument(
        "--case",
        dest="case_name",
        help="Show one exact case name instead of the full plan",
    )
    review_progress.add_argument(
        "--allow-incomplete-candidate",
        action="store_true",
        help="Tolerate coverage-incomplete packets as candidate-only navigation",
    )
    review_packet_audit = corpus_actions.add_parser(
        "audit-review-packet",
        help="Audit one persisted review packet without reading its repository",
    )
    review_packet_audit.add_argument("path", help="Review packet JSON path")
    review_packet_audit.add_argument(
        "--strict", action="store_true", help="Fail unless packet evidence is valid"
    )
    review_packet_batch_audit = corpus_actions.add_parser(
        "audit-review-batch",
        help="Audit every persisted review packet in a directory without mutation",
    )
    review_packet_batch_audit.add_argument("directory", help="Review packet directory")
    review_packet_batch_audit.add_argument(
        "--strict", action="store_true", help="Fail unless every packet is valid"
    )
    review_markdown = corpus_actions.add_parser(
        "export-review-markdown",
        help="Export an audited review packet as a read-only Markdown handoff",
    )
    review_markdown.add_argument("packet", help="Persisted review packet JSON path")
    review_markdown.add_argument("output", help="New Markdown output path")
    review_markdown.add_argument(
        "--allow-incomplete-candidate",
        action="store_true",
        help="Allow coverage-incomplete static packets for candidate-only navigation",
    )
    review_markdown_batch = corpus_actions.add_parser(
        "export-review-markdown-batch",
        help="Export an audited review-packet directory as Markdown atomically",
    )
    review_markdown_batch.add_argument("packet_directory", help="Review packet directory")
    review_markdown_batch.add_argument(
        "output_directory", help="New Markdown output directory"
    )
    review_markdown_batch.add_argument(
        "--allow-incomplete-candidate",
        action="store_true",
        help="Allow coverage-incomplete static packets for candidate-only navigation",
    )
    review_markdown_audit = corpus_actions.add_parser(
        "audit-review-markdown-bundle",
        help="Audit a previously exported Markdown reviewer handoff without mutation",
    )
    review_markdown_audit.add_argument("directory", help="Markdown handoff directory")
    review_markdown_audit.add_argument(
        "--strict", action="store_true", help="Fail unless all manifest and hash checks pass"
    )
    review_workspace = corpus_actions.add_parser(
        "export-review-workspace",
        help="Create an editable evidence-bound workspace for independent review",
    )
    review_workspace.add_argument("kind", choices=["understanding", "coding"])
    review_workspace.add_argument("path", help="Source independent review plan JSON path")
    review_workspace.add_argument(
        "output_directory", help="New reviewer workspace directory"
    )
    review_workspace.add_argument(
        "--blind",
        action="store_true",
        help=(
            "Do not copy candidate ground truth, baseline evidence, or coding "
            "fixtures into the reviewer workspace"
        ),
    )
    review_workspace.add_argument(
        "--allow-incomplete-candidate",
        action="store_true",
        help="Allow coverage-incomplete static packets for candidate-only navigation",
    )
    review_workspace_audit = corpus_actions.add_parser(
        "audit-review-workspace",
        help="Audit review-workspace bindings and reviewer completion without mutation",
    )
    review_workspace_audit.add_argument("directory", help="Reviewer workspace directory")
    review_workspace_audit.add_argument(
        "--complete", action="store_true", help="Fail unless every review entry is ready"
    )
    review_workspace_record = corpus_actions.add_parser(
        "record-review-metadata",
        help="Atomically record reviewer metadata for one editable review-workspace case",
    )
    review_workspace_record.add_argument("directory", help="Reviewer workspace directory")
    review_workspace_record.add_argument("case_name", help="Exact benchmark case name")
    review_workspace_record.add_argument("--reviewer", required=True)
    review_workspace_record.add_argument("--notes", required=True)
    review_workspace_record.add_argument(
        "--baseline-evidence",
        help=(
            "Candidate-only JSON manifest with a hash-bound pre-fix reproduction; "
            "relative paths resolve inside the review workspace"
        ),
    )
    review_workspace_record.add_argument(
        "--confirm-candidate-baseline",
        action="store_true",
        help="Confirm the issue, fix reference, and pre-fix reproduction for a candidate-backed case",
    )
    review_workspace_capture_baseline = corpus_actions.add_parser(
        "capture-review-baseline",
        help="Run a candidate case's pre-fix reproduction in an isolated pinned checkout",
    )
    review_workspace_capture_baseline.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_capture_baseline.add_argument(
        "case_name", help="Exact benchmark case name"
    )
    review_workspace_capture_baseline.add_argument(
        "--reviewer", required=True, help="Reviewer identity recorded in the manifest"
    )
    review_workspace_capture_baseline.add_argument(
        "--program", required=True, help="Executable to run; shell syntax is not accepted"
    )
    review_workspace_capture_baseline.add_argument(
        "--arg", action="append", default=[], help="Argument passed to the executable; repeatable"
    )
    review_workspace_capture_baseline.add_argument(
        "--expected-exit-code", type=int,
        help="Optional exit code expected for this reproduction"
    )
    review_workspace_capture_baseline.add_argument(
        "--expected-behavior", required=True,
        help="User-visible behavior expected after the fix"
    )
    review_workspace_capture_baseline.add_argument(
        "--observed-behavior", required=True,
        help="Behavior observed on the pinned pre-fix baseline"
    )
    review_workspace_capture_baseline.add_argument(
        "--issue-checked", action="store_true",
        help="Record that the reviewer checked the public issue (does not confirm the case)"
    )
    review_workspace_capture_baseline.add_argument(
        "--fix-checked", action="store_true",
        help="Record that the reviewer checked the fix reference (does not confirm the case)"
    )
    review_workspace_capture_baseline.add_argument(
        "--reproduced", action="store_true",
        help="Reviewer assertion that the captured run reproduces the reported failure"
    )
    review_workspace_capture_baseline.add_argument(
        "--timeout-seconds", type=int, default=300,
        help="Maximum baseline command duration (1-86400 seconds)"
    )
    review_workspace_capture_baseline_plan = corpus_actions.add_parser(
        "init-review-baseline-capture-plan",
        help="Create an unfilled per-case candidate baseline capture specification",
    )
    review_workspace_capture_baseline_plan.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_capture_baseline_plan.add_argument(
        "output", help="New JSON capture specification path"
    )
    review_workspace_capture_baseline_plan.add_argument(
        "--reviewer", default="", help="Optional reviewer identity copied into each blank entry"
    )
    review_workspace_capture_baseline_batch = corpus_actions.add_parser(
        "capture-review-baseline-batch",
        help="Capture several candidate baselines with an atomic resumable status ledger",
    )
    review_workspace_capture_baseline_batch.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_capture_baseline_batch.add_argument(
        "specification_file",
        help=(
            "JSON file containing an array of capture specifications, or an object "
            "with a 'captures' array"
        ),
    )
    review_workspace_capture_baseline_batch.add_argument(
        "--status",
        help="Status ledger path inside the reviewer workspace (default: baseline-capture-status.json)",
    )
    review_workspace_capture_baseline_batch.add_argument(
        "--resume", action="store_true", help="Resume the matching incomplete batch"
    )
    review_workspace_capture_baseline_batch.add_argument(
        "--fail-fast", action="store_true", help="Stop after the first failed case"
    )
    review_workspace_capture_baseline_audit = corpus_actions.add_parser(
        "audit-review-baseline-capture-plan",
        help="Audit a candidate baseline capture plan without executing commands",
    )
    review_workspace_capture_baseline_audit.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_capture_baseline_audit.add_argument(
        "specification_file", help="JSON capture plan generated by init-review-baseline-capture-plan"
    )
    review_workspace_capture_baseline_audit.add_argument(
        "--complete", action="store_true", help="Fail unless every capture entry is ready"
    )
    review_workspace_checklist = corpus_actions.add_parser(
        "record-review-checklist",
        help="Record one externally evidenced Understanding checklist duty",
    )
    review_workspace_checklist.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_checklist.add_argument(
        "case_name", help="Exact benchmark case name"
    )
    review_workspace_checklist.add_argument(
        "duty", help="Exact review checklist duty id"
    )
    review_workspace_checklist.add_argument(
        "--status",
        choices=["covered", "not_applicable"],
        required=True,
        help="Independent reviewer decision for this duty",
    )
    review_workspace_checklist.add_argument(
        "--evidence",
        action="append",
        required=True,
        help="External auditable evidence reference; repeat for multiple references",
    )
    review_workspace_checklist.add_argument(
        "--note",
        default="",
        help="Reviewer note; required when status is not_applicable",
    )
    review_workspace_task_analysis = corpus_actions.add_parser(
        "record-review-task-analysis",
        help="Record one externally evidenced Task Analyzer review duty",
    )
    review_workspace_task_analysis.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_task_analysis.add_argument(
        "case_name", help="Exact benchmark case name"
    )
    review_workspace_task_analysis.add_argument(
        "dimension", help="Exact Task Analyzer investigation dimension"
    )
    review_workspace_task_analysis.add_argument(
        "--status",
        choices=["covered", "not_applicable"],
        required=True,
        help="Independent reviewer decision for this dimension",
    )
    review_workspace_task_analysis.add_argument(
        "--evidence",
        action="append",
        required=True,
        help="External auditable evidence reference; repeat for multiple references",
    )
    review_workspace_task_analysis.add_argument(
        "--note",
        default="",
        help="Reviewer note; required when status is not_applicable",
    )
    review_workspace_coding_scenario = corpus_actions.add_parser(
        "record-review-coding-scenario",
        help="Record one independently authored Coding acceptance scenario",
    )
    review_workspace_coding_scenario.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_coding_scenario.add_argument(
        "case_name", help="Exact benchmark case name"
    )
    review_workspace_coding_scenario.add_argument(
        "scenario", nargs="+", help="User-visible behavior to verify"
    )
    review_workspace_coding_evaluation = corpus_actions.add_parser(
        "record-review-coding-evaluation",
        help="Hash-bind one reviewer-authored hidden Coding evaluator",
    )
    review_workspace_coding_evaluation.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_coding_evaluation.add_argument(
        "case_name", help="Exact benchmark case name"
    )
    review_workspace_coding_evaluation.add_argument("--name", required=True)
    review_workspace_coding_evaluation.add_argument(
        "--purpose", choices=["acceptance", "regression"], required=True
    )
    review_workspace_coding_evaluation.add_argument(
        "--fixture",
        required=True,
        help="Existing reviewer-authored fixture; relative paths resolve from the workspace",
    )
    review_workspace_coding_evaluation.add_argument("--program", required=True)
    review_workspace_coding_evaluation.add_argument(
        "--arg",
        action="append",
        default=[],
        help="Command argument before the automatically appended fixture; repeatable",
    )
    review_workspace_coding_evaluation.add_argument(
        "--timeout-seconds", type=int, default=300
    )
    review_workspace_coding_calibrate = corpus_actions.add_parser(
        "calibrate-review-coding-evaluator",
        help="Run one hidden Coding evaluator against the pinned pre-fix baseline",
    )
    review_workspace_coding_calibrate.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_coding_calibrate.add_argument(
        "case_name", help="Exact benchmark case name"
    )
    review_workspace_coding_calibrate.add_argument("--name", required=True)
    review_workspace_coding_finalize = corpus_actions.add_parser(
        "finalize-review-coding-evidence",
        help="Attest and finalize a complete hidden-evaluator manifest",
    )
    review_workspace_coding_finalize.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_coding_finalize.add_argument(
        "case_name", help="Exact benchmark case name"
    )
    review_workspace_coding_finalize.add_argument(
        "--attest-independent",
        action="store_true",
        help="Assert that an independent reviewer authored or checked both hidden evaluators",
    )
    review_workspace_coding_verify_fix = corpus_actions.add_parser(
        "verify-review-coding-evaluator-fix",
        help="Run one hidden Coding evaluator against the known correct fix commit",
    )
    review_workspace_coding_verify_fix.add_argument(
        "directory", help="Reviewer workspace directory"
    )
    review_workspace_coding_verify_fix.add_argument(
        "case_name", help="Exact benchmark case name"
    )
    review_workspace_coding_verify_fix.add_argument("--name", required=True)
    artifact_batch = corpus_actions.add_parser(
        "capture-understanding-artifacts",
        help="Capture native read-only artifacts for every understanding corpus case",
    )
    artifact_batch.add_argument("kind", choices=["understanding"])
    artifact_batch.add_argument("path", help="Audited understanding corpus JSON path")
    artifact_batch.add_argument("output_directory", help="New artifact output directory")
    artifact_batch.add_argument("--system", choices=["codex", "claude-code"], required=True)
    artifact_batch.add_argument("--model", required=True)
    artifact_batch.add_argument("--executable")
    artifact_batch.add_argument("--timeout-seconds", type=int, default=1800)
    artifact_batch.add_argument(
        "--release", action="store_true", help="Require a release-ready corpus before capture"
    )
    artifact_batch.add_argument(
        "--yes", action="store_true", help="Approve all native model calls"
    )
    artifact_batch.add_argument(
        "--resume", action="store_true", help="Resume a verified partial batch"
    )
    artifact_audit = corpus_actions.add_parser(
        "audit-understanding-artifacts",
        help="Audit a native understanding artifact batch without model calls",
    )
    artifact_audit.add_argument("kind", choices=["understanding"])
    artifact_audit.add_argument("path", help="Understanding corpus JSON path")
    artifact_audit.add_argument("artifact_directory")
    artifact_audit.add_argument("--system", choices=["codex", "claude-code"], required=True)
    artifact_audit.add_argument("--model", required=True)
    artifact_audit.add_argument(
        "--release", action="store_true", help="Require a release-ready corpus"
    )
    corpus_capture = corpus_actions.add_parser(
        "capture-case", help="Capture a clean repository SHA into an unverified case"
    )
    corpus_capture.add_argument("kind", choices=["understanding", "coding"])
    corpus_capture.add_argument("path")
    corpus_capture.add_argument("--repository", required=True)
    corpus_capture.add_argument("--name", required=True)
    corpus_capture.add_argument("--task", required=True, help="Task prompt or understanding question")
    corpus_capture.add_argument("--query", help="Understanding anchor query (defaults to --task)")
    corpus_capture.add_argument(
        "--base-ref",
        help="Full 40-character commit SHA; defaults to the current HEAD",
    )
    corpus_capture.add_argument(
        "--provenance-source",
        choices=["bug_report", "commit", "issue", "manual_reproduction", "pull_request"],
        default="manual_reproduction",
    )
    corpus_capture.add_argument("--provenance-reference", required=True)
    corpus_capture.add_argument("--prepared-by", default="case-author")
    corpus_capture.add_argument("--reviewer", default="")
    corpus_capture.add_argument(
        "--dimension",
        action="append",
        choices=[
            "api", "async_event", "cache", "config", "database", "execution_path", "exception",
            "frontend_backend", "cross_layer_path", "behavioral_readback",
            "implementation", "root_cause", "state_flow", "test_mapping",
        ],
        help="Relationship dimension represented by the case; repeat for multiple values",
    )
    corpus_review = corpus_actions.add_parser(
        "review-case", help="Record independent review metadata and external evidence"
    )
    corpus_review.add_argument("kind", choices=["understanding", "coding"])
    corpus_review.add_argument("path", help="Single authored case JSON path")
    corpus_review.add_argument("--reviewer", required=True)
    corpus_review.add_argument("--notes", required=True)
    corpus_review.add_argument(
        "--baseline-evidence",
        help="Candidate-only external JSON manifest with hash-bound pre-fix reproduction artifacts",
    )
    corpus_review.add_argument(
        "--confirm-candidate-baseline",
        action="store_true",
        help="Confirm a prepared PR baseline after independent issue/PR/reproduction review",
    )
    corpus_review.add_argument(
        "--ground-truth",
        help="JSON file containing raw or wrapped ground truth (required for understanding)",
    )
    corpus_review.add_argument(
        "--coding-evidence",
        help="Independent JSON manifest for existing hidden evaluators (required for coding)",
    )
    corpus_review_batch = corpus_actions.add_parser(
        "review-batch", help="Create independently reviewed case copies from a plan"
    )
    corpus_review_batch.add_argument("kind", choices=["understanding", "coding"])
    corpus_review_batch.add_argument(
        "plan", help="JSON plan containing case, reviewer, notes, and evidence paths"
    )
    corpus_review_batch.add_argument(
        "output_directory", help="Directory for reviewed case JSON files"
    )
    corpus_add = corpus_actions.add_parser(
        "add-case", help="Atomically append one authored case to a corpus"
    )
    corpus_add.add_argument("path", help="Corpus JSON path")
    corpus_add.add_argument("case", help="Single case JSON path")
    corpus_add_batch = corpus_actions.add_parser(
        "add-batch", help="Atomically append all JSON cases from one directory"
    )
    corpus_add_batch.add_argument("path", help="Corpus JSON path")
    corpus_add_batch.add_argument("case_directory", help="Directory of reviewed case JSON files")
    corpus_merge_reviewed = corpus_actions.add_parser(
        "merge-reviewed-batch",
        help="Atomically replace unreviewed cases or add reviewed cases",
    )
    corpus_merge_reviewed.add_argument("path", help="Corpus JSON path")
    corpus_merge_reviewed.add_argument(
        "case_directory", help="Directory of independently reviewed case JSON files"
    )
    corpus_audit = corpus_actions.add_parser("audit", help="Audit corpus evidence")
    corpus_audit.add_argument("path")
    corpus_audit.add_argument(
        "--release", action="store_true", help="Fail unless the 20+ case release gate is satisfied"
    )
    corpus_audit.add_argument(
        "--claim-ready",
        action="store_true",
        help="Fail unless release evidence and 20 observations per primary metric are ready",
    )
    corpus_export = corpus_actions.add_parser(
        "export", help="Export a validated runtime benchmark manifest"
    )
    corpus_export.add_argument("path")
    corpus_export.add_argument("--output", required=True)
    corpus_export.add_argument(
        "--comparison-track", choices=["harness", "product"], required=True
    )
    corpus_export.add_argument(
        "--system", choices=["myagent", "claude-code", "codex", "hermes"], required=True
    )
    corpus_export.add_argument("--model", required=True)
    corpus_export.add_argument(
        "--runner",
        choices=["myagent", "codex", "claude-code", "index", "import", "external"],
        required=True,
    )
    corpus_export.add_argument(
        "--runner-program",
        help="External Understanding bridge executable (runner=external)",
    )
    corpus_export.add_argument(
        "--runner-arg",
        action="append",
        default=[],
        help="Repeatable external runner argument; supports benchmark placeholders",
    )
    corpus_export.add_argument(
        "--runner-timeout-seconds", type=int, default=1800
    )
    corpus_export.add_argument(
        "--post-completion-observation-window-seconds", type=int, default=86400,
        help="Coding manifest observation window; defaults to 24 hours",
    )
    corpus_export.add_argument(
        "--artifact-directory",
        help="Directory containing one <case-name>.json artifact for runner=import",
    )
    corpus_export.add_argument("--critic", action="store_true")
    corpus_export.add_argument("--release", action="store_true")
    corpus_suite = corpus_actions.add_parser(
        "export-suite",
        help="Export a product-track coding suite for native MyAgent, Codex, and Claude Code",
    )
    corpus_suite.add_argument("kind", choices=["coding"])
    corpus_suite.add_argument("path", help="Coding corpus JSON path")
    corpus_suite.add_argument("output_directory", help="New directory for the three manifests")
    corpus_suite.add_argument(
        "--comparison-track", choices=["product"], required=True
    )
    corpus_suite.add_argument("--myagent-model", required=True)
    corpus_suite.add_argument("--codex-model", required=True)
    corpus_suite.add_argument("--claude-code-model", required=True)
    corpus_suite.add_argument("--critic", action="store_true")
    corpus_suite.add_argument(
        "--post-completion-observation-window-seconds", type=int, default=86400,
        help="Shared coding-suite observation window; defaults to 24 hours",
    )
    corpus_suite.add_argument("--release", action="store_true")
    understanding_suite = corpus_actions.add_parser(
        "export-understanding-suite",
        help="Export a product-track understanding suite with native Codex/Claude Code artifacts",
    )
    understanding_suite.add_argument("kind", choices=["understanding"])
    understanding_suite.add_argument("path", help="Understanding corpus JSON path")
    understanding_suite.add_argument("output_directory", help="New directory for the three manifests")
    understanding_suite.add_argument(
        "--comparison-track", choices=["product"], required=True
    )
    understanding_suite.add_argument("--myagent-model", required=True)
    understanding_suite.add_argument("--codex-model", required=True)
    understanding_suite.add_argument("--claude-code-model", required=True)
    understanding_suite.add_argument("--codex-artifacts", required=True)
    understanding_suite.add_argument("--claude-code-artifacts", required=True)
    understanding_suite.add_argument("--critic", action="store_true")
    understanding_suite.add_argument("--release", action="store_true")
    understanding_harness_suite = corpus_actions.add_parser(
        "export-understanding-harness-suite",
        help="Export a shared-model MyAgent/Hermes understanding harness suite",
    )
    understanding_harness_suite.add_argument("kind", choices=["understanding"])
    understanding_harness_suite.add_argument("path", help="Understanding corpus JSON path")
    understanding_harness_suite.add_argument("output_directory", help="New directory for the two manifests")
    understanding_harness_suite.add_argument("--model", required=True)
    understanding_harness_suite.add_argument("--hermes-program", required=True)
    understanding_harness_suite.add_argument(
        "--hermes-arg", action="append", default=[],
        help="Repeatable Hermes bridge argument; supports benchmark placeholders",
    )
    understanding_harness_suite.add_argument("--runner-timeout-seconds", type=int, default=1800)
    understanding_harness_suite.add_argument("--critic", action="store_true")
    understanding_harness_suite.add_argument("--release", action="store_true")
    suite_audit = corpus_actions.add_parser(
        "audit-suite",
        help="Validate a generated Product or Understanding Harness suite without running models",
    )
    suite_audit.add_argument("kind", choices=["coding", "understanding"])
    suite_audit.add_argument("directory")
    suite_audit.add_argument("--release", action="store_true")
    suite_status = corpus_actions.add_parser(
        "status-suite",
        help="Audit a suite run status against its reports and comparison",
    )
    suite_status.add_argument("kind", choices=["coding", "understanding"])
    suite_status.add_argument("output_directory")
    suite_status.add_argument(
        "--complete", action="store_true", help="Fail unless the suite run is complete"
    )
    suite_run = corpus_actions.add_parser(
        "run-suite",
        help="Audit and run a generated coding suite, then write its comparison",
    )
    suite_run.add_argument("kind", choices=["coding"])
    suite_run.add_argument("directory", help="Generated coding suite directory")
    suite_run.add_argument("output_directory", help="Directory for reports and comparison")
    suite_run.add_argument("--release", action="store_true")
    suite_run.add_argument("--yes", action="store_true", help="Approve all runner/evaluator commands")
    suite_run.add_argument(
        "--resume", action="store_true", help="Resume a verified incomplete suite run"
    )
    suite_run.add_argument(
        "--allow-runner-credentials",
        action="store_true",
        help="Let external runners inherit model and cloud credential variables",
    )
    understanding_run = corpus_actions.add_parser(
        "run-understanding-suite",
        help="Audit and run a generated Product or Harness understanding suite, then write its comparison",
    )
    understanding_run.add_argument("kind", choices=["understanding"])
    understanding_run.add_argument("directory", help="Generated understanding suite directory")
    understanding_run.add_argument("output_directory", help="Directory for reports and comparison")
    understanding_run.add_argument("--release", action="store_true")
    understanding_run.add_argument("--yes", action="store_true", help="Approve all benchmark commands")
    understanding_run.add_argument(
        "--resume", action="store_true", help="Resume a verified incomplete suite run"
    )
    understanding_run.add_argument(
        "--allow-runner-credentials",
        action="store_true",
        help="Let the external Hermes runner inherit model and cloud credential variables",
    )

    subparsers.add_parser("tasks", help="List recent tasks")
    subparsers.add_parser("diff", help="Show the current Git diff")
    return parser


def main(argv: list[str] | None = None) -> None:
    _configure_stdio()
    parser = build_parser()
    # Accept the project option in the conventional trailing position too:
    # ``myagent doctor --project C:\\repo`` is common in CMD sessions even
    # though argparse declares global options before the subcommand.
    args = parser.parse_args(_normalize_project_argument(argv))
    requested_root = Path(args.project).resolve()
    try:
        if args.command == "gateway":
            serve_gateway(
                GatewayConfig(
                    upstream_url=args.upstream_url,
                    api_key_env=args.api_key_env,
                    model=args.model,
                    host=args.listen,
                    port=args.port,
                    timeout_seconds=args.timeout_seconds,
                    allow_http=args.allow_http,
                )
            )
            return
        if args.command == "configure":
            fields = (
                args.provider,
                args.base_url,
                args.model,
                args.fast_model,
                args.bounded_model,
                args.deep_model,
                args.review_model,
                args.review_provider,
                args.review_base_url,
                args.review_api_key_env,
                args.api_key_env,
                args.ca_bundle,
                args.timeout_seconds,
            )
            if args.show:
                if any(value is not None for value in fields):
                    raise ConfigError("--show cannot be combined with configuration values")
                print(json.dumps(configuration_status(), ensure_ascii=False, indent=2))
                return
            if not any(value is not None for value in fields) and not sys.stdin.isatty():
                raise ConfigError(
                    "Interactive model setup requires a terminal. Pass --base-url, --model, "
                    "and the other desired values for non-interactive setup."
                )
            configure_user_model(
                provider=args.provider,
                base_url=args.base_url,
                model=args.model,
                fast_model=args.fast_model,
                bounded_model=args.bounded_model,
                deep_model=args.deep_model,
                review_model=args.review_model,
                review_provider=args.review_provider,
                review_base_url=args.review_base_url,
                review_api_key_env=args.review_api_key_env,
                api_key_env=args.api_key_env,
                ca_bundle=args.ca_bundle,
                timeout_seconds=args.timeout_seconds,
                interactive=not any(value is not None for value in fields),
                test_connection=not args.no_test,
            )
            return
        if args.command == "config":
            if args.config_action == "show":
                print(json.dumps(configuration_status(), ensure_ascii=False, indent=2))
                return
            fields = (
                args.provider,
                args.base_url,
                args.model,
                args.fast_model,
                args.bounded_model,
                args.deep_model,
                args.review_model,
                args.review_provider,
                args.review_base_url,
                args.review_api_key_env,
                args.api_key_env,
                args.ca_bundle,
                args.timeout_seconds,
            )
            if not any(value is not None for value in fields):
                raise ConfigError(
                    "'myagent config set' requires at least one setting; use "
                    "'myagent config show' to inspect the current configuration."
                )
            configure_user_model(
                provider=args.provider,
                base_url=args.base_url,
                model=args.model,
                fast_model=args.fast_model,
                bounded_model=args.bounded_model,
                deep_model=args.deep_model,
                review_model=args.review_model,
                review_provider=args.review_provider,
                review_base_url=args.review_base_url,
                review_api_key_env=args.review_api_key_env,
                api_key_env=args.api_key_env,
                ca_bundle=args.ca_bundle,
                timeout_seconds=args.timeout_seconds,
                interactive=False,
                test_connection=not args.no_test,
            )
            return
        if args.command == "benchmark-adapter":
            result = run_benchmark_adapter(
                args.system,
                workspace=args.workspace,
                prompt=args.prompt,
                result_path=args.result,
                model=args.model,
                executable=args.executable,
                transcript_path=args.transcript,
                timeout_seconds=args.timeout_seconds,
                permission_mode=args.permission_mode,
            )
            print(
                json.dumps(
                    {
                        "result": str(Path(args.result).resolve()),
                        "system": result["system"],
                        "model": result["model"],
                        "state": result["state"],
                        "repair_cycles": result["repair_cycles"],
                        "model_calls": result["model_calls"],
                        "prompt_tokens": result["prompt_tokens"],
                        "completion_tokens": result["completion_tokens"],
                        "adapter_evidence": result["adapter_evidence"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.command == "benchmark-adapter-doctor":
            # Exclude only a real project worktree.  Excluding the requested
            # directory itself would hide globally installed CLIs when the
            # user runs the doctor from a home directory such as C:\\Users\\...
            adapter_excluded_root = find_git_root(requested_root)
            print(
                json.dumps(
                    benchmark_adapter_status(
                        args.system,
                        executable=args.executable,
                        excluded_root=adapter_excluded_root,
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.command == "benchmark-understanding-adapter":
            result = run_understanding_benchmark_adapter(
                args.system,
                workspace=args.workspace,
                task=args.task,
                query=args.query,
                result_path=args.result,
                model=args.model,
                executable=args.executable,
                transcript_path=args.transcript,
                timeout_seconds=args.timeout_seconds,
            )
            print(
                json.dumps(
                    {
                        "result": str(Path(args.result).resolve()),
                        "system": result["system"],
                        "model": result["model"],
                        "base_ref": result["base_ref"],
                        "adapter_evidence": result["adapter_evidence"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.command == "benchmark-corpus":
            # Suite execution resolves the requested project root before the
            # early benchmark dispatch. The general project-command setup
            # below runs after this branch, so product Understanding runs
            # must not rely on a later local ``root`` assignment.
            root = find_git_root(requested_root) or requested_root
            if args.corpus_action == "init":
                output = write_corpus_template(args.kind, args.path)
                print(json.dumps({"created": str(output)}, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "init-case":
                output = write_case_template(
                    args.kind,
                    args.path,
                    repository=args.repository,
                    base_ref=args.base_ref,
                    name=args.name,
                )
                print(json.dumps({"created": str(output)}, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "init-batch":
                outputs = write_case_batch(args.kind, args.plan, args.output_directory)
                print(
                    json.dumps(
                        {
                            "created": [str(path) for path in outputs],
                            "verified": False,
                            "count": len(outputs),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "capture-batch":
                outputs = capture_case_batch(args.kind, args.plan, args.output_directory)
                print(
                    json.dumps(
                        {
                            "created": [str(path) for path in outputs],
                            "verified": False,
                            "count": len(outputs),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "prepare-repository-plan":
                result = prepare_repository_task_capture_plan(
                    args.plan, args.repository_root, args.output, replace=args.replace
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "retarget-plan":
                result = retarget_capture_plan(
                    args.plan,
                    args.output,
                    from_root=args.from_root,
                    to_root=args.to_root,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "inspect-case":
                if args.output:
                    output = write_review_packet(
                        args.kind,
                        args.path,
                        args.output,
                        max_index_files=args.max_index_files,
                        index_checkpoint_directory=args.index_checkpoint_directory,
                        temporary_directory=args.temporary_directory,
                    )
                    print(
                        json.dumps(
                            {
                                "created": str(output),
                                "read_only": True,
                                "ground_truth_written": False,
                            },
                            ensure_ascii=False,
                            indent=2,
                        )
                    )
                else:
                    packet = inspect_corpus_case(
                        args.kind,
                        args.path,
                        max_index_files=args.max_index_files,
                        index_checkpoint_directory=args.index_checkpoint_directory,
                        temporary_directory=args.temporary_directory,
                    )
                    print(json.dumps(packet, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "draft-ground-truth":
                output = write_static_ground_truth_draft(
                    args.kind, args.packet, args.output
                )
                print(
                    json.dumps(
                        {
                            "created": str(output),
                            "status": "static_candidate_only",
                            "human_verified": False,
                            "release_ready": False,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "draft-ground-truth-batch":
                created_paths = write_static_ground_truth_draft_batch(
                    args.kind,
                    args.packet_directory,
                    args.output_directory,
                    additional_packet_directories=args.additional_packet_directory,
                )
                created = [str(path) for path in created_paths]
                print(json.dumps({
                    "created": created,
                    "status": "static_candidate_only",
                    "human_verified": False,
                    "release_ready": False,
                    "count": len(created),
                }, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "inspect-batch":
                outputs = inspect_corpus_case_batch(
                    args.kind,
                    args.case_directory,
                    args.output_directory,
                    max_index_files=args.max_index_files,
                    index_checkpoint_directory=args.index_checkpoint_directory,
                    temporary_directory=args.temporary_directory,
                    resume=args.resume,
                    durable=args.durable,
                )
                print(
                    json.dumps(
                        {
                            "created": [str(path) for path in outputs],
                            "read_only": True,
                            "count": len(outputs),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "init-review-plan":
                output = write_review_plan_template(
                    args.kind,
                    args.case_directory,
                    args.path,
                    additional_case_directories=args.additional_case_directory,
                    ground_truth_directory=args.ground_truth_directory,
                    coding_evidence_directory=args.coding_evidence_directory,
                    review_packet_directory=args.review_packet_directory,
                    additional_review_packet_directories=args.additional_review_packet_directory,
                    allow_incomplete_candidate=args.allow_incomplete_candidate,
                )
                print(
                    json.dumps(
                        {"created": str(output), "status": "incomplete", "verified": False},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "bind-review-plan":
                output = bind_review_plan_packets(
                    args.kind,
                    args.path,
                    args.output,
                    review_packet_directory=args.review_packet_directory,
                    additional_review_packet_directories=args.additional_review_packet_directory,
                    allow_incomplete_candidate=args.allow_incomplete_candidate,
                )
                print(
                    json.dumps(
                        {
                            "created": str(output),
                            "status": "incomplete",
                            "verified": False,
                            "ground_truth_created": False,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "init-review-evidence":
                outputs = write_review_evidence_templates(args.kind, args.path)
                print(
                    json.dumps(
                        {
                            "created": [str(path) for path in outputs],
                            "status": "incomplete",
                            "verified": False,
                            "count": len(outputs),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "audit-review-plan":
                result = audit_review_plan(
                    args.kind,
                    args.path,
                    require_complete=args.complete,
                    allow_incomplete_candidate=args.allow_incomplete_candidate,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "review-progress":
                result = review_plan_progress(
                    args.kind,
                    args.path,
                    case_name=args.case_name,
                    allow_incomplete_candidate=args.allow_incomplete_candidate,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "audit-review-packet":
                result = audit_review_packet(args.path, require_valid=args.strict)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "audit-review-batch":
                result = audit_review_packet_batch(args.directory, require_valid=args.strict)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "export-review-markdown":
                output = write_review_packet_markdown(
                    args.packet,
                    args.output,
                    allow_incomplete_candidate=args.allow_incomplete_candidate,
                )
                print(
                    json.dumps(
                        {
                            "created": str(output),
                            "read_only": True,
                            "ground_truth_written": False,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "export-review-markdown-batch":
                outputs = write_review_packet_markdown_batch(
                    args.packet_directory,
                    args.output_directory,
                    allow_incomplete_candidate=args.allow_incomplete_candidate,
                )
                print(
                    json.dumps(
                        {
                            "created": [str(path) for path in outputs],
                            "manifest": str(
                                Path(args.output_directory).resolve() / "review-manifest.json"
                            ),
                            "read_only": True,
                            "ground_truth_written": False,
                            "count": len(outputs),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "audit-review-markdown-bundle":
                result = audit_review_markdown_bundle(
                    args.directory, require_valid=args.strict
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "export-review-workspace":
                result = write_review_workspace(
                    args.kind,
                    args.path,
                    args.output_directory,
                    blind=args.blind,
                    allow_incomplete_candidate=args.allow_incomplete_candidate,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "audit-review-workspace":
                result = audit_review_workspace(
                    args.directory, require_complete=args.complete
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "record-review-metadata":
                result = record_review_workspace_metadata(
                    args.directory,
                    case_name=args.case_name,
                    reviewer=args.reviewer,
                    notes=args.notes,
                    baseline_evidence=args.baseline_evidence,
                    confirm_candidate_baseline=args.confirm_candidate_baseline,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "capture-review-baseline":
                result = capture_review_workspace_candidate_baseline(
                    args.directory,
                    case_name=args.case_name,
                    reviewer=args.reviewer,
                    program=args.program,
                    arguments=args.arg,
                    expected_exit_code=args.expected_exit_code,
                    expected_behavior=args.expected_behavior,
                    observed_behavior=args.observed_behavior,
                    issue_checked=args.issue_checked,
                    fix_checked=args.fix_checked,
                    reproduced=args.reproduced,
                    timeout_seconds=args.timeout_seconds,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "init-review-baseline-capture-plan":
                output = write_review_workspace_candidate_baseline_capture_plan(
                    args.directory,
                    args.output,
                    reviewer=args.reviewer,
                )
                print(json.dumps({"output": str(output)}, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "capture-review-baseline-batch":
                specification_path = Path(args.specification_file).resolve()
                try:
                    specification_payload = json.loads(
                        specification_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError) as exc:
                    raise ConfigError(
                        f"Cannot load baseline capture specification {specification_path}: {exc}"
                    ) from exc
                if isinstance(specification_payload, dict):
                    specifications = specification_payload
                    capture_entries = specification_payload.get("captures")
                else:
                    specifications = specification_payload
                    capture_entries = specification_payload
                if not isinstance(capture_entries, list):
                    raise ConfigError(
                        "Baseline capture specification must be a JSON array or an object with a captures array"
                    )
                result = capture_review_workspace_candidate_baseline_batch(
                    args.directory,
                    specifications,
                    status_path=args.status,
                    resume=args.resume,
                    fail_fast=args.fail_fast,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "audit-review-baseline-capture-plan":
                result = audit_review_workspace_candidate_baseline_capture_plan(
                    args.directory,
                    args.specification_file,
                    require_complete=args.complete,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "record-review-checklist":
                result = record_review_workspace_checklist(
                    args.directory,
                    case_name=args.case_name,
                    duty=args.duty,
                    status=args.status,
                    evidence=args.evidence,
                    note=args.note,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "record-review-task-analysis":
                result = record_review_workspace_task_analysis(
                    args.directory,
                    case_name=args.case_name,
                    dimension=args.dimension,
                    status=args.status,
                    evidence=args.evidence,
                    note=args.note,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "record-review-coding-scenario":
                result = record_review_workspace_coding_scenario(
                    args.directory,
                    case_name=args.case_name,
                    scenario=" ".join(args.scenario),
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "record-review-coding-evaluation":
                result = record_review_workspace_coding_evaluation(
                    args.directory,
                    case_name=args.case_name,
                    name=args.name,
                    purpose=args.purpose,
                    fixture=args.fixture,
                    program=args.program,
                    arguments=args.arg,
                    timeout_seconds=args.timeout_seconds,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "calibrate-review-coding-evaluator":
                result = calibrate_review_workspace_coding_evaluator(
                    args.directory,
                    case_name=args.case_name,
                    evaluation_name=args.name,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "verify-review-coding-evaluator-fix":
                result = verify_review_workspace_coding_evaluator_fix(
                    args.directory,
                    case_name=args.case_name,
                    evaluation_name=args.name,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "finalize-review-coding-evidence":
                result = finalize_review_workspace_coding_evidence(
                    args.directory,
                    case_name=args.case_name,
                    attest_independent=args.attest_independent,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "capture-understanding-artifacts":
                preview = load_understanding_capture_cases(
                    args.path, require_release_ready=args.release
                )
                print(
                    json.dumps(
                        {
                            "system": args.system,
                            "model": args.model,
                            "corpus": preview["corpus"],
                            "corpus_sha256": preview["corpus_sha256"],
                            "release_ready": preview["release_ready"],
                            "output_directory": str(Path(args.output_directory).resolve()),
                            "resume": args.resume,
                            "cases": preview["cases"],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                _approve_benchmark_execution(assume_yes=args.yes)
                result = capture_understanding_artifact_batch(
                    args.system,
                    corpus_path=args.path,
                    output_directory=args.output_directory,
                    model=args.model,
                    executable=args.executable,
                    timeout_seconds=args.timeout_seconds,
                    require_release_ready=args.release,
                    resume=args.resume,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "audit-understanding-artifacts":
                corpus = load_understanding_capture_cases(
                    args.path, require_release_ready=args.release
                )
                result = audit_understanding_artifact_batch(
                    args.artifact_directory,
                    expected_system=args.system,
                    expected_model=args.model,
                    expected_corpus_sha256=corpus["corpus_sha256"],
                    expected_cases=[item["name"] for item in corpus["cases"]],
                )
                result["corpus"] = corpus["corpus"]
                result["corpus_sha256"] = corpus["corpus_sha256"]
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "capture-case":
                output = capture_case_template(
                    args.kind,
                    args.path,
                    repository=args.repository,
                    name=args.name,
                    task=args.task,
                    query=args.query,
                    base_ref=args.base_ref,
                    provenance_source=args.provenance_source,
                    provenance_reference=args.provenance_reference,
                    prepared_by=args.prepared_by,
                    reviewer=args.reviewer,
                    dimensions=args.dimension,
                )
                print(json.dumps({"created": str(output), "verified": False}, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "review-case":
                result = review_corpus_case(
                    args.kind,
                    args.path,
                    reviewer=args.reviewer,
                    notes=args.notes,
                    ground_truth=args.ground_truth,
                    coding_evidence=args.coding_evidence,
                    baseline_evidence=args.baseline_evidence,
                    confirm_candidate_baseline=args.confirm_candidate_baseline,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "review-batch":
                outputs = review_case_batch(
                    args.kind, args.plan, args.output_directory
                )
                print(
                    json.dumps(
                        {
                            "created": [str(path) for path in outputs],
                            "verified_for_release": False,
                            "count": len(outputs),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "add-case":
                result = append_corpus_case(args.path, args.case)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "add-batch":
                result = append_corpus_case_batch(args.path, args.case_directory)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "merge-reviewed-batch":
                result = merge_reviewed_corpus_case_batch(
                    args.path, args.case_directory
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "audit":
                result = audit_benchmark_corpus(
                    args.path,
                    require_release_ready=args.release,
                    require_claim_ready=args.claim_ready,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "audit-suite":
                result = audit_benchmark_suite(
                    args.kind, args.directory, require_release_ready=args.release
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "status-suite":
                result = audit_benchmark_suite_run(
                    args.kind,
                    args.output_directory,
                    require_complete=args.complete,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "run-suite":
                suite_audit = audit_benchmark_suite(
                    args.kind, args.directory, require_release_ready=args.release
                )
                print(json.dumps(suite_audit, ensure_ascii=False, indent=2))
                _approve_benchmark_execution(assume_yes=args.yes)
                result = run_coding_benchmark_suite(
                    args.directory,
                    args.output_directory,
                    release_claim=args.release,
                    allow_external_credentials=args.allow_runner_credentials,
                    resume=args.resume,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "run-understanding-suite":
                suite_audit = audit_benchmark_suite(
                    args.kind, args.directory, require_release_ready=args.release
                )
                print(json.dumps(suite_audit, ensure_ascii=False, indent=2))
                suite_manifest = UnderstandingBenchmarkManifest.load(
                    Path(args.directory).resolve() / "myagent.json"
                )
                provider = None
                reviewer_provider = None
                require_distinct_reviewer = False
                completed_systems: set[str] = set()
                # The release manifest is authoritative for product-track
                # reviewer policy even when resuming after MyAgent already
                # completed.  Configuration is only needed when that report
                # still has to run.
                if (
                    getattr(suite_manifest, "comparison_track", "") == "product"
                    and bool(getattr(suite_manifest, "release_gate", False))
                ):
                    require_distinct_reviewer = True
                if args.resume:
                    run_status = audit_benchmark_suite_run(
                        args.kind, args.output_directory
                    )
                    completed_systems = set(run_status["completed_systems"])
                    stored_run_settings = run_status.get("run_settings", {})
                    if (
                        "myagent" in completed_systems
                        and isinstance(stored_run_settings, dict)
                        and isinstance(
                            stored_run_settings.get("require_distinct_reviewer"),
                            bool,
                        )
                    ):
                        # Preserve the exact policy bound to the interrupted
                        # suite without loading credentials for a completed
                        # MyAgent report.
                        require_distinct_reviewer = stored_run_settings[
                            "require_distinct_reviewer"
                        ]
                if "myagent" not in completed_systems:
                    benchmark_config = load_effective_config(
                        root, include_project_config=False
                    )
                    benchmark_config = _ensure_model_configuration(
                        root, benchmark_config, False
                    )
                    if benchmark_config.models.model != suite_manifest.model:
                        raise ConfigError(
                            "Understanding suite model metadata does not match the configured model: "
                            f"{suite_manifest.model!r} != {benchmark_config.models.model!r}"
                        )
                    provider, reviewer_provider = _understanding_benchmark_providers(
                        benchmark_config, suite_manifest
                    )
                    # Product-track Understanding suites must carry the same
                    # distinct-reviewer policy as the direct benchmark entry
                    # point. Harness suites deliberately keep the executor
                    # and critic on the same model for fair same-model runs.
                    if suite_manifest.comparison_track == "product":
                        require_distinct_reviewer = bool(
                            benchmark_config.review.require_distinct_model
                            or suite_manifest.release_gate
                        )
                _approve_benchmark_execution(assume_yes=args.yes)
                result = run_understanding_benchmark_suite(
                    args.directory,
                    args.output_directory,
                    provider=provider,
                    reviewer_provider=reviewer_provider,
                    require_distinct_reviewer=require_distinct_reviewer,
                    release_claim=args.release,
                    allow_external_credentials=args.allow_runner_credentials,
                    resume=args.resume,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
            if args.corpus_action == "export-suite":
                outputs = export_coding_benchmark_suite(
                    args.path,
                    args.output_directory,
                    comparison_track=args.comparison_track,
                    models={
                        "myagent": args.myagent_model,
                        "codex": args.codex_model,
                        "claude-code": args.claude_code_model,
                    },
                    release_gate=args.release,
                    critic=args.critic,
                    post_completion_observation_window_seconds=(
                        args.post_completion_observation_window_seconds
                    ),
                )
                print(
                    json.dumps(
                        {"outputs": {key: str(value) for key, value in outputs.items()}},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "export-understanding-suite":
                outputs = export_understanding_benchmark_suite(
                    args.path,
                    args.output_directory,
                    comparison_track=args.comparison_track,
                    models={
                        "myagent": args.myagent_model,
                        "codex": args.codex_model,
                        "claude-code": args.claude_code_model,
                    },
                    codex_artifacts=args.codex_artifacts,
                    claude_code_artifacts=args.claude_code_artifacts,
                    release_gate=args.release,
                    critic=args.critic,
                )
                print(
                    json.dumps(
                        {"outputs": {key: str(value) for key, value in outputs.items()}},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.corpus_action == "export-understanding-harness-suite":
                outputs = export_understanding_harness_suite(
                    args.path,
                    args.output_directory,
                    model=args.model,
                    hermes_program=args.hermes_program,
                    hermes_args=args.hermes_arg,
                    runner_timeout_seconds=args.runner_timeout_seconds,
                    release_gate=args.release,
                    critic=args.critic,
                )
                print(
                    json.dumps(
                        {"outputs": {key: str(value) for key, value in outputs.items()}},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            output = export_benchmark_corpus(
                args.path,
                args.output,
                comparison_track=args.comparison_track,
                system=args.system,
                model=args.model,
                runner_type=args.runner,
                release_gate=args.release,
                critic=args.critic,
                artifact_directory=args.artifact_directory,
                runner_program=args.runner_program,
                runner_args=args.runner_arg,
                runner_timeout_seconds=args.runner_timeout_seconds,
                post_completion_observation_window_seconds=(
                    args.post_completion_observation_window_seconds
                ),
            )
            print(
                json.dumps(
                    {
                        "output": str(output),
                        "release_gate": args.release,
                        "system": args.system,
                        "model": args.model,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.command == "audit-understanding":
            artifact_path = Path(args.path).resolve()
            try:
                artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigError(
                    f"Cannot load Understanding Artifact {artifact_path}: {exc}"
                ) from exc
            if not requested_root.is_dir():
                raise ConfigError(f"Project directory does not exist: {requested_root}")
            root = find_git_root(requested_root) or requested_root
            trust_status = project_trust_status(root)
            include_project = not trust_status["config_exists"] or trust_status["trusted"]
            config = load_effective_config(
                root, include_project_config=bool(include_project)
            )
            workspace = Workspace(root, config.protected_paths)
            result = audit_understanding_artifact(
                artifact,
                # ``audit-understanding --strict-evidence-metadata`` is the
                # file-based counterpart of ``understand --strict-audit``;
                # keep both entry points on the same pre-edit quality gate.
                require_bug_root_cause=bool(args.strict_evidence_metadata),
                require_critical_relationships=bool(args.strict_evidence_metadata),
                require_evidence_metadata=bool(args.strict_evidence_metadata),
                require_symptom=bool(args.strict_evidence_metadata),
                require_behavioral_readback=bool(args.strict_evidence_metadata),
                require_exploration_evidence=bool(args.strict_evidence_metadata),
                require_evidence_manifest=bool(args.strict_evidence_metadata),
                workspace=workspace,
                require_current_evidence=bool(args.strict_evidence_metadata),
                require_candidate_review=bool(args.strict_evidence_metadata),
            )
            evidence_blockers = [
                *validate_root_cause_evidence(artifact, workspace),
                *validate_not_applicable_evidence(
                    artifact,
                    workspace,
                    require_current_evidence=bool(args.strict_evidence_metadata),
                ),
            ]
            if evidence_blockers:
                result["passed"] = False
                result["blockers"] = list(
                    dict.fromkeys([*result.get("blockers", []), *evidence_blockers])
                )
            result["evidence_validation"] = {
                "workspace": str(root),
                "passed": not evidence_blockers,
                "blockers": list(dict.fromkeys(evidence_blockers)),
            }
            result["artifact"] = str(artifact_path)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if not result["passed"]:
                raise SystemExit(2)
            return
        if args.command != "init" and not requested_root.is_dir():
            raise ConfigError(f"Project directory does not exist: {requested_root}")
        root = find_git_root(requested_root) or requested_root
        if args.command == "readiness":
            result = build_readiness_report(
                root,
                understanding_corpus=args.understanding_corpus,
                coding_corpus=args.coding_corpus,
                repository_preflight=args.repository_preflight,
                understanding_review_plan=args.understanding_review_plan,
                understanding_candidate_drafts=args.understanding_candidate_drafts,
                understanding_review_workspace=args.understanding_review_workspace,
                coding_review_plan=args.coding_review_plan,
                coding_review_workspace=args.coding_review_workspace,
                understanding_comparison=args.understanding_comparison,
                coding_comparison=args.coding_comparison,
            )
            # Keep redirected reports valid UTF-8/ASCII on Windows consoles
            # whose stdout encoding is cp936; readiness is machine-readable.
            print(json.dumps(result, ensure_ascii=True, indent=2))
            return
        if args.command == "readiness-bundle":
            bundle_path = Path(args.path).resolve()
            try:
                bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigError(f"Cannot load readiness bundle {bundle_path}: {exc}") from exc
            if not isinstance(bundle, dict):
                raise ConfigError("Readiness bundle must contain a JSON object")
            allowed = {
                "understanding_corpus",
                "coding_corpus",
                "repository_preflight",
                "understanding_review_plan",
                "understanding_candidate_drafts",
                "understanding_review_workspace",
                "coding_review_plan",
                "coding_review_workspace",
                "understanding_comparison",
                "coding_comparison",
            }
            unknown = sorted(set(bundle) - allowed)
            if unknown:
                readiness_report_fields = {
                    "protocol",
                    "project_root",
                    "git_repository",
                    "implementation_ready",
                    "implementation_coverage",
                    "empirical_evidence_ready",
                    "superiority_claim_supported",
                    "requirements",
                    "evidence",
                    "blockers",
                    "next_actions",
                    "configuration",
                    "platform",
                    "adapters",
                    "comparisons",
                    "benchmark_actions",
                    "comparison_actions",
                }
                if set(unknown).issubset(readiness_report_fields):
                    raise ConfigError(
                        "The supplied file is a readiness report, not a readiness bundle. "
                        "Create a small JSON file containing evidence paths such as "
                        "understanding_corpus, repository_preflight, and review plans."
                    )
                raise ConfigError(
                    "Readiness bundle contains unsupported fields: " + ", ".join(unknown)
                )
            # Resolve relative evidence paths against the bundle itself so the
            # same audit is reproducible from any CMD working directory.
            bundle_root = bundle_path.parent
            resolved_bundle = dict(bundle)
            for key, value in tuple(resolved_bundle.items()):
                if isinstance(value, str) and value.strip():
                    candidate = Path(value)
                    if not candidate.is_absolute():
                        resolved_bundle[key] = str((bundle_root / candidate).resolve())
                elif isinstance(value, list):
                    resolved_bundle[key] = [
                        str((bundle_root / Path(item)).resolve())
                        if isinstance(item, str) and item.strip() and not Path(item).is_absolute()
                        else item
                        for item in value
                    ]
            result = build_readiness_report(root, **resolved_bundle)
            result["bundle"] = str(bundle_path)
            print(json.dumps(result, ensure_ascii=True, indent=2))
            return
        if args.command == "trust":
            if args.status:
                print(json.dumps(project_trust_status(root), ensure_ascii=False, indent=2))
                return
            if args.revoke:
                removed = revoke_project_trust(root)
                print("Project trust revoked." if removed else "Project was not trusted.")
                return
            _approve_project_config(root, assume_yes=args.yes)
            print(json.dumps(project_trust_status(root), ensure_ascii=False, indent=2))
            return
        if args.command == "ask":
            # A plain question must not pay the cost of opening the repository
            # index or SQLite task store. Coding requests continue through the
            # evidence-gated ``run``/``chat`` path.
            config = load_effective_config(root, include_project_config=False)
            config = _ensure_model_configuration(root, config, False)
            provider = (
                OpenAICompatibleProvider(config.models)
                if config.models.provider == "openai-compatible"
                else provider_for_config(config.models)
            )
            set_reasoning_effort = getattr(provider, "set_reasoning_effort", None)
            if callable(set_reasoning_effort):
                set_reasoning_effort("low")
            try:
                response = provider.complete(
                    [{"role": "user", "content": " ".join(args.prompt)}], []
                )
            finally:
                if callable(set_reasoning_effort):
                    set_reasoning_effort(None)
            if response.content.strip():
                print(response.content)
                return
            if response.reasoning_content and response.reasoning_content.strip():
                raise ConfigError(
                    "Model returned reasoning but no answer content. "
                    "Try a non-thinking model or configure a larger output budget."
                )
            raise ConfigError("Model returned an empty response")
        if args.command == "init":
            path = write_default_config(root)
            print(f"Created {path}")
            trust_project_config(root)
            print("Trusted this workspace with the configuration created by this command.")
            if not is_git_repository(root):
                print("Note: V0.1 requires a Git worktree before running tasks.")
            return
        if args.command == "doctor":
            trust_status = project_trust_status(root)
            include_project = not trust_status["config_exists"] or trust_status["trusted"]
            config = load_effective_config(root, include_project_config=bool(include_project))
            info = probe_platform(config.runtime.python, excluded_root=root)
            git_repository = is_git_repository(root)
            result = info.to_dict()
            result["agent_runtime"] = {
                "path": str(Path(sys.executable).resolve()),
                "version": sys.version.split()[0],
                "frozen": bool(getattr(sys, "frozen", False)),
            }
            result["project_root"] = str(root)
            result["project_config_found"] = (root / ".agent.toml").exists()
            result["user_state_directory"] = str(user_config_directory())
            result["user_state_directory_source"] = (
                "MYAGENT_STATE_DIR"
                if os.environ.get("MYAGENT_STATE_DIR", "").strip()
                else "platform-default"
            )
            result["user_config"] = str(user_config_path())
            result["user_config_found"] = user_config_path().exists()
            result["trust_store"] = str(trust_store_path())
            result["trust_store_found"] = trust_store_path().exists()
            result["project_config_trust"] = trust_status
            result["is_git_repository"] = git_repository
            result["assessment"] = assess_platform(info, config, git_repository)
            state_directory = Path(user_config_directory()).resolve()
            temporary_root = Path(tempfile.gettempdir()).resolve()
            try:
                uses_temporary_state = state_directory.is_relative_to(temporary_root)
            except AttributeError:
                uses_temporary_state = str(state_directory).casefold().startswith(
                    str(temporary_root).casefold().rstrip("\\/") + "\\"
                )
            if uses_temporary_state:
                result["assessment"]["warnings"].append(
                    "User state is stored in a temporary directory; configure MYAGENT_STATE_DIR or a writable APPDATA/LOCALAPPDATA path"
                )
            if trust_status["config_exists"] and not trust_status["trusted"]:
                result["assessment"]["warnings"].append(
                    "Project configuration is ignored until its current hash is trusted"
                )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.command in {"classify", "analyze"}:
            result = IntentRouter().analyze(" ".join(args.prompt))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.command == "index" and args.language_status:
            tree_sitter_cache = root / ".agent" / "index" / "tree-sitter"
            trust_status = project_trust_status(root)
            print(
                json.dumps(
                    {
                        "tree_sitter": language_status(tree_sitter_cache),
                        "project_config_trusted": (
                            not trust_status["config_exists"]
                            or bool(trust_status["trusted"])
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.command == "benchmark":
            manifest = BenchmarkManifest.load(args.manifest)
            if args.allow_runner_credentials and manifest.runner.type != "external":
                raise ConfigError(
                    "--allow-runner-credentials is only valid for an external benchmark runner"
                )
            runner = BenchmarkRunner(
                manifest,
                allow_external_credentials=args.allow_runner_credentials,
            )
            commands = runner.command_preview(resolve_executables=not args.validate)
            if args.validate:
                commands = runner.validate()
                print(
                    json.dumps(
                        {
                            "valid": True,
                            "manifest": str(Path(args.manifest).resolve()),
                            "comparison_track": manifest.comparison_track,
                            "system": manifest.system,
                            "model": manifest.model,
                            "release_gate": manifest.release_gate,
                            "cases": len(manifest.cases),
                            "benchmark_commands": commands,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if not args.output:
                raise ConfigError("benchmark requires --output unless --validate is used")
            print(
                json.dumps(
                    {
                        "comparison_track": manifest.comparison_track,
                        "system": manifest.system,
                        "model": manifest.model,
                        "benchmark_commands": commands,
                        "external_runner_credentials": args.allow_runner_credentials,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            _approve_benchmark_execution(assume_yes=args.yes)
            result = runner.run(output_path=args.output)
            output = write_benchmark_result(result, args.output)
            print(
                json.dumps(
                    {
                        "output": str(output),
                        **{
                            key: result[key]
                            for key in (
                                "comparison_track",
                                "system",
                                "model",
                                "trials",
                                "passed",
                                "pass_rate",
                                "duration_seconds",
                                "coding_metrics",
                            )
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.command == "benchmark-acceptance":
            if bool(args.scenario_id) != bool(args.result):
                raise ConfigError("--scenario-id and --result must be provided together")
            if not args.scenario_id and not args.defect:
                raise ConfigError("Record a scenario result or provide --defect")
            result = update_benchmark_acceptance(
                args.report,
                case=args.case,
                trial=args.trial,
                scenario_id=args.scenario_id,
                passed=None if args.result is None else args.result == "passed",
                note=args.note,
                defect=args.defect,
                source=args.source,
                severity=args.severity,
                reviewed_by=args.reviewed_by,
                evidence_ref=args.evidence_ref,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.command == "benchmark-observe-completion":
            result = record_post_completion_observation(
                args.report,
                case=args.case,
                trial=args.trial,
                scenario_id=args.scenario_id,
                reviewed_by=args.reviewed_by,
                evidence_ref=args.evidence_ref,
                source=args.source,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.command == "benchmark-compare":
            result = compare_benchmark_results(
                args.reports, release_claim=args.release
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.command == "benchmark-understanding":
            manifest = UnderstandingBenchmarkManifest.load(args.manifest)
            if args.allow_runner_credentials and manifest.runner.type != "external":
                raise ConfigError(
                    "--allow-runner-credentials is only valid for an external Understanding runner"
                )
            benchmark_provider = None
            benchmark_reviewer_provider = None
            require_distinct_reviewer = False
            if manifest.runner.type == "myagent" and not args.validate:
                benchmark_config = load_effective_config(
                    root, include_project_config=False
                )
                benchmark_config = _ensure_model_configuration(
                    root, benchmark_config, False
                )
                if benchmark_config.models.model != manifest.model:
                    raise ConfigError(
                        "Understanding benchmark model metadata does not match the "
                        f"configured model: {manifest.model!r} != "
                        f"{benchmark_config.models.model!r}"
                    )
                (
                    benchmark_provider,
                    benchmark_reviewer_provider,
                ) = _understanding_benchmark_providers(
                    benchmark_config, manifest
                )
                if manifest.comparison_track == "product":
                    require_distinct_reviewer = bool(
                        benchmark_config.review.require_distinct_model
                        or manifest.release_gate
                    )
            if args.validate:
                validated_cases = UnderstandingBenchmarkRunner(
                    manifest,
                    provider=None,
                    validate_only=True,
                    allow_external_credentials=args.allow_runner_credentials,
                ).validate()
                print(
                    json.dumps(
                        {
                            "valid": True,
                            "manifest": str(Path(args.manifest).resolve()),
                            "comparison_track": manifest.comparison_track,
                            "system": manifest.system,
                            "model": manifest.model,
                            "release_gate": manifest.release_gate,
                            "runner": {
                                "type": manifest.runner.type,
                                "critic": manifest.runner.critic,
                                "configuration": {
                                    "executor_model": (
                                        manifest.model
                                        if manifest.runner.type == "myagent"
                                        else None
                                    ),
                                    "reviewer_model": (
                                        manifest.model
                                        if manifest.runner.type == "myagent"
                                        and manifest.runner.critic
                                        else None
                                    ),
                                    "adaptive_model_routing": False,
                                },
                            },
                            "cases": validated_cases,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if not args.output:
                raise ConfigError(
                    "benchmark-understanding requires --output unless --validate is used"
                )
            print(
                json.dumps(
                    {
                        "comparison_track": manifest.comparison_track,
                        "system": manifest.system,
                        "model": manifest.model,
                        "runner": {
                            "type": manifest.runner.type,
                            "critic": manifest.runner.critic,
                            "configuration": {
                                "executor_model": (
                                    manifest.model
                                    if manifest.runner.type == "myagent"
                                    else None
                                ),
                                "reviewer_model": (
                                    manifest.model
                                    if manifest.runner.type == "myagent"
                                    and manifest.runner.critic
                                    else None
                                ),
                                "adaptive_model_routing": False,
                            },
                        },
                        "benchmark_cases": [
                            {
                                "name": case.name,
                                "repository": str(case.repository),
                                "base_ref": case.base_ref,
                            }
                            for case in manifest.cases
                        ]
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            _approve_benchmark_execution(assume_yes=args.yes)
            result = UnderstandingBenchmarkRunner(
                manifest,
                provider=benchmark_provider,
                reviewer_provider=benchmark_reviewer_provider,
                require_distinct_reviewer=require_distinct_reviewer,
                allow_external_credentials=args.allow_runner_credentials,
            ).run(output_path=args.output)
            output = write_understanding_benchmark_result(result, args.output)
            print(
                json.dumps(
                    {
                        "output": str(output),
                        "cases": result["cases"],
                        "duration_seconds": result["duration_seconds"],
                        "aggregate": result["aggregate"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.command == "benchmark-understanding-compare":
            result = compare_understanding_benchmark_results(
                args.reports, release_claim=args.release
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return

        trust_status = project_trust_status(root)
        project_config_trusted = (
            not trust_status["config_exists"] or bool(trust_status["trusted"])
        )
        read_only_project_command = args.command in READ_ONLY_PROJECT_COMMANDS
        if read_only_project_command and trust_status["config_exists"] and not trust_status["trusted"]:
            include_project = False
        else:
            include_project = _ensure_project_config_trust(root)
        config = load_effective_config(
            root,
            include_project_config=include_project,
            include_project_index_config=(args.command in {"understand", "explore"}),
        )
        if (
            (root / ".agent.toml").exists()
            and not is_project_config_trusted(root)
            and not read_only_project_command
        ):
            raise ConfigError("Project configuration changed while it was being loaded")
        if args.command in {"verify", "test"}:
            if config.safety.require_git and not is_git_repository(root):
                raise ConfigError(
                    "MyAgent must run inside a Git worktree. Use 'git init' or pass --project PATH."
                )
            workspace = Workspace(root, config.protected_paths)
            store = TaskStore(
                config.storage_path / "agent.db",
                project_root=config.project_root,
                storage_root=config.storage_path,
            )
            try:
                summary = VerificationPipeline(
                    config, workspace, store, trust_root=root
                ).run_configured()
            finally:
                store.close()
            print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
            if not summary.passed:
                raise SystemExit(2)
            return
        if args.command in {None, "chat", "run", "investigate"}:
            if config.safety.require_git and not is_git_repository(root):
                raise ConfigError(
                    "MyAgent must run inside a Git worktree. Use 'git init' or pass --project PATH."
                )
            if args.command in {None, "chat"} and not sys.stdin.isatty():
                raise ConfigError(
                    "Interactive chat requires a terminal. Use 'myagent run PROMPT' for automation."
                )
            config = _ensure_model_configuration(root, config, include_project)
        if args.command in {None, "chat"}:
            _interactive_chat(root, config, getattr(args, "mode", "auto"))
            return
        if args.command == "run":
            runtime = _create_runtime(config)
            try:
                result = runtime.run(
                    " ".join(args.prompt),
                    None if args.mode == "auto" else TaskMode(args.mode),
                    max_turns=args.max_turns,
                )
                print(json.dumps({"task_id": result.task_id, "state": result.state.value, "mode": result.mode.value, "message": result.message}, ensure_ascii=False, indent=2))
            finally:
                runtime.close()
            return
        if args.command == "resume":
            resume_storage = (
                Path(args.storage_root).resolve() if args.storage_root else None
            )
            resume_database_root = resume_storage or config.storage_path
            source_store = TaskStore(
                resume_database_root / "agent.db",
                project_root=config.project_root,
                storage_root=resume_database_root,
                allow_external_storage=resume_storage is not None,
            )
            try:
                source = source_store.get_task(args.task_id)
                source_state = RuntimeState(str(source["state"]))
                resumable_states = {RuntimeState.BLOCKED, RuntimeState.STOPPED}
                terminal_states = {
                    RuntimeState.COMPLETE,
                    RuntimeState.ACCEPTANCE_PENDING,
                }
                if source_state in terminal_states:
                    raise ConfigError(
                        f"Task {args.task_id} is {source_state.value} and cannot be resumed"
                    )
                if source_state not in resumable_states and not args.force:
                    raise ConfigError(
                        f"Task {args.task_id} is still {source_state.value}; "
                        "use --force only if the original process is no longer running"
                    )
                resume_context = _resume_context(source_store, args.task_id)
                source_store.append_event(
                    args.task_id,
                    "task_resume_requested",
                    {
                        "force": bool(args.force),
                        "source_state": source_state.value,
                    },
                )
                selected_mode = (
                    None
                    if args.mode == "auto"
                    else TaskMode(str(source["mode"]))
                    if args.mode == "same"
                    else TaskMode(args.mode)
                )
            finally:
                source_store.close()

            config = _ensure_model_configuration(root, config, include_project)
            runtime = _create_runtime(
                config,
                storage_root=resume_storage,
                allow_external_storage=resume_storage is not None,
            )
            try:
                result = runtime.run(
                    str(source["prompt"]),
                    selected_mode,
                    max_turns=args.max_turns,
                    session_context=[resume_context],
                    resumed_from_task_id=args.task_id,
                )
                runtime.store.append_event(
                    args.task_id,
                    "task_resumed",
                    {
                        "resumed_task_id": result.task_id,
                        "state": result.state.value,
                    },
                )
                print(
                    json.dumps(
                        {
                            "task_id": result.task_id,
                            "resumed_from_task": args.task_id,
                            "state": result.state.value,
                            "mode": result.mode.value,
                            "message": result.message,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            finally:
                runtime.close()
            return
        if args.command == "investigate":
            investigation_storage = (
                Path(args.storage_root).resolve() if args.storage_root else None
            )
            runtime = _create_runtime(
                config,
                storage_root=investigation_storage,
                allow_external_storage=investigation_storage is not None,
            )
            try:
                result = runtime.run(
                    " ".join(args.prompt),
                    None if args.mode == "auto" else TaskMode(args.mode),
                    max_turns=args.max_turns,
                    investigation_only=True,
                )
                latest = runtime.store.latest_understanding(result.task_id)
                if latest is None:
                    raise ConfigError(
                        f"Investigation {result.task_id} completed without an Understanding Artifact"
                    )
                artifact = latest["artifact"]
                payload = {
                    "task_id": result.task_id,
                    "state": result.state.value,
                    "mode": result.mode.value,
                    "message": result.message,
                    "verified": latest["verified"],
                    "understanding": artifact,
                    "change_specification": runtime.store.latest_change_specification(result.task_id),
                }
                if args.output:
                    output_path = _read_only_artifact_output_path(
                        root,
                        config.protected_paths,
                        args.output,
                        investigation_storage,
                    )
                    payload["output"] = str(write_artifact(artifact, output_path))
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            finally:
                runtime.close()
            return

        read_only_index_commands = {"index", "symbols", "impact", "understand", "explore"}
        requested_storage_root = getattr(args, "storage_root", None)
        external_analysis_storage = (
            Path(requested_storage_root).resolve()
            if args.command in read_only_index_commands and requested_storage_root
            else None
        )
        analysis_storage_root = external_analysis_storage or config.storage_path
        store = TaskStore(
            analysis_storage_root / "agent.db",
            project_root=config.project_root,
            storage_root=analysis_storage_root,
            allow_external_storage=external_analysis_storage is not None,
        )
        try:
            if args.command == "tasks":
                print(json.dumps(store.list_tasks(), ensure_ascii=False, indent=2))
            elif args.command == "status":
                payload = store.get_task(args.task_id)
                payload["changesets"] = store.list_changesets(args.task_id)
                payload["verifications"] = store.list_verifications(args.task_id)
                payload["post_completion_defects"] = store.list_post_completion_defects(args.task_id)
                payload["behavioral_scenarios"] = store.behavioral_scenarios(args.task_id)
                payload["acceptance_summary"] = store.acceptance_summary(args.task_id)
                payload["model_usage"] = store.model_usage_summary(args.task_id)
                payload["investigation_metrics"] = store.investigation_metrics(args.task_id)
                events = store.list_events(args.task_id)
                payload["behavioral_scenario_audit"] = _latest_event_payload(
                    events, "behavioral_scenarios_audited"
                )
                payload["change_scope_audit"] = _latest_event_payload(
                    events, "change_scope_audited"
                )
                payload["acceptance_reviews"] = [
                    event.get("payload", {})
                    for event in events
                    if event.get("event_type")
                    in {"llm_review_completed", "deterministic_review_passed"}
                ]
                payload["understanding_reviews"] = [
                    event.get("payload", {})
                    for event in events
                    if event.get("event_type") == "understanding_review_completed"
                ]
                payload["understanding_artifact_audits"] = [
                    event.get("payload", {})
                    for event in events
                    if event.get("event_type") == "understanding_artifact_audited"
                ]
                report = config.storage_path / "sessions" / args.task_id / "blocked-report.md"
                payload["blocked_report"] = str(report) if report.exists() else None
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            elif args.command == "usage":
                print(
                    json.dumps(
                        store.model_usage_summary(args.task_id),
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            elif args.command in {"task-report", "report"}:
                report = build_task_report(
                    store,
                    args.task_id,
                    include_events=bool(args.include_events),
                    include_patches=bool(args.include_patches),
                )
                if args.format == "markdown":
                    rendered = render_task_report_markdown(report)
                    encoded = rendered
                else:
                    rendered = json.dumps(report, ensure_ascii=True, indent=2) + "\n"
                    encoded = rendered
                if args.output:
                    destination = _read_only_artifact_output_path(
                        root,
                        config.protected_paths,
                        args.output,
                        None,
                    )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_text(encoded, encoding="utf-8")
                    print(
                        json.dumps(
                            {
                                "report": str(destination),
                                "format": args.format,
                                "report_sha256": report["report_sha256"],
                                "payloads_included": bool(args.include_events),
                                "patches_included": bool(args.include_patches),
                            },
                            ensure_ascii=True,
                            indent=2,
                        )
                    )
                elif args.format == "markdown":
                    print(rendered, end="")
                else:
                    print(rendered, end="")
            elif args.command == "context":
                payload = {
                    "task": store.get_task(args.task_id),
                    "evidence": store.list_evidence(args.task_id),
                    "understanding": store.latest_understanding(args.task_id),
                    "change_specification": store.latest_change_specification(args.task_id),
                    "events": store.list_events(args.task_id),
                }
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            elif args.command == "graph":
                print(json.dumps(_task_graph_payload(
                    store,
                    args.task_id,
                    direction=args.direction,
                    kind=args.kind,
                    edge_type=args.edge_type,
                ), ensure_ascii=False, indent=2))
            elif args.command == "scenarios":
                if bool(args.scenario_id) != bool(args.result):
                    raise ConfigError(
                        "--scenario-id and --result must be provided together"
                    )
                final_review: dict[str, object] | None = None
                if args.scenario_id:
                    store.record_behavioral_scenario_result(
                        args.task_id,
                        args.scenario_id,
                        passed=args.result == "passed",
                        note=args.note,
                        evidence_ref=args.evidence_ref,
                    )
                acceptance = store.acceptance_summary(args.task_id)
                should_finalize = bool(args.scenario_id or args.finalize) and (
                    acceptance["status"] == "awaiting_acceptance_review"
                )
                if args.finalize and not should_finalize:
                    raise ConfigError(
                        "Final acceptance review requires all manual scenarios to pass "
                        "while the task remains acceptance_pending"
                    )
                if should_finalize:
                    final_config = _ensure_model_configuration(
                        root, config, include_project
                    )
                    runtime = _create_runtime(final_config)
                    try:
                        result = runtime.finalize_acceptance(args.task_id)
                        final_review = {
                            "state": result.state.value,
                            "message": result.message,
                        }
                    finally:
                        runtime.close()
                events = store.list_events(args.task_id)
                payload = {
                    "scenarios": store.behavioral_scenarios(args.task_id),
                    "acceptance_summary": store.acceptance_summary(args.task_id),
                    "final_review": final_review,
                    "audit": _latest_event_payload(
                        events, "behavioral_scenarios_audited"
                    ),
                }
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            elif args.command == "report-defect":
                defect_id = store.record_post_completion_defect(
                    args.task_id,
                    " ".join(args.summary),
                    source=args.source,
                    severity=args.severity,
                    resolved=args.resolved,
                )
                print(
                    json.dumps(
                        {
                            "defect_id": defect_id,
                            "task_id": args.task_id,
                            "source": args.source,
                            "severity": args.severity,
                            "resolved": args.resolved,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            elif args.command == "resolve-defect":
                store.resolve_post_completion_defect(
                    args.task_id,
                    args.defect_id,
                    " ".join(args.resolution),
                )
                print(
                    json.dumps(
                        {
                            "task_id": args.task_id,
                            "defect_id": args.defect_id,
                            "resolved": True,
                            "resolution": " ".join(args.resolution),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            elif args.command == "undo":
                workspace = Workspace(root, config.protected_paths)
                changeset_id = PatchEngine(
                    workspace, store, config.runtime.encoding_fallbacks
                ).undo_latest(args.task_id)
                print(f"Undid changeset {changeset_id}")
            elif args.command == "memory":
                memory = ExperienceStore(store)
                query = " ".join(args.query)
                result = memory.retrieve(query, limit=20) if query else store.list_experiences(20)
                print(json.dumps(result, ensure_ascii=False, indent=2))
            elif args.command == "facts":
                facts = ProjectFactStore(store)
                query = " ".join(args.query)
                result = facts.retrieve(
                    query,
                    subject=args.subject or "",
                    predicate=args.predicate or "",
                    object_=args.object_ or "",
                    limit=max(0, min(args.limit, 100)),
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
            elif args.command == "learn":
                experience_id = ExperienceStore(store).record_human_lesson(
                    args.task_id, " ".join(args.lesson)
                )
                print(f"Recorded human-confirmed experience {experience_id}")
            elif args.command == "explore":
                result = _run_deterministic_exploration(
                    root,
                    config,
                    args.artifact,
                    args.output,
                    max_probes=args.max_probes,
                    storage_root=external_analysis_storage,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
            elif args.command in {"index", "symbols", "impact", "understand"}:
                workspace = Workspace(root, config.protected_paths)
                analysis_storage = external_analysis_storage or config.storage_path
                tree_sitter_cache = analysis_storage / "index" / "tree-sitter"
                installation = None
                if args.command == "index" and args.install_language:
                    ensure_safe_storage_path(
                        tree_sitter_cache / ".cache-marker",
                        root,
                        tree_sitter_cache.parent,
                        allow_external=external_analysis_storage is not None,
                    )
                    installation = install_languages(
                        tree_sitter_cache, args.install_language
                    )
                code_index = CodeIndex(
                    analysis_storage / "agent.db",
                    workspace,
                    config.index.max_file_bytes,
                    tree_sitter_cache=tree_sitter_cache,
                    allow_external_storage=external_analysis_storage is not None,
                )
                try:
                    task_text = " ".join(args.task) if args.command == "understand" else ""
                    if args.command == "index":
                        max_files = args.max_files
                        if max_files is not None and max_files < 1:
                            raise ConfigError("index --max-files must be a positive integer")
                        checkpoint_path = None
                        checkpoint_value = str(args.checkpoint or "").strip()
                        snapshot_value = str(args.snapshot_id or "").strip()
                        if bool(checkpoint_value) != bool(snapshot_value):
                            raise ConfigError(
                                "index --checkpoint and --snapshot-id must be provided together"
                            )
                        if checkpoint_value:
                            checkpoint_candidate = Path(checkpoint_value)
                            if not checkpoint_candidate.is_absolute():
                                checkpoint_candidate = analysis_storage / checkpoint_candidate
                            checkpoint_path = ensure_safe_storage_path(
                                checkpoint_candidate.resolve(strict=False),
                                root,
                                analysis_storage,
                                allow_external=external_analysis_storage is not None,
                            )
                        refresh = code_index.refresh(
                            max_files=max_files,
                            priority_paths=tuple(args.priority_path or ()),
                            checkpoint_path=checkpoint_path,
                            snapshot_id=snapshot_value or None,
                        )
                    else:
                        refresh = (
                            refresh_task_index(
                                code_index,
                                task_text,
                                max_files=config.index.initial_max_files,
                                priority_path_limit=config.index.initial_priority_path_limit,
                            )
                            if args.command == "understand"
                            else code_index.refresh()
                        )
                    if args.command == "index":
                        result = {
                            "refresh": refresh,
                            "tree_sitter": language_status(tree_sitter_cache),
                            "project_config_trusted": project_config_trusted,
                        }
                        if installation is not None:
                            result["language_install"] = installation
                    elif args.command == "symbols":
                        result = {
                            "refresh": refresh,
                            "symbols": code_index.find_symbols(args.query),
                            "project_config_trusted": project_config_trusted,
                        }
                    elif args.command == "impact":
                        result = {
                            "refresh": refresh,
                            "impact": code_index.impact(args.symbol),
                            "project_config_trusted": project_config_trusted,
                        }
                    else:
                        artifact = build_understanding_artifact(
                            task_text,
                            code_index,
                            workspace,
                            query=args.query,
                            strict_task_analysis=config.strict_task_analysis,
                            refresh_index=False,
                        )
                        if args.explore and not args.output:
                            raise ConfigError(
                                "understand --explore requires --output so the continuation artifact can be reused"
                            )
                        output_path = None
                        exploration = None
                        if args.output:
                            output_path = _read_only_artifact_output_path(
                                root,
                                config.protected_paths,
                                args.output,
                                external_analysis_storage,
                            )
                            artifact["output"] = str(write_artifact(artifact, output_path))
                        if args.explore:
                            exploration = _run_deterministic_exploration(
                                root,
                                config,
                                str(output_path),
                                args.output,
                                max_probes=args.max_probes,
                                storage_root=external_analysis_storage,
                                index=code_index,
                            )
                            # The continuation writes the canonical artifact. Reload it
                            # before auditing or rendering the summary so the CLI output
                            # and the persisted evidence describe the same snapshot.
                            artifact = json.loads(
                                output_path.read_text(encoding="utf-8")
                            )
                        audit = None
                        if args.audit or args.strict_audit:
                            audit = audit_understanding_artifact(
                                artifact,
                                # Keep the standalone strict gate aligned
                                # with the runtime pre-edit gate.  A strict
                                # CLI audit must not report a deterministic
                                # graph as implementation-ready while it is
                                # missing the same structured bug root cause,
                                # behavioral relationship selection, or
                                # write/readback proof required by runtime.
                                require_bug_root_cause=bool(args.strict_audit),
                                require_critical_relationships=bool(args.strict_audit),
                                require_evidence_metadata=bool(args.strict_audit),
                                require_symptom=bool(args.strict_audit),
                                require_behavioral_readback=bool(args.strict_audit),
                                require_exploration_evidence=bool(args.strict_audit),
                                require_evidence_manifest=bool(args.strict_audit),
                                workspace=workspace,
                                require_current_evidence=bool(args.strict_audit),
                                require_candidate_review=bool(args.strict_audit),
                            )
                            if args.strict_audit:
                                evidence_blockers = list(
                                    validate_root_cause_evidence(artifact, workspace)
                                )
                                if evidence_blockers:
                                    audit["passed"] = False
                                    audit["blockers"] = list(
                                        dict.fromkeys(
                                            [
                                                *audit.get("blockers", []),
                                                *evidence_blockers,
                                            ]
                                        )
                                    )
                                audit["root_cause_evidence_validation"] = {
                                    "passed": not evidence_blockers,
                                    "blockers": list(dict.fromkeys(evidence_blockers)),
                                }
                        understanding = (
                            _understanding_summary(artifact)
                            if args.summary
                            else artifact
                        )
                        result = {
                            "refresh": refresh,
                            "understanding": understanding,
                            "project_config_trusted": project_config_trusted,
                        }
                        if exploration is not None:
                            result["exploration"] = exploration
                        if audit is not None:
                            result["audit"] = audit
                            if args.strict_audit and not audit.get("passed", False):
                                print(json.dumps(result, ensure_ascii=False, indent=2))
                                raise SystemExit(2)
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                finally:
                    code_index.close()
            elif args.command == "diff":
                _show_git_diff(root)
        finally:
            store.close()
    except sqlite3.OperationalError as exc:
        message = str(exc)
        if (
            getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL
            or "database or disk is full" in message.lower()
            or "disk is full" in message.lower()
        ):
            print(
                "error: MyAgent local storage is full. Free disk space or set "
                "MYAGENT_STATE_DIR to a writable drive, then retry.",
                file=sys.stderr,
            )
        else:
            print(f"error: MyAgent local SQLite storage failed: {message}", file=sys.stderr)
        raise SystemExit(2) from exc
    except AgentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except KeyboardInterrupt as exc:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130) from exc


def _configure_stdio() -> None:
    for stream, errors in (
        (sys.stdin, "replace"),
        (sys.stdout, "backslashreplace"),
        (sys.stderr, "backslashreplace"),
    ):
        # Windows CMD commonly exposes cp936 for redirected streams.  Keep
        # the native console encoding when a user is typing interactively so
        # Chinese remains readable, but make redirected stdout/stderr UTF-8
        # so JSON reports and task text can be consumed by files and pipes.
        redirected_output = False
        if stream is sys.stdout or stream is sys.stderr:
            try:
                redirected_output = not bool(stream.isatty())
            except (AttributeError, OSError):
                redirected_output = False
        options = {"errors": errors}
        if redirected_output:
            options["encoding"] = "utf-8"
        try:
            stream.reconfigure(**options)
        except (AttributeError, ValueError):
            # StringIO and a few embedding hosts do not expose reconfigure;
            # the CLI can still write through their existing text interface.
            try:
                stream.reconfigure(errors=errors)
            except (AttributeError, ValueError):
                pass


def _normalize_project_argument(argv: list[str] | None) -> list[str] | None:
    if argv is None:
        values = list(sys.argv[1:])
    else:
        values = list(argv)
    project_value: str | None = None
    retained: list[str] = []
    index = 0
    while index < len(values):
        value = values[index]
        if value == "--project":
            if index + 1 >= len(values):
                retained.append(value)
            else:
                if project_value is not None:
                    retained.extend((value, values[index + 1]))
                else:
                    project_value = values[index + 1]
                index += 2
                continue
        elif value.startswith("--project="):
            candidate = value.split("=", 1)[1]
            if project_value is None:
                project_value = candidate
            else:
                retained.append(value)
            index += 1
            continue
        retained.append(value)
        index += 1
    if project_value is not None:
        return ["--project", project_value, *retained]
    return retained if argv is not None else None


def _approve_project_config(root: Path, *, assume_yes: bool) -> None:
    status = project_trust_status(root)
    if not status["config_exists"]:
        raise ConfigError(f"No project configuration exists at {root / '.agent.toml'}")
    if status["trusted"]:
        print("Project configuration is already trusted.")
        return
    if not assume_yes:
        if not sys.stdin.isatty():
            raise ConfigError("Run 'myagent trust --yes' after reviewing .agent.toml")
        print(f"Review before trusting: {root / '.agent.toml'}")
        print(
            "Trusting this workspace allows the listed verification programs to execute current and "
            "future repository code, and allows the configuration to adjust runtime policy."
        )
        answer = input("Trust this workspace with the current configuration hash? [y/N]: ").strip().lower()
        if answer not in {"y", "yes"}:
            raise ConfigError("Project configuration was not trusted")
    trust_project_config(root)


def _approve_benchmark_execution(*, assume_yes: bool) -> None:
    if assume_yes:
        return
    if not sys.stdin.isatty():
        raise ConfigError(
            "Benchmark commands require approval. Review the displayed argv, then rerun with --yes."
        )
    print(
        "Benchmark runner and evaluation commands execute local code in temporary Git worktrees."
    )
    answer = input("Run every displayed command? [y/N]: ").strip().lower()
    if answer not in {"y", "yes"}:
        raise ConfigError("Benchmark execution was not approved")


def _ensure_project_config_trust(root: Path) -> bool:
    status = project_trust_status(root)
    if not status["config_exists"]:
        return False
    if status["trusted"]:
        return True
    _approve_project_config(root, assume_yes=False)
    return True


def _ensure_model_configuration(
    root: Path,
    config: AgentConfig,
    include_project_config: bool,
) -> AgentConfig:
    if is_model_configured(config.models):
        return config
    if not sys.stdin.isatty():
        raise ConfigError(
            "No model is configured. Run 'myagent configure' before starting a task."
        )
    print("No model profile was found. Starting first-run setup.\n")
    configure_user_model()
    return load_effective_config(root, include_project_config=include_project_config)


def _create_runtime(
    config: AgentConfig,
    *,
    storage_root: str | Path | None = None,
    allow_external_storage: bool = False,
) -> AgentRuntime:
    if config.models.provider not in SUPPORTED_PROVIDERS:
        raise ConfigError(f"Unsupported model provider: {config.models.provider}")
    executor_provider = (
        OpenAICompatibleProvider(config.models)
        if config.models.provider == "openai-compatible"
        else provider_for_config(config.models)
    )
    reviewer_provider = None
    if config.review.enabled:
        reviewer_config = replace(
            reviewer_config_for(config.models),
            model=config.review.model or config.models.review_model or config.models.model,
        )
        reviewer_provider = (
            OpenAICompatibleProvider(reviewer_config)
            if reviewer_config.provider == "openai-compatible"
            else provider_for_config(reviewer_config)
        )
    return AgentRuntime(
        config,
        executor_provider,
        reviewer_provider=reviewer_provider,
        storage_root=storage_root,
        allow_external_storage=allow_external_storage,
    )


def _read_only_artifact_output_path(
    root: Path,
    protected_paths: tuple[str, ...],
    output: str,
    storage_root: Path | None,
) -> Path:
    """Resolve an artifact destination without allowing read-only source writes."""

    if storage_root is None:
        _relative, destination = Workspace(root, protected_paths).require_writable(output)
        return destination
    candidate = Path(output)
    if not candidate.is_absolute():
        candidate = storage_root / candidate
    destination = candidate.resolve(strict=False)
    ensure_safe_storage_path(
        destination,
        root,
        storage_root,
        allow_external=True,
    )
    return destination


def _understanding_benchmark_providers(
    config: AgentConfig,
    manifest: UnderstandingBenchmarkManifest,
) -> tuple[object, object | None]:
    executor = (
        OpenAICompatibleProvider(config.models)
        if config.models.provider == "openai-compatible"
        else provider_for_config(config.models)
    )
    if manifest.runner.type != "myagent" or not manifest.runner.critic:
        return executor, None
    if manifest.comparison_track == "harness":
        return executor, executor
    reviewer_config = replace(
        reviewer_config_for(config.models),
        model=(
            config.review.model
            or config.models.review_model
            or config.models.model
        ),
    )
    reviewer = (
        OpenAICompatibleProvider(reviewer_config)
        if reviewer_config.provider == "openai-compatible"
        else provider_for_config(reviewer_config)
    )
    return executor, reviewer


def _interactive_chat(root: Path, config: AgentConfig, initial_mode: str) -> None:
    runtime = _create_runtime(config)
    mode_name = initial_mode
    last_task_id: str | None = None
    session_context: list[dict[str, object]] = []
    print(f"MyAgent {__version__} | {config.models.model} | {root}")
    print("Type a coding task, or /help for commands.")
    try:
        while True:
            try:
                value = input(f"[{mode_name}] > ").strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print("\nInterrupted.")
                break
            if not value:
                continue
            if value.startswith("/"):
                if value == "/clear":
                    session_context.clear()
                    print("Session context cleared.")
                    continue
                try:
                    should_exit, mode_name, last_task_id = _chat_command(
                        value, mode_name, last_task_id, runtime, root
                    )
                except AgentError as exc:
                    print(f"error: {exc}", file=sys.stderr)
                    continue
                if should_exit:
                    break
                continue
            try:
                result = runtime.run(
                    value,
                    None if mode_name == "auto" else TaskMode(mode_name),
                    session_context=session_context,
                )
            except AgentError as exc:
                print(f"error: {exc}", file=sys.stderr)
                continue
            last_task_id = result.task_id
            session_context.append(_chat_turn_summary(runtime, value, result))
            del session_context[:-8]
            print(
                json.dumps(
                    {
                        "task_id": result.task_id,
                        "state": result.state.value,
                        "mode": result.mode.value,
                        "message": result.message,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
    finally:
        runtime.close()


def _chat_command(
    value: str,
    mode_name: str,
    last_task_id: str | None,
    runtime: AgentRuntime,
    root: Path,
) -> tuple[bool, str, str | None]:
    command, _, argument = value.partition(" ")
    argument = argument.strip()
    if command in {"/exit", "/quit"}:
        return True, mode_name, last_task_id
    if command == "/help":
        print(
            "/plan  /context [TASK]  /graph [TASK]  /report [TASK]  /diff  /test  /review [TASK]  /memory [QUERY]  /facts [QUERY]\n"
            "/undo [TASK]  /status [TASK]  /usage [TASK]  /model  /config\n"
            "/mode auto|fast|bounded|deep  /clear  /exit"
        )
    elif command == "/mode":
        if argument not in {"auto", *[mode.value for mode in TaskMode]}:
            print("mode must be auto, fast, bounded, or deep")
        else:
            mode_name = argument
            print(f"Mode set to {mode_name}")
    elif command == "/diff":
        _show_git_diff(root)
    elif command == "/test":
        print(json.dumps(runtime.verifier.run_configured().to_dict(), ensure_ascii=False, indent=2))
    elif command == "/memory":
        result = (
            runtime.memory.retrieve(argument, limit=20)
            if argument
            else runtime.store.list_experiences(20)
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif command == "/facts":
        result = runtime.facts.retrieve(argument, limit=20)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif command in {"/model", "/config"}:
        model = runtime.config.models
        payload = {
            "provider": model.provider,
            "base_url": model.base_url,
            "model": model.model,
            "fast_model": model.fast_model,
            "bounded_model": model.bounded_model,
            "deep_model": model.deep_model,
            "review_model": model.review_model,
            "api_key_env": model.api_key_env,
            "api_key_available": bool(model.api_key),
            "ca_bundle": model.ca_bundle,
            "user_config": str(user_config_path()),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif command in {"/status", "/usage", "/context", "/graph", "/report", "/undo", "/review", "/plan"}:
        task_id = argument or last_task_id
        if not task_id:
            print("No task is selected")
        elif command == "/status":
            payload = runtime.store.get_task(task_id)
            payload["changesets"] = runtime.store.list_changesets(task_id)
            payload["verifications"] = runtime.store.list_verifications(task_id)
            payload["behavioral_scenarios"] = runtime.store.behavioral_scenarios(task_id)
            payload["acceptance_summary"] = runtime.store.acceptance_summary(task_id)
            payload["model_usage"] = runtime.store.model_usage_summary(task_id)
            payload["investigation_metrics"] = runtime.store.investigation_metrics(task_id)
            payload["behavioral_scenario_audit"] = _latest_event_payload(
                runtime.store.list_events(task_id), "behavioral_scenarios_audited"
            )
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        elif command == "/usage":
            print(
                json.dumps(
                    runtime.store.model_usage_summary(task_id),
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif command == "/context":
            payload = {
                "task": runtime.store.get_task(task_id),
                "evidence": runtime.store.list_evidence(task_id),
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        elif command == "/graph":
            print(json.dumps(_task_graph_payload(runtime.store, task_id), ensure_ascii=False, indent=2))
        elif command == "/report":
            print(
                json.dumps(
                    build_task_report(runtime.store, task_id),
                    ensure_ascii=True,
                    indent=2,
                )
            )
        elif command == "/undo":
            print(f"Undid changeset {runtime.patch_engine.undo_latest(task_id)}")
        elif command == "/plan":
            plan = runtime.store.latest_plan(task_id)
            print(json.dumps(plan.to_dict() if plan else None, ensure_ascii=False, indent=2))
        else:
            reviews = [
                event
                for event in runtime.store.list_events(task_id)
                if event["event_type"] in {"llm_review_completed", "deterministic_review_passed"}
            ]
            print(json.dumps(reviews, ensure_ascii=False, indent=2))
    else:
        print(f"Unknown command: {command}. Type /help.")
    return False, mode_name, last_task_id


def _chat_turn_summary(runtime: AgentRuntime, prompt: str, result: object) -> dict[str, object]:
    task_id = str(getattr(result, "task_id"))
    plan = runtime.store.latest_plan(task_id)
    changesets = runtime.store.list_changesets(task_id)
    paths = sorted(
        {
            str(item["path"])
            for changeset in changesets
            if changeset.get("status") == "applied"
            for item in runtime.store.changeset_files(str(changeset["id"]))
        }
    )
    verifications = runtime.store.list_verifications(task_id)
    return {
        "user_request": prompt[:4_000],
        "task_id": task_id,
        "state": getattr(result, "state").value,
        "mode": getattr(result, "mode").value,
        "result": str(getattr(result, "message"))[:2_000],
        "plan_summary": plan.summary[:2_000] if plan else None,
        "changed_paths": paths,
        "last_verification_passed": (
            bool(verifications[-1]["passed"]) if verifications else None
        ),
    }


def _resume_context(store: TaskStore, task_id: str) -> dict[str, object]:
    """Build bounded continuity metadata for an auditable task restart.

    This deliberately excludes source evidence, patches, and write permits. The
    new runtime must investigate the current worktree again before it can edit.
    """
    task = store.get_task(task_id)
    understanding = store.latest_understanding(task_id)
    plan = store.latest_plan(task_id)
    verifications = store.list_verifications(task_id)
    events = store.list_events(task_id)
    recent_events: list[dict[str, object]] = []
    for event in events[-12:]:
        recent_events.append(
            {
                "event_type": event.get("event_type"),
                "created_at": event.get("created_at"),
                "payload": _bounded_event_payload(event.get("payload")),
            }
        )
    understanding_summary: dict[str, object] | None = None
    if understanding is not None:
        understanding_summary = _understanding_summary(understanding["artifact"])
    plan_summary: dict[str, object] | None = None
    if plan is not None:
        plan_summary = {
            "summary": plan.summary[:2_000],
            "steps": [step[:500] for step in plan.steps[:12]],
            "intended_paths": [change.path for change in plan.intended_changes[:30]],
        }
    verification_summary = [
        {
            "passed": bool(item.get("passed")),
            "created_at": item.get("created_at"),
            "result": _bounded_event_payload(item.get("result")),
        }
        for item in verifications[-3:]
    ]
    return {
        "resume": {
            "source_task_id": task_id,
            "source_state": task.get("state"),
            "source_status": task.get("status"),
            "source_mode": task.get("mode"),
            "source_updated_at": task.get("updated_at"),
            "understanding_summary": understanding_summary,
            "plan_summary": plan_summary,
            "verification_summary": verification_summary,
            "acceptance_summary": store.acceptance_summary(task_id),
            "recent_events": recent_events,
            "continuity_only": True,
        }
    }


def _bounded_event_payload(value: object, limit: int = 1_500) -> object:
    """Keep recovery output useful without replaying unbounded model/tool data."""
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for key, item in list(value.items())[:20]:
            result[str(key)] = _bounded_event_payload(item, limit)
        return result
    if isinstance(value, list):
        return [_bounded_event_payload(item, limit) for item in value[:20]]
    if isinstance(value, str):
        return value[:limit]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:limit]


def _latest_event_payload(
    events: list[dict[str, object]], event_type: str
) -> dict[str, object]:
    for event in reversed(events):
        if event.get("event_type") == event_type:
            payload = event.get("payload")
            if isinstance(payload, dict):
                return payload
    return {}


def _task_graph_payload(
    store: TaskStore,
    task_id: str,
    *,
    direction: str = "both",
    kind: str | None = None,
    edge_type: str | None = None,
) -> dict[str, object]:
    """Build a bounded, read-only view of the persisted task relationship graph."""
    if direction not in {"both", "outgoing", "incoming"}:
        raise ConfigError("graph direction must be both, outgoing, or incoming")
    latest = store.latest_understanding(task_id)
    if latest is None:
        raise ConfigError(f"Task {task_id} has no persisted Understanding Artifact")
    artifact = latest["artifact"]
    if direction == "outgoing":
        relationships = artifact.get("forward_execution_paths", [])
    elif direction == "incoming":
        relationships = artifact.get("upstream_callers", [])
    else:
        relationships = artifact.get("relationships")
        if not isinstance(relationships, list):
            # Artifacts written before the canonical collection was introduced
            # continue to be readable through the legacy field.
            relationships = artifact.get("execution_paths", [])
    if not isinstance(relationships, list):
        relationships = []
    normalized_edge = str(edge_type or "").strip().upper()
    if normalized_edge:
        relationships = [
            item
            for item in relationships
            if isinstance(item, dict)
            and str(item.get("edge_type", "")).upper() == normalized_edge
        ]
    nodes = artifact.get("semantic_nodes")
    if not isinstance(nodes, list):
        # Artifacts written before the semantic_nodes field was introduced
        # still carry typed entries in related_symbols. Keep graph inspection
        # useful across the persisted-artifact version boundary.
        related = artifact.get("related_symbols", [])
        nodes = (
            [
                item
                for item in related
                if isinstance(item, dict)
                and str(item.get("kind", "")).strip()
            ]
            if isinstance(related, list)
            else []
        )
    normalized_kind = str(kind or "").strip().lower()
    if normalized_kind:
        nodes = [
            item
            for item in nodes
            if isinstance(item, dict)
            and str(item.get("kind", "")).lower() == normalized_kind
        ]
    evidence = artifact.get("evidence", {})
    return {
        "task_id": task_id,
        "artifact_version": latest["version"],
        "direction": direction,
        "entry_points": artifact.get("entry_points", []),
        "file_nodes": artifact.get("file_nodes", []),
        "semantic_nodes": nodes,
        "relationships": relationships,
        "slice_metadata": evidence.get("task_slice", {}) if isinstance(evidence, dict) else {},
    }


# Kept as a private compatibility name for callers that imported the CLI
# helper before normalization became a shared protocol.
_normalize_exploration_step = normalize_exploration_step


def _run_bounded_git_history(
    root: Path,
    workspace: Workspace,
    arguments: dict[str, object],
    config: AgentConfig,
) -> dict[str, object]:
    """Run the same bounded, hash-bound Git history query used by runtime tools."""
    raw_paths = arguments.get("paths", [])
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ValueError("git_history.paths must be a non-empty array")
    if len(raw_paths) > 8:
        raise ValueError("git_history accepts at most 8 paths")
    paths: list[str] = []
    file_hashes: dict[str, str] = {}
    for raw_path in raw_paths:
        path, _absolute = workspace.require_readable(str(raw_path))
        if path not in paths:
            paths.append(path)
        file_hash = workspace.hash_file(path)
        if file_hash:
            file_hashes[path] = file_hash
    git_executable = resolve_executable("git", excluded_roots=(root,))
    if git_executable is None:
        raise ValueError("Git executable is unavailable outside the workspace")
    max_count = min(max(int(arguments.get("max_count", 10)), 1), 20)
    env = sanitized_environment(extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    timeout = min(config.runtime.command_timeout_seconds, 60)
    head_completed = subprocess.run(
        [git_executable, "rev-parse", "--verify", "HEAD"],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    repository_head = decode_text(
        head_completed.stdout, config.runtime.encoding_fallbacks
    ).strip().lower()
    if head_completed.returncode != 0 or not repository_head:
        repository_head = "unborn"
    completed = subprocess.run(
        [
            git_executable,
            "log",
            "--no-show-signature",
            f"--max-count={max_count}",
            "--format=%H%x1f%aI%x1f%s",
            "--",
            *(f":(top,literal){path}" for path in paths),
        ],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    stderr = decode_text(completed.stderr, config.runtime.encoding_fallbacks).strip()
    if completed.returncode != 0 and not _is_unborn_git_history_cli(stderr):
        raise ValueError(f"git history failed: {stderr}")
    commits: list[dict[str, str]] = []
    for line in decode_text(
        completed.stdout, config.runtime.encoding_fallbacks
    ).splitlines():
        parts = line.split("\x1f", 2)
        if len(parts) == 3:
            commits.append(
                {
                    "commit": parts[0],
                    "authored_at": parts[1],
                    "subject": parts[2][:500],
                }
            )
    return {
        "paths": paths,
        "max_count": max_count,
        "repository_head": repository_head,
        "file_hashes": file_hashes,
        "commits": commits,
        "count": len(commits),
    }


def _is_unborn_git_history_cli(stderr: str) -> bool:
    lowered = str(stderr).casefold()
    return (
        "does not have any commits yet" in lowered
        or "your current branch has no commits yet" in lowered
        or "bad default revision 'head'" in lowered
    )


def _run_deterministic_exploration(
    root: Path,
    config: AgentConfig,
    artifact_path_value: str,
    output_value: str | None,
    *,
    max_probes: int,
    storage_root: Path | None,
    index: CodeIndex | None = None,
) -> dict[str, object]:
    """Execute bounded controller probes without promoting claims to truth.

    This is intentionally a read-only continuation primitive.  It records what
    the index found, but leaves ``verified`` and ``exploration_complete`` alone.
    A model or an independent critic must still interpret and accept the evidence.
    """
    if not 1 <= max_probes <= 4:
        raise ConfigError("--max-probes must be between 1 and 4")
    artifact_path = Path(artifact_path_value)
    if not artifact_path.is_absolute():
        artifact_path = root / artifact_path
    artifact_path = artifact_path.resolve()
    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load Understanding Artifact {artifact_path}: {exc}") from exc
    if not isinstance(artifact, dict):
        raise ConfigError("Understanding Artifact must be a JSON object")
    _validate_continuation_artifact(root, artifact)
    steps = artifact.get("next_exploration", [])
    if not isinstance(steps, list):
        raise ConfigError("Understanding Artifact next_exploration must be an array")
    owns_index = index is None
    if index is None:
        analysis_root = storage_root or config.storage_path
        workspace = Workspace(root, config.protected_paths)
        index = CodeIndex(
            analysis_root / "agent.db",
            workspace,
            config.index.max_file_bytes,
            tree_sitter_cache=analysis_root / "index" / "tree-sitter",
            allow_external_storage=storage_root is not None,
        )
    try:
        if owns_index:
            refresh_task_index(
                index,
                str(artifact.get("task", "")),
                max_files=config.index.initial_max_files,
                priority_path_limit=config.index.initial_priority_path_limit,
            )
        continuation_state = artifact.get("exploration_continuation")
        if isinstance(continuation_state, dict):
            prior_fingerprint = str(continuation_state.get("index_fingerprint", "")).strip()
            if prior_fingerprint and prior_fingerprint != _continuation_index_fingerprint(index):
                raise ConfigError(
                    "Repository index changed since this artifact was explored; rebuild understanding before continuing"
                )
        probes: list[dict[str, object]] = []
        # A critic's concrete findings are first-class controller input.  Add
        # them as candidate-only searches so the next bounded continuation can
        # investigate the rejected relationship without trusting the prose.
        critic = artifact.get("critic_review")
        if isinstance(critic, dict):
            findings = []
            for field in ("missing_relationships", "alternative_paths", "required_investigation"):
                values = critic.get(field, [])
                if isinstance(values, list):
                    findings.extend(str(value).strip() for value in values if str(value).strip())
            existing = {
                json.dumps(item, ensure_ascii=False, sort_keys=True)
                for item in steps if isinstance(item, dict)
            }
            for finding_index, finding in enumerate(findings[:8], 1):
                generated = {
                    "priority": len(steps) + 1,
                    "dimension": "critic_followup",
                    "tool": "search",
                    "arguments": {"query": finding, "purpose": "critic_followup"},
                    "rationale": "Investigate an explicit independent-critic finding before implementation.",
                    "source": "understanding_critic",
                    "critic_finding_id": f"critic-followup:{finding_index}",
                }
                marker = json.dumps(generated, ensure_ascii=False, sort_keys=True)
                if marker not in existing:
                    steps.append(generated)
                    existing.add(marker)
        seen: set[str] = set()
        # Continuations are a queue, not a replay log.  Older artifacts may
        # still contain a step that was already executed, so derive the
        # attempted keys from persisted probe history before selecting work.
        attempted_keys: set[str] = set()
        prior_history = artifact.get("deterministic_exploration")
        if isinstance(prior_history, list):
            for history_item in prior_history:
                if not isinstance(history_item, dict):
                    continue
                history_probes = history_item.get("probes", [])
                if not isinstance(history_probes, list):
                    continue
                for history_probe in history_probes:
                    if not isinstance(history_probe, dict):
                        continue
                    history_tool = str(history_probe.get("tool", "")).strip()
                    history_dimension = str(history_probe.get("dimension", "")).strip()
                    history_arguments = history_probe.get("arguments")
                    if history_tool and isinstance(history_arguments, dict):
                        attempted_keys.add(
                            json.dumps(
                                {
                                    "dimension": history_dimension,
                                    "tool": history_tool,
                                    "arguments": history_arguments,
                                },
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                        )
        allowed = DETERMINISTIC_EXPLORATION_TOOLS
        followup_results: list[dict[str, object]] = []
        skipped_steps: list[dict[str, object]] = []
        pending_steps: list[dict[str, object]] = []
        for raw_step in steps:
            normalized_step, diagnostic = _normalize_exploration_step(raw_step)
            if normalized_step is None:
                if diagnostic is not None:
                    skipped_steps.append(diagnostic)
                continue
            if diagnostic is not None:
                skipped_steps.append(diagnostic)
                continue
            step = normalized_step
            candidate_only = step.get("candidate_only") is True
            if candidate_only:
                candidate_error = candidate_navigation_step_error(step)
                if candidate_error is not None:
                    skipped_steps.append({
                        "status": "skipped",
                        "reason": candidate_error,
                        "dimension": str(step.get("dimension", "")),
                        "tool": str(step.get("tool", "")),
                        "arguments": step.get("arguments"),
                        "candidate_only": True,
                    })
                    continue
            tool = str(step.get("tool", "")).strip()
            arguments = step.get("arguments")
            if tool not in allowed:
                skipped_steps.append({
                    "status": "skipped",
                    "reason": f"unsupported exploration tool: {tool or '<empty>'}",
                    "dimension": str(step.get("dimension", "")),
                    "tool": tool,
                })
                continue
            if not isinstance(arguments, dict):
                skipped_steps.append({
                    "status": "skipped",
                    "reason": "step arguments must be an object",
                    "dimension": str(step.get("dimension", "")),
                    "tool": tool,
                })
                continue
            descriptor = {
                "dimension": str(step.get("dimension", "")),
                "tool": tool,
                "arguments": arguments,
            }
            key = json.dumps(descriptor, ensure_ascii=False, sort_keys=True)
            if key in attempted_keys:
                skipped_steps.append({
                    "status": "skipped",
                    "reason": "probe was already attempted in an earlier continuation",
                    **descriptor,
                })
                continue
            if key in seen:
                skipped_steps.append({
                    "status": "skipped",
                    "reason": "duplicate probe in continuation queue",
                    **descriptor,
                })
                continue
            seen.add(key)
            if len(probes) >= max_probes:
                pending_steps.append(step)
                continue
            try:
                if tool == "find_symbol":
                    value = {"symbols": index.find_symbols(str(arguments.get("query", "")), limit=50)}
                elif tool == "find_references":
                    value = {"references": index.find_references(str(arguments.get("symbol", "")), limit=100)}
                elif tool == "find_relationships":
                    direction = str(arguments.get("direction", "both"))
                    value = {"relationships": index.find_relationships(str(arguments.get("symbol", "")), limit=100, direction=direction), "direction": direction}
                elif tool == "task_slice":
                    anchors = [str(item) for item in arguments.get("anchors", [])]
                    value = index.task_slice_pages(anchors, max_depth=3, max_edges=120, direction=str(arguments.get("direction", "both")), follow_runtime_flows=bool(arguments.get("follow_runtime_flows", False)), max_pages=1)
                elif tool == "find_tests":
                    value = {"tests": index.find_tests(str(arguments.get("symbol", "")), limit=100)}
                elif tool == "read_file":
                    raw_paths = arguments.get("paths")
                    paths = raw_paths if isinstance(raw_paths, list) else [arguments.get("path", "")]
                    if not paths or not all(str(path).strip() for path in paths):
                        raise ValueError("read_file requires non-empty paths")
                    if len(paths) > 100:
                        raise ValueError("read_file accepts at most 100 paths")
                    page = arguments.get("page", False)
                    if type(page) is not bool:
                        raise ValueError("read_file.page must be a boolean")
                    start_line = int(arguments.get("start_line", 1))
                    raw_end = arguments.get("end_line")
                    end_line = int(raw_end) if raw_end is not None else None
                    files = []
                    for raw_path in paths:
                        path, _ = index.workspace.require_readable(str(raw_path))
                        options = {"start_line": start_line, "end_line": end_line,
                                   "encodings": config.runtime.encoding_fallbacks,
                                   "max_bytes": max(1_000, config.runtime.max_tool_output_chars - 2_000)
                                   if page else 256_000}
                        if page:
                            snapshot, _content, returned_end = index.workspace.read_text_page(
                                path, **options, max_chars=max(0, config.runtime.max_tool_output_chars - 1_024
                                                              - len(json.dumps(path, ensure_ascii=False))),
                            )
                        else:
                            snapshot, _content = index.workspace.read_text(path, **options)
                        expected = arguments.get("expected_sha256")
                        if expected is not None and expected != snapshot.sha256:
                            raise ValueError("read_file source changed since the investigation step")
                        total = len(decode_text(snapshot.content or b"", config.runtime.encoding_fallbacks).splitlines())
                        if not page:
                            returned_end = min(end_line if end_line is not None else total, total)
                        file_item = {
                            "path": snapshot.path, "sha256": snapshot.sha256,
                            "read_range": {"start_line": start_line, "end_line": returned_end,
                                           "total_lines": total, "complete": start_line == 1 and returned_end >= total,
                                           "response_truncated": False},
                        }
                        if page and returned_end < total and returned_end < (end_line or total):
                            continuation = {
                                "path": snapshot.path, "start_line": returned_end + 1, "page": True,
                                "expected_sha256": snapshot.sha256,
                                **({"end_line": end_line} if end_line is not None else {}),
                            }
                            file_item["next_read"] = continuation
                            pending_steps.append({**step, "arguments": continuation})
                        files.append(file_item)
                    value = {"files": files, "file_hashes": {file["path"]: file["sha256"] for file in files},
                             "count": len(files)}
                elif tool == "git_history":
                    value = _run_bounded_git_history(
                        root, index.workspace, arguments, config
                    )
                elif tool == "search":
                    query = str(arguments.get("query", "")).strip()
                    matches = []
                    if query:
                        for path in index.workspace.iter_files():
                            if path.endswith((".json", ".jsonl", ".ndjson")) or path.startswith((".agent/", "understanding-")):
                                continue
                            try:
                                _snapshot, content = index.workspace.read_text(path, max_bytes=120_000)
                            except Exception:
                                continue
                            for line_no, line in enumerate(content.splitlines(), 1):
                                if query.casefold() in line.casefold():
                                    matches.append({"path": path, "line": line_no, "text": line[:500]})
                                    if len(matches) >= 100:
                                        break
                            if len(matches) >= 100:
                                break
                    file_hashes = {}
                    for match in matches:
                        path = str(match.get("path", "")).replace("\\", "/").strip()
                        if not path or path in file_hashes:
                            continue
                        try:
                            file_hashes[path] = index.workspace.hash_file(path)
                        except Exception:
                            # The match remains useful for diagnostics, but a
                            # strict audit will reject it without a hash.
                            continue
                    value = {
                        "matches": matches,
                        "file_hashes": file_hashes,
                        "query": query,
                        "truncated": len(matches) >= 100,
                    }
                else:
                    dependency_path = str(arguments.get("path", "")).strip()
                    value = {
                        "dependencies": index.find_dependencies(dependency_path, limit=100),
                        "query": dependency_path,
                        "file_hashes": {
                            dependency_path: index.workspace.hash_file(dependency_path)
                        }
                        if dependency_path
                        else {},
                    }
                probe = {
                    **descriptor,
                    "status": "completed",
                    "result": value,
                    "evidence_ref": f"deterministic-exploration:{tool}:{len(probes) + 1}",
                    "source": step.get("source", "controller"),
                    "critic_finding_id": step.get("critic_finding_id"),
                }
                if candidate_only:
                    probe["candidate_only"] = True
                    probe["qualification"] = candidate_navigation_qualification(
                        arguments, value
                    )
                probes.append(probe)
                attempted_keys.add(key)
                if step.get("source") == "understanding_critic":
                    followup_results.append({
                        "critic_finding_id": step.get("critic_finding_id"),
                        "status": probes[-1].get("status"),
                        "evidence_ref": probes[-1].get("evidence_ref"),
                    })
            except (AgentError, ValueError, OSError, KeyError) as exc:
                failed_probe = {**descriptor, "status": "failed", "error": str(exc)}
                if candidate_only:
                    failed_probe["candidate_only"] = True
                probes.append(failed_probe)
                # A failed read-only probe is still an attempted investigation
                # and remains in the immutable history.  Keep it out of the
                # queue so a continuation cannot spin on the same failure.
                attempted_keys.add(key)
        # Keep only work that was not consumed by this or an earlier
        # continuation. The immutable probe history is the replay log; this
        # list is strictly the pending queue.
        steps = pending_steps
        history = artifact.get("deterministic_exploration")
        history_items = history if isinstance(history, list) else []
        artifact["deterministic_exploration"] = [*history_items, {
            "protocol": DETERMINISTIC_EXPLORATION_PROTOCOL,
            "max_probes": max_probes,
            "probes": probes,
            "skipped_steps": skipped_steps,
        }]
        # Persist generated follow-ups so the next command can continue from
        # the controller's queue instead of reconstructing it from prose.
        artifact["next_exploration"] = steps
        # Feed only successful, bounded probe metadata into the controller-owned
        # evidence map.  The probe result is evidence for a duty, not a model
        # conclusion, so this never changes verified/exploration_complete.
        coverage = artifact.get("exploration_coverage")
        coverage_map = dict(coverage) if isinstance(coverage, dict) else {}
        evidence_by_dimension = coverage_map.get("evidence_by_dimension")
        evidence_map = {
            str(key): list(value) if isinstance(value, list) else []
            for key, value in evidence_by_dimension.items()
        } if isinstance(evidence_by_dimension, dict) else {}
        for probe in probes:
            if probe.get("status") != "completed":
                continue
            dimension = str(probe.get("dimension", "")).strip()
            evidence_dimension = (
                "candidate_navigation"
                if probe.get("candidate_only") is True
                else dimension
            )
            if not dimension:
                continue
            result = probe.get("result")
            if not isinstance(result, dict):
                continue
            relationships = result.get("relationships", [])
            symbols = result.get("symbols", [])
            tests = result.get("tests", [])
            references = result.get("references", [])
            files = result.get("files", [])
            commits = result.get("commits", [])
            count = sum(
                len(value)
                for value in (relationships, symbols, tests, references, files, commits)
                if isinstance(value, list)
            )
            tool = str(probe.get("tool", "")).strip()
            raw_relationship_refs = [
                {
                    "src_symbol": item.get("src_symbol", ""),
                    "dst_symbol": item.get("dst_symbol", ""),
                    "edge_type": item.get("edge_type", ""),
                    "file_path": item.get("file_path", ""),
                    "line": item.get("line", 0),
                    "file_hash": item.get("file_hash", ""),
                }
                for key in ("relationships", "references")
                for item in (result.get(key, []) if isinstance(result.get(key), list) else [])[:100]
                if isinstance(item, dict)
            ]
            # ``find_references`` returns every incoming edge, including
            # ordinary REFERENCES/DEFINES edges.  When a continuation probe
            # is assigned to the upstream-callers duty, keep the same
            # executable-edge contract as ToolBroker and Understanding rather
            # than turning a generic incoming reference into a caller proof.
            relationship_refs = [
                item
                for item in raw_relationship_refs
                if not (
                    tool == "find_references"
                    and dimension == "upstream_callers"
                )
                or str(item.get("edge_type", "")).upper()
                in UPSTREAM_CALLER_RELATIONSHIP_TYPES
            ]
            if tool == "find_relationships" or tool == "task_slice":
                if dimension == "forward_execution_path":
                    allowed_relationship_types = FORWARD_PATH_RELATIONSHIP_TYPES
                elif dimension == "upstream_callers":
                    allowed_relationship_types = UPSTREAM_CALLER_RELATIONSHIP_TYPES
                elif dimension == "cross_layer_path":
                    allowed_relationship_types = RELATIONSHIP_EVIDENCE_PURPOSE_TYPES[
                        "cross_layer_path"
                    ]
                else:
                    purpose = RELATIONSHIP_DIMENSION_PURPOSES.get(dimension)
                    allowed_relationship_types = (
                        RELATIONSHIP_EVIDENCE_PURPOSE_TYPES.get(purpose)
                        if purpose is not None
                        else None
                    )
                if allowed_relationship_types is not None:
                    relationship_refs = [
                        item for item in relationship_refs
                        if str(item.get("edge_type", "")).upper()
                        in allowed_relationship_types
                    ]
            file_hashes = {
                str(path).replace("\\", "/"): str(file_hash)
                for path, file_hash in (
                    result.get("file_hashes", {}).items()
                    if isinstance(result.get("file_hashes"), dict)
                    else []
                )
                if str(path).strip() and str(file_hash).strip()
            }
            base = {
                "tool": tool,
                "evidence_ref": probe.get("evidence_ref"),
            }
            entries: list[dict[str, object]] = []
            if tool == "read_file" and isinstance(files, list):
                for file_item in files[:100]:
                    if not isinstance(file_item, dict):
                        continue
                    path = str(file_item.get("path", "")).replace("\\", "/").strip()
                    file_hash = str(file_item.get("sha256", "")).strip()
                    if not path:
                        continue
                    read_range = file_item.get("read_range")
                    complete = (
                        bool(read_range.get("complete", False))
                        if isinstance(read_range, dict)
                        else False
                    )
                    read_ranges = []
                    if not complete and isinstance(read_range, dict):
                        for record in artifact["deterministic_exploration"]:
                            if not isinstance(record, dict) or not isinstance(record.get("probes"), list):
                                continue
                            for prior_probe in record["probes"]:
                                if (not isinstance(prior_probe, dict)
                                    or prior_probe.get("tool") != "read_file" or prior_probe.get("status") != "completed"
                                    or prior_probe.get("dimension") != dimension):
                                    continue
                                prior_result = prior_probe.get("result")
                                if (not isinstance(prior_result, dict)
                                    or prior_result.get("truncated") is True
                                    or not isinstance(prior_result.get("files"), list)):
                                    continue
                                for prior_file in prior_result["files"]:
                                    if (isinstance(prior_file, dict)
                                        and prior_file.get("path") == path and prior_file.get("sha256") == file_hash
                                        and isinstance(prior_file.get("read_range"), dict)):
                                        read_ranges.append({"metadata": prior_file["read_range"]})
                        from myagent.policy import EvidenceGate
                        complete = EvidenceGate._reads_cover_file(read_ranges)
                    if not complete:
                        # Keep partial pages in the immutable history; they
                        # cannot claim dimension coverage until every line
                        # of this same source revision has been returned.
                        continue
                    entries.append({
                        **base,
                        "kind": "file_read",
                        "path": path,
                        "file_hash": file_hash,
                        "file_hashes": {path: file_hash} if file_hash else {},
                        "complete": complete,
                        **({"read_ranges": [read["metadata"] for read in read_ranges]} if read_ranges else {}),
                    })
            elif tool in {"git_history", "search", "find_dependencies"}:
                purpose = (
                    "git_history"
                    if tool == "git_history"
                    else str(probe.get("arguments", {}).get("purpose", ""))
                    or ("dependencies" if tool == "find_dependencies" else dimension)
                )
                query = str(probe.get("arguments", {}).get("query", "")).strip()
                if not query:
                    query = ",".join(
                        str(path).replace("\\", "/")
                        for path in result.get("paths", [])
                        if str(path).strip()
                    )
                if not query and tool == "find_dependencies":
                    query = str(probe.get("arguments", {}).get("path", "")).strip()
                entry = {
                    **base,
                    "kind": "search",
                    "purpose": purpose,
                    "query": query,
                    "result_count": len(commits)
                    if tool == "git_history" and isinstance(commits, list)
                    else (
                        len(result.get("matches", []))
                        if isinstance(result.get("matches"), list)
                        else len(result.get("dependencies", []))
                        if isinstance(result.get("dependencies"), list)
                        else count
                    ),
                    "matches": result.get("matches", [])[:100]
                    if isinstance(result.get("matches"), list)
                    else [],
                    "file_hashes": file_hashes,
                }
                if isinstance(result.get("relationships"), list):
                    entry["relationships"] = relationship_refs
                for key in ("paths", "max_count", "repository_head", "commits"):
                    if key in result:
                        entry[key] = result.get(key)
                entries.append(entry)
            elif tool in {"find_relationships", "find_references", "task_slice"}:
                relationship_direction = result.get("direction")
                if tool == "find_references":
                    # The index adapter is intrinsically an incoming query;
                    # preserve that direction in continuation evidence so a
                    # caller-duty audit does not have to infer it from the
                    # tool name.
                    relationship_direction = "incoming"
                if relationship_refs:
                    entries.append({
                        **base,
                        "kind": "task_slice",
                        "relationship_count": len(relationship_refs),
                        "direction": relationship_direction or "both",
                        "relationships": relationship_refs,
                    })
                else:
                    query = str(probe.get("arguments", {}).get("symbol", "")).strip()
                    if not query:
                        raw_anchors = probe.get("arguments", {}).get("anchors", [])
                        if isinstance(raw_anchors, list):
                            query = ",".join(str(anchor).strip() for anchor in raw_anchors if str(anchor).strip())
                    entries.append({
                        **base,
                        "kind": "search",
                        "purpose": "references" if tool == "find_references" else dimension,
                        "query": query or dimension,
                        "result_count": len(relationship_refs),
                        "direction": relationship_direction,
                        "matches": [],
                        "file_hashes": file_hashes,
                        "relationship_refs": relationship_refs,
                        "relationships": relationship_refs,
                    })
            elif tool == "find_tests":
                if isinstance(tests, list) and tests:
                    entries.append({
                        **base,
                        "kind": "indexed_tests",
                        "count": len(tests),
                    })
            elif tool == "find_symbol" and isinstance(symbols, list):
                if probe.get("candidate_only") is True:
                    # Candidate qualification is persisted as separately
                    # auditable navigation evidence. It cannot satisfy the
                    # entry-point checklist or become a graph anchor.
                    qualification = probe.get("qualification")
                    if (
                        isinstance(qualification, dict)
                        and qualification.get("binding_valid") is True
                    ):
                        exact_symbols = qualification.get("symbols", [])
                        entries.append({
                            **base,
                            "kind": "candidate_symbols",
                            "candidate_only": True,
                            "qualification": dict(qualification),
                            "count": len(exact_symbols)
                            if isinstance(exact_symbols, list)
                            else 0,
                            "symbols": [
                                dict(item) for item in exact_symbols[:8]
                                if isinstance(item, dict)
                            ]
                            if isinstance(exact_symbols, list)
                            else [],
                        })
                else:
                    entries.append({
                        **base,
                        "kind": "indexed_symbols",
                        "count": len(symbols),
                        "symbols": [dict(item) for item in symbols[:100] if isinstance(item, dict)],
                    })
            for entry in entries:
                # `relationship_refs` is retained for compatibility with tool
                # payloads; `relationships` is the canonical audit field.
                if relationship_refs and "relationships" not in entry:
                    entry["relationship_refs"] = relationship_refs
                evidence_map.setdefault(evidence_dimension, []).append(entry)
        coverage_map["evidence_by_dimension"] = evidence_map
        coverage_map["continuation_probe_count"] = sum(
            len(value) for value in evidence_map.values()
        )
        artifact["exploration_coverage"] = coverage_map
        manifest = {
            "algorithm": "sha256-canonical-json-v1",
            "sha256": hashlib.sha256(
                json.dumps(evidence_map, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "dimensions": sorted(evidence_map),
            "entry_count": sum(len(value) for value in evidence_map.values()),
        }
        # Keep the manifest in the same location consumed by the strict audit.
        coverage_map["evidence_manifest"] = manifest
        artifact["exploration_coverage"] = coverage_map
        artifact["exploration_continuation"] = {
            "protocol": "myagent-exploration-continuation-v1",
            "probe_count": len(probes),
            "remaining_step_count": len(steps),
            "verified_unchanged": bool(artifact.get("verified", False)),
            "exploration_complete_unchanged": bool(artifact.get("exploration_complete", False)),
            "critic_followup_results": followup_results,
        }
        artifact["exploration_continuation"]["critic_followup_count"] = sum(
            1 for step in steps
            if isinstance(step, dict) and step.get("dimension") == "critic_followup"
        )
        artifact["exploration_continuation"]["index_fingerprint"] = _continuation_index_fingerprint(index)
        _validate_continuation_artifact(root, artifact)
        destination = None
        if output_value:
            output_path = Path(output_value)
            if output_path.is_absolute():
                resolved_output = output_path.resolve()
                relative_output = None
                for base in (root.resolve(), storage_root.resolve() if storage_root else None):
                    if base is None:
                        continue
                    try:
                        relative_output = resolved_output.relative_to(base).as_posix()
                        break
                    except ValueError:
                        continue
                if relative_output is None:
                    raise ConfigError(
                        "Artifact output must be inside the repository or the external storage root"
                    )
                output_value = relative_output
            destination = _read_only_artifact_output_path(root, config.protected_paths, output_value, storage_root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {
            "artifact": str(destination or artifact_path),
            "probe_count": len(probes),
            "skipped_count": len(skipped_steps),
            "skipped_steps": skipped_steps,
            "probes": probes,
            "critic_followup_count": artifact["exploration_continuation"].get("critic_followup_count", 0),
            "critic_followup_results": artifact["exploration_continuation"].get(
                "critic_followup_results", []
            ),
            "index_fingerprint": artifact["exploration_continuation"].get("index_fingerprint", ""),
            "verified": bool(artifact.get("verified", False)),
            "exploration_complete": bool(artifact.get("exploration_complete", False)),
        }
    finally:
        if owns_index:
            index.close()


def _continuation_index_fingerprint(index: CodeIndex) -> str:
    """Hash the indexed paths, source hashes, and analyzer versions."""
    connection = getattr(index, "_connection", None)
    if connection is None:
        return ""
    rows = connection.execute(
        "SELECT path, file_hash, index_version FROM code_files ORDER BY path"
    ).fetchall()
    canonical = json.dumps(
        [[str(row["path"]), str(row["file_hash"]), str(row["index_version"])] for row in rows],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_continuation_artifact(root: Path, artifact: dict[str, object]) -> None:
    """Reject stale or malformed continuation evidence before reusing it."""
    source = artifact.get("evidence")
    source_map = source if isinstance(source, dict) else {}
    evidence_root = str(source_map.get("root", "")).strip()
    if evidence_root:
        try:
            if Path(evidence_root).resolve() != root.resolve():
                raise ConfigError(
                    "Understanding Artifact belongs to a different project root"
                )
        except OSError as exc:
            raise ConfigError(f"Cannot validate Understanding Artifact root: {exc}") from exc
    continuation = artifact.get("exploration_continuation")
    if isinstance(continuation, dict) and str(continuation.get("index_fingerprint", "")).strip():
        # The current index is refreshed by the caller before probes execute;
        # the fingerprint is checked after refresh in the probe loop.
        fingerprint = str(continuation.get("index_fingerprint", "")).strip()
        if len(fingerprint) != 64 or any(char not in "0123456789abcdefABCDEF" for char in fingerprint):
            raise ConfigError("Understanding Artifact has an invalid index fingerprint")
    coverage = artifact.get("exploration_coverage")
    coverage_map = coverage if isinstance(coverage, dict) else {}
    by_dimension = coverage_map.get("evidence_by_dimension")
    if not isinstance(by_dimension, dict):
        by_dimension = {}
    manifest = coverage_map.get("evidence_manifest")
    if isinstance(manifest, dict):
        expected = {
            "algorithm": "sha256-canonical-json-v1",
            "sha256": hashlib.sha256(
                json.dumps(by_dimension, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "dimensions": sorted(str(key) for key in by_dimension),
            "entry_count": sum(
                len(value) for value in by_dimension.values() if isinstance(value, list)
            ),
        }
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ConfigError(
                "Understanding Artifact evidence manifest is stale or invalid; regenerate or audit the artifact before exploring"
            )

    steps = artifact.get("next_exploration", [])
    candidates = artifact.get("semantic_navigation_candidates", [])
    known_candidates = {
        str(item.get("qualified_name", "")).strip()
        for item in candidates
        if isinstance(item, dict) and str(item.get("qualified_name", "")).strip()
    }
    if isinstance(steps, list):
        for raw_step in steps:
            if not isinstance(raw_step, dict) or raw_step.get("candidate_only") is not True:
                continue
            normalized, diagnostic = _normalize_exploration_step(raw_step)
            if normalized is None or diagnostic is not None:
                continue
            candidate_error = candidate_navigation_step_error(normalized)
            if candidate_error is not None:
                raise ConfigError(f"Invalid candidate navigation step: {candidate_error}")
            query = str(normalized["arguments"].get("query", "")).strip()
            if query not in known_candidates:
                raise ConfigError(
                    "Candidate navigation query is not bound to semantic_navigation_candidates"
                )
    history = artifact.get("deterministic_exploration", [])
    if isinstance(history, list):
        for record in history:
            if not isinstance(record, dict):
                continue
            probes = record.get("probes", [])
            if not isinstance(probes, list):
                continue
            for probe in probes:
                if not isinstance(probe, dict) or probe.get("candidate_only") is not True:
                    continue
                if str(probe.get("status", "")).strip().lower() != "completed":
                    continue
                qualification = probe.get("qualification")
                if (
                    not isinstance(qualification, dict)
                    or qualification.get("candidate_only") is not True
                    or qualification.get("authorization") != "none"
                    or (
                        qualification.get("exact_match") is True
                        and qualification.get("binding_valid") is not True
                    )
                ):
                    raise ConfigError(
                        "Candidate navigation history has invalid qualification metadata"
                    )


def _understanding_summary(artifact: dict[str, object]) -> dict[str, object]:
    """Return a bounded CLI view without discarding the persisted artifact."""
    evidence = artifact.get("evidence")
    evidence_map = evidence if isinstance(evidence, dict) else {}
    task_slice = evidence_map.get("task_slice")
    task_slice_map = task_slice if isinstance(task_slice, dict) else {}
    initial_task_slice = artifact.get("initial_task_slice")
    initial_slice_map = (
        initial_task_slice if isinstance(initial_task_slice, dict) else {}
    )
    coverage = artifact.get("exploration_coverage")
    coverage_map = coverage if isinstance(coverage, dict) else {}
    unknowns = artifact.get("unknowns")
    blocking = artifact.get("blocking_unknowns")
    non_blocking = artifact.get("non_blocking_unknowns")
    next_exploration = artifact.get("next_exploration")
    next_items = next_exploration if isinstance(next_exploration, list) else []
    task_analysis = artifact.get("task_analysis")
    task_analysis_map = task_analysis if isinstance(task_analysis, dict) else {}
    initial_anchors = artifact.get("initial_anchors")
    anchor_items = initial_anchors if isinstance(initial_anchors, list) else []
    anchor_probes = (
        evidence_map.get("initial_anchor_probes")
        if isinstance(evidence_map.get("initial_anchor_probes"), list)
        else []
    )
    rejected_fuzzy_candidates: list[str] = []
    for probe in anchor_probes:
        if not isinstance(probe, dict):
            continue
        values = probe.get("rejected_fuzzy_candidates")
        if not isinstance(values, list):
            continue
        for value in values:
            text = str(value).strip()
            if text and text not in rejected_fuzzy_candidates:
                rejected_fuzzy_candidates.append(text)
                if len(rejected_fuzzy_candidates) >= 12:
                    break
        if len(rejected_fuzzy_candidates) >= 12:
            break

    def _edge_preview(value: object, limit: int = 8) -> list[dict[str, object]]:
        """Keep relationship evidence useful in CMD without claiming runtime truth."""
        if not isinstance(value, list):
            return []
        preview: list[dict[str, object]] = []
        for edge in value[:limit]:
            if not isinstance(edge, dict):
                continue
            item: dict[str, object] = {}
            for key in ("src_symbol", "dst_symbol", "edge_type", "file_path", "line"):
                value = edge.get(key)
                if value is not None and str(value).strip():
                    item[key] = value
            if item:
                preview.append(item)
        return preview

    def _cross_layer_preview(value: object, limit: int = 6) -> list[dict[str, object]]:
        if not isinstance(value, list):
            return []
        preview: list[dict[str, object]] = []
        for candidate in value[:limit]:
            if not isinstance(candidate, dict):
                continue
            item: dict[str, object] = {
                "chain_kind": candidate.get("chain_kind"),
                "layers": list(candidate.get("layers", []))[:8]
                if isinstance(candidate.get("layers"), list)
                else [],
                "completeness": candidate.get("completeness"),
                "missing_layers": list(candidate.get("missing_layers", []))[:8]
                if isinstance(candidate.get("missing_layers"), list)
                else [],
                "verification_requirement": candidate.get("verification_requirement"),
                "static_candidate": bool(candidate.get("static_candidate", True)),
                "runtime_verified": bool(candidate.get("runtime_verified", False)),
                "relationship_chain": _edge_preview(candidate.get("relationship_chain")),
            }
            preview.append(item)
        return preview

    def _behavioral_preview(value: object, limit: int = 6) -> list[dict[str, object]]:
        if not isinstance(value, list):
            return []
        preview: list[dict[str, object]] = []
        for flow in value[:limit]:
            if not isinstance(flow, dict):
                continue
            action_path = flow.get("action_path")
            observation_path = flow.get("observation_path")
            preview.append(
                {
                    "flow_kind": flow.get("flow_kind"),
                    "effect_domain": flow.get("effect_domain"),
                    "shared_resource": flow.get("shared_resource"),
                    "static_candidate": bool(flow.get("static_candidate", True)),
                    "runtime_verified": bool(flow.get("runtime_verified", False)),
                    "action_path": _edge_preview(
                        action_path.get("relationship_chain")
                        if isinstance(action_path, dict)
                        else []
                    ),
                    "observation_path": _edge_preview(
                        observation_path.get("relationship_chain")
                        if isinstance(observation_path, dict)
                        else []
                    ),
                }
            )
        return preview

    unresolved = artifact.get("unresolved_endpoints")
    unresolved_items = unresolved if isinstance(unresolved, list) else []
    unresolved_preview: list[dict[str, object]] = []
    for endpoint in unresolved_items[:12]:
        if not isinstance(endpoint, dict):
            continue
        item = {
            key: endpoint.get(key)
            for key in ("edge_type", "endpoint", "file_path", "line", "reason")
            if endpoint.get(key) is not None
        }
        if item:
            unresolved_preview.append(item)

    cross_layer_paths = artifact.get("cross_layer_paths")
    behavioral_flows = artifact.get("behavioral_flows")
    critical_relationships = artifact.get("critical_relationships")
    state_reads = artifact.get("state_reads")
    state_writes = artifact.get("state_writes")
    external_effects = artifact.get("external_effects")
    graph_coverage = artifact.get("graph_coverage")
    graph_coverage_map = graph_coverage if isinstance(graph_coverage, dict) else None

    def _bounded_strings(value: object, limit: int = 12) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item)[:500] for item in value[:limit] if str(item).strip()]

    bounded_next: list[dict[str, object]] = []
    for item in next_items[:20]:
        if not isinstance(item, dict):
            continue
        arguments = item.get("arguments")
        compact_arguments: dict[str, object] = {}
        if isinstance(arguments, dict):
            for key in ("query", "symbol", "direction", "glob"):
                value = arguments.get(key)
                if isinstance(value, (str, int, float, bool)):
                    compact_arguments[key] = value
        # Standalone deterministic artifacts use a flat ``query``/``reason``
        # shape, while model-driven controller steps use ``arguments`` and
        # ``rationale``. Preserve both forms so a summary remains executable
        # evidence rather than an empty preview.
        if not compact_arguments and isinstance(item.get("query"), (str, int, float, bool)):
            compact_arguments["query"] = item["query"]
        rationale = str(item.get("rationale") or item.get("reason") or "")[:240]
        bounded_next.append(
            {
                "priority": item.get("priority"),
                "dimension": item.get("dimension"),
                "tool": item.get("tool"),
                "rationale": rationale,
                "arguments": compact_arguments,
            }
        )
    return {
        "task_type": task_analysis_map.get("task_type"),
        "symptom": str(artifact.get("symptom", ""))[:1_000],
        "anchor_query": artifact.get("anchor_query"),
        "initial_anchors": _bounded_strings(anchor_items),
        "initial_task_slice": {
            "protocol": initial_slice_map.get("protocol"),
            "status": initial_slice_map.get("status"),
            "anchor_count": len(initial_slice_map.get("anchors", []))
            if isinstance(initial_slice_map.get("anchors"), list)
            else 0,
            "symbol_count": len(initial_slice_map.get("symbols", []))
            if isinstance(initial_slice_map.get("symbols"), list)
            else 0,
            "relationship_count": len(initial_slice_map.get("relationships", []))
            if isinstance(initial_slice_map.get("relationships"), list)
            else 0,
            "file_count": len(initial_slice_map.get("files", []))
            if isinstance(initial_slice_map.get("files"), list)
            else 0,
            "truncated": bool(initial_slice_map.get("truncated")),
        },
        "anchor_probe_count": len(anchor_probes),
        "rejected_fuzzy_candidates": rejected_fuzzy_candidates,
        "exploration_complete": bool(artifact.get("exploration_complete")),
        "verified": bool(artifact.get("verified")),
        "critic_verdict": artifact.get("critic_verdict", "not_run"),
        "unknowns": _bounded_strings(unknowns),
        "blocking_unknowns": _bounded_strings(blocking),
        "non_blocking_unknowns": _bounded_strings(non_blocking),
        "unknown_count": len(unknowns) if isinstance(unknowns, list) else 0,
        "blocking_unknown_count": len(blocking) if isinstance(blocking, list) else 0,
        "non_blocking_unknown_count": (
            len(non_blocking) if isinstance(non_blocking, list) else 0
        ),
        "exploration_coverage": {
            "required": coverage_map.get("required", 0),
            "covered": coverage_map.get("covered", 0),
            "not_applicable": coverage_map.get("not_applicable", 0),
            "missing": coverage_map.get("missing", 0),
            "ratio": coverage_map.get("ratio", 0.0),
        },
        "relationship_count": task_slice_map.get(
            "relationship_count", len(artifact.get("relationships", []))
            if isinstance(artifact.get("relationships"), list)
            else 0,
        ),
        "graph_coverage": (
            {
                "protocol": graph_coverage_map.get("protocol"),
                "status": graph_coverage_map.get("status"),
                "runtime_verified": graph_coverage_map.get("runtime_verified"),
                "relationship_count": graph_coverage_map.get("relationship_count", 0),
                "relationship_type_counts": dict(
                    graph_coverage_map.get("relationship_type_counts", {})
                    if isinstance(graph_coverage_map.get("relationship_type_counts", {}), dict)
                    else {}
                ),
                "forward_relationship_count": graph_coverage_map.get("forward_relationship_count", 0),
                "upstream_relationship_count": graph_coverage_map.get("upstream_relationship_count", 0),
                "symbol_count": graph_coverage_map.get("symbol_count", 0),
                "file_count": graph_coverage_map.get("file_count", 0),
                "covered_dimensions": list(
                    graph_coverage_map.get("covered_dimensions", [])
                    if isinstance(graph_coverage_map.get("covered_dimensions", []), list)
                    else []
                ),
                "unresolved_endpoint_count": graph_coverage_map.get("unresolved_endpoint_count", 0),
                "ambiguous_anchor_count": graph_coverage_map.get("ambiguous_anchor_count", 0),
                "ambiguous_endpoint_count": graph_coverage_map.get("ambiguous_endpoint_count", 0),
                "truncation": dict(
                    graph_coverage_map.get("truncation", {})
                    if isinstance(graph_coverage_map.get("truncation", {}), dict)
                    else {}
                ),
                "sha256": graph_coverage_map.get("sha256"),
            }
            if graph_coverage_map is not None
            else None
        ),
        "directional_path_semantics": artifact.get("directional_path_semantics"),
        "cross_layer_path_count": len(cross_layer_paths)
        if isinstance(cross_layer_paths, list)
        else 0,
        "cross_layer_paths": _cross_layer_preview(cross_layer_paths),
        "behavioral_flow_count": len(behavioral_flows)
        if isinstance(behavioral_flows, list)
        else 0,
        "behavioral_flows": _behavioral_preview(behavioral_flows),
        "critical_relationship_count": len(critical_relationships)
        if isinstance(critical_relationships, list)
        else 0,
        "critical_relationships": _edge_preview(critical_relationships),
        "state_read_count": len(state_reads) if isinstance(state_reads, list) else 0,
        "state_write_count": len(state_writes) if isinstance(state_writes, list) else 0,
        "external_effect_count": len(external_effects)
        if isinstance(external_effects, list)
        else 0,
        "unresolved_endpoint_count": len(unresolved_items),
        "unresolved_endpoints": unresolved_preview,
        "truncated": bool(task_slice_map.get("truncated")),
        "forward_truncated": bool(task_slice_map.get("forward_truncated")),
        "upstream_truncated": bool(task_slice_map.get("upstream_truncated")),
        "next_exploration": bounded_next,
        "exploration_continuation": (
            dict(artifact.get("exploration_continuation", {}))
            if isinstance(artifact.get("exploration_continuation"), dict)
            else None
        ),
        "index_fingerprint": (
            str(artifact.get("exploration_continuation", {}).get("index_fingerprint", ""))
            if isinstance(artifact.get("exploration_continuation"), dict)
            else ""
        ),
        "deterministic_exploration_count": len(
            artifact.get("deterministic_exploration", [])
        ) if isinstance(artifact.get("deterministic_exploration"), list) else 0,
        "output": artifact.get("output"),
    }


def _show_git_diff(root: Path) -> None:
    git_executable = resolve_executable("git", excluded_roots=(root,))
    if git_executable is None:
        raise AgentError("Git executable is unavailable outside the workspace")
    completed = subprocess.run(
        [git_executable, "diff", "--no-ext-diff", "--"],
        cwd=root,
        env=sanitized_environment(
            extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
        ),
        check=False,
    )
    if completed.returncode != 0:
        raise AgentError("git diff failed")


if __name__ == "__main__":
    main()
