from __future__ import annotations

import json
import os
import sqlite3
import time
import anyio
from typing import Annotated, Any, Literal
from typing_extensions import TypedDict
from myagent.errors import PolicyError

from pydantic import ConfigDict, Field, StrictBool

from . import __version__
from .engine import Engine
from . import services
from .envelope import fail, invoke
from .context_batch import SourceReads, read_context_batch
from .requirement_checks import RequirementCheck
from .patch_scope import FunctionBodyScope
from .prose import (
    CALL_CHAIN_DESCRIPTION,
    CODE_INTEL_DESCRIPTION,
    DEEP_DESCRIPTION,
    ASYNC_DEEP_DESCRIPTION,
    PROJECT_EXPERIENCE_DESCRIPTION,
    PREVIEW_DESCRIPTION,
    TASK_STATE_DESCRIPTION,
    VERIFY_CHANGE_DESCRIPTION,
    VERIFY_BEHAVIOR_DESCRIPTION,
    VERIFICATION_GUIDE,
)

# Query caches, continuation tokens and queued read work do not edit project
# files or execute repository code. Execution and lesson persistence retain
# separate non-read-only declarations below; never default every tool to read.
READ_ONLY_QUERY = {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False}
VerificationTimeout = Annotated[float, Field(ge=0.1, le=30, allow_inf_nan=False)]


class ExactTextEdit(TypedDict):
    __pydantic_config__ = ConfigDict(extra='forbid')
    before: Annotated[str, Field(min_length=1)]
    after: str


class SourceLineEdit(TypedDict):
    __pydantic_config__ = ConfigDict(extra='forbid')
    start_line: Annotated[int, Field(strict=True, ge=1)]
    end_line: Annotated[int, Field(strict=True, ge=1)]
    source_sha256: Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
    after: str


class SourceInsertion(TypedDict):
    __pydantic_config__ = ConfigDict(extra='forbid')
    insert_before_line: Annotated[int, Field(strict=True, ge=1)]
    source_sha256: Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
    insert: Annotated[str, Field(min_length=1, description='Only new indented lines. The original line is retained automatically.')]


class NamedBodyEdit(TypedDict):
    __pydantic_config__ = ConfigDict(extra='forbid')
    symbol: Annotated[str, Field(min_length=1, max_length=500)]
    source_sha256: Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
    body: str


SourceEdit = ExactTextEdit | SourceLineEdit | SourceInsertion | NamedBodyEdit


class SourceProposal(TypedDict):
    __pydantic_config__ = ConfigDict(extra='forbid')
    path: str
    edits: Annotated[list[SourceEdit], Field(min_length=1, max_length=32)]


class CheckedProposal(TypedDict):
    __pydantic_config__ = ConfigDict(extra='forbid')
    path: str
    checked_edit: str


class RetainedProposal(TypedDict):
    __pydantic_config__ = ConfigDict(extra='forbid')
    path: str
    replay_check: str
    draft_sha256: str


# Ask sessions retain complete input schemas but use concise tool roles. The
# long repair/execution prose is useful during repair, while tool discovery is
# model context in a read-only question.
ASK_TOOL_DESCRIPTIONS = {
    'source_question': 'Ask about a workflow, named function, callers, arguments, or state writes. For end-to-end questions pass the full question once. Check grouped routes, shared values and scan limits. Static candidates are not runtime bindings.',
    'find_symbols': 'Locate declarations by name; indexed mode requires a fresh complete index. mode="source" reads current source; additional_queries accepts up to three more names in the same scan/budget, query_coverage reports each spelling. path_prefix accepts a file or directory. Up to two exact short matches include implementation and bounded Python binding_dependencies. Inspect declaration_read_complete, sources and unread next entries. Navigation, never exhaustive.',
    'find_references': 'Find bounded incoming references for a symbol with file/line witnesses. Ambiguous or truncated identities remain marked.',
    'find_relationships': 'Read bounded graph edges around a symbol. Use for navigation; unresolved endpoints and incomplete pages remain explicit.',
    'impact': 'Summarize bounded impact evidence for a symbol or path, with provenance and freshness checks. Do not treat it as exhaustive.',
    'review_patch_contract': 'Read source-bound task and patch constraints. This is evidence for a proposed change, not execution.',
    'verification_status': 'Read saved verification state and requirements. This ask session does not execute tests or builds.',
    'check_repair_edits': 'Check whether a proposed edit applies to current source. No edit is written and no tests run.',
    'verify_change_intent': 'Map a declared change intent to bounded caller/import evidence. Results are navigation candidates.',
    'affected_tests': 'Find bounded candidate tests affected by changed paths or symbols. Follow continuation_token; routes are not precision and results are never exhaustive.',
    'affected_tests_submit': 'Start bounded affected-test analysis for a large repository. Poll the job; results remain non-exhaustive.',
    'affected_tests_job_status': 'Poll a bounded affected-test job. Pending is not an empty result; completed results may have continuation pages.',
    'affected_tests_preview': 'Fast one-hop affected-test preview. It is a non-exhaustive high-signal preview; use deep continuation only when needed.',
    'affected_tests_continue': 'Read the next cached affected-test page. Preserve the token and inspect each page witnesses and limits.',
    'code_context': 'Read current source, bounded helpers and optional test evidence for a path/symbol. Use answer mode for cited markers and follow next for missing lines.',
    'code_context_batch': 'Read up to 6 known source paths/symbols in one round trip. Read envelope.data.sources for cited text and envelope.data.results for source_ids and continuations. Use structuredContent or parse the text content once.',
    'investigate_change_packet': 'Use response_detail=focus for cited callers, dependencies, behavior and tests before editing. For TS interfaces use max_related=4. Check status and errors; never exhaustive.',
    'task_slice': 'Read a bounded task slice around anchors with source witnesses. It is navigation evidence, not complete coverage.',
    'status': 'Read task status and model usage. This does not inspect or validate the code index.',
    'context': 'Read bounded task context and stored project facts. This does not inspect or validate the code index.',
    'task_report': 'Read the current task report and bounded investigation metrics. No code execution occurs.',
    'memory': 'Retrieve bounded project experience and facts relevant to the question. Memories are not source proof.',
}

# These tools cannot provide graph evidence from an uninitialized database.
# Source discovery has its own live-source mode and remains available.
ASK_INDEX_TOOLS = frozenset({
    'find_relationships', 'impact', 'verify_change_intent',
    'affected_tests', 'affected_tests_submit', 'affected_tests_job_status',
    'affected_tests_preview', 'affected_tests_continue', 'task_slice',
})


def _index_metadata(engine, *, details=False):
    """Availability metadata must not queue behind background graph work."""
    build = engine.index_build_status()
    result = {'coverage': None, 'index_build': build, 'index_fingerprint': None,
              'freshness_checked': False, 'index_busy': False}
    if build['state'] == 'running' or not engine.code_lock.acquire(blocking=False):
        result.update(index_busy=True,
            next='Graph metadata is busy. Read current source with code_context; poll again later.')
        return result
    try:
        result['coverage'] = engine.index.index_coverage()
        if details:
            result.update(derivation=engine.index.index_derivation_status(),
                index_fingerprint=engine.index.index_fingerprint(),
                language_summary=engine.index.language_summary())
        return result
    finally:
        engine.code_lock.release()


def _ask_index_missing(metadata):
    # Unknown while busy is not proof that the index is missing. Keep job
    # polling available; every actual graph query still has its own guard.
    return ((metadata.get('coverage') or {}).get('status') in {'not_run', 'building'}
            or metadata['index_build']['state'] == 'running')


class ExpectedBehaviorChange(TypedDict):
    __pydantic_config__ = ConfigDict(extra='forbid')
    baseline: Any
    current: Any


LANGUAGE_CAPABILITIES = {
    "python": {
        "analyzer": "python-ast",
        "evidence_mode": "structured",
        "notes": "AST definitions/imports/calls with project-specific resolution passes.",
    },
    "javascript": {
        "analyzer": "javascript-tree-sitter-or-regex",
        "evidence_mode": "structured_or_bounded",
        "notes": "Tree-sitter when cached; otherwise conservative fallback.",
    },
    "typescript": {
        "analyzer": "typescript-tree-sitter-or-regex",
        "evidence_mode": "structured_or_bounded",
        "notes": "Tree-sitter when cached; otherwise conservative fallback.",
    },
    "vue": {
        "analyzer": "vue-tree-sitter-or-regex",
        "evidence_mode": "structured_or_bounded",
        "notes": "Template/script edges require the Vue and JS/TS parsers.",
    },
    "rust": {
        "analyzer": "rust-regex+tree-sitter-source",
        "evidence_mode": "bounded",
        "notes": "Regex index anchors are supplemented by current-source tree-sitter function extents and explicit todo/unimplemented completion sites; macro binding, type resolution, trait dispatch and behavior remain unresolved.",
    },
    "go": {
        "analyzer": "go-regex",
        "evidence_mode": "bounded",
        "notes": "Syntax-oriented anchors plus bounded local factory/concrete receiver flow; branches, unknown writes, generated code and build tags may remain unresolved.",
    },
    "c": {"analyzer": "c-regex", "evidence_mode": "bounded", "notes": "Syntax-oriented anchors only."},
    "cpp": {"analyzer": "cpp-regex", "evidence_mode": "bounded", "notes": "Syntax-oriented anchors; templates/macros may remain unresolved."},
    "java": {"analyzer": "java-regex", "evidence_mode": "bounded", "notes": "Heuristic fallback; verify compiler-level resolution manually."},
    "csharp": {"analyzer": "csharp-regex", "evidence_mode": "bounded", "notes": "Heuristic fallback; verify compiler-level resolution manually."},
}

# These languages share the same conservative fallback contract. Keeping them
# in server-info makes the limitation explicit while still giving clients a
# useful cross-language module/definition/import/call skeleton.
for _language in (
    "ruby", "php", "kotlin", "swift", "scala", "dart", "lua", "shell",
    "sql", "elixir", "erlang", "julia", "r", "perl", "groovy", "fsharp",
    "visual-basic", "pascal", "objective-c", "objective-cpp", "assembly",
    "svelte", "html", "css",
):
    if _language in {"assembly", "html", "css"}:
        LANGUAGE_CAPABILITIES[_language] = {
            "analyzer": f"{_language}-resource-only",
            "evidence_mode": "file_only",
            "notes": "File/module anchors only; no symbol or call graph is inferred.",
        }
        continue
    LANGUAGE_CAPABILITIES.setdefault(
        _language,
        {
            "analyzer": f"{_language}-regex",
            "evidence_mode": "bounded",
            "notes": (
                "Polyglot fallback emits only anchors covered by this language's "
                "patterns; import and call resolution vary by language. Macros, "
                "overloads, generated code and dynamic dispatch may remain unresolved."
            ),
        },
    )


def create_server(
    workspace: str,
    database: str | None = None,
    data_root: str | None = None,
    task_file: str | None = None,
    *,
    auto_index: bool = False,
    native_repair: bool = False,
    fixed_session: tuple[str, str, str] | None = None,
    share_reference_examples: bool = False,
    read_capture: tuple[str,str,str] | None = None,
) -> tuple[Any, Engine]:
    """Create a FastMCP stdio server and its bounded engine instance."""

    from .answer_sources import session_answer_sources
    answer_sources = session_answer_sources(workspace)
    if fixed_session and (answer_sources is not None or native_repair):
        raise ValueError('Fixed completion cannot be combined with ask or native repair')
    wire_mode = os.environ.get('MYAGENT_MCP_WIRE_MODE', 'dual').strip().casefold()
    if wire_mode not in {'dual', 'structured_only', 'content_only'}:
        wire_mode = 'dual'

    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import CallToolResult, ResourceLink, TextContent
    except Exception as exc:  # pragma: no cover - depends on the host install
        raise RuntimeError(
            "The official MCP SDK could not be imported. Install dependencies "
            "with `python -m pip install -e .`."
        ) from exc

    fixed_resources = {'myagent://task/requirements'}

    class CompactFastMCP(FastMCP):
        async def list_prompts(self):
            prompts = await super().list_prompts()
            return [p for p in prompts if p.name == 'complete-function'] if fixed_session else prompts

        async def get_prompt(self, name, arguments=None):
            if fixed_session and name != 'complete-function':
                raise ValueError('Only complete-function is available in fixed completion')
            return await super().get_prompt(name, arguments)

        async def list_resources(self):
            resources = await super().list_resources()
            return [r for r in resources if str(r.uri) in fixed_resources] if fixed_session else resources

        async def list_resource_templates(self):
            return [] if fixed_session else await super().list_resource_templates()

        async def read_resource(self, uri):
            if fixed_session and str(uri) not in fixed_resources:
                raise ValueError('Resource not issued in this fixed completion session')
            return await super().read_resource(uri)

        async def list_tools(self):
            listed = await super().list_tools()
            if fixed_session:
                descriptions = {
                    'code_context': 'Read current workspace source. Use the host path and symbol in source mode for prepared_check and the function source hash.',
                    'code_context_batch': None,
                    'preview_repair': 'Use the supplied prepared_check.arguments plus edits=[{body}]. The fixed plan binds the symbol and source hash. '
                        'Python: body contains indented statements only. Other languages: entire braced block. '
                        'Runs the trusted host checks on a copy with local permissions. On failure revise against '
                        'the original source. Only a passed verified_candidate URI is deliverable. No workspace write.',
                }
                listed = [t.model_copy(update={'description': descriptions[t.name] or t.description})
                          for t in listed if t.name in descriptions]
            if answer_sources is not None:
                # ask is a source-reading session, not a repair/execution loop.
                # Default-deny tools without an explicit read-only declaration.
                listed = [tool for tool in listed
                          if tool.annotations is not None and tool.annotations.readOnlyHint is True]
                metadata = _index_metadata(engine)
                missing = _ask_index_missing(metadata)
                if missing:
                    listed = [tool for tool in listed if tool.name not in ASK_INDEX_TOOLS]
                listed = [tool.model_copy(update={
                    'description': ASK_TOOL_DESCRIPTIONS.get(tool.name, tool.description or '')
                }) for tool in listed]
                if missing or metadata['index_busy']:
                    scoped = []
                    for tool in listed:
                        if tool.name == 'find_symbols':
                            properties = dict(tool.inputSchema.get('properties', {}))
                            properties['mode'] = {**properties['mode'], 'default': 'source'}
                            tool = tool.model_copy(update={
                                'inputSchema': {**tool.inputSchema, 'properties': properties},
                                'description': 'Locate current-source declarations with file/line/hash evidence. '
                                    'Defaults to source when the index is missing or busy. path_prefix accepts a file or directory. '
                                    'Up to two exact short matches include implementation and bounded Python '
                                    'binding_dependencies. Inspect declaration_read_complete and unread next '
                                    'entries. Navigation, never exhaustive.'})
                        scoped.append(tool)
                    listed = scoped
            for tool in listed:
                tool.inputSchema = {**tool.inputSchema, 'additionalProperties': False}
            if wire_mode == 'content_only':
                # The SDK enforces outputSchema even when the JSON is already in a text block.
                listed = [tool.model_copy(update={'outputSchema': None}) for tool in listed]
            return listed

        async def call_tool(self, name, arguments):
            attempt = None
            if fixed and name == 'preview_repair':
                from .repair_recovery import begin_fixed_preview, finish_fixed_preview
                attempt = begin_fixed_preview(engine, fixed['arguments']['replay_check'])
            listed = await self.list_tools()
            tool = next((tool for tool in listed if tool.name == name), None)
            if fixed_session and tool is None:
                envelope = fail('TOOL_NOT_AVAILABLE', 'Fixed completion permits only source reads and its pinned preview.')
                return CallToolResult(isError=True, structuredContent=envelope,
                    content=[TextContent(type='text', text=json.dumps(envelope))])
            if answer_sources is not None and tool is None:
                envelope = fail('TOOL_NOT_AVAILABLE',
                    'Tool unavailable in this read-only question or current index state. '
                    'Use code_context or find_symbols(mode="source") for current source; '
                    'myagent://index/status reports graph availability. Execution and lesson writes are unavailable.')
                return CallToolResult(isError=True, structuredContent=envelope,
                    content=[TextContent(type='text', text=json.dumps(envelope, ensure_ascii=False,
                                                                    separators=(',', ':')))])
            if (answer_sources is not None and name == 'find_symbols' and tool is not None
                    and isinstance(arguments, dict) and 'mode' not in arguments
                    and tool.inputSchema.get('properties', {}).get('mode', {}).get('default') == 'source'):
                arguments = {**arguments, 'mode': 'source'}
            # FastMCP's argument models can silently ignore unknown keys. Reject
            # them before defaults turn a misspelled query into a different one,
            # or a write tool executes with an ignored constraint.
            if isinstance(arguments, dict):
                if tool is not None:
                    allowed = set(tool.inputSchema.get('properties', {}))
                    unknown = set(arguments) - allowed
                    if unknown:
                        envelope = fail('INVALID_ARGUMENT',
                            'Unknown argument names. Retry using the declared tool parameters.',
                            details={'unknown_arguments': sorted(str(key)[:100] for key in unknown)[:12],
                                     'allowed_arguments': sorted(allowed)})
                        return CallToolResult(isError=True, structuredContent=envelope,
                            content=[TextContent(type='text', text=json.dumps(envelope, ensure_ascii=False,
                                                                            separators=(',', ':')))])
            result = await super().call_tool(name, arguments)
            if attempt and isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
                finish_fixed_preview(engine, attempt, result[1])
            # Keep both MCP representations; large passing details remain available
            # as a recorded resource without another probe/model round trip.
            if isinstance(result, tuple) and len(result) == 2:
                content, structured = result
                if (isinstance(structured, dict) and {'data', 'provenance', 'error'} <= structured.keys()
                        and len(content) == 1 and isinstance(content[0], TextContent)):
                    if answer_sources is not None:
                        from .answer_rendering import marker_only_evidence
                        if (structured.get('data') or {}).get('sources'):
                            structured = {**structured, 'data': marker_only_evidence(structured['data'])}
                    if name == 'find_symbols':
                        from .source_discovery_response import bounded_source_discovery
                        structured = bounded_source_discovery(structured)
                    if answer_sources is not None:
                        answer_sources.record(structured)
                    if name in {'verify_behavior','verify_tests','verify_build','preview_repair'}:
                        from .candidate_response import candidate_repair_action
                        structured = candidate_repair_action(structured, engine)
                    if name in {'verify_behavior','verify_build','preview_repair'} and (arguments or {}).get('response_detail') != 'full':
                        from .candidate_response import compact_candidate_response
                        structured = compact_candidate_response(engine,structured)
                    if name in {'affected_tests', 'affected_tests_continue', 'affected_tests_job_status'}:
                        from .impact_response import compact_impact_response
                        structured = compact_impact_response(engine, structured)
                    blocks = [TextContent(type='text', text=json.dumps(structured, ensure_ascii=False,
                                                                       separators=(',', ':')))]
                    data = structured.get('data') or {}
                    delivery = data.get('verified_candidate')
                    details = data.get('verification_details')
                    nested_result = data.get('result')
                    nested_data = nested_result.get('data') if isinstance(nested_result, dict) else None
                    impact = data.get('impact_details') or (nested_data.get('impact_details') if isinstance(nested_data, dict) else None)
                    if impact:
                        blocks.append(ResourceLink(type='resource_link', uri=impact['uri'],
                            name='Deep impact query diagnostics', mimeType='application/json',
                            description='Original page including diagnostic samples. Reading rechecks freshness '
                                        'without repeating traversal. Follow continuation_token for further tests.'))
                    if details:
                        if fixed_session:
                            fixed_resources.add(details['uri'])
                        blocks.append(ResourceLink(type='resource_link',uri=details['uri'],
                            name='Recorded candidate verification details',mimeType='application/json',
                            description='Original observation packet. Reading executes no checks and does not '
                                        'refresh its evidence. This is not a deliverable candidate.'))
                    if (name in {'verify_behavior','verify_tests','verify_build','preview_repair'} and
                            not structured.get('error') and data.get('status') == 'passed' and delivery):
                        if fixed_session:
                            fixed_resources.add(delivery['uri'])
                        blocks.append(ResourceLink(type='resource_link', uri=delivery['uri'],
                            name=delivery.get('path') or 'Verified source file set', mimeType='application/json',
                            description='Exact tested candidate code, edits and selected verification results. '
                                        'Read before applying; source/runtime changes or expiration invalidate it.'))
                    if wire_mode == 'structured_only':
                        # Structured MCP clients already receive the complete
                        # JSON value. Keep resource links (deep pages and
                        # deliveries) in content, but omit the duplicate text
                        # serialization that otherwise doubles the wire size.
                        links = [block for block in blocks if not isinstance(block, TextContent)]
                        return links, structured
                    if wire_mode == 'content_only':
                        return blocks, None
                    return blocks, structured
            return result

    engine = Engine(workspace, database, data_root=data_root, task_file=task_file)
    engine.read_only_session = answer_sources is not None
    fixed = None
    if read_capture:
        from .required_preview import bind_readonly_examples
        try:
            if not share_reference_examples or fixed_session or native_repair or answer_sources is not None:
                raise ValueError('Read-only examples require explicit sharing in a standard session')
            engine.shared_capture = bind_readonly_examples(engine,*read_capture)
        except Exception:
            engine.close()
            raise
    if fixed_session:
        from .required_preview import fixed_completion
        try:
            fixed = fixed_completion(engine, *fixed_session, share_reference_examples=share_reference_examples)
        except Exception:
            engine.close()
            raise
    initial_coverage = engine.index.index_coverage()
    build_started = engine.start_background_index() if auto_index else False
    if build_started:
        readiness_note = (
            'No code index is ready yet; an initial code index is being built in a separate process '
            '(at most 1000 files and a 15-second worker budget). '
            'Use code_context for current source, declarations and import-source navigation immediately; '
            'Read myagent://index/status for progress. Full graph queries require complete coverage; '
            'Saved progress resumes on the next startup. For full indexing now, run index --resume '
            'and restart the server; partial/timed-out results are not full graph evidence. '
        )
    elif initial_coverage.get('status') == 'not_run':
        readiness_note = (
            'No code index is ready. Use source_question for workflows, find_symbols and find_references for source candidates, '
            'and code_context for current source. Only graph-specific queries require indexing. '
        )
    else:
        readiness_note = (
            'Indexed tools still validate freshness on every request. After edits, code_context auto mode '
            'can return current-file source without rebuilding; graph tools still require fresh indexes. '
        )
    readiness_note += ('' if answer_sources is not None else
        'review_patch_contract for edits, verify_behavior for typed input/output comparisons, verify_build for installed compiler checks and verify_tests for original assertions. '
    )
    readiness_note += (
        'Graph tools require an index; code_context auto mode works without one. '
        'If the file is unknown, find_symbols(mode="source") provides bounded current-source declaration navigation. '
    )
    mcp = CompactFastMCP(
        "myagent-code-intelligence",
        instructions=(f"Target: {fixed['allowed_function_bodies'][0]}. Read code_context only for missing facts. "
                      'Task: myagent://task/requirements. Use prepared_check.arguments '
                      'plus edits=[{body}] with preview_repair. Only a passed candidate URI is deliverable. '
                      'No workspace edits.' if fixed else (
            ('Read-only source question session. Use the current-source excerpts already supplied in the question. '
             'For missing facts, locate unknown paths with find_symbols(mode="source") and read with '
             'code_context(response_detail="answer"). For multiple known files use code_context_batch. '
             'Read its data.sources for numbered source and data.results for coverage and version-bound next reads. '
             'Follow the continuation for a missing premise. Graph tools supply bounded navigation '
             'candidates, not proof of exhaustive coverage. Tests/builds, repair execution and lesson writes '
             'are unavailable in this session. Read original assertions without executing them. Keep each MCP '
             'inspection bounded; do not print several complete tool results through one exec output. '
             + readiness_note) if answer_sources is not None else (
            'Use compact tool responses; request full only for a specific missing fact. Use code_context, review_patch_contract, verify_behavior; preserve existing state with relation=preserves and action_source. '
            'For a change investigation with known paths or symbols, call investigate_change_packet first; it combines current source, symbol identity, impact and affected-test candidates in one bounded response. Inspect every section error/provenance before editing. '
            'For a known repair target use code_context(response_detail="repair") to read source/failures. '
            'For workspace-wide failures call verification_status(mode="requirements"). '
            'For named function, caller and argument questions start with source_question. Use code_context(response_detail="answer") for missing source. For completion use code_context to inspect the target and helpers. '
            'When existing state must survive an action, start with a populated object and use relation=preserves with action_source. Use the task to set required values. Replay saved inputs and failed checks. '
            'For a proposed patch, use preview_repair with the saved batch if execution is permitted. '
            'After reviewing a passed verified-candidate resource, apply it only when the user explicitly requests '
            'write-back, by calling apply_candidate with the exact delivery reference and confirm=true; otherwise '
            'leave the candidate unapplied. '
            'For original Python tests, verify_tests runs their unchanged assertions without a custom probe; '
            'use mode=repair if those tests already fail on HEAD. '
            'When the host owns execution, return the candidate for checking and use the actual failures on the next edit. '
            'Use the tools exposed by this MCP server through the client tool interface; no host-specific discovery helper is required. '
            'Verification tools already check proposed edit applicability; do not add a separate inspection call unless its evidence is needed. '
            + readiness_note +
            ('Host task text is attached: use exact complete clauses from code_context.task_requirements in checks.requirement. '
             if engine.task_requirements else '')
            )
        )),
    )

    @mcp.resource('myagent://candidate/{reference}', name='verified-candidate',
                  description='Exact verified candidate code, edits and check scope. Saved delivery2 references survive restart while retained; stale, evicted or expired references are rejected. Reading does not execute tests.',
                  mime_type='application/json')
    def verified_candidate(reference: str) -> str:
        from .candidate_delivery import read_delivery
        return json.dumps(read_delivery(engine, reference), ensure_ascii=False, separators=(',', ':'))

    @mcp.tool(annotations={'readOnlyHint': False, 'destructiveHint': True, 'openWorldHint': False},
              description=(
                  'Apply an already verified candidate to the original workspace. This is the only write-back path: '
                  'first read the delivery resource and then call with confirm=true and its candidate URI or delivery2 reference. '
                  'The server rechecks task/source/runtime/check obligations after staging and source hashes before '
                  'each per-file atomic replacement; stale or unresolved candidates are rejected. Multi-file writes '
                  'are sequential, not one atomic transaction. On failure, rollback preserves concurrent editor changes; '
                  'if restoration fails, APPLY_RECOVERY_REQUIRED includes retained original backup paths. '
                  'This does not establish complete task correctness or run new tests.'
              ))
    def apply_candidate(reference: str, confirm: StrictBool = False) -> dict[str, Any]:
        if confirm is not True:
            return fail('CONFIRMATION_REQUIRED',
                        'Pass confirm=true only after reviewing the verified candidate resource and its check scope.')
        try:
            from .candidate_delivery import ApplyRecoveryError, apply_delivery
            result = apply_delivery(engine, reference)
            return {'data': result, 'provenance': [], 'error': None}
        except ApplyRecoveryError as exc:
            return fail('APPLY_RECOVERY_REQUIRED', str(exc), details=exc.details)
        except (ValueError, KeyError, OSError, sqlite3.Error, PolicyError) as exc:
            return fail('APPLY_REJECTED', str(exc))

    @mcp.tool(annotations={'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': True},
              description=(
                  'Recover a retained native repair draft after a client timeout or failed exit. '
                  'The reference is printed by the repair host as recovery1.<sha256>; it is bound to the '
                  'original workspace, HEAD, task, source files, runtime and complete fixed check plan. '
                  'This tool never writes the workspace and never treats the draft as verified. '
                  'Pass allow_verification=true only when you explicitly authorize execution of that original '
                  'plan. A passed result returns a new verified candidate URI; failed, stale or incomplete '
                  'checks return an error and leave the draft unverified. The default check timeout is 30 seconds '
                  'per command and cannot exceed 30 seconds.'
              ))
    def recover_repair(
        recovery_ref: str,
        allow_verification: StrictBool = False,
        timeout_seconds: Annotated[float, Field(ge=0.1, le=30.0, allow_inf_nan=False, strict=True)] = 30.0,
    ) -> dict[str, Any]:
        if allow_verification is not True:
            return fail('CONFIRMATION_REQUIRED',
                        'Pass allow_verification=true to execute the retained original fixed checks.')
        try:
            from .repair_recovery import recover_draft
            result = recover_draft(engine, recovery_ref, timeout_seconds=timeout_seconds)
            return {'data': {'candidate_uri': result['candidate_uri'], 'recovered_from': recovery_ref,
                             'status': 'passed', 'applied': False, 'task_complete': result['task_complete']},
                    'provenance': [], 'error': None}
        except (ValueError, KeyError, OSError, sqlite3.Error, PolicyError) as exc:
            return fail('RECOVERY_REJECTED', str(exc))

    @mcp.resource('myagent://verification/candidate/{reference}',mime_type='application/json',
                  description='Original candidate tool reply, retained briefly. Read-only historical observation, not a fresh verification.')
    def candidate_evidence(reference: str) -> str:
        from .candidate_response import read_candidate_evidence
        return json.dumps(read_candidate_evidence(engine,reference),ensure_ascii=False)

    @mcp.resource('myagent://verification/inputs/{reference}', mime_type='application/json',
                  description='Original saved check inputs without reexecution. Historical definition, not a current verification.')
    def saved_check_inputs(reference: str) -> str:
        from .candidate_response import read_check_inputs
        return json.dumps(read_check_inputs(engine, reference), ensure_ascii=False, separators=(',', ':'))

    @mcp.resource('myagent://impact/details/{reference}', mime_type='application/json',
                  description='Original deep-query page and diagnostics, with current workspace freshness checked.')
    def impact_details(reference: str) -> str:
        from .impact_response import read_impact_details
        return json.dumps(read_impact_details(engine, reference), ensure_ascii=False, separators=(',', ':'))

    @mcp.resource('myagent://task/requirements', name='task-requirements',
                  description='Exact host-supplied task clauses and their file/line witnesses; no inferred expected behavior.',
                  mime_type='application/json')
    def task_requirements() -> str:
        return json.dumps(engine.task_requirements.summary(max_chars=64000) if engine.task_requirements
                          else {'status': 'not_attached', 'next': 'Start with --task-file <UTF-8 task text> to bind checks to original clauses.'},
                          ensure_ascii=False)

    @mcp.resource('myagent://verification/guide', name='verification-guide',
                  description='Detailed verification inputs, snapshot rules and observation limits. Read when a parameter or diagnostic needs explanation.',
                  mime_type='text/plain')
    def verification_guide() -> str:
        return VERIFICATION_GUIDE + '\n\nCandidate replay and edit forms:\n' + preview_repair_guide

    @mcp.resource(
        "myagent://server/info",
        name="server-info",
        description="Read-only capability and evidence-boundary information for this server.",
        mime_type="application/json",
    )
    def server_info() -> str:
        from .parser_setup import parser_status
        metadata = _index_metadata(engine)
        missing = _ask_index_missing(metadata)
        return json.dumps(
            {
                "name": "myagent-code-intelligence",
                "version": __version__,
                "protocol": "MCP stdio",
                "index_coverage": metadata['coverage'],
                "index_build": metadata['index_build'],
                "index_busy": metadata['index_busy'],
                "session_mode": "read_only_ask" if answer_sources is not None else "full",
                "wire_mode": wire_mode,
                **({'tool_availability': {
                    'hidden_without_index': sorted(ASK_INDEX_TOOLS) if missing else [],
                    'symbol_default': 'source' if missing or metadata['index_busy'] else 'auto',
                    'scope': 'Uninitialized graph tools are omitted in this question session; source tools remain. '
                             'An initialized index still requires each tool freshness/coverage guard.'}}
                   if answer_sources is not None else {}),
                "verification": ("Execution tools are unavailable in this read-only ask session. Saved observations may be read, but no new test/build results are produced."
                    if answer_sources is not None else "verify_behavior compares HEAD/current probes or explicitly checks current-only requirements with separate receipts; verify_tests executes original pytest assertions on HEAD/current snapshots; verify_build runs an installed compiler/build argv and requires exit zero. Candidate failures remain obligations across runtimes. review_patch_contract reads source-bound results. The local verify-contract CLI remains available."),
                "capabilities": {
                    "tools": "deterministic code intelligence, task state, project experience",
                    "resources": "server info, index metadata, original task clauses and verification guide",
                    "prompts": "evidence-bound change investigation workflow",
                },
                "evidence_boundary": (
                    "Code claims require checked file/line provenance. Source-mode witnesses do not require an index. Bounded results "
                    "are never exhaustive and must not be treated as proof of no impact."
                ),
                "claim_policy": {
                    "universal_language_project_improvement": "unsupported",
                    "reason": (
                        "This server provides repository evidence, not a model-quality "
                        "guarantee. Language coverage and analyzer strength vary by index."
                    ),
                    "required_for_improvement_claim": [
                        "same-model same-task baseline and MCP comparison",
                        "at least three repetitions per arm",
                        "language/project-stratified tasks",
                        "first-pass, touch-point recall, and regression metrics",
                    ],
                },
                "language_capabilities": LANGUAGE_CAPABILITIES,
                "historical_sample_caveat": (
                    "Python path-heuristic evidence share was 0.2%-3.5%; one Node/JS run used "
                    "heuristic candidates for approximately 33% of test files. Different denominators; "
                    "not language-wide recall or precision. Consult current index metadata for this repository."
                ),
                "parsers": parser_status(),
            },
            ensure_ascii=False,
        )

    @mcp.resource(
        "myagent://index/status",
        name="index-status",
        description="Read index derivation, coverage, and fingerprint metadata without a full freshness scan.",
        mime_type="application/json",
    )
    def index_status() -> str:
        return json.dumps(
            {
                **_index_metadata(engine, details=True),
                "freshness_action": "Use strict code-intelligence tools or check for a full workspace freshness verdict.",
            },
            ensure_ascii=False,
        )

    async def preload_change(requirement, paths=(), symbols=()):
        packet = await anyio.to_thread.run_sync(lambda: services.investigate_change_packet(
            engine, requirement=requirement, changed_paths=paths, changed_symbols=symbols))
        if packet['error']:
            raise ValueError(packet['error']['code'] + ': ' + packet['error']['message'])
        if answer_sources is not None:
            answer_sources.record(packet)
        from .change_discovery import change_prompt
        return change_prompt(packet['data'])

    @mcp.prompt(
        name="investigate-change",
        title="Investigate a code change",
        description="Preload current source evidence from a requirement and optional newline-separated paths or symbols.",
    )
    def investigate_change(
        changed_paths: str = "",
        changed_symbols: str = "",
        requirement: str | None = None,
    ):
        if requirement is not None:
            return preload_change(requirement, changed_paths.strip().splitlines(), changed_symbols.strip().splitlines())
        paths = changed_paths.strip() or "(provide production source paths)"
        symbols = changed_symbols.strip() or "(optional supplementary symbols)"
        metadata = _index_metadata(engine)
        if metadata['index_busy']:
            workflow = ('Graph metadata is busy. Read known production paths with code_context(mode="source"); '
                        'use find_symbols(mode="source") for unknown paths. Poll an existing background job '
                        'with affected_tests_job_status; pending is not an empty result. ')
        elif _ask_index_missing(metadata):
            workflow = (
                "No index is ready. Read each known production path with code_context, passing an exact symbol "
                "or line when known. For unknown paths use find_symbols(mode=\"source\") or ordinary source search. Graph tools cannot "
                "supply indexed evidence until an index is explicitly built. "
            )
        else:
            workflow = (
                "For a change with known paths or symbols, call investigate_change_packet first; it combines current source, symbol identity, impact and affected-test candidates in one bounded response. Inspect every section error/provenance. "
                "Use separate code_context/find_symbols/impact/affected_tests_preview calls only for an explicit missing section; skip already answered lookups. "
                "Continue only when continuation_available=true and more multi-hop evidence is needed. "
                "Partial previews cannot continue. Large repos may use affected_tests_submit and poll "
                "affected_tests_job_status to avoid synchronous waits. "
            )
        return [
            {
                "role": "user",
                "content": (
                    "Investigate this change using deterministic repository evidence.\n"
                    f"changed_paths: {paths}\nchanged_symbols: {symbols}\n\n"
                    f"{workflow}"
                    "Use line-backed unique claims as evidence, treat ambiguous/unresolved "
                    "edges as candidates, and never claim the bounded result is exhaustive."
                ),
            }
        ]

    def present(response, tool, arguments, detail):
        from .response_view import response_view
        return response_view(response, tool, arguments, detail)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=(
        'Locate declarations. Default auto uses available graph evidence or searches current files. '
        'When a file is unknown and no fresh index exists, use mode="source": bounded current-source '
        'declaration navigation with excerpts and file/line/hash witnesses; path_prefix accepts a source file or directory. '
        'Exact Python module assignments use unevaluated AST uniqueness checks. '
        'Up to two exact short declarations include their analyzed span; declaration_read_complete covers only '
        'that span, not external imports/decorators/callers. Follow next for missing source. '
        'Short Python matches also return bounded same-file binding_dependencies with source IDs and unread continuations. '
        'Short JS/TS matches may return module const and named value-import helper witnesses; runtime binding stays unverified. '
        'Short Go matches may include direct and one-hop same-file helpers plus same-package source candidates; read completeness and hash-bound continuations are explicit, compiler binding remains unverified. '
        'Source mode ranks exact names first. Broad searches return a compact pageable catalog. '
        'In source mode additional_queries accepts up to three more literal names in the same scan and budget; '
        'results share the return limit and source budget. '
        'For comparisons, paths accepts up to four explicit source files instead of path_prefix, sharing the same '
        'scan, time and reply budgets; path_coverage reports searched/returned files. '
        'a missing or omitted match is not proof of absence. '
        'The complete MCP reply has an 18000-byte budget; omitted_observed reports observed omitted matches. '
        'Narrow query/path_prefix for further locations. '
        'Never exhaustive; duplicates, overloads and regex candidates are not resolved graph identities. '
        'Follow the returned code_context line/hash for the implementation. ' + CALL_CHAIN_DESCRIPTION))
    async def find_symbols(query: str, limit: int = 50, mode: str = 'auto',
                     path_prefix: str | None = None, max_files: int = 400,
                     budget_seconds: float = 2.0,
                     additional_queries: Annotated[list[str], Field(max_length=3)] | None = None,
                     paths: Annotated[list[str], Field(max_length=4)] | None = None,
                     cursor: str | None = None) -> dict[str, Any]:
        if cursor is not None:
            from .retrieval import catalog_next
            return invoke(catalog_next, engine, cursor, query)
        return await anyio.to_thread.run_sync(lambda: invoke(services.find_symbols, engine, query, limit, mode=mode,
                      path_prefix=path_prefix, max_files=max_files, budget_seconds=budget_seconds,
                      additional_queries=additional_queries, paths=paths, _catalog=True))

    @mcp.tool(annotations=READ_ONLY_QUERY, description='Find incoming references. Auto falls back to current source calls, writes and literal candidates without claiming graph identity. Use source for shared string values, indexed for strict graph-only results.')
    async def find_references(symbol: str, limit: int = 100, mode: Literal['auto','indexed','source']='auto',
                              budget_seconds: float=4.0, cursor: str | None=None) -> dict[str, Any]:
        if cursor is not None:
            if mode == 'indexed':
                return fail('INVALID_ARGUMENT','Source pages cannot be used as indexed references.')
            from .retrieval import next_references
            return await anyio.to_thread.run_sync(lambda: invoke(next_references,engine,symbol,cursor))
        return await anyio.to_thread.run_sync(lambda: invoke(services.find_references, engine, symbol, limit,
                                                            mode=mode, budget_seconds=budget_seconds))

    @mcp.tool(annotations=READ_ONLY_QUERY, description=f"{CODE_INTEL_DESCRIPTION} List indexed callers, callees, tests, and other relations.\n")
    def find_relationships(symbol: str, limit: int = 200, direction: str = "both") -> dict[str, Any]:
        return invoke(services.relationships, engine, symbol, limit, direction)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=(
        f"{CODE_INTEL_DESCRIPTION} Summarize definitions, references, files, and indexed tests. "
        "Pass one symbol string, or batch up to 8 related symbol strings in an array "
        "to share one strict workspace freshness check. Array replies contain items "
        "with separate, bounded per-symbol evidence; claim IDs are unique across items. "
        f"{CALL_CHAIN_DESCRIPTION}\n"
    ))
    def impact(symbol: str | list[str]) -> dict[str, Any]:
        return invoke(services.impact, engine, symbol)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=(
        "Pass requirement (original feature/bug text, including constraints) with optional source_path and source_symbol "
        "to locate Python web handlers, reuse candidates and shared effects from current source without an index. "
        "For end-to-end workflow questions inspect groups and scan_complete; these are candidates, not an edit list. "
        "Read review_role, observations and guard_inputs before editing; examples and regression checks are not an edit list. "
        "With known anchors use response_detail=focus for generation_contract: cited target, caller uses, "
        "dependencies, behavior sites, test examples and a hash-bound edit_base for supported stubs. "
        "For TypeScript methods use max_related=4 to include interface and option types. "
        "Blocked: resolve/read target first. Partial: inspect missing evidence. Full adds graph details. "
        "Check section errors; static evidence is never exhaustive or proof of passing tests."
    ))
    async def investigate_change_packet(
        changed_paths: list[str] | str | None = None,
        changed_symbols: list[str] | str | None = None,
        source_path: str | None = None,
        source_symbol: str | None = None,
        max_chars: int = 12000,
        max_related: int = 2,
        budget_seconds: float = 5.0,
        response_detail: Literal['full', 'focus'] = 'full',
        requirement: str | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        if cursor is not None:
            if cursor.startswith('facts1.'):
                from .workflow_search import relation_page
                return await anyio.to_thread.run_sync(lambda: invoke(relation_page,engine,requirement,cursor))
            from .search_hits import next_hits
            return await anyio.to_thread.run_sync(lambda: invoke(next_hits,engine,requirement,cursor))
        return await anyio.to_thread.run_sync(lambda: invoke(
            services.investigate_change_packet, engine,
            requirement=requirement,
            changed_paths=changed_paths, changed_symbols=changed_symbols,
            source_path=source_path, source_symbol=source_symbol,
            max_chars=max_chars, max_related=max_related,
            budget_seconds=budget_seconds, response_detail=response_detail,
        ))

    @mcp.tool(annotations={'readOnlyHint': True, 'openWorldHint': False}, description=(
        'For tasks restricting edits to function bodies, pass allowed_function_bodies=[{"path":"src/file.ts","symbol":"functionName"}]. '
        'For JS/TS this pairs unchanged assignments with different enclosing branches in HEAD and the patch. '
        'response_detail=compact (default) focuses executed preservation failures in failure_review with exact clauses and current write candidates; other diagnostics remain available in full. '
        'For critical priority_actions, inspect the evidence and reproduce relevant failures, then repair and verify. Follow next_action for unresolved working-tree checks; fresh passed workspace_tests need no rerun. Candidate delivery still requires checks on the exact proposed bytes. '
        'Compact task_clauses joins exact task quotes with observed behavior and declared snapshot scope. '
        'Review plans are shown first; root outcomes and candidate clauses are adjacent, with explicit links for moved evidence. '
        'This additionally checks ALL HEAD-tracked files, regardless of changed_paths, including signatures and new module helpers. '
        'Scope is caller-declared, not inferred from the task. Unsupported/ambiguous syntax is unverified; a scope pass is not a behavior pass. '
        "After editing tracked files, inspect HEAD-to-worktree diff (including staged edits; excluding untracked files). Works without a fresh index. Returns changed constraint syntax, original/current test witnesses and source-bound verification receipts. JS/TS state_effects highlights current writes under existing-receiver branches in touched functions; check their full conditions against preservation requirements, not as automatic bug verdicts. Read verification_plan.next_action: syntax_scan_complete or no findings does NOT verify behavior; unknown/incomplete is not a clean patch. HEAD may be buggy: derive expected outputs from task requirements and use verify_behavior(mode='requirements'). For compatibility, compare typed boundary/coercion inputs and output/schema values against HEAD. Schema and serialization declarations prioritize common dedicated output-test suites when present; all test candidates remain bounded lexical evidence, not coverage proof. Test links are lexical priorities, not proven coverage; assertions are unexecuted until checked. verify_tests runs original Python assertions; editing tests cannot bless a regression. Preserve existing output/state unless the task explicitly changes it."
    ))
    def review_patch_contract(
        changed_paths: list[str] | str,
        limit: int = 64,
        allowed_function_bodies: Annotated[list[FunctionBodyScope] | None, Field(
            description='Only for an explicit task restriction to named function bodies. Omit for ordinary repairs; selecting a target function does not establish an edit-scope restriction.')] = None,
        response_detail: Annotated[Literal['compact', 'full'], Field(description='All page candidates, witnesses and limits remain inline. For either mode, large diagnostics are linked through impact_details; full cannot bypass this output policy. Read that resource for the original page.')] = 'compact',
    ) -> dict[str, Any]:
        return present(invoke(services.review_patch_contract, engine, changed_paths, limit, allowed_function_bodies),
            'review_patch_contract', {'changed_paths': changed_paths, 'limit': limit,
                'allowed_function_bodies': allowed_function_bodies}, response_detail)

    @mcp.tool(annotations={'readOnlyHint': True, 'openWorldHint': False}, description=(
        'Start a repair with mode=requirements and the default compact view. It includes the saved failed batch, bounded triggering inputs and failed predicates when available. Request full only for additional diagnostics. Reads the source-bound receipt without executing the probe. mode=compare_head reads HEAD/current compatibility. Rechecks source, probe, spec and executable hashes; external dependencies are not fingerprinted. passed covers only listed observations; not_run/incomplete/stale is unverified. A requirements pass does not clear a compatibility failure. Use verify_behavior to execute checks.'
    ))
    def verification_status(mode: Literal['compare_head', 'requirements'] = 'compare_head',
                            response_detail: Annotated[Literal['compact', 'full'], Field(description='All page candidates, witnesses and limits remain inline. For either mode, large diagnostics are linked through impact_details; full cannot bypass this output policy. Read that resource for the original page.')] = 'compact') -> dict[str, Any]:
        return present(invoke(services.verification_status, engine, mode), 'verification_status', {'mode': mode}, response_detail)

    body_edit_help = ('For a single named function use one edit {symbol, source_sha256, body}. Use the full-file SHA-256 from code_context. '
                      'For JS/TS declarations, methods and identifier-bound arrow/function expressions include the braces. '
                      'When replacing an expression-bodied arrow, supply an explicit return in the block if it must return a value; the tool does not infer return semantics. '
                      'Go check_repair_edits accepts a complete { ... } block '
                      'for a top-level function or Type.Method (including generic and pointer receivers); omit the signature. '
                      'Supported Python, JS/TS, Go and Rust declarations accept the target_symbol returned by code_context for the same file; ambiguous names and arbitrary module prefixes are rejected. '
                      'Proven Python typing overload families select their unique implementation body and preserve overload signatures. '
                      'Go applicability is not compilation or execution: use the client terminal and project Go toolchain for those checks. '
                      'Rust function and method bodies are also accepted when tree-sitter can uniquely bind the target; use the exact qualified target_symbol from code_context (for example module.Type.method or module.Type.Trait.method), and run verify_build with the project Cargo command afterward. '
                      'For Python provide the statement span starting at the first token, '
                      'retaining source indentation on subsequent lines. For a documented Python placeholder the '
                      'server retains its docstring when you submit implementation statements only. Qualify ambiguous method names with their owner. ')

    @mcp.tool(annotations={'readOnlyHint': True, 'openWorldHint': False}, description=(
        'Check that your final list of exact before/after edits applies sequentially to the current file. '
        'Alternatively supply nonoverlapping inclusive start_line/end_line, source_sha256 and after, all against the same original file. '
        'Use after without a final line terminator, or empty to delete. Returns source and candidate hashes or the first invalid edit. '
        'Shows changed Python choice predicates or JS/TS if conditions on edited lines, with separate original and candidate witnesses. '
        'When available, test_evidence includes current original test excerpts for changed functions; preserve their inputs and expectations. These tests have not been executed. '
        'Applicable means only that the patch applies. For Python, pass the returned checked_proposal as proposed_edit '
        'to verify_tests with the task interpreter and relevant original pytest selectors to execute the draft. ' + body_edit_help))
    def check_repair_edits(path: str, edits: Annotated[list[SourceEdit], Field(min_length=1, max_length=32)]) -> dict[str, Any]:
        return invoke(services.check_repair_edits, engine, path, edits)

    preview_repair_guide = (
        'Preferred tool for revising an already checked candidate. Copy next_action.arguments and change only edits. '
        'Provide replay_check, path and edits; never rewrite or resend the probe, command or assertions. '
        'Accepts saved requirements batch hashes, candidate1.* references from compatibility/pytest failures, '
        'and check1.* prepared_check references from an already executed passing batch. '
        'A host-supplied required1.* reference executes its entire fixed check plan and returns failures in this session; reuse it with revised workspace-relative edits. '
        'For multiple required checks, replay_check may be a list of 2–4 distinct check1/candidate1 references. '
        'Host fixed plans may declare allowed_function_bodies: candidates changing signatures/imports/siblings '
        'outside those bodies fail before commands execute. Keep the host scope; this checks edit boundaries, '
        'not behavior or completeness. '
        'The server runs all selected original checks on identical candidate bytes and returns one delivery only if every check passes and outstanding failure history is clear. '
        'The group shares twice timeout_seconds (at most 60s) across subprocesses; setup overhead can overrun. Unexecuted checks remain incomplete. '
        'Keep the entire list when revising; do not replace it with the last individual prepared_check. '
        'Add edits to prepared_check.arguments for a first candidate; the probe and command stay on the server. '
        'A candidate1.* or check1.* reference executes its selected saved batch; other outstanding batches remain incomplete '
        'and return another next_action. To edit the submitted candidate incrementally, copy '
        'revise_candidate.arguments and fill its changes with exact before/after strings. '
        'That expiring candidate_revision pins the candidate and saved check; ordinary edits still target '
        'the original workspace. Retained draft_sha256 revisions and automatic replay_pending apply only to '
        'requirements batch hashes. check1.* expires with the server cache and rejects changed source/task/runtime. '
        'Runs the pinned checks on a disposable copy with local process '
        'permissions. Use trusted code only. Read the original assertion and candidate observations in '
        'counterexamples. check_delta identifies newly broken controls when the saved source and checks match. '
        'When available, regression_field_samples compare the original and proposed outputs for the same sampled input field. Revise edits against the original file. '
        'best_public_draft retains a proposal until another fixes more checks while preserving every check it passed. '
        'draft_delta lists controls lost and gained compared with that proposal. For a separate check of the submitted function, '
        'pass probe_candidate directly to verify_behavior(proposed_edit=...) before the next preview. '
        'To correct one part of a retained function, use edits=[{draft_sha256,changes:[{before,after}]}] with the hash in '
        'revise_draft (retained best) or revise_submitted_draft (latest candidate, including regressions). '
        'The latter lets you fix newly_failing controls without discarding newly_passing fixes; it expires after the next completed preview. '
        'A successful revision returns verified_edits for application against the original file. '
        'A failed preview includes the pinned public setup, action and predicates by default. '
        'An incomplete preview also includes those inputs; execution_stage, when present, identifies the last emitted check stage before timeout or error, not a proven cause or completed verdict. '
        'Use include_check_inputs=false only if you already have those inputs. '
        'By default, a passing batch replays up to 8 outstanding saved candidate batches within a 15s scheduling '
        'budget; snapshot overhead may overrun. pending_checks_replayed shows actual results; unfinished or failing '
        'checks keep the result incomplete. Set replay_pending=false to execute only the requested batch. '
        'Passing batch inputs and diagnostic catalogs may be deferred to verification_details, a read-only '
        'resource containing the original reply. Read it instead of rerunning checks for more detail. '
        'saved_check_inputs links the exact saved probe/selectors and expectations; read it if needed to understand '
        'the check, instead of requesting another execution or rewriting its assertions. '
        'For large retained candidates, next_action may contain an empty candidate_revision changes template. '
        'Fill it with exact before/after replacements from the candidate source, not workspace source. '
        'Keep the host checks fixed, including assertions about existing state. '
        'A pass covers the candidate only. Apply the same edits and verify the workspace separately. ' + body_edit_help
    )
    @mcp.tool(annotations={'readOnlyHint': False, 'openWorldHint': True}, description=(
        'Execute original saved checks on an unapplied candidate. Copy prepared_check.arguments or next_action.arguments '
        'and supply edits; never rewrite the probe, command or assertions. replay_check is a saved requirements hash, '
        'candidate1.* failure reference, check1.* passing-check reference, host-supplied required1.* full check plan, or a list of 2–4 distinct check1/candidate1 references. '
        'Keep the entire list: group delivery requires every selected check on identical candidate bytes and no unresolved '
        'failure history. A single reference covers only its selected batch. '
        'Ordinary {before,after} or hash-bound {start_line,end_line,source_sha256,after} edits target the unchanged WORKSPACE; '
        'For a host-prepared native work copy only, required1 accepts edits=[{"workspace_candidate":true}]; '
        'edit that copy with native tools and reuse the exact action to verify its current bytes against original checks. '
        'earlier candidates were not applied. For incremental candidate edits copy revise_candidate.arguments (candidate_revision + changes) and fill changes '
        'with exact before/after replacements against that retained candidate. Do not submit the empty changes template. '
        'Named body edits use {symbol,source_sha256,body}; copy code_context.target_symbol and the full-file hash. '
        'JS/TS and Go bodies include braces; Python bodies retain indentation. Read myagent://verification/guide for other edit forms. '
        'Use supplied source and checks first; read saved_check_inputs only if their definitions are missing. '
        'On failure inspect check_results/counterexamples and diagnostics, preserve passing controls, and rerun the same checks. '
        'Source/task/runtime changes invalidate replay. Commands run on disposable copies with local permissions, not a sandbox. '
        'Default 20s per command, max 30s. A host-pinned Node suite may use up to 60s. Groups share up to 60s; setup may overrun. '
        'Only requirements hashes support replay_pending automatic followup (up to 8 batches/15s); false disables it. '
        'Timeout/unexecuted checks are incomplete. verified_candidate is exact checked code, not an applied patch or full-suite proof. '
        'verification_details is the original read-only reply; reading it does not execute checks. '
        'See myagent://verification/guide for draft_sha256 revisions, diagnostic fields and snapshot limits.'
    ))
    def preview_repair(replay_check: str | list[str], path: str, edits: list[dict[str, Any]],
                       timeout_seconds: Annotated[float, Field(ge=0.1, allow_inf_nan=False, strict=True,
                           description='Optional maximum wait per command. The server caps it at 30 seconds.')] = 20.0,
                       include_check_inputs: bool = True, replay_pending: bool = True) -> dict[str, Any]:
        if fixed and {'replay_check':replay_check, 'path':path} != fixed['arguments']:
            return fail('INVALID_ARGUMENT', 'Use the host-selected path and prepared_check reference.')
        return invoke(services.preview_repair, engine, replay_check, path, edits, min(timeout_seconds, 30.0), include_check_inputs, replay_pending)

    @mcp.tool(annotations={'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': True}, description=(
        'If a candidate already has next_action or prepared_check, use preview_repair with its reference, path and revised edits. '
        'Use this tool to establish a new check, not to retype a saved probe after each edit. '
        + VERIFY_BEHAVIOR_DESCRIPTION + ' To check a completion before applying it, use mode=compare_head with an inline probe '
        'and proposed_edit={path, edits} against original source, or the checked_proposal already returned by '
        'check_repair_edits. proposed_edit={path,replay_check,draft_sha256} '
        'from a retained function preview to check an additional repository example on that draft. The same probe runs on HEAD and on '
        'a disposable copy of the working tree with your proposed edit. Compare observed outputs for compatibility. '
        'For named JS/TS candidates, mismatch_write_sites can locate guards and writes whose spellings match '
        'a failed expected/observed string pair. local_completion supplies the source-bound line for a focused edit. '
        'related_passing_controls pairs failures with executed passing observations sharing caller-reported input fields; '
        'compare their differing fields before changing code. These input labels are not captured runtime arguments or proof of cause. '
        'For a new task requirement on a candidate use mode=requirements, probe_source, action_source and checks with '
        'requirement_id plus the same proposed_edit reference. A retained draft reference lets you omit command and '
        'probe_suffix: they inherit the exact runtime/loader arguments of its pinned check. Only the candidate executes. These extra checks do not '
        'replace the workspace receipt or the pinned preview batch; keep both sets of checks when revising. '
        'Failed candidate requirement, compatibility and pytest batches are retained together for the same source, task '
        'and runtime. Changing the predicate, inputs or tool cannot clear them. Use next_action.arguments to rerun '
        'the unchanged batch on the repaired candidate; a replacement pass may remain incomplete. '
        'A candidate1.* replay_check accepts only proposed_edit={path,edits} or the checked_proposal from '
        'check_repair_edits, plus optional timeout_seconds. It reuses the original probe or pytest selectors; '
        'do not resend command, probe_source, checks or expectations. It rejects changed source, task or runtime. '
        'A finish1.* replay_check from finish_candidate takes no proposed_edit or probe arguments: it finishes '
        'verification of the exact retained candidate, replaying bounded outstanding checks. The host can call '
        'this after the model stops. Deliver only a passed verified_candidate resource; incomplete is not delivery.'
        ' Compact candidate replies retain failures and summarize passing values; verification_details links '
        'the original recorded reply without executing code. Reading it is not a fresh verification.'
    ))
    def verify_behavior(command: Annotated[list[str] | None, Field(
                            description='New inline checks require the task runtime argv: ["/path/to/python", "{probe}"], ["node", "{probe}"] or ["/path/to/go", "run", "-mod=readonly", "{probe}"]. Go requires a package main that emits observations JSON; its generated main.go lives in an isolated subdirectory of each snapshot. A bare Python/Node interpreter list appends {probe}. Keep loader flags; never use -c/-e. Omit only for spec/replay or an inherited retained-draft runtime.')] = None,
                        probe_source: Annotated[str | None, Field(
                            description='compare_head: complete script printing {"observations":[{"id":"case","value":JSON}]}; omit action_source. requirements with checks: imports and fixtures; the server prints results.')] = None,
                        expected_changes: Annotated[dict[str, ExpectedBehaviorChange] | None, Field(
                            description='compare_head only: observation ID -> {baseline: exact JSON value, current: exact required JSON value}. Both keys are required, including explicit null. Textual explanations are not expectations. Omit when comparing unchanged behavior; if only the required current value is known, use expected_current.')] = None,
                        probe_suffix: str | None = None, timeout_seconds: VerificationTimeout = 20.0,
                        expected_current: Annotated[dict[str, Any] | None, Field(
                            description='Observation ID -> exact required JSON value, derived from the task. In compare_head, other observations must remain unchanged; do not overlap expected_changes. Omit when using checks.')] = None,
                        mode: Annotated[Literal['compare_head', 'requirements'], Field(
                            description='Use requirements with checks. compare_head requires printed observations JSON and no checks/action_source.')] = 'compare_head',
                        coverage_matrix: dict[str, Any] | None = None, spec_path: str | None = None,
                        expected_relations: dict[str, Any] | None = None,
                        checks: Annotated[list[RequirementCheck] | None, Field(
                            description='Requires mode=requirements. Each check uses a complete requirement quote, or a real attached task ID. Omit expected_* when using checks.')] = None,
                        action_source: Annotated[str | None, Field(
                            description='Only with checks and mode=requirements: production calls between before/after snapshots. For compare_head include calls in probe_source instead.')] = None,
                        replay_check: str | None = None,
                        response_detail: Annotated[Literal['compact', 'full'], Field(description='All page candidates, witnesses and limits remain inline. For either mode, large diagnostics are linked through impact_details; full cannot bypass this output policy. Read that resource for the original page.')] = 'compact',
                        proposed_edit: SourceProposal | CheckedProposal | RetainedProposal | None = None,
                        retain_for_repair: Annotated[str | None, Field(description='Before editing: required1 reference for retaining a passing inline HEAD comparison for final replay. Use a project executable from the fixed plan.')] = None,
                        observation_ids: Annotated[list[str] | None, Field(description='With retain_for_repair: exact IDs emitted by the probe whose HEAD behavior should be preserved.')] = None) -> dict[str, Any]:
        if retain_for_repair is not None or observation_ids is not None:
            if (not retain_for_repair or mode != 'compare_head' or any(value is not None for value in
                    (replay_check, proposed_edit, expected_changes, expected_current, expected_relations,
                     coverage_matrix, spec_path, checks, action_source))):
                return fail('INVALID_ARGUMENT', 'Use the prepared preservation_probe arguments: mode=compare_head, '
                            'retain_for_repair=required1 reference, command, probe_source and observation_ids. '
                            'Put setup and production calls together in probe_source. Print {"observations":[{"id":"preserved","value":...}]}. '
                            'Submit expected values, proposed edits and requirements checks in separate calls.')
            from .required_preview import retain_comparison
            return services._envelope(engine, lambda: retain_comparison(engine, retain_for_repair, command,
                probe_source, observation_ids, probe_suffix, timeout_seconds), source='executed_behavior_verification')
        response = invoke(services.verify_behavior, engine, command, probe_source, expected_changes, probe_suffix,
            timeout_seconds, expected_current, mode, coverage_matrix, spec_path, expected_relations, checks, action_source,
            replay_check, proposed_edit)
        if isinstance(replay_check, str) and replay_check.startswith('finish1.'):
            return response
        if proposed_edit is not None and (response.get('data') or {}).get('scope') != 'proposed_edits_vs_head':
            return response
        return present(response, 'verify_behavior', {'mode': mode}, response_detail)

    @mcp.tool(annotations={'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': True}, description=(
        'Run an installed compiler/typecheck/build argv once on a disposable current/candidate snapshot, optionally with proposed_edit. '
        'HEAD is not executed; use verify_behavior compare_head or verify_tests for baseline compatibility. '
        'No JSON probe required. Supply an external executable and actual project flags, e.g. node plus an installed '
        'TypeScript tsc.js, --noEmit and the relevant tsconfig. Snapshot cwd is the repository root; use relative source paths. '
        'Candidate exit code must be zero even if HEAD fails. Captures bounded compiler output; timeout/output overflow cannot pass. '
        'Runs local commands with local permissions; snapshots are NOT a sandbox. No automatic dependency installs or shell launchers. '
        'Use preview_repair with the returned prepared_check/next_action for subsequent candidates, preserving the command. '
        'A build pass does not establish behavioral correctness; keep failed behavior/test checks until replayed. '
        'External scripts/config/dependencies are not fingerprinted. Returned candidate hash identifies the actual checked bytes.'
        ' For Node runtime assertions on JS/TS source, execution_targets=[{path,symbol}] requires V8 to record '
        'entry into each of 1–4 uniquely named .js/.mjs/.cjs/.ts/.mts/.cts callables. A stale dist-only check cannot deliver. '
        'Use this in the fixed host plan. Missing/unavailable evidence remains incomplete. Compiler-only checks '
        'omit execution_targets. This is entry evidence, not branch/input coverage or transformed-code identity.'
    ))
    def verify_build(command: list[str], timeout_seconds: VerificationTimeout = 20.0,
                     proposed_edit: SourceProposal | CheckedProposal | RetainedProposal | None = None,
                     execution_targets: list[FunctionBodyScope] | None = None) -> dict[str, Any]:
        return invoke(services.verify_build, engine, command, timeout_seconds, proposed_edit, execution_targets)

    @mcp.tool(annotations={'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': True}, description=(
        'changed_callable_execution reports bounded line hits for changed Python functions during main-thread test calls; unobserved lines require inspection, and hits do not prove branch outcomes or missing requirements. Candidate lines belong to the candidate, not workspace source. '
        'EXECUTE 1-6 original Python pytest selectors on disposable HEAD/current production snapshots without writing a probe. python is the external task interpreter; test_selectors use file.py or file.py::test_name. Optional pytest_args accepts paired -o overrides, explicit -p pytester or -p pytest_mock for installed project fixtures, and redundant -p no:cacheprovider. Other plugin flags remain unsupported; use verify_build for a different full project command. HEAD assertions, conventional fixtures and pytest config are frozen, so edited tests cannot bless regressions. Runs local code with local permissions; snapshots are NOT a sandbox; no installs. Default compatibility requires passing baseline assertions. Use mode=repair when original tests reproduce the bug: HEAD may have failures, but the same non-excluded tests must execute and pass on the candidate. Original skip/xfail nodes may remain excluded only with identical type, reason and phase; exclusions are reported as unverified, never as passes. All-skipped selections, new skips, changed exclusions, XPASS, missing tests, timeout or source changes cannot pass. Returns baseline/current counts and failed-to-passed/passed-to-failed transitions; unselected behavior is unverified. A candidate with unresolved saved compatibility, requirement or pytest failures remains incomplete: follow next_action to replay the original checks. Dependencies are not fingerprinted. Default 20s/max 30s per phase, 512 collected tests, 600 chars/input selector, 4096 chars/collected node ID, 128MiB/20,000 source files.'
    ))
    def verify_tests(python: str, test_selectors: list[str] | str | None = None,
                     pytest_args: Annotated[list[str] | None, Field(description='For projects using Hypothesis, ["--hypothesis-seed","692"] loads its installed plugin with the same explicit seed on both sides. Other runner options are described above.')] = None, timeout_seconds: VerificationTimeout = 20.0,
                     proposed_edit: Annotated[SourceProposal | CheckedProposal | None, Field(description='Copy checked_proposal from check_repair_edits directly ({path,checked_edit}, process-local). Alternatively submit {path,edits}. Returns the executed candidate hash, assertion differences and bounded examples for failures and passing controls. Parameters were observed at collection.')] = None,
                     mode: Literal['compatibility', 'repair'] = 'compatibility',
                     check_pickle_state: Annotated[bool, Field(strict=True, description='Opt-in: after original tests, check observed repository pickle fixtures for exception state/notes or dataclass container/plain-scalar preservation, including bounded declared Sequence tuple variants. Opaque values type-only; missing/comparison budgets remain incomplete.')] = False,
                     check_exceptions: Annotated[bool, Field(strict=True, description='Compare exception types, messages and chains in pytest.raises or unittest assertRaises/Regex in passing HEAD tests. With target, require a matching traceback through that function on both sides. Missing evidence or over 128 captures per run yields incomplete.')] = False,
                     restore_contract: Annotated[list[Literal['mutable_identity','tuple_error_input','text_error_cause']] | None, Field(description='Only when required: for one changed __setstate__, check same mutable fields by identity, original tuple repr in TypeError, or explicit caught cause on invalid text. Uses original tests; missing evidence is incomplete.')] = None,
                     target: Annotated[FunctionBodyScope | None, Field(description='Require actual entry to a Python function or Class.method during tests. Omit test_selectors for bounded HEAD discovery. Compatibility compares sampled built-in containers and bounded plain-object fields plus return identity, and probes recognized two-mapping merges with 8 synthetic input pairs after pytest. Use mode=repair for a committed stub.')] = None) -> dict[str, Any]:
        return invoke(services.verify_tests, engine, python, test_selectors, pytest_args, timeout_seconds,
                      proposed_edit, mode, check_pickle_state, check_exceptions, restore_contract, target)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=(
        f"{VERIFY_CHANGE_DESCRIPTION}\n"
    ))
    def verify_change_intent(
        symbol: str,
        intent: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return invoke(services.verify_change_intent, engine, symbol, intent, details)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=f"{DEEP_DESCRIPTION}\n")
    def affected_tests(
        changed_symbols: list[str] | str | None = None,
        changed_paths: list[str] | str | None = None,
        max_nodes: int = services.DEEP_DEFAULT_MAX_NODES,
        budget_seconds: float = 30.0,
        response_detail: Annotated[Literal['compact', 'full'], Field(description='All page candidates, witnesses and limits remain inline. For either mode, large diagnostics are linked through impact_details; full cannot bypass this output policy. Read that resource for the original page.')] = 'compact',
    ) -> dict[str, Any]:
        return invoke(services.affected_tests, engine, changed_symbols, changed_paths, max_nodes, budget_seconds)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=f"{ASYNC_DEEP_DESCRIPTION}\n")
    def affected_tests_submit(
        changed_symbols: list[str] | str | None = None,
        changed_paths: list[str] | str | None = None,
        max_nodes: int = services.DEEP_DEFAULT_MAX_NODES,
        budget_seconds: float = services.DEEP_DEFAULT_BUDGET_SECONDS,
    ) -> dict[str, Any]:
        return invoke(
            services.affected_tests_submit,
            engine,
            changed_symbols,
            changed_paths,
            max_nodes,
            budget_seconds,
        )

    @mcp.tool(annotations=READ_ONLY_QUERY, description=(
        "Read the state of an affected-tests background job. Poll while status is "
        "queued or running; completed contains the ordinary bounded affected_tests "
        "envelope. Each status call waits up to wait_seconds (default 5, maximum 10) "
        "for completion to avoid rapid repeated polls. Pending is not an empty result; "
        "continue polling until completed or explicitly report that no result was obtained. "
        "Jobs are process-local and expire after 15 minutes.\n"
    ))
    async def affected_tests_job_status(job_id: str, wait_seconds: float = 5.0,
                                  response_detail: Annotated[Literal['compact', 'full'], Field(description='All page candidates, witnesses and limits remain inline. For either mode, large diagnostics are linked through impact_details; full cannot bypass this output policy. Read that resource for the original page.')] = 'compact') -> dict[str, Any]:
        return await anyio.to_thread.run_sync(
            lambda: invoke(services.affected_tests_job_status, engine, job_id, wait_seconds))

    @mcp.tool(annotations=READ_ONLY_QUERY, description=(
        f"{PREVIEW_DESCRIPTION} Fast affected-test preview. {CALL_CHAIN_DESCRIPTION}\n"
    ))
    def affected_tests_preview(
        changed_symbols: list[str] | str | None = None,
        changed_paths: list[str] | str | None = None,
        max_edges: int = 500,
        budget_seconds: float = 2.0,
        strict_freshness: bool = False,
    ) -> dict[str, Any]:
        return invoke(
            services.affected_tests_preview,
            engine,
            changed_symbols,
            changed_paths,
            max_edges,
            budget_seconds,
            strict_freshness,
        )

    @mcp.tool(annotations=READ_ONLY_QUERY, description=(
        'Continue a deep result when has_more=true, or a preview when more multi-hop evidence is needed and continuation_available=true. Copy continuation_token exactly. A preview token starts one bounded deep traversal; deep-result tokens page the cached result with each page\'s own witnesses. page_size is a maximum count and must remain unchanged; direct deep results use 64. An 8000-byte candidate budget may return fewer; one oversized candidate retains all evidence and is flagged. Node/time budgets are inherited. Each page rechecks full workspace freshness. Requires fresh complete index; ambiguous endpoints/budgets truncate traversal, never exhaustive. direct/path/regression are routes, not precision. Multi/none and runtime dependencies remain candidates. For large repos prefer affected_tests_submit.'
    ))
    def affected_tests_continue(
        continuation_token: str,
        page_size: int = 64,
        response_detail: Annotated[Literal['compact', 'full'], Field(description='All page candidates, witnesses and limits remain inline. For either mode, large diagnostics are linked through impact_details; full cannot bypass this output policy. Read that resource for the original page.')] = 'compact',
    ) -> dict[str, Any]:
        return invoke(
            services.affected_tests_continue,
            engine,
            continuation_token,
            None,
            None,
            page_size,
        )

    @mcp.tool(annotations={'readOnlyHint': True, 'openWorldHint': False}, description=(
        'For Python/JS/TS/Go/Rust completion, compact and repair views return completion_site for an isolated placeholder. Go recognizes standalone panic("TODO") or panic("implement NAME") matching the enclosing declaration. Rust recognizes isolated todo!()/unimplemented!() lines and binds them to a tree-sitter-verified function or method span. With max_related>0, Python/Go module_functions lists bounded same-file function names and lines for helper discovery even when the placeholder has no calls; inspect relevant bodies before reuse, not a dependency list. Bounded implementation_examples can supply other current same-name declarations within the shared time/text budget; compare them, never assume equivalence. Copy edit_base and indent into the proposed edit passed directly to the execution check. '
        'After preview_repair, copy inspect_candidate.arguments to read the exact proposed function. Omit symbol and specify line to read another range in that candidate; test_evidence contains separately labeled current-workspace test/source excerpts sharing max_chars. max_related=0 omits that test search. Ordinary calls read the workspace, which may still contain the old function. '
        'Read a known declaration before analyzing, completing or editing it: path="src/file.ts", symbol="functionName". Prefer symbol for a known function or module const; line=42 selects an enclosing declaration, not an arbitrary file range. Returns current source, nearby APIs/helpers, syntax flow and existing test assertions with checked file hashes/line numbers. Default auto works without an index and after edits; source bypasses graph queries, indexed requires fresh witnesses. symbol may be qualified or uniquely file-scoped. Follow target_coverage.next for missing body ranges; max_related accepts 0..8 (default 4); max_related=0 reserves space for target source, max_chars<=24000.\n'
        'BATCHING RULE (use this first): if the question names two or more known independent declarations in the same file, make ONE code_context call with the first symbol plus additional_symbols (up to 3). Do not issue one call per same-file name. It shares max_chars/time, disables automatic related expansion, and reports targets[].target_coverage separately; inspect every target. Use separate calls only for another file, an unresolved/ambiguous target, or a continuation returned for one target. '
        'For consecutive file lines use mode="range", line=start and no symbol. Range mode bypasses declaration selection and graph parsing, returns only bounded source with hashes, and next continues at the first unread line; it does not establish function completeness. '
        'Copy expected_source_sha256 from continuation arguments to bind pages to the same file version. If SOURCE_CHANGED is returned, restart the read; do not combine old and new pages. '
        'If a symbol is ambiguous, inspect target_candidates signatures and follow a relevant candidate.next; do not guess a declaration or scan the whole file merely to locate it. Candidates remain source navigation, not resolved call identities. '
        'For an isolated Python nonimplementation body, bounded completion_import_api excerpts can show current '
        'local classes/functions behind otherwise unused named imports. Inspect declaration_context.next for '
        'unread implementation; imported names are candidate APIs, not required dependencies or authorization '
        'to replace intentional abstract/error behavior. Inherited/dynamic members remain unverified. '
        'For Go, max_related>0 also supplies bounded same-file types named in signatures and nested type fields; retain it when answering about data shape or copying. Generic parameters and externally qualified types are excluded, and no compiler binding is asserted. '
        'If a Go symbol is absent from the requested file, max_related>0 can list same-package sibling-file candidates within a bounded directory scan. Follow their paths instead of repeating the same missing-symbol lookup. '
        'In Go source mode, max_related>0 also includes bounded sibling-file implementations matching unqualified calls, and same-file/sibling methods matching the declared receiver or up to two explicit named-field type spellings. Receiver/field source witnesses accompany these candidates; arbitrary selectors, interface dispatch and compiler identity remain unresolved. Bounded signature/type witnesses accompany up to two helpers. Build tags and platform alternatives remain unverified. Follow next on truncated helpers; do not reread a fully displayed helper merely to locate it. '
        'Python owner_context includes lexical class bases/assignments. source_bindings supplies up to eight Python module import/assignment witnesses for a top-level function or method body outside enclosing functions, or four JS/TS module const witnesses. max_related=0 disables these. Visible shadowing, repeated Python bindings, generic scopes and wildcard imports are conservatively excluded. Initializers are unevaluated source, not proven runtime values. JS/TS member writes and conditions stay with their callable owner; alias/call effects are unresolved. JS/TS assertion expressions include matcher modifiers but are unevaluated, not executed results. Use original assertions before inventing expected outputs. Python/JS/TS/Vue can follow bounded local imports; other languages retain source windows. Relations, test matches, owner_fallback and same-name APIs are navigation candidates, not runtime identity or proven coverage. Only displayed witnesses are freshness-checked; body_complete is displayed-source completeness, never behavioral correctness. Missing/unsupported/truncated evidence requires source inspection or tests.'
    ))
    def code_context(
        path: str, line: Annotated[int, Field(ge=1)] = 1, symbol: str | None = None,
        additional_symbols: Annotated[list[str] | str | None, Field(description='Up to 3 other explicit same-file names. Source/auto only, requires symbol. Shared text/time budget; automatic helpers/tests are not expanded. Inspect each targets entry and follow its next for unread text.')] = None,
        max_chars: Annotated[int, Field(ge=500, le=24000)] = 12000,
        max_related: Annotated[int, Field(ge=0, le=8, description='Default 4. Zero reads isolated target source and omits helper/caller/test evidence. For Python, 5–8 also look for one same-class input check on placeholders and prioritize callable unittest exception examples. These are navigation only.')] = 4,
        budget_seconds: Annotated[float, Field(ge=0.1, allow_inf_nan=False, strict=True,
            description='Optional retrieval budget. The server caps it at 5 seconds.')] = 2.0,
        mode: Literal['auto', 'indexed', 'source', 'range'] = 'auto',
        response_detail: Annotated[Literal['compact', 'full', 'repair', 'answer'], Field(description='For sourced Q&A use answer to cite unique line markers across files. Compact is the default. Use repair for attached task clauses and observed failures. Full includes navigation and syntax catalogs.')] = 'compact',
        known_source_sha256: Annotated[str | None, Field(pattern='^[0-9a-f]{64}$', description='For repair detail, omit duplicate snippet text only if the client already has the entire target file at this exact byte hash.')] = None,
        expected_source_sha256: Annotated[str | None, Field(pattern='^[0-9a-f]{64}$', description='Workspace continuation precondition. Copy from next; reject a changed target file instead of mixing pages. Applies to the requested file only, not a repository-wide snapshot.')] = None,
        replay_check: Annotated[str | None, Field(pattern=r'^(?:[0-9a-f]{64}|revision1\.[0-9a-f]{32})$', description='With draft_sha256 from preview_repair.inspect_candidate, read the uncommitted candidate instead of workspace source.')] = None,
        draft_sha256: Annotated[str | None, Field(pattern='^[0-9a-f]{64}$', description='Retained candidate reference; requires replay_check. Includes same-file helpers and candidate-specific line numbers.')] = None,
        include_tests: Annotated[bool | None, Field(strict=True, description='Workspace repository test-source search: answer view defaults to false for implementation Q&A; compact/full/repair default to true. Set true for questions about tests, regressions, callers or compatibility. Helpers remain enabled by max_related. Not applicable to retained candidates.')] = None,
    ) -> dict[str, Any]:
        if replay_check is not None or draft_sha256 is not None:
            if fixed and replay_check != fixed['arguments']['replay_check']:
                return fail('INVALID_ARGUMENT', 'Use the current fixed completion reference.')
            if additional_symbols is not None:
                return fail('INVALID_ARGUMENT', 'additional_symbols applies to workspace source reads, not retained candidates.')
            if include_tests is not None:
                return fail('INVALID_ARGUMENT', 'include_tests applies to workspace reads; retained candidates use max_related for their evidence.')
            if expected_source_sha256 is not None:
                return fail('INVALID_ARGUMENT', 'expected_source_sha256 applies to workspace reads; retained candidates use replay_check and draft_sha256.')
            response = invoke(services.retained_draft_context, engine, replay_check, path, draft_sha256, line, max_chars, symbol,
                              max_related, min(budget_seconds, 5.0))
            if response_detail == 'answer':
                from .response_view import answer_context
                return invoke(answer_context, response, engine.workspace)
            return response
        from .function_prompt import workspace_context
        result = workspace_context(engine, path, line, symbol, additional_symbols, max_chars, max_related,
                                 budget_seconds, mode, response_detail, known_source_sha256,
                                 expected_source_sha256, include_tests)
        if fixed and not result.get('error') and {'path':path,'symbol':symbol} in fixed['allowed_function_bodies']:
            result['data']['prepared_check'] = fixed
        return result

    @mcp.tool(annotations=READ_ONLY_QUERY, description=(
        'Read 1..6 known source selections with shared citations. Each typed query supports path, symbol or '
        'line, max_chars (500..4000), max_related (0..4), include_tests, mode and expected_source_sha256. '
        'Returns answer excerpts with per-read coverage and next, without executing tests. The shared time '
        'budget is cooperative; unread queries return BATCH_BUDGET_EXHAUSTED and retry_query. '
        'All returned file versions are checked again before return. Never exhaustive; not an atomic snapshot.'
    ))
    def code_context_batch(
        queries: SourceReads,
        budget_seconds: Annotated[float, Field(ge=0.1, le=5.0, strict=True, allow_inf_nan=False)] = 4.0,
        max_source_chars: Annotated[int, Field(ge=500, le=12000, strict=True)] = 12000,
    ) -> dict[str, Any]:
        return invoke(read_context_batch, engine, queries, budget_seconds, max_source_chars)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=(
        'Ask about a workflow (完整流程), shared lock, function or parameter. No path or index required. '
        'Returns cited declarations, Python, Go and JS/TS argument flow and supported Python exception chains. '
        'For Python class fields, ask e.g. "Store 哪些方法会修改 queue？" for writes and separate method calls. '
        'For direct Python attribute assignments across files ask "哪些函数会给 queue 赋值？". '
        'Follow next.arguments for more caller sites in Python, same-package Go or JS/TS. '
        'JS/TS can group homonyms by file and include nearby relative imports for explicit exports. '
        'Direct source calls do not establish runtime bindings. '
        'For evidence_only or needs_lookup, read missing premises with code_context or find_symbols. '
        'No model call or repository execution. Bounded source, never exhaustive.'))
    def source_question(question: str, path: str | None = None, symbol: str | None = None,
                        cursor: str | None = None) -> dict[str, Any]:
        from .repository_question import source_question as read_question
        return invoke(read_question, engine, question, path, symbol, cursor)

    @mcp.prompt(name='ask-repository', title='Ask a repository question without locating its code first',
                description='Start a read-only source investigation from a question. Path and symbol hints are optional; no initial source facts are assumed.')
    def ask_repository(question: str, path: str | None = None, symbol: str | None = None) -> str:
        from .repository_question import repository_question
        return repository_question(engine, question, path=path, symbol=symbol)

    @mcp.prompt(name='explain-function', title='Ask about a function using its current source',
                description='Supply the path, symbol and question. The prompt retrieves cited code_context excerpts before the first model response.')
    def explain_function(path: str, symbol: str, question: str) -> str:
        from .function_prompt import function_question
        return function_question(engine, path, symbol, question)

    @mcp.prompt(name='complete-function', title='Complete a placeholder with repository evidence',
                description='Preload a unique Python, JS/TS, Go or Rust stub, current helpers, test examples and hash-bound edit site. In Go use an isolated panic("TODO") or panic("implement NAME") line with the exact function or method name. JS/TS supports an isolated throw new Error(...) placeholder whose message is Not implemented, TODO, Unimplemented, or begins Complete/Implement. Rust supports isolated todo!() / unimplemented!() syntax.')
    def complete_function(path: str, symbol: str) -> str:
        from .response_view import completion_evidence
        packet = code_context(path=path, symbol=symbol, mode='source', max_chars=18000)
        if packet.get('error'):
            return json.dumps({'error':packet['error']}, ensure_ascii=False)
        data = packet['data']
        # code_context keeps syntax_flow deferred in its full response; the
        # completion projection is the canonical place to expose the
        # hash-bound edit site to this prompt.
        evidence = completion_evidence(data, engine=engine)
        if not evidence.get('completion_site'):
            return json.dumps({'error':{'code':'NO_COMPLETION_SITE', 'path':path, 'symbol':symbol,
                               'target_resolution':data.get('target_resolution'),
                               'message':'Inspect code_context for the current declaration.'}}, ensure_ascii=False)
        from .repair_references import add_attribute_evidence
        add_attribute_evidence(engine.workspace, evidence)
        if fixed:
            if 'prepared_check' not in data:
                return json.dumps({'error':{'code':'OUTSIDE_FIXED_TARGET'}})
            evidence['prepared_check'] = fixed
            return ('Complete only the selected function. Copy prepared_check.arguments into preview_repair, '
                    'adding edits=[{body}]. Python: indented statements only; other languages: entire braced block. '
                    'On failure revise against the unchanged source and repeat the same check. Deliver only a '
                    'verified_candidate URI, not an unchecked draft.\n' + json.dumps(evidence, ensure_ascii=False))
        return ('Complete the requested placeholder using these current source excerpts. The draft is unverified and '
                'must not be delivered directly; run project-appropriate fixed verification on the exact proposed_edit '
                'and deliver only a verified_candidate with the matching candidate hash. Keep signatures, '
                'docstrings and neighboring code. Reuse relevant helpers. Inspect the inputs and assertions '
                'in the supplied excerpts first. available_apis is a bounded inventory, not a dependency list. If an API is relevant to '
                'the requested behavior, inspect its exact source_preview first; preview_complete means its '
                'declaration body is already supplied. Otherwise follow next for missing implementation '
                'before reimplementing it or relying on its name. Do not read an irrelevant API just because it is nearby. '
                'A name_in_target_docstring helper is supplied because its exact name appears in documentation; '
                'this is navigation evidence, not proof of a required dependency or runtime behavior. '
                'test_contexts links each selected test to source snippets by snippet_ids, including its parameters and setup; '
                'these are unexecuted navigation candidates, not verified runtime bindings. '
                'Reread only missing relevant source. A file hash alone does not '
                'mean the full file text was supplied; use known_source_sha256 only when you have that entire file. '
                'For a normal multiline site, add after to completion_site.edit_base with the '
                'replacement statements at the displayed indent, without outer block braces. For completion_site.inline=true, '
                'use the exact edit_base.before text in a {before,after} edit so the declaration signature remains intact. When the task supplies '
                'a project interpreter and authorizes tests, submit {path,edits:[edit]} directly as proposed_edit. '
                'For Python use verify_tests with relevant test_selectors; for JS/TS use verify_behavior with '
                'the project runtime/loader and original assertions or task-derived checks. '
                'When the task provides an installed compiler and project flags, also run verify_build on the same '
                'proposed_edit: runtime execution that strips TypeScript types does not check them. '
                'For Go use verify_build with the project go test command. For Rust use verify_build with the installed project toolchain and actual compile/test argv; '
                'verify_behavior does not run native .rs probes. Without a toolchain, check_repair_edits establishes '
                'edit applicability only; report compilation as unverified and do not install tools automatically. '
                'Syntax recognition does not verify macro binding, types, compilation or behavior. '
                'These execution tools already validate the proposed edit; a separate check_repair_edits call '
                'is unnecessary when you are going to execute the same candidate. '
                'After a failed run use its failure_samples, counterexamples and passing_controls. '
                'If the host supplied prepared_check.saved_check_inputs.uri, read it before '
                'writing code when the original check definitions have not already been supplied. '
                'These are selected checks, not complete requirements. '
                'Add your edits to prepared_check.arguments and call preview_repair; '
                'the original executed checks and runtime are retained, so do not rewrite the probe. '
                'For compatibility with a working HEAD, verify_behavior(mode="compare_head", proposed_edit=...) '
                'can compare the same boundary inputs on both implementations. Exercise overlapping conditions '
                'and observe the requested properties (including order and input state when relevant). '
                'When revising a failing candidate, use the current helper bodies to trace the first branch '
                'taken for the counterexample. candidate_progress distinguishes newly failing checks from '
                'resolved and still-failing checks for the same batch; preserve earlier passes while repairing. '
                'Recheck the changed candidate against those same inputs. '
                'If more than one check is required, all must pass on the same candidate_file_sha256 before delivery. '
                'Pass 2–4 pinned check1/candidate1 references together as a replay_check list to preview_repair to execute them as one group. '
                'A build pass does not replace behavior checks; if a type repair changes the candidate, rerun the original '
                'behavior check too. Use each returned prepared_check/next_action to retain its original command. '
                'When verified_candidate is returned, deliver its resource URI: the client can read the exact tested '
                'code and hash without regenerating them. Report candidate_file_sha256 when provided (candidate_sha256 may identify the entire snapshot), '
                'selected test results and any unverified requirements. Path syntax in a test is not proof that '
                'it ran on that operating system.\n'
                + json.dumps(evidence, ensure_ascii=False, separators=(',', ':')))

    @mcp.prompt(name='repair-function', title='Repair a function with current check results',
                description='Read a uniquely located function, attached original task clauses and any saved check results. Task text is not a verified behavioral oracle.')
    def repair_function(path: str, symbol: str) -> str:
        packet = code_context(path=path, symbol=symbol, mode='source', response_detail='repair')
        if packet.get('error'):
            return json.dumps({'error': packet['error']}, ensure_ascii=False)
        data = packet['data']
        if not data.get('target_symbol'):
            return json.dumps({'error': {'code': 'TARGET_NOT_RESOLVED',
                'message': 'The requested function is missing or ambiguous. Read code_context and supply its unique qualified name before generating a repair.',
                'details': {'path': path, 'symbol': symbol, 'resolution': data.get('target_resolution')}}},
                ensure_ascii=False)
        from .repair_references import add_attribute_evidence, preload_repair_references
        data['reference_context'] = preload_repair_references(engine, data)
        if data['reference_context']['status'] == 'source_changed':
            return json.dumps({'error': data['reference_context']['error']}, ensure_ascii=False)
        instructions = ['Repair the requested function against the original user task.']
        if not native_repair:
            instructions.append('Submit all edits against the original file.')
        if data['reference_context']['status'] == 'bounded':
            instructions.append('The reference_context supplies bounded hash-checked caller/test source from indexed navigation. Inspect its source witnesses alongside the target before changing behavior; navigation routes and runtime bindings are unverified, and no tests were executed by this prefetch.')
        if data.get('task_requirements'):
            instructions.append('The attached task clauses are exact host text; preserve their conditions and exceptions. A matching quote does not prove a predicate is correct.')
            if data['task_requirements'].get('truncated'):
                instructions.append('Read myagent://task/requirements for the remaining clauses before assessing completion.')
        else:
            instructions.append('No host task file is attached. Use the original conversation task; any requirements you supply to checks are caller assertions, not independently bound task text.')
        coverage = data.get('target_coverage', {})
        if coverage.get('complete') is not True:
            instructions.append('The complete function body is not established by this packet. Follow target_coverage.next when present; otherwise inspect the surrounding source before replacing the body.')
        checks = data.get('requirements_run', {})
        add_attribute_evidence(engine.workspace, data)
        if data.get('attribute_defaults'):
            instructions.append('Read attribute_defaults for existing same-file writes to a task-named attribute. '
                'Check whether the same condition applies to the destination after construction. '
                'For a fallback, exercise the actual two sources in the task with distinct values and an '
                'explicit empty destination. A source being present does not establish a missing destination.')
        if native_repair:
            instructions.append('Use the native work copy and the prepared host-check action below. '
                'For a precedence or fallback rule, check whether the public tests cover conflicting values, '
                'including explicit empty or false values. Before editing use preservation_probe for already '
                'correct behavior, with distinct values from both sources. The fixed preview_repair action '
                'tests the edited copy against the public checks and registered observations. '
                'When it passes, immediately return its verified_candidate.uri in the requested JSON.')
            return ' '.join(instructions) + '\n' + json.dumps(data, ensure_ascii=False, separators=(',', ':'))
        if checks.get('replay_check') and checks.get('source_witnesses_match'):
            instructions.append('A source-matched check batch is available. Use candidate_preview with preview_repair; keep the original inputs and predicates. New assertions cannot replace unresolved checks.')
        else:
            instructions.append('This packet contains no source-matched replayable batch. Use the original failing tests for the reproduction. For a precedence or fallback requirement, check which combinations those tests actually assert. If they omit the conflict, run a small production call before editing with distinct values from both sources. Include any explicit empty/false value named in the task and a missing-value control. Set expected results from the task. Reuse those exact cases against the final bytes, alongside the original tests. verify_behavior can run a task-derived probe, and verify_tests(mode="repair") accepts the original pytest selectors and proposed_edit.')
        instructions.append('Follow declaration_context.next for incomplete helper source that the repair depends on. Helper navigation does not prove runtime call identity.')
        instructions.append('For a compiler/type error use verify_build with the supplied installed project toolchain and flags. Preserve its prepared_check/next_action and the original behavior checks; after revising the candidate, both must pass on the same candidate_file_sha256 before delivery. Pass their 2–4 pinned check1/candidate1 references together as a replay_check list to preview_repair to execute them as one group. A runtime that strips types cannot establish type correctness; without a toolchain report compilation as unverified.')
        instructions.append('For a preservation requirement, use existing state and compare before/after values. Patch applicability alone is not behavioral correctness. Report checks actually executed and remaining uncertainty.')
        return ' '.join(instructions) + '\n' + json.dumps(data, ensure_ascii=False, separators=(',', ':'))

    @mcp.tool(annotations=READ_ONLY_QUERY, description=f"{CODE_INTEL_DESCRIPTION} Return a bounded relationship slice around task anchors.\n")
    def task_slice(
        anchors: list[str] | str,
        max_depth: int = 3,
        max_edges: int = 500,
        direction: str = "both",
        follow_runtime_flows: bool = False,
        max_pages: int = 4,
    ) -> dict[str, Any]:
        return invoke(services.task_slice, engine, anchors, max_depth, max_edges, direction, follow_runtime_flows, max_pages)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=f"{TASK_STATE_DESCRIPTION} Read persisted task status.\n")
    def status(task_id: str | None = None, limit: int = 20) -> dict[str, Any]:
        return invoke(services.status, engine, task_id, limit)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=f"{TASK_STATE_DESCRIPTION} Read persisted investigation and model-usage context for a task.\n")
    def context(task_id: str) -> dict[str, Any]:
        return invoke(services.context, engine, task_id)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=f"{TASK_STATE_DESCRIPTION} Build a bounded persisted task report.\n")
    def task_report(task_id: str, include_events: bool = False) -> dict[str, Any]:
        return invoke(services.task_report, engine, task_id, include_events)

    @mcp.tool(annotations=READ_ONLY_QUERY, description=f"{PROJECT_EXPERIENCE_DESCRIPTION} Retrieve freshness-bound project experience and relationship facts.\n")
    def memory(
        query: str = "",
        paths: list[str] | str | None = None,
        symbols: list[str] | str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        return invoke(services.memory, engine, query, paths, symbols, limit)

    @mcp.tool(annotations={'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': False}, description=f"{PROJECT_EXPERIENCE_DESCRIPTION} Record an explicit human lesson for a persisted task.\n")
    def learn(task_id: str, lesson: str) -> dict[str, Any]:
        return invoke(services.learn, engine, task_id, lesson)

    return mcp, engine


def run_stdio(
    workspace: str,
    database: str | None = None,
    data_root: str | None = None,
    task_file: str | None = None,
    *,
    auto_index: bool = False,
    fixed_session: tuple[str, str, str] | None = None,
    share_reference_examples: bool = False,
    read_capture: tuple[str,str,str] | None = None,
) -> None:
    mcp, engine = create_server(workspace, database, data_root, task_file, auto_index=auto_index,
                                fixed_session=fixed_session, share_reference_examples=share_reference_examples,
                                read_capture=read_capture)
    try:
        mcp.run(transport="stdio")
    finally:
        engine.close()
