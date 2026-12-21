"""Generate client wiring without overwriting the user's global configuration."""
from __future__ import annotations

import json
from pathlib import Path
import sys

QUESTION_WORKFLOW = '''For a source question about named functions, callers or arguments, start with myagent source_question using the user's question verbatim. Discover source_question if deferred. Read data.answer and data.sources and follow next.arguments for requested callers. For evidence_only or needs_lookup, read missing premises with code_context or local search. Cite file paths and lines. Keep upstream_calls separate from direct callers and state limits on coverage. Do not run verification for read-only questions.'''

CLIENT_WORKFLOW = QUESTION_WORKFLOW + '''
Use myagent MCP as repository and execution evidence. The user's complete requirements define correct behavior; source code and passing self-written checks may both be wrong. Use compact tool responses by default; request full output only when a specific required fact is missing.
When preparing a candidate with a saved requirements batch, call preview_repair if the client permits execution. Revise failing edits against the original source. When the host applies proposals and runs checks, deliver the requested patch or function body even in a read-only session. If the user explicitly authorizes write-back, call apply_candidate with the exact passed delivery reference and confirm=true; otherwise leave the verified candidate unapplied. Use the host's actual failed assertions for the next edit and retain passing controls. Attribute executed results to the host and keep unexecuted proposals unverified.
For a repair, first call verification_status(mode="requirements"). When it returns a saved failed_batch_replay for this task, use its replay_check before editing and again after editing until the original failures are resolved. Read the triggering call and each failed predicate together. If two clauses appear to conflict, hold the fixture constant and vary only the triggering condition in a separate control. A passing control cannot clear the original reproduction. If no reproduction exists, establish one below.
1. Discover code_context, code_context_batch, verify_behavior and review_patch_contract (ALL_TOOLS when deferred). Read code_context for the target; when multiple known files or symbols are needed, use one bounded code_context_batch call instead of serial reads, with each query max_chars between 500 and 4000. Inspect relevant callers/types with ordinary tools where needed. Work on the production implementation, within the user's edit scope. When changing a schema, serializer or validator that feeds a public representation, inspect that derived output and its dedicated tests (for example JSON Schema or serialized output); lexical test candidates are bounded and may omit a separate output suite.
2. Run task-derived checks with verify_behavior(mode="requirements") before editing to establish failures. Bind each check to a complete original clause using requirement_id or requirement. Derive expectations from its conditions and exceptions, not from current output. Exercise both sides of relevant conditions and filter combinations. For a preservation requirement, create the original state in probe_source, perform the real production call in action_source, and compare a pre-action snapshot to the post-action state with relation="preserves" (whole object/array) or relation="equal" (raw scalar). Never write a post-state assertion whose expected value is copied from the observed output; that can certify an overwrite. Required changes and absent-state initialization need separate cases. Keep the task runtime/loader and use "{probe}" as the generated script path.
3. Repair the observed code failures and rerun the same checks without weakening their expectations, narrowing snapshots, or replacing triggering inputs. Read failure_review or verification_plan.next_action with the cited full clauses. A literal assertion accepting an overwrite does not demonstrate preservation. If a declaration is actually wrong, explain its precise disagreement with the original clause and keep the requirement unresolved until verified.
4. After the final checks, run review_patch_contract, supplying allowed_function_bodies when required. Address source/test witnesses and relevant remaining behavior. failed, stale, incomplete and unverified are unresolved, including when submitted_check_status=passed. Report actual executed checks and limitations; neither a smoke pass nor valid edit scope proves the whole repair.
For behavior conditional on a mode, use two fresh copies of the same triggering fixture. Make one call with the mode enabled and one with it disabled or omitted. Inspect the side effects in both. A production caller may compute a flag automatically while the function also accepts direct calls.
Use compact responses by default. Read full evidence only for a missing fact. Advanced input formats and observation fields are documented at myagent://verification/guide; read it when needed rather than treating every diagnostic as a mandatory extra test. No tool receipt independently proves complete task correctness.
'''


def server_config(workspace, database=None, data_root=None, task_file=None, wire_mode=None):
    root = Path(workspace).resolve()
    if not root.is_dir():
        raise ValueError('workspace must be an existing directory')
    args = ['-m', 'myagent_mcp', 'serve', '--workspace', str(root)]
    if wire_mode is not None:
        if wire_mode not in {'dual', 'structured_only', 'content_only'}:
            raise ValueError('wire_mode must be dual, structured_only or content_only')
        args += ['--wire-mode', wire_mode]
    if database is not None:
        args += ['--database', str(database)]
    if data_root is not None:
        args += ['--data-root', str(Path(data_root).resolve())]
    if task_file is not None:
        from .task_requirements import TaskRequirements
        task = TaskRequirements(task_file)
        args += ['--task-file', str(task.path)]
    return {'command': str(Path(sys.executable).resolve()), 'args': args,
            'required': True, 'startup_timeout_sec': 30, 'tool_timeout_sec': 90}


def render_client_config(client, workspace, database=None, data_root=None, *, with_workflow=False,
                         task_file=None, wire_mode=None):
    config = server_config(workspace, database, data_root, task_file, wire_mode)
    if client == 'codex':
        workflow = ('# Merge with existing developer_instructions if one is already configured.\n'
                    + 'developer_instructions = ' + json.dumps(CLIENT_WORKFLOW, ensure_ascii=False) + '\n\n') if with_workflow else ''
        return workflow + '[mcp_servers.myagent]\n' + '\n'.join(
            key + ' = ' + json.dumps(value, ensure_ascii=False) for key, value in config.items()) + '\n'
    if client == 'claude':
        if with_workflow:
            raise ValueError('--with-workflow currently generates Codex developer_instructions only')
        return json.dumps({'mcpServers': {'myagent': {key: config[key] for key in ('command', 'args')}}},
                          ensure_ascii=False, indent=2) + '\n'
    raise ValueError('client must be codex or claude')
