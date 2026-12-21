"""Pass deterministic evidence to an installed client; no model API or agent loop."""
from __future__ import annotations

import os
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time


def client_executable(client, workspace):
    if client not in {'codex', 'claude'}:
        raise ValueError('client must be codex or claude')
    root = Path(workspace).resolve()
    # Never interpret a batch/PowerShell launcher or resolve a repository-local
    # executable. On Windows prefer the native client, then a known npm entry.
    directories = []
    for entry in os.get_exec_path():
        if not entry:
            continue
        directory = Path(entry).resolve()
        if directory.is_relative_to(root):
            continue
        directories.append(directory)
    for directory in directories:
        name = client + '.exe' if os.name == 'nt' else client
        candidate = directory/name
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root) and shutil.which(str(candidate)):
            return [str(resolved)]
    if os.name == 'nt':
        for directory in directories:
            package = directory/'node_modules'/('@openai/codex' if client == 'codex' else '@anthropic-ai/claude-code')
            native = package/'bin/claude.exe'
            if client == 'claude' and native.is_file() and not native.resolve().is_relative_to(root):
                return [str(native.resolve())]
            script = package/('bin/codex.js' if client == 'codex' else 'cli.js')
            if script.is_file() and not script.resolve().is_relative_to(root):
                for node_dir in directories:
                    node = node_dir/'node.exe'
                    if node.is_file() and not node.resolve().is_relative_to(root):
                        return [str(node.resolve()), str(script.resolve())]
    raise ValueError(f'{client} is not installed on PATH; install/configure the client first, or use explain-prompt to export evidence.')


def client_environment():
    host_keys = {'CODEX_THREAD_ID', 'CODEX_SESSION_ID', 'CODEX_TOOL_CALL_ID',
                 'CODEX_PERMISSION_PROFILE', 'CODEX_TASK_WORKSPACE_VERIFYING_IDENTITY'}
    return {key: value for key, value in os.environ.items()
            if key not in host_keys and not key.startswith(
                ('CODEX_APP_', 'CODEX_WINDOWS_', 'CODEX_INTERNAL_', 'CODEX_SAGE_'))}


def _check_hashes(workspace, hashes):
    from myagent.errors import PolicyError
    from myagent.workspace import Workspace
    from .engine import DEFAULT_PROTECTED
    current = Workspace(workspace, DEFAULT_PROTECTED)
    for path, digest in hashes:
        try:
            actual = current.hash_file(path, allow_missing=True)
        except PolicyError as exc:
            raise ValueError('Source packet no longer readable: ' + path) from exc
        if actual != digest:
            raise ValueError('Source packet changed during answer generation: ' + path)


def _publish(text):
    sys.stdout.buffer.write((text if text.endswith('\n') else text+'\n').encode('utf-8'))
    return 0


def run_question(command, client, workspace, prompt, *, database=None, data_root=None, task_file=None,
                 timeout_seconds=600, codex_profile='source', wire_mode=None, answer_cache=None):
    from .question_profile import QuestionBatch, packet_ready
    options = dict(database=database, data_root=data_root, task_file=task_file,
                   codex_profile=codex_profile, wire_mode=wire_mode, answer_cache=answer_cache)
    if not isinstance(prompt, QuestionBatch):
        return _ask(command, client, workspace, prompt, timeout_seconds=timeout_seconds, **options)
    if client != 'codex' or codex_profile != 'packet':
        raise ValueError('Multiple questions require Codex packet mode')
    # Each open question needs a private receipt registry. Closed packets can share one call.
    batch = prompt
    closed = [i for i, text in batch.prompts.items() if packet_ready(text)]
    jobs = ([closed] if closed else []) + [[i] for i in batch.prompts if i not in closed]
    start = time.monotonic()
    for index, indices in enumerate(jobs):
        remaining = timeout_seconds - (time.monotonic() - start) if index else timeout_seconds
        if remaining < 1:
            print('Question batch timed out; no answer delivered.', file=sys.stderr)
            return 124
        texts = [batch.prompts[i] for i in indices]

        def collect(parts, hashes):
            batch.answers.update(zip(indices, parts, strict=True))
            batch.hashes.update(hashes)
            return 0

        code = _ask(command, client, workspace, texts[0] if len(texts)==1 else texts,
                    timeout_seconds=remaining, collect=collect, **options)
        if code:
            return code
    try:
        _check_hashes(workspace, batch.hashes)
    except (ValueError, OSError) as exc:
        print(f'Answer rejected: {exc}', file=sys.stderr)
        return 2
    return _publish(batch.render())


def _ask(command, client, workspace, prompt, *, database, data_root, task_file, timeout_seconds,
         codex_profile, wire_mode, answer_cache, collect=None):
    from .answer_citations import MAX_ANSWER_BYTES, source_evidence
    from .answer_rendering import MARKER_INSTRUCTION, OUTPUT_SIZE_INSTRUCTION, marker_only_prompt
    from .answer_blocks import ANSWER_BLOCK_INSTRUCTION
    from .client_config import server_config
    if codex_profile not in {'source', 'inherit', 'packet'}:
        raise ValueError('codex_profile must be source, packet or inherit')
    from .question_profile import batch_request, packet_ready, packet_request
    groups = {}
    upstream = []
    if isinstance(prompt, list):
        if client != 'codex' or codex_profile != 'packet':
            raise ValueError('Multiple questions require Codex packet mode')
        request, groups = batch_request(prompt)
        sources = {k:v for group in groups.values() for k,v in group.items()}
        packet = True
    else:
        prompt = marker_only_prompt(prompt)
        sources = source_evidence(prompt)
        evidence = json.loads(prompt.rpartition('\nSource evidence:\n')[2])
        upstream = evidence.get('caller_lookup',{}).get('upstream_calls',[])
        packet = client == 'codex' and codex_profile == 'packet' and packet_ready(prompt)
        request = packet_request(prompt) if packet else (
            'Read-only source question: do not edit files or run tests/builds. '
            'Use the supplied evidence and read additional source only when needed. ' + OUTPUT_SIZE_INSTRUCTION + '\n'
            + ANSWER_BLOCK_INSTRUCTION + '\n' + MARKER_INSTRUCTION + '\n' + prompt)
    cache = None
    if packet and answer_cache is not None:
        from .question_profile import answer_entry
        cache = answer_entry(answer_cache, workspace, request, sources)
        if cache is not None and cache.exists():
            with cache.open('rb') as stream:
                raw = stream.read(MAX_ANSWER_BYTES+1)
            return _deliver(raw, sources, groups, workspace, packet=True, reused=True, collect=collect)
    # Keep the historical dual representation by default, but allow a host
    # that has opted into the compact MCP wire format to carry that choice
    # into the transient server used by ``myagent-mcp ask``.  Without this,
    # ``client-config --wire-mode structured_only`` and a direct ``ask``
    # invocation behaved differently even though they used the same server.
    explicit_wire_mode = wire_mode is not None
    if wire_mode is None:
        wire_mode = os.environ.get('MYAGENT_MCP_WIRE_MODE', '').strip().casefold() or None
    if wire_mode not in {None, 'dual', 'structured_only', 'content_only'}:
        if explicit_wire_mode:
            raise ValueError('wire_mode must be dual, structured_only or content_only')
        wire_mode = None
    config = server_config(workspace, database, data_root, task_file, wire_mode=wire_mode)
    # A transient read-only question should not start an unrelated repository
    # build behind the model. Source tools work immediately and existing graph
    # data remains available under its normal freshness guard. Full indexing
    # stays an explicit CLI operation or the normal persistent serve workflow.
    config['args'].append('--no-auto-index')
    if client == 'codex':
        argv = [*command, 'exec', '--sandbox', 'read-only', '--cd', str(Path(workspace).resolve())]
        if not packet:
            for key, value in config.items():
                argv += ['-c', 'mcp_servers.myagent.' + key + '=' + json.dumps(value)]
        argv += ['-']
    elif client == 'claude':
        wiring = None
        argv = [*command, '--print', '--input-format', 'text', '--output-format', 'text',
                '--tools', 'Read,Glob,Grep']
    else:
        raise ValueError('client must be codex or claude')
    environment = client_environment()
    # stdin preserves Unicode/large contexts and keeps source/question text out
    # of process arguments and shell expansion. Keep the client's auth/config.
    # Read the final answer separately from client progress/tool output. Never
    # reinterpret a client's log as its answer or retry the model implicitly.
    # A client may leave a short-lived child process holding an inherited log
    # handle on Windows after its final answer is written. Cleanup must not
    # turn an otherwise validated answer into exit code 1; the directory is
    # private, bounded and disposable.
    with tempfile.TemporaryDirectory(prefix='myagent-answer-', ignore_cleanup_errors=True) as directory:
        from .answer_sources import AnswerSources, ENVIRONMENT_KEY
        receipts = None if packet else AnswerSources.create(Path(directory) / 'sources.sqlite', workspace)
        # Bind the connected MCP to this ask session. The host subsequently
        # validates newly supplied source IDs as well as its initial packet.
        config['env'] = {ENVIRONMENT_KEY: str(receipts.path)} if receipts else {}
        if client == 'codex':
            if codex_profile != 'inherit':
                from .question_profile import write_source_profile
                instructions, schema = write_source_profile(directory, packet=packet, batch_keys=groups.keys())
                argv[-1:-1] = ['-c', 'model_instructions_file=' + json.dumps(str(instructions)),
                               '--output-schema', str(schema)]
            # Codex -c parses TOML values, not JSON objects. Pass scalar dotted
            # keys so a JSON object cannot fall back to an invalid string.
            for key, value in config['env'].items():
                argv[-1:-1] = ['-c', 'mcp_servers.myagent.env.' + key + '=' + json.dumps(value)]
        if client == 'claude':
            wiring = Path(directory) / 'mcp.json'
            wiring.write_text(json.dumps(
                {'mcpServers': {'myagent': {key: config[key] for key in ('command', 'args', 'env')}}},
                ensure_ascii=False), encoding='utf-8')
            argv += ['--mcp-config', str(wiring)]
        final = Path(directory)/'answer.txt'
        if client == 'codex':
            argv[-1:-1] = ['--output-last-message', str(final)]
        with (Path(directory)/'client.stdout').open('w+b') as output, \
                (Path(directory)/'client.stderr').open('w+b') as diagnostics:
            from .question_process import run_client
            completed = run_client(argv, request.encode('utf-8'), workspace, environment, output, diagnostics,
                                   timeout_seconds=timeout_seconds)
            if completed['reason']:
                code = 124 if completed['reason'] == 'timeout' else 125
                print(json.dumps({'error': 'QUESTION_CLIENT_TIMEOUT' if code == 124 else 'QUESTION_CLIENT_OUTPUT_LIMIT',
                    'timeout_seconds': timeout_seconds, 'elapsed_seconds': completed['elapsed_seconds'],
                    'answer_delivered': False, 'model_retries': 0}), file=sys.stderr)
                return code
            if completed['exit_code']:
                print(f'Client failed with exit code {completed["exit_code"]}; no checked answer delivered.',file=sys.stderr)
                for stream in (diagnostics, output):
                    stream.seek(0, 2)
                    stream.seek(max(0, stream.tell()-8000))
                    sys.stderr.write(stream.read().decode('utf8', errors='replace'))
                return completed['exit_code']
            if client == 'codex':
                if not final.is_file():
                    print('Answer rejected: client produced no final answer file.', file=sys.stderr)
                    return 2
                with final.open('rb') as stream:
                    raw = stream.read(MAX_ANSWER_BYTES+1)
            else:
                output.seek(0)
                raw = output.read(MAX_ANSWER_BYTES+1)
        return _deliver(raw, sources, groups, workspace, packet=packet, receipts=receipts, cache=cache,
                        collect=collect, upstream=upstream)


def _deliver(raw, sources, groups, workspace, *, packet, receipts=None, cache=None, reused=False, collect=None,
             upstream=()):
    from .answer_blocks import render_answer_blocks, render_batch
    try:
        answer = raw.decode('utf8')
        if groups:
            rendered, report = render_batch(answer, groups, workspace)
        else:
            sources = receipts.merge(sources) if receipts else sources
            rendered, report = render_answer_blocks(answer, sources, workspace)
            if upstream and report['status']!='rejected':
                from .answer_rendering import upstream_notes
                rendered += upstream_notes(upstream,json.loads(answer)['claims'],sources,workspace)
        hashes = {(s['file_path'], s['file_hash']) for s in sources.values()
                  if packet or collect or s.get('parameter_flow_witness')}
        if packet or (hashes and not collect):
            _check_hashes(workspace, hashes)
    except (ValueError, UnicodeError, OSError, sqlite3.Error) as exc:
        print(f'Answer rejected: {exc}', file=sys.stderr)
        return 2
    if report['status'] == 'rejected':
        print(json.dumps({'error':'INVALID_ANSWER_CITATIONS', **report},ensure_ascii=False),file=sys.stderr)
        return 2
    if reused:
        print('Reused checked answer; no model call.', file=sys.stderr)
    if cache is not None:
        try:
            with cache.open('xb') as stream:
                stream.write(raw)
        except FileExistsError:
            pass
        except OSError as exc:
            print(f'Answer not cached: {exc}', file=sys.stderr)
    if collect:
        return collect(rendered.values() if groups else [rendered], hashes)
    if groups:
        rendered = '\n\n'.join(f'{key}:\n{text}' for key, text in rendered.items())
    return _publish(rendered)
