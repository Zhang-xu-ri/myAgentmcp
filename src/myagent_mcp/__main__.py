from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

# ``python -m myagent_mcp`` is normally launched with the target repository as
# its current directory.  Removing that directory before importing the MCP SDK
# prevents a repository package (for example ``pydantic/``) from shadowing the
# SDK's installed third-party dependencies during stdio startup.
_LAUNCH_CWD = os.path.abspath(os.getcwd())
sys.path[:] = [entry for entry in sys.path if entry not in ("", _LAUNCH_CWD)]

from .engine import Engine
from . import __version__


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="myagent-mcp",
        description="Deterministic code intelligence MCP server",
    )
    parser.add_argument("command", nargs="?", choices=("serve", "index", "check", "doctor", "verify-contract", "replay-requirements", "preview-repair", "repair-prompt", "repair", "capture-baseline", "recover-repair", "apply-candidate", "explain-prompt", "ask", "install-parsers", "client-config"), default="serve")
    parser.add_argument("--version", action="version", version=f"myagent-mcp {__version__}")
    parser.add_argument("--workspace", default=os.getcwd())
    parser.add_argument("--database", "--index", dest="database", default=None)
    parser.add_argument(
        "--data-root",
        default=None,
        help="allow an external database only below this directory",
    )
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument('--resume', action='store_true',
                        help='index: preserve checkpoints and resume only source-bound work; --max-files bounds each pass')
    parser.add_argument('--max-file-bytes', type=int,
                        help='index: maximum bytes per source file (default 1000000, maximum 10000000)')
    indexing = parser.add_mutually_exclusive_group()
    indexing.add_argument('--auto-index', action='store_true', help='serve: opt into a bounded initial background build')
    indexing.add_argument('--no-auto-index', action='store_true', help='serve: source-first startup (default)')
    parser.add_argument('--wire-mode', choices=('dual', 'structured_only', 'content_only'), default=None,
                        help='default dual; use structured_only only if the client exposes structuredContent to the model')
    parser.add_argument('--spec', help='repository-relative JSON probe specification for verify-contract')
    parser.add_argument('--replay-check', help='original replay token pinned by the host before applying the proposal')
    parser.add_argument('--recovery-ref', help='recover-repair: retained unverified draft; executes its original fixed checks without calling a model')
    parser.add_argument('--candidate-uri', help='apply-candidate: write the verified delivery identified by the candidate_uri from repair')
    parser.add_argument('--timeout-seconds', type=float, default=20.0,
                        help='command timeout, default 20s. With --test-node, bind 0.1 to 60s to the selected suite within the shared check budget')
    parser.add_argument('--client-timeout-seconds', type=float, default=600.0,
                        help='ask/repair client turn budget, 1–3600 seconds; excludes source prefetch and final host checks')
    parser.add_argument('--probe-path', help='explicit PATH for checks; inherits SYSTEMROOT/WINDIR plus explicit --probe-env-file variables')
    parser.add_argument('--probe-env-file', help='host-selected JSON string environment map for project checks, at most 16 KiB')
    parser.add_argument('--allow-verification', action='store_true',
                        help='authorize local verification; fixed serve also requires --task-file --checks-file --path --symbol --probe-path')
    parser.add_argument('--client', choices=('codex', 'claude'), default='codex', help='client for ask or client-config; ask uses its existing model/auth configuration')
    parser.add_argument('--codex-question-profile', choices=('source', 'inherit', 'packet'), default=None,
                        help='ask --client codex: packet skips transient MCP for complete function excerpts and falls back to source for incomplete or test/binding questions; source is default; inherit keeps client instructions/output settings')
    parser.add_argument('--with-workflow', action='store_true', help='include the optional Codex evidence workflow in printed config')
    parser.add_argument('--task-file', help='host-supplied UTF-8 task text; bind requirement checks to exact complete clauses')
    parser.add_argument('--checks-file', help='host JSON plan of 1–4 project checks for fixed serve, repair or capture-baseline')
    parser.add_argument('--fixed-session', action='store_true', help='repair: use only the selected function and fixed MCP preview, withholding check inputs from the initial prompt')
    parser.add_argument('--share-test-source', action='store_true', help='Python repair --fixed-session: send bounded current workspace test excerpts, including examples outside the pytest plan. Does not authorize additional execution.')
    parser.add_argument('--diagnose-first', action='store_true', help='repair --fixed-session: run trusted checks on current source first and send bounded failure details to the model')
    parser.add_argument('--output-plan', help='capture-baseline: new JSON plan with stable observations from trusted Git HEAD')
    parser.add_argument('--reference-plan', help='Python completion: include a trusted captured behavior plan from outside the workspace')
    parser.add_argument('--from-tests', action='append', help='original pytest file or node ID, or a committed JS/TS test file with --test-node. Repeat up to six times')
    parser.add_argument('--auto-tests', action='store_true', help='select pytest callers (direct first, then bounded wrappers) from trusted HEAD for capture-baseline or repair, or a small Node suite for repair')
    parser.add_argument('--preserve-exceptions', action='store_true',
                        help='Python repair with selected tests: require unchanged observed exception types, messages and causes')
    parser.add_argument('--mypy', help='Python repair: also require this absolute external mypy executable to accept the target file')
    parser.add_argument('--mypy-arg', action='append', help='Repeat for project settings, e.g. --mypy-arg=--strict')
    parser.add_argument('--test-node', help='repair --direct-body or --fixed-session: absolute Node executable for original JS/TS tests. TS requires runtime support or --node-runner')
    parser.add_argument('--node-runner', help='trusted external JS test runner accepting selected paths; default: node --test')
    parser.add_argument('--capture-state', action='store_true', help='capture-baseline --from-tests: compare list/dict mutations and returned references')
    parser.add_argument('--probe-varargs', action='store_true', help='capture-baseline --from-tests: also execute empty and reordered pairs of observed *args on trusted HEAD')
    parser.add_argument('--probe-digits', action='store_true', help='capture-baseline --from-tests: compare return types and exceptions, adding up to 32 fullwidth-digit variants on trusted HEAD')
    parser.add_argument('--probe-options', action='store_true', help='capture-baseline or repair --auto-tests: combine field errors and try omitted options with True or zero on trusted HEAD, up to 32 additional calls')
    parser.add_argument('--share-reference-examples', action='store_true', help='Serve or repair: share bounded Python behavior examples. May contain sensitive data.')
    parser.add_argument('--probe-objects', action='store_true', help='Repeat trusted Python factory calls and compare type, equality, identity and pickle.dumps success. With --auto-tests, also try scalar inputs for optional tuple keywords.')
    parser.add_argument('--probe-repeat', action='store_true', help='Trusted Python methods only. Repeat up to eight successes on copies and compare fields, containers, outcomes and up to eight original exceptions with HEAD. Field names and messages may be shared. Additional calls may have external effects.')
    parser.add_argument('--probe-order', action='store_true', help='repair --fixed-session --test-python: probe stable deduplication with additional permutations of explicit example values')
    parser.add_argument('--test-runner', choices=('pytest', 'unittest'), help='capture-baseline: test runner (default pytest)')
    parser.add_argument('--test-python', help='capture-baseline or repair --fixed-session/--direct-body: external Python interpreter for project checks')
    parser.add_argument('--native-edits', action='store_true',
                        help='repair: allow native edits in a temporary work copy; requires fixed checks and verification authorization')
    parser.add_argument('--direct-body', action='store_true',
                        help='repair: request one placeholder body from a read-only client; host runs fixed checks')
    parser.add_argument('--retry-on-failure', action='store_true',
                        help='direct body only: send the failed body and bounded diagnostics for one revision within the same client budget')
    parser.add_argument('--codex-native-sandbox', choices=('workspace-write', 'danger-full-access'), default=None,
                        help='repair --client codex --native-edits: explicitly select native command permissions; default workspace-write')
    parser.add_argument('--additional-path', action='append', default=None,
                        help='repair --native-edits: another existing production file; repeat up to 7 times for combined verification')
    parser.add_argument('--path', help='source path; optional hint for ask/explain-prompt, required for repair')
    parser.add_argument('--symbol', help='target symbol; optional hint for ask/explain-prompt, required for repair')
    parser.add_argument('--question', help='question for explain-prompt or ask; alternatively supply --task-file')
    parser.add_argument('--questions-file', help='ask: 2-4 Codex questions as a UTF-8 JSON array of path, symbol, question objects. Exact declarations are local. Each question needing additional source checks uses a separate read-only session.')
    parser.add_argument('--answer-cache', help='ask: reuse checked packet answers in a trusted private directory outside the workspace')
    return parser


def _local_prompt(args):
    """Prepare the first client message and close its engine before handoff."""
    from contextlib import closing

    is_question = args.command in ('ask', 'explain-prompt')
    options = dict(data_root=args.data_root, task_file=args.task_file)
    hints = {key: value for key, value in (('path', args.path), ('symbol', args.symbol)) if value is not None}
    if is_question:
        with closing(Engine(args.workspace, args.database, **options)) as engine:
            if args.questions_file is not None:
                from .question_profile import batch_prompts
                return batch_prompts(engine, args.questions_file)
            question = args.question if args.question is not None else engine.task_requirements.raw.decode('utf-8-sig')
            allow_local = args.command == 'ask' and args.question is not None
            from .repository_question import _caller_clause, repository_question
            if args.path and args.symbol and not _caller_clause(question,args.symbol):
                from .function_prompt import function_question
                return function_question(engine, args.path, args.symbol, question, allow_local=allow_local)
            return repository_question(engine, question, **hints, allow_local=allow_local)

    if args.command == 'repair-prompt' and not hints:
        from .change_discovery import change_prompt
        from .services import investigate_change_packet
        with closing(Engine(args.workspace, args.database, **options)) as engine:
            task = engine.task_requirements
            response = investigate_change_packet(engine, requirement=task.raw.decode('utf-8-sig'))
            task.fresh()
            if response['error']:
                raise ValueError(response['error']['code'] + ': ' + response['error']['message'])
            return change_prompt(response['data'])

    import asyncio
    from .server import create_server
    server, engine = create_server(args.workspace, args.database, **options,
                                   native_repair=args.command == 'repair' and args.native_edits)
    with closing(engine):
        prompt = asyncio.run(server.get_prompt('repair-function', hints))
        return prompt.messages[0].content.text


def main() -> None:
    args = _parser().parse_args()
    if args.answer_cache is not None:
        if (not args.answer_cache.strip() or args.command != 'ask' or args.client != 'codex'
                or args.codex_question_profile not in (None, 'packet')):
            _parser().error('--answer-cache requires ask --client codex in packet mode and a trusted directory')
        args.codex_question_profile = 'packet'
    if args.questions_file is not None:
        if (args.command != 'ask' or args.client != 'codex' or args.codex_question_profile not in (None, 'packet')
                or any(x is not None for x in (args.path, args.symbol, args.question, args.task_file))):
            _parser().error('--questions-file requires ask --client codex in packet mode without single-question arguments')
        args.codex_question_profile = 'packet'
    if args.codex_question_profile is not None and (args.command != 'ask' or args.client != 'codex'):
        _parser().error('--codex-question-profile requires ask --client codex')
    if args.codex_native_sandbox is not None and (args.command != 'repair' or args.client != 'codex'
            or not args.native_edits or not args.allow_verification or not args.checks_file):
        _parser().error('--codex-native-sandbox requires repair --client codex --native-edits --checks-file --allow-verification')
    if args.command in ('ask', 'repair') and not 1 <= args.client_timeout_seconds <= 3600:
        _parser().error('--client-timeout-seconds must be between 1 and 3600 seconds')
    if args.resume and args.command != 'index':
        _parser().error('--resume requires index')
    if args.max_file_bytes is not None and (args.command != 'index' or not 1 <= args.max_file_bytes <= 10_000_000):
        _parser().error('--max-file-bytes requires index and a value between 1 and 10000000')
    if (args.no_auto_index or args.auto_index) and args.command != 'serve':
        _parser().error('--auto-index and --no-auto-index require serve')
    if args.wire_mode is not None and args.command not in {'serve', 'client-config', 'ask'}:
        _parser().error('--wire-mode requires serve, ask or client-config')
    fixed_session = None
    from_task = (args.fixed_session or args.direct_body) and args.test_python is not None
    if args.probe_repeat and not (args.command == 'repair' and from_task and args.allow_verification and (args.auto_tests or args.from_tests)):
        _parser().error('--probe-repeat requires authorized Python repair and selected tests')
    if args.mypy is not None and not (args.command == 'repair' and from_task and args.allow_verification):
        _parser().error('--mypy requires authorized Python repair with --test-python')
    if args.mypy_arg and not args.mypy:
        _parser().error('--mypy-arg requires --mypy')
    if args.preserve_exceptions and not (from_task and (args.auto_tests or args.from_tests)):
        _parser().error('--preserve-exceptions requires Python repair with --auto-tests or --from-tests')
    read_capture = None
    if args.command == 'serve' and args.reference_plan is not None:
        if not (args.path and args.symbol and args.share_reference_examples) or args.allow_verification or args.checks_file:
            _parser().error('Read-only --reference-plan requires --path --symbol --share-reference-examples without verification')
        read_capture=(args.reference_plan,args.path,args.symbol)
    elif args.reference_plan is not None and not from_task:
        _parser().error('--reference-plan requires serve or Python repair with --fixed-session or --direct-body')
    if args.diagnose_first and not args.fixed_session:
        _parser().error('--diagnose-first requires repair --fixed-session')
    if args.share_test_source and not (args.fixed_session and args.path and args.path.endswith('.py')):
        _parser().error('--share-test-source requires Python repair --fixed-session')
    if args.share_reference_examples and not (read_capture or args.fixed_session or args.direct_body or (args.command == 'serve' and args.checks_file)):
        _parser().error('--share-reference-examples requires fixed serve or repair --fixed-session/--direct-body')
    node_tests = args.test_node is not None
    if node_tests and (not (args.fixed_session or args.direct_body) or from_task or args.checks_file is not None
                       or not (args.auto_tests or args.from_tests) or not args.probe_path):
        _parser().error('--test-node requires --fixed-session or --direct-body, --probe-path and --auto-tests or --from-tests, without --test-python or --checks-file')
    if args.node_runner is not None and not node_tests:
        _parser().error('--node-runner requires --test-node')
    auto_capture = args.command == 'capture-baseline' and args.auto_tests
    if auto_capture and args.test_runner not in (None, 'pytest'):
        _parser().error('Automatic capture supports pytest only')
    if args.auto_tests and (not (from_task or node_tests or auto_capture) or args.from_tests is not None):
        _parser().error('Use --auto-tests with capture-baseline or fixed repair and omit --from-tests')
    if args.probe_order and not from_task:
        _parser().error('--probe-order requires --test-python with --fixed-session or --direct-body')
    if from_task and (not args.test_python or args.checks_file is not None):
        _parser().error('Choose exactly one of --test-python or --checks-file for fixed repair')
    if args.fixed_session and (args.command != 'repair' or not args.allow_verification or not (args.checks_file or from_task or node_tests)
                               or not args.probe_path or args.direct_body or args.native_edits):
        _parser().error('--fixed-session requires repair --allow-verification --probe-path and one of --checks-file, --test-python or --test-node without --direct-body or --native-edits')
    if args.command == 'serve' and (args.allow_verification or args.checks_file is not None
                                    or args.probe_path is not None or args.probe_env_file is not None):
        if not all((args.allow_verification, args.checks_file, args.probe_path, args.task_file, args.path, args.symbol)):
            _parser().error('Fixed serve requires --allow-verification --checks-file --probe-path --task-file --path --symbol')
        fixed_session = (args.checks_file, args.path, args.symbol)
    if args.allow_verification and args.command not in ('serve', 'repair', 'recover-repair', 'capture-baseline'):
        _parser().error('--allow-verification requires fixed serve, repair, capture-baseline or recover-repair')
    if args.checks_file is not None and (args.command not in ('serve', 'repair', 'capture-baseline') or not args.allow_verification):
        _parser().error('--checks-file requires serve, repair or capture-baseline with --allow-verification')
    capture_selection = auto_capture or bool(args.from_tests)
    if args.probe_options and args.command != 'capture-baseline':
        if not (from_task and args.auto_tests and args.probe_path and args.allow_verification) or (
                args.reference_plan or args.probe_objects or args.from_tests):
            _parser().error('Option probes need Python repair --auto-tests --probe-path and no other reference plan or object probe')
    if auto_capture or args.capture_state or args.probe_varargs or args.probe_digits or (args.probe_options and not from_task) or (args.probe_objects and not from_task) or args.test_runner is not None or (not (from_task or node_tests) and (args.from_tests is not None or args.test_python is not None)):
        if args.command != 'capture-baseline' or not (capture_selection and args.test_python and args.path and args.symbol):
            _parser().error('Test capture requires --from-tests or --auto-tests with --test-python --path --symbol')
    if args.command == 'capture-baseline':
        if bool(args.checks_file) == capture_selection or not (args.allow_verification and args.output_plan):
            _parser().error('capture-baseline requires --checks-file, --auto-tests or --from-tests with --output-plan and --allow-verification')
        if not (args.probe_path or os.environ.get('MYAGENT_PROBE_PATH')):
            _parser().error('capture-baseline requires --probe-path or MYAGENT_PROBE_PATH')
    elif args.output_plan is not None:
        _parser().error('--output-plan requires capture-baseline')
    if args.retry_on_failure and not args.direct_body:
        _parser().error('--retry-on-failure requires --direct-body')
    if args.direct_body and (args.command != 'repair' or args.native_edits or not (args.checks_file or from_task or node_tests) or not args.allow_verification):
        _parser().error('--direct-body requires repair --allow-verification with --checks-file, --test-node or --test-python and without --native-edits')
    if args.native_edits and (args.command != 'repair' or not args.checks_file or not args.allow_verification):
        _parser().error('--native-edits requires repair --checks-file --allow-verification')
    if args.additional_path and (args.command != 'repair' or not args.native_edits or len(args.additional_path) > 7):
        _parser().error('--additional-path requires repair --native-edits, at most 7 additional files')
    if args.probe_path is not None:
        if args.command not in ('serve', 'repair', 'recover-repair', 'apply-candidate', 'capture-baseline'):
            _parser().error('--probe-path requires repair, recover-repair, capture-baseline or apply-candidate')
        os.environ['MYAGENT_PROBE_PATH'] = args.probe_path
    if args.probe_env_file is not None:
        if args.command not in ('serve', 'repair', 'recover-repair', 'apply-candidate', 'capture-baseline'):
            _parser().error('--probe-env-file requires repair, recover-repair, capture-baseline or apply-candidate')
        try:
            with Path(args.probe_env_file).open('rb') as stream:
                raw = stream.read(16385)
            if len(raw) > 16384:
                raise ValueError('Probe environment exceeds 16 KiB')
            os.environ['MYAGENT_PROBE_ENV_JSON'] = raw.decode('utf-8-sig')
            from .contract_verification import _probe_environment
            _probe_environment()
        except (OSError, UnicodeError, ValueError) as exc:
            _parser().error(f'Invalid --probe-env-file: {exc}')
    if (args.command == 'apply-candidate') != (args.candidate_uri is not None):
        _parser().error('apply-candidate requires --candidate-uri, which is specific to this command')
    if args.recovery_ref is not None and args.command != 'recover-repair':
        _parser().error('--recovery-ref requires recover-repair')
    if args.command == 'recover-repair':
        if not args.recovery_ref or not args.task_file or not args.allow_verification:
            _parser().error('recover-repair requires --recovery-ref, --task-file and --allow-verification')
        if args.spec or args.path or args.symbol or args.question:
            _parser().error('recover-repair uses the retained draft and original plan; no new target or spec')
        engine = None
        try:
            from .repair_recovery import recover_draft
            engine = Engine(args.workspace, args.database, data_root=args.data_root, task_file=args.task_file)
            result = recover_draft(engine, args.recovery_ref, timeout_seconds=args.timeout_seconds,
                                   replay_check=args.replay_check)
            sys.stdout.buffer.write((json.dumps(result, ensure_ascii=False)+'\n').encode('utf8'))
        except Exception as exc:
            print(f'Recovery rejected: {exc}', file=sys.stderr)
            raise SystemExit(2) from exc
        finally:
            if engine is not None:
                engine.close()
        return
    if args.question is not None and args.command not in ('explain-prompt', 'ask'):
        _parser().error('--question requires explain-prompt or ask')
    if args.command in ('repair-prompt', 'repair', 'explain-prompt', 'ask'):
        discover = args.command == 'repair-prompt' and args.task_file and args.path is None and args.symbol is None
        if args.command in ('repair-prompt', 'repair') and not discover and (not args.path or not args.symbol):
            _parser().error(f'{args.command} requires --path and --symbol')
        if args.command == 'repair' and not args.task_file:
            _parser().error('repair requires --task-file with the task and authorized project checks/runtime')
        if args.command in ('explain-prompt', 'ask') and args.questions_file is None:
            if (args.question is None) == (args.task_file is None):
                _parser().error(f'{args.command} requires exactly one of --question or --task-file')
            if args.question is not None and (not args.question.strip() or len(args.question.encode('utf-8')) > 64000):
                _parser().error('--question must contain nonempty text of at most 64 KiB')
        try:
            message = None
            if args.command == 'ask':
                from .source_answer import LocalAnswer
                message = _local_prompt(args)
                if isinstance(message, LocalAnswer):
                    sys.stdout.buffer.write((message.text+'\n').encode('utf8'))
                    return
                if args.questions_file is not None and isinstance(message, str):
                    sys.stdout.buffer.write((message+'\n').encode('utf8'))
                    return
            if node_tests:
                from contextlib import closing
                from .node_execution import node_test_plan
                with closing(Engine(args.workspace, args.database, data_root=args.data_root, task_file=args.task_file)) as engine:
                    args.checks_file = node_test_plan(engine, args.test_node, args.path, args.symbol,
                                                       selectors=args.from_tests, runner=args.node_runner,
                                                       timeout_seconds=args.timeout_seconds)
            if from_task:
                from contextlib import closing
                from .task_examples import example_plan
                with closing(Engine(args.workspace, args.database, data_root=args.data_root, task_file=args.task_file)) as engine:
                    args.checks_file = example_plan(engine, args.test_python, args.path, args.symbol,
                                                   probe_order=args.probe_order, selectors=args.from_tests,
                                                   auto_tests=args.auto_tests, reference_plan=args.reference_plan,
                                                   preserve_exceptions=args.preserve_exceptions, probe_objects=args.probe_objects,
                                                   probe_options=args.probe_options, mypy=args.mypy, mypy_args=args.mypy_arg,
                                                   probe_repeat=args.probe_repeat)
            if args.command in ('ask', 'repair'):
                from .client_handoff import client_executable, run_question
                command = client_executable(args.client, args.workspace)
            if args.direct_body:
                from contextlib import closing
                from .direct_body import complete_body
                with closing(Engine(args.workspace, args.database, data_root=args.data_root, task_file=args.task_file)) as engine:
                    result = complete_body(engine, command, args.client, args.path, args.symbol,
                                           args.checks_file, args.client_timeout_seconds,
                                           retry_on_failure=args.retry_on_failure,
                                           share_reference_examples=args.share_reference_examples)
                if from_task or node_tests:
                    # The edits already contain the exact function. Keep full source in the candidate resource.
                    result.pop('candidate_text', None)
                    result['verification'] = result['verification']['required_checks']
                sys.stdout.buffer.write((json.dumps(result, ensure_ascii=False)+'\n').encode('utf8'))
                return
            if message is None:
                message = '' if args.fixed_session else _local_prompt(args)
            if isinstance(message, str) and message.startswith('{'):
                raise ValueError(message)
            if args.command not in ('ask','repair'):
                sys.stdout.buffer.write((message + '\n').encode('utf-8'))
            if args.command == 'ask':
                raise SystemExit(run_question(command, args.client, args.workspace, message,
                    database=args.database, data_root=args.data_root, task_file=args.task_file,
                    timeout_seconds=args.client_timeout_seconds, codex_profile=args.codex_question_profile or 'source',
                    wire_mode=args.wire_mode, **({'answer_cache':args.answer_cache} if args.answer_cache else {})))
            if args.command == 'repair':
                from .repair_handoff import run_repair
                raise SystemExit(run_repair(command,args.client,args.workspace,message,path=args.path,
                    database=args.database,data_root=args.data_root,task_file=args.task_file,
                    timeout_seconds=args.client_timeout_seconds,allow_verification=args.allow_verification,
                    checks_file=args.checks_file,native_edits=args.native_edits,
                    fixed_symbol=args.symbol if args.fixed_session else None,
                    share_reference_examples=args.share_reference_examples,
                    **({'share_test_source':True} if args.share_test_source else {}),
                    **({'diagnose_first':True} if args.diagnose_first else {}),
                    additional_paths=args.additional_path,codex_native_sandbox=args.codex_native_sandbox))
        except Exception as exc:
            print(f'{args.command} failed: {exc}', file=sys.stderr)
            raise SystemExit(1) from exc
        return
    replay_commands = ('replay-requirements', 'preview-repair')
    if args.command in replay_commands and (not args.replay_check or args.spec):
        _parser().error(f'{args.command} requires --replay-check and takes no --spec')
    if args.replay_check and args.command not in replay_commands:
        _parser().error('--replay-check requires replay-requirements or preview-repair')
    if args.command == 'client-config':
        from .client_config import render_client_config
        try:
            print(render_client_config(args.client, args.workspace, args.database, args.data_root,
                                       with_workflow=args.with_workflow, task_file=args.task_file,
                                       wire_mode=args.wire_mode), end='')
        except (ValueError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        return
    if args.command == 'install-parsers':
        try:
            from .parser_setup import install_parsers
            result = install_parsers()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            raise SystemExit(0 if result['ready'] else 1)
        except Exception as exc:
            print(json.dumps({'ready': False, 'error': str(exc),
                              'next': 'Check network/proxy access, then retry myagent-mcp install-parsers in the installed virtual environment.'}))
            raise SystemExit(1) from exc
    if args.command == "serve":
        from .server import run_stdio
        try:
            if args.wire_mode is not None:
                os.environ['MYAGENT_MCP_WIRE_MODE'] = args.wire_mode
            run_stdio(args.workspace, args.database, args.data_root, args.task_file,
                      auto_index=args.auto_index and not fixed_session, fixed_session=fixed_session,
                      share_reference_examples=args.share_reference_examples, read_capture=read_capture)
        except Exception as exc:
            # stdout is reserved for MCP JSON-RPC.  A startup diagnostic must
            # never corrupt the protocol stream consumed by a client.
            print(
                f"myagent-mcp failed to start: {exc.__class__.__name__}: {exc}",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc
        return
    try:
        engine = Engine(args.workspace, args.database, data_root=args.data_root, task_file=args.task_file)
    except Exception as exc:
        print(
            f"myagent-mcp {args.command} failed: {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    exit_code = 0
    try:
        if args.command == 'capture-baseline' and capture_selection:
            from .call_capture import capture_tests
            result = capture_tests(engine, args.output_plan, path=args.path, symbol=args.symbol,
                                   python=args.test_python, selectors=args.from_tests, runner=args.test_runner or 'pytest',
                                   capture_state=args.capture_state, probe_varargs=args.probe_varargs,
                                   probe_digits=args.probe_digits, auto_tests=auto_capture, probe_objects=args.probe_objects,
                                   probe_options=args.probe_options)
        elif args.command == 'capture-baseline':
            from .repair_checks import capture_baseline
            result = capture_baseline(engine, args.checks_file, args.output_plan)
        elif args.command == 'apply-candidate':
            from .candidate_delivery import ApplyRecoveryError, apply_delivery
            try:
                result = apply_delivery(engine, args.candidate_uri)
            except ApplyRecoveryError as exc:
                result = {'status': 'incomplete', 'error': {'code': 'APPLY_RECOVERY_REQUIRED',
                          'message': str(exc), 'details': exc.details}}
                exit_code = 1
        elif args.command == 'verify-contract':
            if not args.spec:
                raise ValueError('verify-contract requires --spec <relative-spec.json>')
            from .contract_verification import verify_contract
            result = verify_contract(engine, args.spec, timeout_seconds=args.timeout_seconds)
            exit_code = 0 if result['status'] == 'passed' else 1
        elif args.command == 'preview-repair':
            from .contract_verification import preview_repair
            raw = sys.stdin.buffer.read(131073)
            if len(raw) > 131072:
                raise ValueError('Candidate input exceeds 128 KiB')
            proposal = json.loads(raw)
            if not isinstance(proposal, dict) or set(proposal) != {'path', 'edits'}:
                raise ValueError('Supply a JSON object on stdin with path and edits')
            result = preview_repair(engine, args.replay_check, proposal['path'], proposal['edits'], args.timeout_seconds)
            exit_code = 0 if result['status'] == 'passed' else 1
        elif args.command == 'replay-requirements':
            from .contract_verification import verify_behavior
            replay = verify_behavior(engine, mode='requirements', replay_check=args.replay_check,
                                     timeout_seconds=args.timeout_seconds)
            result = {key: replay[key] for key in ('status', 'reason', 'run_id', 'source_snapshot_sha256', 'differences')
                      if key in replay}
            result['replay_check'] = args.replay_check
            exit_code = 0 if replay['status'] == 'passed' else 1
        elif args.command == "index":
            if args.max_file_bytes is not None:
                engine.index.max_file_bytes = args.max_file_bytes
            refresh = engine.index.refresh_resumable if args.resume else engine.index.refresh
            result = refresh(max_files=args.max_files)
        else:
            try:
                guard = engine.guard.check(allow_oversize=True)
                result = {"ready": guard['coverage_complete'], "guard": guard}
                if guard.get('excluded_oversize'):
                    result.update(partial_ready=True, available=['find_symbols', 'find_references', 'find_relationships', 'impact'],
                                  excluded_oversize=guard['excluded_oversize'])
            except Exception as exc:
                result = {
                    "ready": False,
                    "workspace": str(engine.workspace_root),
                    "database": str(engine.database),
                    "error": {
                        "type": exc.__class__.__name__,
                        "message": str(exc),
                    },
                    "next": (
                        "Run `myagent-mcp index --workspace <repo>` and retry."
                        if args.command in {"check", "doctor"}
                        else "Inspect the error and retry with an isolated environment."
                    ),
                }
                exit_code = 1
            if args.command == "doctor":
                from .parser_setup import parser_status
                result['source_ready'] = True
                result['workspace_exclusions'] = list(engine.workspace.protected_patterns[4:])
                if not result['ready']:
                    result['next'] = 'Source questions and change discovery are available now. Index only for graph queries.'
                result["version"] = __version__
                result["runtime"] = sys.executable
                result["parsers"] = parser_status()
                result["language_summary"] = engine.index.language_summary()
                result["toolchains"] = {
                    name: {
                        "available": shutil.which(name) is not None,
                        "path": shutil.which(name),
                        "hint": ("Pass the tool's directory with --probe-path for repair checks."
                                 if shutil.which(name) is None else None),
                    }
                    for name in ("python", "node", "go", "rustc", "cargo")
                }
                result["commands"] = {
                    "index": f"myagent-mcp index --workspace {engine.workspace_root}",
                    "check": f"myagent-mcp check --workspace {engine.workspace_root}",
                }
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    except Exception as exc:
        print(json.dumps({'status': 'incomplete', 'error': {'type': type(exc).__name__, 'message': str(exc)}}, ensure_ascii=False))
        exit_code = 1
    finally:
        engine.close()
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
