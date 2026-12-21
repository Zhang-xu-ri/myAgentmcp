"""Opt-in state checks from exception roundtrips already exercised by tests."""
from __future__ import annotations

import re
from .pickle_dataclasses import RUNNER_DATACLASS_STATE


RUNNER_PICKLE_STATE = RUNNER_DATACLASS_STATE + r'''
import hashlib as _ps_hashlib
import inspect as _ps_inspect
import json as _ps_json
import pickle as _ps_pickle
import time as _ps_time
import base64 as _ps_base64
import subprocess as _ps_subprocess
import tempfile as _ps_tempfile
from pathlib import Path as _ps_Path

class PickleStateChecks:
    def __init__(self):
        self.active = None
        self.saved = _ps_pickle.dumps
        self.loads = _ps_pickle.loads
        self.queue = []
        self.omitted = 0
        self.counts = {}
        self.sources = {}
        self.root = _ps_Path.cwd().resolve()
        self.runner = _ps_Path(__file__).resolve()

    def pytest_runtest_setup(self, item):
        self.active = item.nodeid

    def pytest_runtest_teardown(self, item):
        self.active = None

    def source(self, cls):
        if cls in self.sources:
            return self.sources[cls]
        if len(self.sources) >= 256:
            self.omitted += 1
            return None
        result = None
        repository_origin = False
        try:
            path = _ps_Path(_ps_inspect.getfile(cls)).resolve()
            relative = path.relative_to(self.root).as_posix()
            repository_origin = True
            with path.open('rb') as stream:
                content = stream.read(256001)
            if len(content) <= 256000:
                line = _ps_inspect.getsourcelines(cls)[1]
                result = {'file_path': relative, 'line': line,
                          'file_hash': _ps_hashlib.sha256(content).hexdigest()}
        except (OSError, TypeError, ValueError):
            pass
        if result is None and repository_origin:
            self.omitted += 1
        self.sources[cls] = result
        return result

    def dumps(self, obj, *args, **kwargs):
        kind = ('exception' if isinstance(obj, BaseException) else
                'dataclass' if _ps_dc.is_dataclass(obj) and not isinstance(obj, type) else None)
        expected = None
        if self.active is not None and kind == 'dataclass':
            try:
                expected = _ps_dc_fingerprint(obj)
            except Exception:
                pass
        data = self.saved(obj, *args, **kwargs)
        if self.active is None or kind is None:
            return data
        if len(self.queue) >= 64:
            self.omitted += 1
            return data
        source = self.source(type(obj))
        if source is None:
            return data
        cls = type(obj)
        name = cls.__module__ + '.' + cls.__qualname__
        protocol = args[0] if args else kwargs.get('protocol')
        key = (self.active, name)
        ordinal = self.counts.get(key, 0)
        self.counts[key] = ordinal + 1
        identity = _ps_json.dumps([self.active, name, ordinal, protocol], default=lambda v: type(v).__name__)
        row = {'id': _ps_hashlib.sha256(identity.encode()).hexdigest(),
               'test_nodeid': self.active, 'exception_class': name[:500],
               'ordinal': ordinal, 'class_source': source}
        if kind == 'dataclass':
            row.update(object_kind='dataclass', expected_container_fingerprint=expected)
        if (not isinstance(data, bytes) or len(data) > 32768
                or protocol is not None and not isinstance(protocol, int)
                or kwargs.get('buffer_callback') is not None
                or type(kwargs.get('fix_imports', True)) is not bool
                or kind == 'dataclass' and expected is None):
            row.update(status='unsupported', reason='payload_or_protocol_budget')
            self.queue.append((row, None, (), {}))
        else:
            self.queue.append((row, data, (), {'protocol': int(protocol) if protocol is not None else None,
                                             'fix_imports': kwargs.get('fix_imports', True)}))
        return data

    def install(self):
        _ps_pickle.dumps = self.dumps

    def result(self):
        _ps_pickle.dumps = self.saved
        if not self.queue:
            return {'version': 1, 'rows': [], 'omitted': self.omitted, 'elapsed_ms': 0, 'isolated_worker': False}
        items = [{'row': row, 'payload': _ps_base64.b64encode(data).decode('ascii') if data is not None else None,
                  'args': list(args), 'kwargs': kwargs} for row, data, args, kwargs in self.queue]
        with _ps_tempfile.TemporaryDirectory(prefix='pickle-state-', dir=self.runner.parent) as directory:
            input_file = _ps_Path(directory) / 'input.json'
            output_file = _ps_Path(directory) / 'output.json'
            input_file.write_bytes(_ps_json.dumps({'items': items, 'omitted': self.omitted}).encode('utf8'))
            # The phase timeout supervises the entire child tree. File output
            # is private to this invocation, so a worker cannot reuse an old result.
            process = _ps_subprocess.Popen([sys.executable, str(self.runner), '--pickle-state-worker',
                str(input_file), str(output_file)], cwd=self.root, stdin=_ps_subprocess.DEVNULL,
                stdout=sys.stderr, stderr=sys.stderr)
            process.wait()
            if process.returncode or not output_file.is_file() or output_file.stat().st_size > 1_000_000:
                return {'version': 1, 'rows': [], 'omitted': self.omitted + len(items),
                        'error': 'isolated_worker_failed'}
            result = _ps_json.loads(output_file.read_text(encoding='utf8'))
        worker_pid = result.pop('worker_pid', None)
        # Windows venv launchers have their own PID before starting Python.
        # The required invariant is an interpreter distinct from this test process.
        if type(worker_pid) is not int or worker_pid <= 0 or worker_pid == os.getpid():
            return {'version': 1, 'rows': [], 'omitted': self.omitted + len(items),
                    'error': 'worker_identity_mismatch'}
        result['isolated_worker'] = True
        return result

    def evaluate(self):
        # This runs in a separate interpreter after original assertions. Even
        # singleton unpicklers cannot mutate the original tests' live objects.
        start = _ps_time.monotonic()
        rows = []
        for row, data, args, kwargs in self.queue:
            if data is None:
                rows.append(row)
                continue
            if _ps_time.monotonic() - start > 1.0:
                row.update(status='unsupported', reason='amplification_time_budget')
                rows.append(row)
                continue
            try:
                replica = self.loads(data)
                if row.get('object_kind') == 'dataclass':
                    if not _ps_dc.is_dataclass(replica) or isinstance(replica, type):
                        raise TypeError('roundtrip_class_changed')
                    row.update(_ps_dc_check(replica, data, args, kwargs, self.saved, self.loads,
                                            row['expected_container_fingerprint']))
                    rows.append(row)
                    continue
                if (not isinstance(replica, BaseException)
                        or type(replica).__module__ + '.' + type(replica).__qualname__ != row['exception_class']):
                    raise TypeError('roundtrip_class_changed')
                namespace = vars(replica)
                if not isinstance(namespace, dict):
                    raise TypeError('no_instance_dictionary')
                marker = '__myagent_pickle_caller_state__'
                while marker in namespace:
                    marker += '_'
                value = {'caller': ['state', 0, False, '']}
                expected_value = _ps_json.dumps(value, sort_keys=True)
                namespace[marker] = value
                notes_supported = hasattr(BaseException, 'add_note')
                if notes_supported:
                    if '__notes__' in namespace:
                        if not isinstance(namespace['__notes__'], list):
                            raise TypeError('nonstandard_notes')
                        namespace['__notes__'] = list(namespace['__notes__'])
                    BaseException.add_note(replica, 'myagent caller-state roundtrip')
                    expected_notes = _ps_json.dumps(namespace['__notes__'], sort_keys=True)
                restored = self.loads(self.saved(replica, *args, **kwargs))
                restored_state = vars(restored)
                caller_retained = (type(restored_state.get(marker)) is dict
                                   and _ps_json.dumps(restored_state[marker], sort_keys=True) == expected_value)
                notes_retained = (type(restored_state.get('__notes__')) is list and
                    _ps_json.dumps(restored_state['__notes__'], sort_keys=True) == expected_notes) if notes_supported else None
                row.update(status='passed' if caller_retained and notes_retained is not False else 'failed',
                           caller_state_retained=caller_retained, notes_retained=notes_retained,
                           notes_supported=notes_supported)
            except Exception as exc:
                row.update(status='unsupported', reason=type(exc).__name__)
            rows.append(row)
        return {'version': 1, 'rows': rows, 'omitted': self.omitted,
                'elapsed_ms': round((_ps_time.monotonic() - start) * 1000, 3)}

if len(sys.argv) == 4 and sys.argv[1] == '--pickle-state-worker':
    _ps_input = _ps_Path(sys.argv[2]).read_bytes()
    if len(_ps_input) > 4_000_000:
        raise SystemExit(7)
    _ps_document = _ps_json.loads(_ps_input)
    _ps_worker = PickleStateChecks()
    _ps_worker.omitted = _ps_document['omitted']
    _ps_worker.queue = [(item['row'], _ps_base64.b64decode(item['payload']) if item['payload'] is not None else None,
                        tuple(item['args']), item['kwargs']) for item in _ps_document['items']]
    with contextlib.redirect_stdout(sys.stderr):
        _ps_result = _ps_worker.evaluate()
    _ps_result['worker_pid'] = os.getpid()
    _ps_Path(sys.argv[3]).write_bytes(_ps_json.dumps(_ps_result).encode('utf8'))
    raise SystemExit(0)
'''


def _validated(payload, manifest, observations):
    if (not isinstance(payload, dict) or payload.get('version') != 1
            or not isinstance(payload.get('rows'), list) or len(payload['rows']) > 64
            or type(payload.get('omitted')) is not int or payload['omitted'] < 0):
        raise ValueError('Missing or invalid pickle-state check output')
    result = {}
    if payload['rows'] and payload.get('isolated_worker') is not True:
        raise ValueError('Pickle-state checks did not execute in an isolated worker')
    for row in payload['rows']:
        if (not isinstance(row, dict) or not re.fullmatch(r'[a-f0-9]{64}', str(row.get('id', '')))
                or row['id'] in result or row.get('status') not in {'passed', 'failed', 'unsupported'}
                or row.get('object_kind', 'exception') not in {'exception', 'dataclass'}
                or row.get('test_nodeid') not in observations):
            raise ValueError('Invalid pickle-state observation identity')
        source = row.get('class_source')
        if (not isinstance(source, dict) or not isinstance(source.get('file_path'), str)
                or not re.fullmatch(r'[a-f0-9]{64}', str(source.get('file_hash', '')))
                or manifest.get(source['file_path']) != source['file_hash']
                or type(source.get('line')) is not int or source['line'] < 1):
            raise ValueError('Pickle-state class witness does not match the tested source')
        if row['status'] != 'unsupported':
            if row.get('object_kind') == 'dataclass':
                if (type(row.get('container_state_retained')) is not bool
                        or not re.fullmatch(r'[a-f0-9]{64}', str(row.get('expected_container_fingerprint', '')))
                        or type(row.get('variants_checked')) is not int or not 1 <= row['variants_checked'] <= 5
                        or type(row.get('variants_omitted')) is not int or row['variants_omitted'] < 0
                        or not isinstance(row.get('variant_failures'), list) or len(row['variant_failures']) > 4
                        or (row['status'] == 'passed') != row['container_state_retained']
                        or row['container_state_retained'] != (not row['variant_failures'])):
                    raise ValueError('Inconsistent dataclass-state observation')
                result[row['id']] = row
                continue
            if (type(row.get('caller_state_retained')) is not bool
                    or type(row.get('notes_supported')) is not bool
                    or (type(row.get('notes_retained')) is not bool if row['notes_supported'] else row.get('notes_retained') is not None)
                    or (row['status'] == 'passed') != (row['caller_state_retained'] and row['notes_retained'] is not False)):
                raise ValueError('Inconsistent pickle-state observation')
        result[row['id']] = row
    return result


def compare_state_checks(baseline, current, before_manifest, after_manifest, before_tests, after_tests, *, mode='compatibility'):
    """Separate added state checks from the unchanged original test counts."""
    scope = ('Observed repository pickle.dumps fixtures: exception caller-state/notes and dataclass field '
             'container types/plain scalars, with up to four Sequence list-to-tuple variants per object. '
             'Opaque dataclass field values checked for type only. No full protocol/requirement coverage claim.')
    try:
        before = _validated(baseline, before_manifest, before_tests)
        after = _validated(current, after_manifest, after_tests)
    except ValueError as exc:
        return {'status': 'incomplete', 'reason': str(exc), 'scope': scope}
    failures, witnesses = [], []
    regressions, repairs = 0, 0
    incomplete = not before or before.keys() != after.keys() or baseline['omitted'] > 0 or current['omitted'] > 0
    for identity in sorted(before.keys() & after.keys()):
        old, new = before[identity], after[identity]
        if (old.get('object_kind', 'exception') != new.get('object_kind', 'exception')
                or old.get('variants_omitted', 0) or new.get('variants_omitted', 0)):
            incomplete = True
        if old['status'] == 'unsupported' or new['status'] == 'unsupported':
            incomplete = True
        elif old['status'] == 'failed' and mode != 'repair':
            incomplete = True
        elif new['status'] == 'failed':
            failures.append({'baseline': old, 'current': new})
            regressions += old['status'] == 'passed'
        elif old['status'] == 'failed':
            repairs += 1
        if len(witnesses) < 4:
            witnesses.append({'baseline': old, 'current': new})
    status = 'failed' if failures else 'incomplete' if incomplete else 'passed'
    return {'status': status, 'baseline_observed': len(before), 'current_observed': len(after),
            'regressions': regressions if not incomplete else None,
            'observed_regressions': regressions, 'observed_repairs': repairs,
            'observed_failures': len(failures), 'failures': failures[:4], 'witnesses': witnesses,
            'failures_truncated': len(failures) > 4, 'complete_observed_comparison': not incomplete,
            'reason': ('dataclass_container_state_changed' if any(row['current'].get('object_kind') == 'dataclass' for row in failures)
                       else 'caller_state_lost') if failures else 'missing_unsupported_or_truncated_roundtrips' if incomplete else None,
            **({'baseline_worker_error': baseline['error']} if baseline.get('error') else {}),
            **({'current_worker_error': current['error']} if current.get('error') else {}),
            'scope': scope}
