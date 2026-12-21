"""Compare exceptions accepted by pytest and unittest in the original selected tests."""

import re

RUNNER_EXCEPTIONS = '''
class CapturedExceptions:
    def __init__(self):
        self.rows = {}
        self.target = witness.spec.get('exception_target')
        self.count = 0
        self.error = None
        self.active = None
        import unittest
        case = unittest.TestCase()
        managers = (pytest.raises(Exception), case.assertRaises(Exception), case.assertRaisesRegex(Exception, ''))
        self.originals = {type(manager): type(manager).__exit__ for manager in managers}

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        self.active = item.nodeid
        self.test_file = os.path.normcase(os.path.abspath(item.path))
        try:
            with contextlib.ExitStack() as stack:
                for cls, original in self.originals.items():
                    stack.enter_context(self.capture_context(cls, original))
                yield
        finally:
            self.active = None

    @contextlib.contextmanager
    def capture_context(self, cls, original):
        def capture(manager, kind, value, traceback):
            accepted = original(manager, kind, value, traceback)
            if accepted and value is not None:
                if witness.restore: witness.restore.accepted(value, self.active)
                if sys.argv[7] == '1': self.record(value, traceback, sys._getframe(1))
            return accepted

        cls.__exit__ = capture
        try:
            yield
        finally:
            if cls.__exit__ is capture:
                cls.__exit__ = original
            else:
                self.error = 'capture_replaced'

    def target_line(self, tb):
        expected = os.path.normcase(os.path.abspath(self.target['path']))
        while tb is not None:
            code = tb.tb_frame.f_code
            if (code.co_qualname == self.target['symbol'] and
                    os.path.normcase(os.path.abspath(code.co_filename)) == expected):
                return tb.tb_lineno
            tb = tb.tb_next
        return None

    def record(self, value, traceback, caller):
        if self.count >= 128:
            self.error = 'exception_budget_exceeded'
            return
        def describe(exc):
            if exc is None:
                return None
            message = str(exc)
            name = type(exc).__module__ + '.' + type(exc).__qualname__
            if len(name) > 256:
                raise ValueError('exception type exceeds budget')
            return {'type': name,
                    'message': message[:200], 'sha256': hashlib.sha256(message.encode('utf8')).hexdigest()}
        try:
            event = {'exception': describe(value), 'cause': describe(value.__cause__),
                     'suppress_context': value.__suppress_context__}
            if os.path.normcase(os.path.abspath(caller.f_code.co_filename)) == self.test_file:
                event['assertion_line'] = caller.f_lineno
                if traceback is not None and traceback.tb_frame is caller:
                    event['call_line'] = traceback.tb_lineno
            if self.target:
                line = self.target_line(traceback)
                event['via_target'] = line is not None
                # Example collection only. An explicit wrapper is not a direct
                # exception witness for verification. Never follow __context__.
                if witness.spec.get('example_causes'):
                    if line is None and value.__cause__ is not None:
                        line = self.target_line(value.__cause__.__traceback__)
                    if line is not None:
                        event['example_site'] = line
            # Hidden messages can contain sensitive data. Compare the type only.
            if value.__context__ is not None:
                cls = type(value.__context__)
                event['context_type'] = cls.__module__ + '.' + cls.__qualname__
        except Exception:
            self.error = 'unreadable_exception'
            return
        self.rows.setdefault(self.active, []).append(event)
        self.count += 1
'''


def _description(value):
    return (isinstance(value, dict) and value.keys() == {'type', 'message', 'sha256'}
            and isinstance(value['type'], str) and 0 < len(value['type']) <= 256
            and isinstance(value['message'], str) and len(value['message']) <= 200
            and isinstance(value['sha256'], str) and re.fullmatch('[0-9a-f]{64}', value['sha256']))


def _capture_error(result, outcomes, *, examples=False):
    if not isinstance(result, dict) or not isinstance(result.get('rows'), dict):
        return 'missing_exception_capture'
    if result.get('error', True) is not None:
        return result['error'] if result.get('error') in (
            'capture_replaced', 'exception_budget_exceeded', 'unreadable_exception') else 'invalid_exception_capture'
    count = 0
    for node, events in result['rows'].items():
        if node not in outcomes or not isinstance(events, list) or not events:
            return 'invalid_exception_capture'
        count += len(events)
        if count > 128:
            return 'exception_budget_exceeded'
        for event in events:
            if (not isinstance(event, dict) or event.keys() - {'context_type','via_target','example_site','assertion_line','call_line'} != {'exception', 'cause', 'suppress_context'}
                    or ('example_site' in event and (not examples or type(event['example_site']) is not int
                        or event['example_site'] < 1 or not (event.get('via_target') or event.get('cause'))))
                    or any(type(event[key]) is not int or event[key] < 1 for key in ('assertion_line','call_line') if key in event)
                    or ('via_target' in event and type(event['via_target']) is not bool)
                    or type(event['suppress_context']) is not bool
                    or ('context_type' in event and not (isinstance(event['context_type'], str)
                                                         and 0 < len(event['context_type']) <= 256))
                    or not _description(event['exception'])
                    or (event['cause'] is not None and not _description(event['cause']))):
                return 'invalid_exception_capture'
    return None


def mismatch_fields(comparison):
    """Expose only differing field names, never exception text or test inputs."""
    fields = set()
    for event in comparison.get('differences', []):
        previous, current = event.get('baseline') or {}, event.get('current') or {}
        for key in ('context_type','suppress_context','cause','exception'):
            if previous.get(key) != current.get(key):
                fields.add(key)
    return sorted(fields)


def representative_events(rows, outcomes, limit=8):
    """Prefer different chains and tests before repeated parameter cases."""
    chains, sites, methods, messages = set(), set(), set(), set()
    primary, branches, distinct, other, repeats = [], [], [], [], []
    for node, events in rows.items():
        if outcomes.get(node) != 'passed':
            continue
        for event in events:
            exc = event['exception']
            chain = (exc['type'], (event['cause'] or {}).get('type'), event.get('context_type'),
                     event['suppress_context'])
            method = (chain, node.partition('[')[0])
            site = event.get('example_site')
            # A rendered diagnostic often repeats the input and caret after
            # its first line. Cover distinct exits before those variations.
            message = (chain, exc['message'].partition(':')[0].partition('\n')[0])
            if chain not in chains:
                group = primary
            elif site and site not in sites:
                group = branches
            elif method not in methods and message not in messages:
                group = distinct
            else:
                group = other if message not in messages else repeats
            group.append((node, event))
            sites.add(site)
            chains.add(chain)
            methods.add(method)
            messages.add(message)
    return (primary + branches + distinct + other + repeats)[:limit]


def compare_exceptions(captures, baseline, current, *, require_target=False, failure_samples=None):
    """Only passing HEAD tests establish exception compatibility obligations."""
    report = {'status': 'incomplete', 'scope': 'pytest.raises and unittest assertRaises/Regex contexts during selected passing test calls',
              'compared': 0, 'differences': []}
    for label, outcomes in (('baseline', baseline), ('current', current)):
        if error := _capture_error(captures.get(label), outcomes):
            report['reason'] = error
            return report
    before, after = captures['baseline']['rows'], captures['current']['rows']
    if require_target:
        report['target_compared'] = 0
    for node, status in baseline.items():
        if status == 'passed' and current.get(node) == 'failed' and before.get(node):
            # A rejected raises(..., match=...) context has no accepted candidate event.
            # Supply the passing baseline for repair only, never as a comparison.
            sample = (failure_samples or {}).get(node, {})
            line = sample.get('test_source', {}).get('line')
            events = before[node]
            matches = [(i, event) for i, event in enumerate(events, 1)
                       if not require_target or event.get('via_target')]
            if line:
                matches = [(i, event) for i, event in matches
                           if line in (event.get('assertion_line'), event.get('call_line'))]
            if len(matches) > 1 and line:
                # Repeated contexts on one line. Only use the next occurrence
                # when all earlier events agree with the observed prefix.
                prefix = after.get(node, [])
                if prefix == events[:len(prefix)]:
                    matches = [(i, event) for i, event in matches if i == len(prefix) + 1]
            if len(matches) == 1 and len(report.get('failed_test_expectations', ())) < 4:
                occurrence, event = matches[0]
                report.setdefault('failed_test_expectations', []).append({'test':node, 'baseline':event,
                    'occurrence':occurrence, 'match':'failure_line' if line else 'test_only'})
            elif any(not require_target or event.get('via_target') for event in events):
                report['omitted_failed_tests'] = report.get('omitted_failed_tests', 0) + 1
        if status != 'passed' or current.get(node) != 'passed':
            continue
        events = before.get(node, [])
        observed = after.get(node, [])
        report['compared'] += max(len(events), len(observed))
        for index in range(max(len(events), len(observed))):
            expected = events[index] if index < len(events) else None
            actual = observed[index] if index < len(observed) else None
            if require_target and expected and expected.get('via_target') and actual and actual.get('via_target'):
                report['target_compared'] += 1
                if expected == actual and expected.get('assertion_line'):
                    site = {'test':node, 'line':expected['assertion_line'],
                            'call_line':expected.get('call_line', expected['assertion_line'])}
                    sites = report.setdefault('target_sites', [])
                    if site not in sites and len(sites) < 8:
                        sites.append(site)
            if expected != actual:
                if len(report['differences']) < 4:
                    report['differences'].append({'test': node, 'occurrence': index + 1,
                                                  'baseline': expected, 'current': actual})
                else:
                    report['omitted_differences'] = report.get('omitted_differences', 0) + 1
    if report['differences']:
        report['status'] = 'failed'
    elif require_target and not report['target_compared']:
        report['reason'] = 'no_comparable_exception_through_target'
    elif report['compared']:
        report['status'] = 'passed'
    else:
        report['reason'] = 'no_comparable_caught_exceptions'
    return report
