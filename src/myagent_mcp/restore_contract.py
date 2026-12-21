"""Opt-in checks on actual __setstate__ calls in frozen pytest tests."""
from typing import Literal, get_args

RestoreRule = Literal['mutable_identity', 'tuple_error_input', 'text_error_cause']


def restore_rules(value):
    if value is None:
        return []
    if (not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 3
            or any(rule not in get_args(RestoreRule) for rule in value) or len(set(value)) != len(value)):
        raise ValueError('restore_contract requires unique rules: ' + ', '.join(get_args(RestoreRule)))
    return sorted(value)


RUNNER_RESTORE = '''
def plain_restore_input(value, budget, depth=0):
    budget[0] -= 1
    if depth > 5 or budget[0] < 0:
        return False
    if type(value) in (list, tuple):
        return all(plain_restore_input(v, budget, depth+1) for v in value)
    if type(value) is dict:
        return all(plain_restore_input(v, budget, depth+1) for pair in value.items() for v in pair)
    if type(value) in (str, bytes):
        return len(value) <= 512
    return value is None or type(value) in (float, bool) or (type(value) is int and value.bit_length() <= 256)

class RestoreChecks:
    def __init__(self, spec):
        self.rules = spec.get('restore_contract', [])
        self.rows = []
        self.error = None
        self.calls = 0
        self.pending = {}

    def start(self, frame, node):
        self.calls += 1
        if self.calls > 128 or frame.f_code.co_argcount != 2:
            self.error = 'unsupported_restore_signature_or_call_budget'
            return None
        obj, state = (frame.f_locals[name] for name in frame.f_code.co_varnames[:2])
        slots = state[1] if type(state) is tuple and len(state) == 2 else state
        fields = []
        if 'mutable_identity' in self.rules and type(slots) is dict:
            if len(slots) > 64:
                self.error = 'restore_field_budget'
                return None
            fields = [(k,v) for k,v in slots.items() if type(k) is str and k.isidentifier()
                      and type(v) in (list, dict, set, bytearray)]
        original = None
        check_tuple = 'tuple_error_input' in self.rules and type(state) is tuple
        if check_tuple and plain_restore_input(state, [64]):
            original = repr(state)
        prior = []
        def observe(frame, event, arg):
            if event == 'exception':
                exc = arg[1]
                if isinstance(exc, TypeError):
                    if check_tuple:
                        self.pending[id(exc)] = (exc, node, 'tuple_error_input', original)
                    if type(state) is str and 'text_error_cause' in self.rules:
                        self.pending[id(exc)] = (exc, node, 'text_error_cause',
                            any(exc.__cause__ is earlier for earlier in prior))
                if len(prior) < 16:
                    prior.append(exc)
                else:
                    self.error = 'restore_exception_budget'
            elif event == 'return' and fields:
                import dis
                if dis.opname[frame.f_code.co_code[frame.f_lasti]] not in ('RETURN_VALUE', 'RETURN_CONST'):
                    self.error = 'unverified_restore_return'
                    return
                for key, value in fields:
                    try:
                        same = object.__getattribute__(obj, key) is value
                    except AttributeError:
                        same = False
                    except Exception:
                        self.error = 'unreadable_restore_field'
                        return
                    self.record(node, 'mutable_identity', same)
        return observe

    def accepted(self, exc, node):
        row = self.pending.pop(id(exc), None)
        if row and row[0] is exc and row[1] == node:
            if row[3] is None:
                self.error = 'unsupported_restore_input'
                return
            passed = row[3] in str(exc) if row[2] == 'tuple_error_input' else row[3]
            self.record(node, row[2], passed)

    def record(self, node, rule, passed):
        if len(self.rows) >= 128:
            self.error = 'restore_observation_budget'
        else:
            self.rows.append([node, rule, passed])
'''


def restore_report(rules, witness, capture, outcomes):
    targets = [row for row in witness.get('targets', []) if row['symbol'].endswith('.__setstate__')]
    report = {'status': 'incomplete', 'observed': dict.fromkeys(rules, 0), 'failures': []}
    if witness['status'] != 'observed' or len(targets) != 1 or not targets[0]['entered']:
        return {**report, 'reason': 'need_one_executed_changed_restore_method'}
    report['target'] = {k: targets[0][k] for k in ('file_path', 'file_hash', 'symbol', 'line')}
    if not isinstance(capture, dict) or capture.get('error', True) is not None:
        return {**report, 'reason': 'restore_capture_incomplete'}
    rows = capture.get('rows')
    if not isinstance(rows, list) or len(rows) > 128:
        return {**report, 'reason': 'invalid_restore_capture'}
    for row in rows:
        if (not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], str)
                or row[0] not in outcomes or row[1] not in rules or type(row[2]) is not bool):
            return {**report, 'reason': 'invalid_restore_capture'}
        node, rule, passed = row
        if outcomes[node] != 'passed':
            continue
        report['observed'][rule] += 1
        if not passed and len(report['failures']) < 8:
            report['failures'].append({'test': node, 'rule': rule})
    report['missing'] = [key for key, count in report['observed'].items() if not count]
    if report['failures']:
        report.update(status='failed', reason='restore_contract_violated')
    elif report['missing']:
        report['reason'] = 'restore_contract_not_exercised'
    else:
        report['status'] = 'passed'
    return report
