"""Bounded execution witnesses for changed Python callables, not behavior coverage."""
import ast
import hashlib
from pathlib import Path
import types

MAX_COMPARE_BYTES = 16_000_000
COMPARE_CHUNK_BYTES = 64 * 1024
MAX_PARSE_BYTES = 256_000


def _newline_digest(path, allowance):
    """Hash with only CRLF normalized, using bounded reads and memory.

    Keep a trailing CR across chunks so CRLF split at a block boundary is
    equivalent to the original bytes.replace operation. A lone CR is data.
    """
    digest = hashlib.sha256()
    pending, consumed = b'', 0
    with path.open('rb') as source:
        while True:
            block = source.read(min(COMPARE_CHUNK_BYTES, allowance - consumed + 1))
            consumed += len(block)
            if consumed > allowance:
                return None, consumed
            if not block:
                digest.update(pending)
                return digest.digest(), consumed
            block = pending + block
            pending = b'\r' if block.endswith(b'\r') else b''
            if pending:
                block = block[:-1]
            digest.update(block.replace(b'\r\n', b'\n'))


def changed_targets(baseline, current, paths, *, required=None):
    targets, omitted = [], []
    parsed, read_bytes = 0, 0
    for index, path in enumerate(paths):
        if index>=120 or read_bytes>=MAX_COMPARE_BYTES:
            omitted.append({'reason':'scan_budget','omitted_files':len(paths)-index});break
        try:
            size = (current/path).stat().st_size
            prior_exists = (baseline/path).is_file()
            old_size = (baseline/path).stat().st_size if prior_exists else 0
            if max(size,old_size)>MAX_PARSE_BYTES:
                # An unmodified generated file can differ from its Git blob
                # only by checkout newlines. Establish that before calling it
                # a missed target; never parse or load the large bodies.
                if size + old_size > MAX_COMPARE_BYTES - read_bytes:
                    omitted.append({'path':path,'reason':'scan_byte_budget'});continue
                current_hash, consumed = _newline_digest(current/path, MAX_COMPARE_BYTES-read_bytes)
                read_bytes += consumed
                old_hash = hashlib.sha256(b'').digest()
                if current_hash is not None and prior_exists:
                    old_hash, consumed = _newline_digest(baseline/path, MAX_COMPARE_BYTES-read_bytes)
                    read_bytes += consumed
                if current_hash is None or old_hash is None:
                    omitted.append({'path':path,'reason':'scan_byte_budget'});continue
                if current_hash == old_hash:
                    continue
                omitted.append({'path':path,'reason':'parse_size_budget'});continue
            content = (current/path).read_bytes()
            old = (baseline/path).read_bytes() if (baseline/path).is_file() else b''
            read_bytes += len(content)+len(old)
            # Git checkout newline conversion is not a callable behavior change.
            pinned = required['symbol'] if required and path == required['path'] else None
            if not pinned and content.replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n'):
                continue
            if parsed>=8:
                omitted.append({'reason':'file_budget','omitted_files':len(paths)-index});break
            parsed += 1
            def functions(tree):
                result={}
                def visit(nodes, prefix=''):
                    for node in nodes:
                        if isinstance(node,ast.ClassDef):visit(node.body,prefix+node.name+'.')
                        elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                            key=prefix+node.name
                            result.setdefault(key,[]).append(node)
                visit(tree.body)
                return result
            tree = ast.parse(content)
            before,after=functions(ast.parse(old)),functions(tree)
            provenance = None
            code=compile(content,path,'exec')
            codes={}
            def walk(code):
                for value in code.co_consts:
                    if isinstance(value,types.CodeType):
                        codes.setdefault(value.co_qualname,[]).append(value);walk(value)
            walk(code)
            for name in sorted(after, key=lambda key: key != pinned):
                nodes = after[name]
                prior=before.get(name,[])
                if name != pinned and [ast.dump(n) for n in nodes]==[ast.dump(n) for n in prior]:
                    continue
                runtimes = codes.get(name, [])
                if len(nodes)>1 and len(nodes)==len(runtimes):
                    from myagent.symbol_identity import python_overload_provenance, OVERLOAD, IMPLEMENTATION
                    if provenance is None:
                        provenance = python_overload_provenance(tree)
                    # The actual definition must follow all proven typing stubs.
                    # Never pick the last of several unrelated definitions.
                    if (not nodes[-1].decorator_list and provenance.get(nodes[-1].lineno)==IMPLEMENTATION
                            and all(provenance.get(n.lineno)==OVERLOAD for n in nodes[:-1])):
                        nodes = nodes[-1:]
                        runtimes = [c for c in runtimes if c.co_firstlineno==nodes[0].lineno]
                if len(nodes)!=1 or len(runtimes)!=1:
                    omitted.append({'path':path,'symbol':name,'reason':'ambiguous_or_unlocated_callable'});continue
                node=nodes[0]
                if len(targets)>=8:
                    omitted.append({'path':path,'symbol':name,'reason':'target_budget'});continue
                runtime=runtimes[0]
                # Compiler-produced executable line table; no guessed branch coverage.
                lines=sorted({line for _,_,line in runtime.co_lines() if line is not None
                              and node.body[0].lineno<=line<=node.end_lineno})
                if len(lines)>512:
                    omitted.append({'path':path,'symbol':name,'reason':'line_budget'});continue
                targets.append({'file_path':path,'symbol':name,'line':node.lineno,'end_line':node.end_lineno,
                    'file_hash':hashlib.sha256(content).hexdigest(),'code_first_line':runtime.co_firstlineno,
                    'executable_lines':lines})
        except (OSError,SyntaxError,ValueError,RecursionError) as exc:
            omitted.append({'path':path,'reason':type(exc).__name__})
    return {'targets':targets,'omitted':omitted[:16], 'exhaustive':False}


def execution_report(spec, raw):
    rows=[]
    if not isinstance(raw,dict) or raw.get('protocol')!='changed-callable-lines-v1':
        return {'status':'unavailable','reason':'missing_execution_witness','exhaustive':False}
    for index,target in enumerate(spec['targets']):
        observed=raw.get('targets',{}).get(str(index),{})
        hits=observed.get('lines',[])
        if not isinstance(hits,list) or any(type(n) is not int for n in hits) or len(hits)>512:
            return {'status':'unavailable','reason':'invalid_execution_witness','exhaustive':False}
        hit=sorted(set(hits)&set(target['executable_lines']))
        missing=sorted(set(target['executable_lines'])-set(hit))
        rows.append({**{k:v for k,v in target.items() if k not in {'executable_lines','code_first_line'}},
            'entered':bool(observed.get('entered')), 'executed_lines':hit,
            'unobserved_lines':missing,'observed_test_count':observed.get('test_count',0),
            'test_node_samples':observed.get('tests',[])[:4],
            'next':{'tool':'code_context','path':target['file_path'],'line':missing[0],
                    'mode':'range','max_related':0,'expected_source_sha256':target['file_hash']}
                    if missing else None})
    status=raw.get('status','unavailable')
    if spec['omitted'] and status in {'observed','no_changed_callable'}:
        status='incomplete_target_selection'
    return {'status':status,'targets':rows,'omitted':spec['omitted'],
        'exhaustive':False,'behavior_coverage_proven':False,
        'scope':'Main-thread pytest test-call phase only; fixtures, collection, threads/subprocesses, '
                'nested callable bodies and native code are not measured. Line hits do not show both branch '
                'outcomes, assertion sensitivity, complete inputs or omitted implementation requirements. '
                'Unobserved lines are navigation for further checks, not proof of unreachable or incorrect code.'}


def compare_input_states(before, after, passed_tests):
    """Only compare the same test, invocation, parameter and bounded input value."""
    if not before:
        return None
    names = {hashlib.sha256(test.encode('utf8')).hexdigest():test for test in passed_tests}
    current = {(r['test'],r['call'],r['parameter']):r for r in after or ()}
    failures, skipped, compared = [], 0, 0
    samples = []
    for prior in before:
        if prior['test'] not in names:
            continue
        row = current.get((prior['test'],prior['call'],prior['parameter']))
        if (not row or prior['before'] != row['before'] or not prior.get('after') or not row.get('after')):
            skipped += 1
            continue
        compared += 1
        if len(samples)<4:
            samples.append({'selector':names[row['test']].partition('[')[0], 'parameter':row['parameter'],
                            'kind':row['kind'], 'changed':row['before']!=row['after'],
                            'intermediate_changed':bool(row.get('intermediate_changed')),
                            'returned_input':row['returned_input']})
        changes = {}
        if prior['after'] != row['after']:
            def effect(item):
                return 'unchanged' if item['before']==item['after'] else 'modified'
            changes['contents'] = {'head':effect(prior), 'candidate':effect(row)}
        if bool(prior.get('intermediate_changed')) != bool(row.get('intermediate_changed')):
            changes['intermediate_writes'] = {'head':bool(prior.get('intermediate_changed')),
                                              'candidate':bool(row.get('intermediate_changed'))}
        if prior['returned_input'] != row['returned_input']:
            changes['returned_input'] = {'head':prior['returned_input'], 'candidate':row['returned_input']}
        if changes:
            failures.append({k:prior[k] for k in ('parameter','kind','call')} | changes)
    if not compared and not skipped:
        return None
    return {'status':'failed' if failures else 'incomplete' if skipped else 'passed', 'samples':samples,
            'compared':compared, 'unmatched':skipped, 'differences':failures[:4],
            'difference_count':len(failures), 'scope':'Sampled bounded mutable argument state in original pytest calls; '
            'includes built-in containers and plain object fields; opaque extension-backed arguments make the '
            'comparison incomplete. It compares final contents and return identity, not intermediate writes or all paths.'}


RUNNER_WITNESS = '''
import threading as _w_threading

def _state_value(value, depth=0, seen=None, budget=None):
    """Bounded structural state without invoking project repr/properties/iterators."""
    if seen is None: seen = set()
    if budget is None: budget = [96, 16000]
    budget[0] -= 1
    if depth > 4 or budget[0] < 0 or id(value) in seen:
        raise ValueError()
    kind = type(value)
    if kind is None or value is None or kind in (bool, int, float, str, bytes):
        if kind in (str, bytes): budget[1] -= len(value)
        if budget[1] < 0: raise ValueError()
        return value if kind is not bytes else {'__bytes__':value.hex()}
    if kind in (dict, list, tuple, set, frozenset):
        if len(value) > 32: raise ValueError()
        seen.add(id(value))
        try:
            if kind is dict:
                rows = [[_state_value(key, depth+1, seen, budget), _state_value(item, depth+1, seen, budget)]
                        for key,item in value.items()]
                return {'__type__':'dict', 'items':rows}
            rows = [_state_value(item, depth+1, seen, budget) for item in value]
            if kind in (set, frozenset): rows.sort(key=lambda item: json.dumps(item, sort_keys=True))
            return {'__type__':kind.__name__, 'items':rows}
        finally: seen.remove(id(value))
    # OrderedDict is used by requests.structures.CaseInsensitiveDict. Only
    # standard mapping storage is read; arbitrary mapping methods are refused.
    if kind.__module__ == 'collections' and kind.__name__ == 'OrderedDict':
        if len(value) > 32: raise ValueError()
        seen.add(id(value))
        try:
            return {'__type__':'OrderedDict', 'items':[
                [_state_value(k, depth+1, seen, budget), _state_value(v, depth+1, seen, budget)]
                for k,v in value.items()]}
        finally: seen.remove(id(value))
    try:
        fields = object.__getattribute__(value, '__dict__')
    except (AttributeError, TypeError):
        fields = None
    # Extension-backed objects can expose an empty __dict__ while keeping
    # mutable native state elsewhere (for example io.BytesIO.tell()).
    if kind.__module__.startswith('_'):
        raise ValueError()
    if fields is None:
        slots = {}
        for cls in type(value).__mro__:
            declared = vars(cls).get('__slots__')
            if isinstance(declared, str): declared = (declared,)
            if not isinstance(declared, (tuple, list)) or len(declared) > 32: continue
            for name in declared:
                if type(name) is not str or name in ('__dict__','__weakref__') or not name.isidentifier(): continue
                member = vars(cls).get(name)
                if type(member).__name__ == 'member_descriptor':
                    try: slots[name] = object.__getattribute__(value, name)
                    except AttributeError: pass
        if slots:
            fields = slots
    if isinstance(fields, dict) and kind.__module__ not in ('builtins',):
        if len(fields) > 32: raise ValueError()
        seen.add(id(value))
        try:
            return {'__type__':kind.__module__+'.'+kind.__qualname__, 'fields':{
                name:_state_value(item, depth+1, seen, budget) for name,item in sorted(fields.items())
                if type(name) is str}}
        finally: seen.remove(id(value))
    raise ValueError()

def input_digest(value):
    # Use only bounded structural state; never invoke project repr or properties.
    try:
        state = _state_value(value)
        return hashlib.sha256(json.dumps(state, sort_keys=True, separators=(',',':')).encode()).hexdigest()
    except (ValueError, TypeError, RuntimeError, RecursionError):
        return None

class ExecutionWitness:
    def __init__(self):
        self.spec = json.loads(sys.argv[5])
        self.restore = RestoreChecks(self.spec) if self.spec.get('restore_contract') else None
        self.rows = {str(i): {'entered':False,'lines':set(),'tests':set()} for i in range(len(self.spec['targets']))}
        self.locations = {}
        for i, row in enumerate(self.spec['targets']):
            key = (os.path.normcase(os.path.abspath(row['file_path'])), row['symbol'], row['code_first_line'])
            self.locations[key] = str(i)
        self.cache = {}
        self.status = 'observed' if self.locations else 'no_changed_callable'
        self.active = None
        self.previous = None
        self.input_rows = []
        self.input_calls = {}
        self.external_activity = False
        self._thread_start = None
        try:
            sys.addaudithook(lambda event, args: setattr(self, 'external_activity', True)
                             if self.active and event in ('subprocess.Popen','os.posix_spawn','os.spawn') else None)
        except (AttributeError, RuntimeError):
            self.external_activity = False
    def track_inputs(self, frame, target):
        code = frame.f_code
        # Generators/coroutines can yield multiple times for a single call.
        if target != self.spec.get('input_target') or code.co_flags & (0x20|0x80|0x200):
            return ()
        number = self.input_calls.get(self.active, 0) + 1
        self.input_calls[self.active] = number
        if number > 16 or len(self.input_rows)>=64:
            return ()
        pending = []
        local = frame.f_locals
        for name in code.co_varnames[:min(16,code.co_argcount+code.co_kwonlyargcount)]:
            value = local.get(name)
            digest = input_digest(value)
            if digest:
                record = {'test':hashlib.sha256(self.active.encode('utf8')).hexdigest(), 'call':number,
                          'parameter':name,
                          'kind':('mapping' if type(value).__module__ == 'collections' and type(value).__name__ == 'OrderedDict'
                                  else 'object' if type(value).__module__ not in ('builtins',) else type(value).__name__),
                          'before':digest, 'intermediate_changed':False}
                self.input_rows.append(record)
                pending.append((value, record))
                if len(self.input_rows)>=64:
                    break
            elif type(value).__module__ not in ('builtins',):
                # An opaque project/C-extension object may still be mutable. Do
                # not silently omit it: matching an unsupported sample makes
                # the comparison incomplete and blocks candidate delivery.
                record = {'test':hashlib.sha256(self.active.encode('utf8')).hexdigest(), 'call':number,
                          'parameter':name, 'kind':'opaque', 'before':None,
                          'unsupported':True}
                self.input_rows.append(record)
                if len(self.input_rows)>=64:
                    break
        return pending
    def trace(self, frame, event, arg):
        if event != 'call': return None
        code = frame.f_code
        if code not in self.cache:
            key = (os.path.normcase(os.path.abspath(code.co_filename)), code.co_qualname, code.co_firstlineno)
            self.cache[code] = self.locations.get(key)
        target = self.cache[code]
        if target is None: return None
        row = self.rows[target]
        row['entered'] = True
        row['tests'].add(self.active)
        inputs = self.track_inputs(frame, target)
        observe = self.restore.start(frame, self.active) if self.restore and code.co_name == '__setstate__' else None
        def local(frame, event, arg):
            if observe: observe(frame, event, arg)
            if event == 'line':
                for value, record in inputs:
                    current = input_digest(value)
                    if current and current != record['before']:
                        record['intermediate_changed'] = True
            if event == 'return':
                for value, record in inputs:
                    record.update(after=input_digest(value), returned_input=arg is value)
            if event == 'line' and len(row['lines']) < 512: row['lines'].add(frame.f_lineno)
            return local
        return local
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        if not self.locations:
            yield; return
        self.active = item.nodeid
        self.previous = sys.gettrace()
        if self.previous is not None:
            self.status = 'incomplete_existing_tracer'
            yield; return
        self._thread_start = _w_threading.Thread.start
        def start_thread(thread, *args, **kwargs):
            self.external_activity = True
            return self._thread_start(thread, *args, **kwargs)
        _w_threading.Thread.start = start_thread
        sys.settrace(self.trace)
        try:
            yield
        finally:
            current = sys.gettrace()
            if current != self.trace: self.status = 'incomplete_tracer_replaced'
            # Do not erase another tracer installed by test code.
            if current == self.trace: sys.settrace(self.previous)
            if self._thread_start is not None: _w_threading.Thread.start = self._thread_start
            self._thread_start = None
            if self.restore: self.restore.pending.clear()
            self.active = None
    def result(self):
        status = 'incomplete_external_activity' if self.external_activity and self.status == 'observed' else self.status
        return {'protocol':'changed-callable-lines-v1','status':status,
            'targets':{key:{'entered':r['entered'],'lines':sorted(r['lines']),
                'test_count':len(r['tests']),'tests':sorted(r['tests'])[:4]} for key,r in self.rows.items()}}
'''
