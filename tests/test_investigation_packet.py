"""Check evidence and scheduling at the composed tool boundary."""
import asyncio
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import threading
import time
from types import SimpleNamespace

import pytest

from myagent_mcp import services
from myagent_mcp.engine import Engine
from myagent_mcp.server import create_server


@pytest.fixture
def indexed(tmp_path):
    (tmp_path/'app.py').write_text('def answer():\n    return 42\n', encoding='utf8')
    engine = Engine(tmp_path)
    engine.index.refresh()
    engine.guard.baseline_fingerprint = engine.index.index_fingerprint()
    try:
        yield engine
    finally:
        engine.close()


def test_ask_packet_registers_usable_source_markers(tmp_path, monkeypatch):
    from myagent_mcp.answer_sources import AnswerSources, ENVIRONMENT_KEY
    from myagent_mcp.answer_citations import validate_answer
    root = tmp_path/'repo'
    root.mkdir()
    (root/'app.py').write_text('def answer():\n    return 42\n', encoding='utf8')
    registry = AnswerSources.create(tmp_path/'sources.sqlite', root)
    monkeypatch.setenv(ENVIRONMENT_KEY, str(registry.path))
    server, engine = create_server(str(root))

    async def exercise():
        _, response = await server.call_tool('investigate_change_packet', {
            'changed_paths': 'app.py', 'source_symbol': 'answer', 'max_related': 0})
        assert response['error'] is None
        data = response['data']
        assert data['sources'], 'Packet source excerpts must be available to the ask citation host'
        assert registry.merge({}).keys() == data['sources'].keys()
        assert data['sections']['source']['data']['source_ids']
        label, source = next(iter(data['sources'].items()))
        assert 'return 42' in source['text']
        checked = validate_answer(f'answer returns 42 [{label}:{source["line"]}-{source["end_line"]}]',
                                  registry.merge({}), engine.workspace)
        assert checked['status'] != 'rejected', checked

    try:
        asyncio.run(exercise())
    finally:
        engine.close()


def test_packet_returns_source_while_graph_and_sqlite_are_busy(indexed):
    held, release = threading.Event(), threading.Event()

    def graph():
        def occupied():
            held.set()
            assert release.wait(10)
        indexed.index._executor.submit(occupied).result()
        return {}

    with ThreadPoolExecutor(max_workers=2) as pool:
        background = pool.submit(services.guarded_code_intel, indexed, graph)
        assert held.wait(3)
        reader = pool.submit(services.investigate_change_packet, indexed,
            changed_paths='app.py', source_symbol='answer', max_related=0)
        try:
            result = reader.result(timeout=2)
            assert result['error'] is None
            assert result['data']['sources']
            assert result['data']['sections']['source']['error'] is None
            assert result['data']['sections']['impact']['error']['code'] == 'INDEX_BUSY'
            assert result['data']['sections']['affected_tests']['error']['code'] == 'INDEX_BUSY'
            assert not release.is_set()
        except TimeoutError:
            pytest.fail('Composed packet queued behind a graph job after reading current source')
        finally:
            release.set()
        assert background.result(timeout=5)['error'] is None


def test_packet_does_not_start_more_work_after_shared_deadline(indexed, monkeypatch):
    clock = [time.monotonic()]
    original = services.code_context
    later = []

    def read_source(*args, **kwargs):
        response = original(*args, **kwargs)
        clock[0] += 2
        return response

    monkeypatch.setattr(services, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(services, 'code_context', read_source)
    for name in ('find_symbols', 'impact', 'affected_tests_preview'):
        monkeypatch.setattr(services, name, lambda *args, _name=name, **kwargs: later.append(_name) or {})
    result = services.investigate_change_packet(indexed, changed_paths='app.py',
        source_symbol='answer', max_related=0, budget_seconds=0.5)
    assert not later, 'Each section must share the same cooperative deadline'
    assert result['error'] is None and result['data']['deadline_exceeded'] is True
    assert all(result['data']['sections'][name]['error']['code'] == 'PACKET_BUDGET_EXHAUSTED'
               for name in ('symbols', 'impact', 'affected_tests'))


def test_packet_rejects_source_that_changes_during_later_sections(indexed, monkeypatch):
    original = services.impact

    def inspect_then_edit(*args, **kwargs):
        response = original(*args, **kwargs)
        (indexed.workspace_root/'app.py').write_text('def answer():\n    return 43\n', encoding='utf8')
        return response

    monkeypatch.setattr(services, 'impact', inspect_then_edit)
    result = services.investigate_change_packet(indexed, changed_paths='app.py',
                                               source_symbol='answer', max_related=0)
    assert result['data'] is None
    assert result['error']['code'] == 'SOURCE_CHANGED'


def test_packet_does_not_search_for_a_file_path_as_a_symbol(indexed, monkeypatch):
    called = []
    original = services.find_symbols

    def observe(engine, query, *args, **kwargs):
        called.append(query)
        return original(engine, query, *args, **kwargs)

    monkeypatch.setattr(services, 'find_symbols', observe)
    result = services.investigate_change_packet(indexed, changed_paths='app.py', max_related=0)
    assert result['error'] is None
    assert all(query != 'app.py' for query in called)


def test_packet_uses_the_file_selected_identity_for_impact(indexed):
    result = services.investigate_change_packet(indexed, changed_paths='app.py',
        changed_symbols='answer', source_symbol='answer', max_related=0)
    assert result['error'] is None
    impact = result['data']['sections']['impact']
    assert impact['error'] is None
    assert impact['data']['symbol'] == 'app.answer'


def test_packet_exposes_bounded_generation_contract(indexed):
    result = services.investigate_change_packet(
        indexed, changed_paths='app.py', source_path='app.py', source_symbol='answer', max_related=0,
    )
    assert result['error'] is None
    contract = result['data']['generation_contract']
    assert contract['status'] == 'ready_with_bounded_evidence'
    assert contract['target']['resolved_symbol'] == 'app.answer'
    assert contract['target']['source_ids']
    assert contract['must_preserve']
    assert contract['before_edit'] and contract['after_edit']
    assert contract['evidence_limits']['packet_exhaustive'] is False


def test_focus_links_actual_callers_and_tests_to_one_file_selected_target(indexed, monkeypatch):
    root = indexed.workspace_root
    (root/'src/pkg').mkdir(parents=True)
    (root/'src/pkg/api.py').write_text('def convert(value):\n    if value is None:\n        raise ValueError\n    return str(value)\n')
    (root/'src/pkg/client.py').write_text('from .api import convert\n' + ''.join(
        f'def render{i}(x):\n    return convert(x).strip()\n' for i in range(16)))
    (root/'test_api.py').write_text('from src.pkg.api import convert\ndef test_convert():\n    assert convert(1) == "1"\n')
    indexed.index.refresh()
    indexed.guard.baseline_fingerprint = indexed.index.index_fingerprint()
    monkeypatch.setattr(services, 'find_symbols', lambda *a, **kw: pytest.fail('duplicate lookup'))
    result = services.investigate_change_packet(indexed, changed_paths='src/pkg/api.py',
        changed_symbols='pkg.api.convert', source_symbol='convert', response_detail='focus')
    assert not result['error']
    d = result['data']
    contract = d['generation_contract']
    assert d['sections']['impact']['data']['symbol'] == 'src.pkg.api.convert'
    assert len(contract['callers']) == 12 and contract['evidence_limits']['callers_omitted'] == 4
    assert contract['status'] == 'partial'
    for caller in contract['callers']:
        source = d['sources'][caller['source_id']]
        assert source['file_path'] == 'src/pkg/client.py'
        assert f"{caller['line']}:     return convert(x).strip()" in source['text']
    assert {s['kind'] for s in contract['behavior_sites']} == {'branch','return','raise'}
    assert all(s['source_id'] in contract['target']['source_ids'] for s in contract['behavior_sites'])
    assert any(t['file_path'] == 'test_api.py' and not t['executed'] for t in contract['tests'])


def test_single_pass_placeholder_preserves_setup_and_two_calls_in_one_window(indexed):
    root = indexed.workspace_root
    (root/'consume.py').write_text('from collections.abc import Iterable\n'
        'def consume(rows: Iterable[str], size: int):\n    raise NotImplementedError\n')
    (root/'caller.py').write_text('from consume import consume\ndef pipeline(a, b):\n'
        '    size = len(a) + 2\n    if size > 10:\n        size = 10\n'
        '    left = consume(a, size)\n    return left, consume(b, size)\n'
        'def unrelated(): return 99\n')
    d = services.investigate_change_packet(indexed,changed_paths='consume.py',source_symbol='consume',
                                            response_detail='focus')['data']
    contract = d['generation_contract']
    arg, = contract['stream_inputs']
    assert arg['parameter']=='rows' and not arg['binding_verified']
    assert 'Iterable[str]' in d['sources'][arg['source_id']]['text']
    assert any('pulls' in item for item in contract['before_edit'])
    assert {row['line'] for row in contract['callers']}=={6,7}
    for row in contract['callers']:
        text = d['sources'][row['source_id']]['text']
        assert 'size = len(a)' in text and 'unrelated' not in text
    with (root/'consume.py').open('a') as source:
        source.write('consume = lambda rows, size: rows\n')
    rebound = services.investigate_change_packet(indexed,changed_paths='consume.py',source_symbol='consume',
                                                  response_detail='focus')['data']
    assert 'edit_base' not in rebound['generation_contract']


def test_packet_blocks_unresolved_and_clipped_bodies(indexed):
    path = indexed.workspace_root/'app.py'
    path.write_text('def big():\n' + '    v = 12345678\n'*80 + '    return v\n')
    for symbol in ('missing', 'big'):
        result = services.investigate_change_packet(indexed, changed_paths='app.py',
            source_symbol=symbol, max_chars=500, response_detail='focus')
        assert not result['error']
        contract = result['data']['generation_contract']
        assert contract['status'] == 'blocked' and 'edit_base' not in contract
        if symbol == 'missing':
            assert contract['target']['resolved_symbol'] is None


def test_focus_keeps_source_examples_and_stub_when_graph_stale(indexed):
    (indexed.workspace_root/'app.py').write_text('def answer():\n    raise NotImplementedError\n\ndef use():\n    return answer() + 1\n')
    (indexed.workspace_root/'test_app.py').write_text('from app import answer\ndef test_answer():\n    assert answer() == 42\n')
    result = services.investigate_change_packet(indexed, changed_paths='app.py',
        source_symbol='answer', response_detail='focus')
    d = result['data']
    assert d['sections']['impact']['error']['code'] == 'STALE_INDEX'
    contract = d['generation_contract']
    assert contract['status'] == 'partial' and not contract['behavior_sites']
    assert any(c['line'] == 5 and c['resolution'] == 'lexical_candidate' for c in contract['callers'])
    assert contract['edit_base']['source_sha256'] == indexed.workspace.hash_file('app.py')
    assert any('assert answer()' in d['sources'][key]['text']
               for t in contract['tests'] for key in t.get('source_ids', []))


@pytest.mark.parametrize('parameter', ['changed_paths', 'changed_symbols'])
def test_packet_rejects_unbounded_scope_before_reading(indexed, parameter, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('No source work should start for an oversized packet request')
    monkeypatch.setattr(services, 'code_context', unexpected)
    with pytest.raises(ValueError, match='at most 8'):
        services.investigate_change_packet(indexed, **{parameter: ['answer']*9})
