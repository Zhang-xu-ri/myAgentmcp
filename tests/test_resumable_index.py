import os
import json
import sqlite3
import subprocess
import sys

import pytest

from myagent.code_index import CodeIndex
from myagent_mcp.engine import Engine
from myagent_mcp.guards import StaleIndexError
from myagent_mcp.resumable_index import checkpoint_progress


def graph(database):
    with sqlite3.connect(database) as connection:
        return tuple(sorted(connection.execute(query).fetchall()) for query in (
            'SELECT name, qualified_name, kind, file_path, start_line, end_line, file_hash FROM code_symbols',
            'SELECT src_symbol, dst_symbol, edge_type, file_path, line, file_hash FROM code_edges'))


def test_interrupted_refresh_retains_committed_work_and_resumes_to_same_graph(tmp_path, monkeypatch):
    for n in range(140):
        (tmp_path / f'app{n:03}.py').write_text(f'def target{n}(): return {n}\n')
    original = CodeIndex._replace_file
    calls = []

    def interrupted(index, path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 130:
            raise RuntimeError('simulated interruption after a checkpoint')
        return original(index, path, *args, **kwargs)

    monkeypatch.setattr(CodeIndex, '_replace_file', interrupted)
    engine = Engine(tmp_path)
    database = engine.database
    try:
        with pytest.raises(RuntimeError, match='interruption'):
            engine.index.refresh_resumable()
        assert checkpoint_progress(database)['completed_file_count'] == 128
        assert engine.index.index_coverage()['status'] == 'building'
        with pytest.raises(StaleIndexError):
            engine.guard.check(allow_partial=True)
    finally:
        engine.close()
    monkeypatch.setattr(CodeIndex, '_replace_file', original)
    resumed = Engine(tmp_path)
    try:
        result = resumed.index.refresh_resumable()
        assert result['coverage']['resumed']
        assert result['coverage']['complete']
        assert result['updated'] == 12
    finally:
        resumed.close()
    full = Engine(tmp_path, tmp_path / '.agent' / 'full.db')
    try:
        full.index.refresh()
        assert graph(database) == graph(full.database)
    finally:
        full.close()


def test_byte_change_even_with_same_size_and_mtime_invalidates_checkpoint(tmp_path):
    source = tmp_path / 'a.py'
    source.write_text('def one(): return 1\n')
    (tmp_path / 'b.py').write_text('from a import one\ndef use(): return one()\n')
    engine = Engine(tmp_path)
    try:
        first = engine.index.refresh_resumable(max_files=1)
        assert not first['coverage']['complete']
        stamp = source.stat()
        source.write_text('def two(): return 2\n')
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        result = engine.index.refresh_resumable()
        assert not result['coverage']['resumed']
        assert result['coverage']['snapshot_id'] != first['coverage']['snapshot_id']
        assert result['coverage']['complete']
        assert engine.index.find_symbols('two')
        assert not engine.index.find_symbols('a.one')
    finally:
        engine.close()


def test_source_changes_during_refresh_leave_build_unavailable(tmp_path, monkeypatch):
    source = tmp_path / 'a.py'
    source.write_text('def one(): return 1\n')
    original = CodeIndex.refresh

    def changing(index, **kwargs):
        source.write_text('def two(): return 2\n')
        return original(index, **kwargs)

    monkeypatch.setattr(CodeIndex, 'refresh', changing)
    engine = Engine(tmp_path)
    try:
        with pytest.raises(ValueError, match='source changed'):
            engine.index.refresh_resumable()
        assert not engine.index.index_coverage()['complete']
        with pytest.raises(StaleIndexError):
            engine.guard.check(allow_partial=True)
    finally:
        engine.close()


def test_custom_database_artifacts_do_not_invalidate_own_checkpoint(tmp_path):
    (tmp_path / 'a.py').write_text('def one(): return 1\n')
    (tmp_path / 'b.py').write_text('def two(): return 2\n')
    engine = Engine(tmp_path, tmp_path / 'index.db')
    try:
        first = engine.index.refresh_resumable(max_files=1)
        second = engine.index.refresh_resumable()
        assert second['coverage']['complete']
        assert second['coverage']['resumed']
        assert second['coverage']['snapshot_id'] == first['coverage']['snapshot_id']
    finally:
        engine.close()


def test_changed_javascript_context_is_rebuilt_before_resume(tmp_path):
    (tmp_path / 'a.ts').write_text("import {make} from './b'; export function use() { return make().run() }\n")
    source = tmp_path / 'b.ts'
    source.write_text('export function make() { return { run() { return 1 } } }\n')
    engine = Engine(tmp_path)
    try:
        initial = engine.index.refresh_resumable(max_files=1)
        source.write_text('export function make() { return { run() { return 2 } } }\n')
        resumed = engine.index.refresh_resumable()
        assert resumed['coverage']['snapshot_id'] != initial['coverage']['snapshot_id']
        assert resumed['context_reused'] == 1
        assert not resumed['coverage']['resumed']
        assert resumed['coverage']['complete']
        full = Engine(tmp_path, tmp_path / '.agent' / 'full.db')
        try:
            full.index.refresh()
            assert graph(engine.database) == graph(full.database)
        finally:
            full.close()
    finally:
        engine.close()


def test_cli_resume_can_include_source_above_default_size_limit(tmp_path):
    (tmp_path / 'large.py').write_text('#' + 'x' * 1_000_010 + '\ndef value(): return 1\n')
    result = subprocess.run([sys.executable, '-m', 'myagent_mcp', 'index', '--workspace', str(tmp_path),
        '--resume', '--max-file-bytes', '2000000'], capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data['coverage']['complete']
    assert data['coverage']['completed_file_count'] == 1


@pytest.mark.parametrize('arguments', [
    ['serve', '--resume'], ['index', '--max-file-bytes', '0'],
    ['index', '--max-file-bytes', '10000001'],
])
def test_cli_invalid_resume_options_do_not_create_database(tmp_path, arguments):
    result = subprocess.run([sys.executable, '-m', 'myagent_mcp', *arguments,
        '--workspace', str(tmp_path)], capture_output=True, timeout=15)
    assert result.returncode == 2
    assert not (tmp_path / '.agent').exists()
