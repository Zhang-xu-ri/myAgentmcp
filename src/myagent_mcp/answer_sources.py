"""Session-local source receipts shared by ask and its MCP subprocess.

Only excerpt identities are retained, never source text. Receipts establish
what this server supplied, not semantic support or complete repository facts.
"""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3

ENVIRONMENT_KEY = 'MYAGENT_ANSWER_SOURCES'
MAX_SOURCES = 4096
_FIELDS = ('file_path', 'file_hash', 'line', 'end_line', 'source_kind')


def _identity(row):
    identity = [row['file_path'], row['file_hash'], row['line'], row['end_line']]
    return 'S' + hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode('utf-8')).hexdigest()[:16]


class AnswerSources:
    def __init__(self, path, workspace):
        self.path = Path(path).resolve()
        self.workspace = str(Path(workspace).resolve())

    @classmethod
    def create(cls, path, workspace):
        registry = cls(path, workspace)
        # The host owns a fresh private temporary directory. Do not adopt an
        # existing database or a client/repository-chosen source inventory.
        with registry.path.open('xb'):
            pass
        with closing(sqlite3.connect(registry.path)) as connection, connection:
            connection.execute('CREATE TABLE session (workspace TEXT NOT NULL)')
            connection.execute('INSERT INTO session VALUES (?)', (registry.workspace,))
            connection.execute('CREATE TABLE sources (id TEXT PRIMARY KEY, record TEXT NOT NULL)')
        return registry

    def _connect(self):
        # mode=rw never creates a replacement if the host session has ended.
        connection = sqlite3.connect(self.path.as_uri() + '?mode=rw', uri=True, timeout=5)
        try:
            rows = connection.execute('SELECT workspace FROM session').fetchall()
            if rows != [(self.workspace,)]:
                raise ValueError('Answer source receipts belong to another workspace')
        except Exception:
            connection.close()
            raise
        return connection

    def record(self, envelope):
        if envelope.get('error'):
            return
        data = envelope.get('data') or {}
        sources = data.get('sources')
        if not isinstance(sources, dict) or not sources or data.get('source_kind') == 'proposed_candidate':
            return
        records = {}
        for label, value in sources.items():
            if not isinstance(value, dict) or value.get('source_kind') == 'proposed_candidate':
                continue
            row = {key: value[key] for key in _FIELDS if key in value}
            if label != _identity(row):
                raise ValueError('Answer source receipt identity mismatch')
            if not isinstance(row['line'], int) or not isinstance(row['end_line'], int) or not 1 <= row['line'] <= row['end_line']:
                raise ValueError('Invalid answer source excerpt')
            records[label] = json.dumps(row, ensure_ascii=False, sort_keys=True)
        with closing(self._connect()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            count = connection.execute('SELECT COUNT(*) FROM sources').fetchone()[0]
            for label, encoded in records.items():
                existing = connection.execute('SELECT record FROM sources WHERE id=?', (label,)).fetchone()
                if existing:
                    if existing[0] != encoded:
                        raise ValueError('Conflicting answer source receipt')
                    continue
                count += 1
                if count > MAX_SOURCES:
                    raise ValueError('Answer source receipt budget exceeded')
                connection.execute('INSERT INTO sources VALUES (?,?)', (label, encoded))

    def merge(self, initial):
        combined = dict(initial)
        with closing(self._connect()) as connection:
            rows = connection.execute('SELECT id,record FROM sources LIMIT ?', (MAX_SOURCES + 1,)).fetchall()
        if len(rows) > MAX_SOURCES:
            raise ValueError('Answer source receipt budget exceeded')
        for label, encoded in rows:
            row = json.loads(encoded)
            if label != _identity(row) or row.get('source_kind') == 'proposed_candidate':
                raise ValueError('Invalid answer source receipt')
            if label in combined:
                if any(combined[label].get(key) != row.get(key) for key in _FIELDS):
                    raise ValueError('Conflicting initial and subsequent answer sources')
            else:
                combined[label] = row
        return combined


def session_answer_sources(workspace):
    path = os.environ.get(ENVIRONMENT_KEY)
    return AnswerSources(path, workspace) if path else None
