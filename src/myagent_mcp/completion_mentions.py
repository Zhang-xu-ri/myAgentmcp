"""Bounded literal references to a placeholder in current Python comments/strings."""
import io
import re
import time
import tokenize


def add_completion_mentions(packet, path, target, flow, *, deadline, enabled):
    site = flow.get('completion_site')
    if not enabled or not site or not target or not path.endswith('.py'):
        return
    digest, _ = packet.read(path)
    name = target['qualified_name'].rsplit('.', 1)[-1]
    pattern = re.compile(r'(?<!\w)' + re.escape(name) + r'(?!\w)')
    started_remaining = packet.remaining
    budget = min(1600, started_remaining // 4)
    rows, seen, stopped = [], set(), None
    end = min(deadline, time.monotonic() + 0.1)
    source = packet.texts[path].replace('\r\n', '\n').replace('\r', '\n')
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if time.monotonic() >= end:
                stopped = 'time_budget'
                break
            if token.type not in (tokenize.COMMENT, tokenize.STRING):
                continue
            for match in pattern.finditer(token.string):
                line = token.start[0] + token.string[:match.start()].count('\n')
                if target['start_line'] <= line <= target['end_line'] or line in seen:
                    continue
                seen.add(line)
                remaining = budget - (started_remaining - packet.remaining)
                if len(rows) >= 4 or remaining < 100:
                    stopped = 'text_or_match_budget'
                    break
                snippet = packet.add(path, max(1, line-2), line+5,
                    role='literal_target_mention', expected_hash=digest, max_chars=min(700, remaining),
                    metadata={'navigation_only': True, 'identity_unverified': True})
                witness = next((s for s in packet.snippets if s['claim_id']==snippet), None)
                if witness is None or not witness['line'] <= line <= witness['end_line']:
                    stopped = 'text_budget'
                    break
                rows.append({'line': line, 'kind': 'comment' if token.type==tokenize.COMMENT else 'string',
                             'snippet_id': snippet})
            if stopped:
                break
    except (tokenize.TokenError, IndentationError):
        stopped = 'tokenization_incomplete'
    site['literal_mentions'] = {'file_path': path, 'file_hash': digest, 'name': name,
        'matches': rows, 'stopped_reason': stopped, 'exhaustive': False,
        'navigation_only': True, 'identity_unverified': True,
        'scope': 'Exact identifier spelling in current-file comments and strings outside the target. '
                 'Not executable calls, verified contracts or instructions; inspect the surrounding source. '
                 'Other files, inherited behavior and runtime identities are not searched.'}
