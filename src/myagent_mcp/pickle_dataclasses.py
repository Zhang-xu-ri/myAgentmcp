"""Bounded dataclass container observations for the existing pickle worker."""

RUNNER_DATACLASS_STATE = r'''
import dataclasses as _ps_dc
import typing as _ps_dc_typing
import re as _ps_dc_re
from collections.abc import Sequence as _ps_dc_sequence

def _ps_dc_fingerprint(value):
    budget = [0]
    active = set()
    def shape(value, depth=0):
        budget[0] += 1
        if budget[0] > 512 or depth > 12:
            raise ValueError('dataclass_shape_budget')
        cls = type(value)
        name = cls.__module__ + '.' + cls.__qualname__
        if cls in (type(None), bool, int, str):
            if cls is str and len(value) > 4000:
                raise ValueError('dataclass_scalar_budget')
            return [name, value]
        if cls is float:
            return [name, value.hex()]
        if cls is bytes:
            if len(value) > 4000:
                raise ValueError('dataclass_scalar_budget')
            return [name, value.hex()]
        container = cls in (dict, list, tuple) or _ps_dc.is_dataclass(value) and not isinstance(value, type)
        if not container:
            # Opaque objects retain their type witness only. Never evaluate
            # their repr, equality or type annotations to invent value proof.
            return ['opaque_type_only', name]
        if id(value) in active:
            raise ValueError('dataclass_cyclic_state')
        active.add(id(value))
        try:
            if cls is dict:
                return [name, [[shape(k, depth+1), shape(v, depth+1)] for k, v in value.items()]]
            if cls in (tuple, list):
                return [name, [shape(v, depth+1) for v in value]]
            return [name, [[f.name, shape(getattr(value, f.name), depth+1)] for f in _ps_dc.fields(value)]]
        finally:
            active.remove(id(value))
    encoded = _ps_json.dumps(shape(value), ensure_ascii=True, separators=(',', ':')).encode()
    if len(encoded) > 32768:
        raise ValueError('dataclass_encoded_budget')
    return _ps_hashlib.sha256(encoded).hexdigest()

def _ps_dc_sequence_field(annotation):
    if isinstance(annotation, str):
        # Recognize declared spellings, never eval postponed annotations.
        return bool(_ps_dc_re.match(r'^(?:(?:typing|collections\.abc)\.)?Sequence\s*\[', annotation.strip()))
    return _ps_dc_typing.get_origin(annotation) is _ps_dc_sequence

def _ps_dc_check(replica, data, args, kwargs, dumps, loads, expected):
    failures = []
    if _ps_dc_fingerprint(replica) != expected:
        failures.append({'variant': 'observed_original', 'reason': 'container_or_plain_value_changed'})
    eligible = [f for f in _ps_dc.fields(replica)
                if _ps_dc_sequence_field(f.type) and type(getattr(replica, f.name)) is list]
    checked = 1
    for field in eligible[:4]:
        variant = loads(data)
        object.__setattr__(variant, field.name, tuple(getattr(variant, field.name)))
        before = _ps_dc_fingerprint(variant)
        try:
            restored = loads(dumps(variant, *args, **kwargs))
            preserved = _ps_dc_fingerprint(restored) == before
        except Exception:
            preserved = False
        checked += 1
        if not preserved:
            failures.append({'variant': 'sequence_as_tuple', 'field': field.name,
                             'reason': 'container_or_plain_value_changed'})
    return {'status': 'failed' if failures else 'passed',
            'container_state_retained': not failures, 'variants_checked': checked,
            'variants_omitted': max(0, len(eligible)-4), 'variant_failures': failures[:4],
            'scope': 'Observed dataclass field container types and plain scalar values; '
                'up to four declared Sequence list fields also roundtrip as tuples. '
                'Opaque values checked for type only; alias identity, opaque values and deepcopy-specific hooks unverified.'}
'''
