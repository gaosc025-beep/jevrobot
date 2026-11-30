"""Resolve subtask names against static LIBERO appearance notes, without scene access."""
from __future__ import annotations

import json
import logging
import re
import unicodedata

from cap_policy import PACKAGE_ROOT, PROJECT_ROOT

ANNOTATIONS_PATH = PROJECT_ROOT / 'docs/libero_object_library/annotations.json'
BUNDLED_ANNOTATIONS_PATH = PACKAGE_ROOT / 'assets/libero_object_appearances.json'
_LOG = logging.getLogger(__name__)
# Expand these generic Chinese names to the same candidate families as English.
_GENERIC_NAMES = {
    '碗': 'bowl', '杯': 'mug', '杯子': 'mug', '书': 'book',
    '柜': 'cabinet', '柜子': 'cabinet', '瓶子': 'bottle', '盒子': 'box', '罐头': 'can',
}
_REFERENCE_FIELDS = (
    'appearance_en', 'review_status',
)


def _normalize(text: str) -> str:
    text = unicodedata.normalize('NFKC', text).casefold()
    return re.sub(r'\s+', ' ', re.sub(r'[_\-\u2010-\u2015]+', ' ', text)).strip()


def _load_library() -> dict | None:
    for path in (ANNOTATIONS_PATH, BUNDLED_ANNOTATIONS_PATH):
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            continue
        except OSError as exc:
            _LOG.warning('Cannot read object appearance library %s: %s', path, exc)
            continue
        try:
            records = json.loads(raw)
            if not isinstance(records, dict):
                raise TypeError('expected an object keyed by category name')
        except (ValueError, TypeError, UnicodeError) as exc:
            _LOG.warning('Cannot parse object appearance library %s: %s', path, exc)
            continue
        return records
    return None


def _name_pattern(name: str) -> re.Pattern:
    """Match complete English names, optional noun plurals, and Chinese aliases."""
    pattern = re.escape(name)
    if name == 'can':
        # Avoid treating the modal verb in "you can move" as a food can.
        pattern = r'(?:(?<=the )can|(?<=a )can|(?<=this )can|(?<=that )can|cans)'
    elif re.fullmatch(r'[a-z0-9 ]+', name):
        stem, _, noun = name.rpartition(' ')
        prefix = re.escape(stem + ' ') if stem else ''
        if noun == 'shelf':
            pattern = prefix + r'shel(?:f|ves)'
        elif noun.endswith(('s', 'x', 'z', 'ch', 'sh')):
            pattern += r'(?:es)?' if not noun.endswith('s') else ''
        elif noun.endswith('y') and len(noun) > 1 and noun[-2] not in 'aeiou':
            pattern = prefix + re.escape(noun[:-1]) + r'(?:y|ies)'
        else:
            pattern += 's?'
    # ASCII boundaries also allow Chinese text immediately around an English name.
    return re.compile(r'(?<![a-z0-9])' + pattern + r'(?![a-z0-9])')


def appearance_dataset(environment: dict | None) -> str | None:
    """Derive the library scope from bound environment metadata, never task prose."""
    return 'libero' if isinstance(environment, dict) and environment.get('adapter') == 'libero' else None


def object_appearance_context(task: str, *, dataset: str | None = None) -> dict:
    """Return only references named by this subtask; never infer scene identities.

    Longer names suppress contained generic matches ("black bowl" over "bowl").
    A bare generic name keeps all applicable catalog candidates. No caller-supplied
    positions, detections, full plan, or evaluation metadata enters this lookup.
    Only an explicitly bound LIBERO dataset may use this library; other or
    missing datasets return an empty list without reading the annotations.
    """
    if dataset != 'libero':
        return {'objects': []}
    records = _load_library()
    if records is None:
        return {'objects': []}
    aliases: dict[str, set[str]] = {}
    references = {}
    heads: dict[str, set[str]] = {}
    for object_id, record in records.items():
        if (not isinstance(object_id, str) or not isinstance(record, dict)
                or not isinstance(record.get('appearance_en'), str)
                or not record['appearance_en'].strip()):
            continue
        references[object_id] = {
            'object_id': object_id,
            **{field: record[field] for field in _REFERENCE_FIELDS
               if isinstance(record.get(field), str) and record[field].strip()},
        }
        names = [object_id, record.get('name_zh', '')]
        if isinstance(record.get('aliases'), list):
            names.extend(record['aliases'])
        for name in names:
            if not isinstance(name, str) or not name.strip():
                continue
            normalized = _normalize(name)
            aliases.setdefault(normalized, set()).add(object_id)
            if re.fullmatch(r'[a-z0-9 ]+', normalized):
                head = normalized.rsplit(' ', 1)[-1]
                if len(head) >= 3:
                    heads.setdefault(head, set()).add(object_id)
    families = {head: ids for head, ids in heads.items() if len(ids) > 1}
    for name, ids in families.items():
        aliases.setdefault(name, set()).update(ids)
    for name, head in _GENERIC_NAMES.items():
        if head in families:
            aliases.setdefault(name, set()).update(families[head])

    text = _normalize(task)
    matches = []
    for name, ids in aliases.items():
        for match in _name_pattern(name).finditer(text):
            matches.append((match.start(), match.end(), name, ids))
    # Distinct aliases can have the same normalized spelling or plural match.
    specific = [item for item in matches if not any(
        other[0] <= item[0] and item[1] <= other[1]
        and other[1] - other[0] > item[1] - item[0]
        for other in matches
    )]
    objects, seen_objects = [], set()
    for _, _, _, ids in sorted(specific, key=lambda item: (item[0], item[2])):
        for object_id in sorted(ids):
            if object_id not in seen_objects:
                seen_objects.add(object_id)
                objects.append(references[object_id])
    return {'objects': objects}
