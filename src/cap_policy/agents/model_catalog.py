"""Project-local model capabilities; provider-specific effort strings are data."""
from __future__ import annotations

import json
import re
from pathlib import Path


def valid_effort(value):
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_+\-]{1,60}', value) is not None


def read_catalog(config_path, document):
    """Return normalized Codex-style entries, or None for a legacy profile."""
    try:
        settings = document.get('models', {})
        if not isinstance(settings, dict):
            raise TypeError
        filename = settings.get('catalog_file')
        if filename is not None and (not isinstance(filename, str) or not filename):
            raise TypeError
        relative = Path(filename or 'models.json')
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError
        folder = Path(config_path).parent.resolve()
        path = folder / relative
        if not path.resolve().is_relative_to(folder):
            raise ValueError
        if filename is None and not path.exists():
            return None
        value = json.loads(path.read_text())
        if (not isinstance(value, dict) or type(value.get('schema_version', 1)) is not int
                or value.get('schema_version', 1) != 1):
            raise ValueError
        entries = value['models']
        if not isinstance(entries, list) or not entries:
            raise ValueError
        models = {}
        for entry in entries:
            slug = entry['slug']
            if (not isinstance(slug, str) or not slug or slug != slug.strip()
                    or len(slug) > 200 or any(ord(c) < 32 for c in slug) or slug in models):
                raise ValueError
            levels = entry['supported_reasoning_levels']
            if not isinstance(levels, list):
                raise TypeError
            normalized = []
            for level in levels:
                effort = level['effort']
                description = level.get('description', effort)
                if (not valid_effort(effort) or not isinstance(description, str)
                        or any(item['effort'] == effort for item in normalized)):
                    raise ValueError
                display_name = level.get('display_name')
                if display_name is not None and (
                        not isinstance(display_name, str) or not display_name.strip()):
                    raise ValueError
                mapped = level.get('mapped_effort')
                if mapped is not None and not valid_effort(mapped):
                    raise ValueError
                normalized.append({'effort': effort, 'description': description,
                                   **({'display_name': display_name} if display_name is not None else {}),
                                   **({'mapped_effort': mapped} if mapped is not None else {})})
            if any(level.get('mapped_effort', level['effort']) not in
                   [item['effort'] for item in normalized] for level in normalized):
                raise ValueError
            default = entry.get('default_reasoning_level')
            if default is not None and default not in [item['effort'] for item in normalized]:
                raise ValueError
            adapter = entry.get('reasoning_adapter')
            if adapter not in {None, 'responses', 'chat', 'deepseek_chat'}:
                raise ValueError
            display = entry.get('display_name', slug)
            if not isinstance(display, str):
                raise TypeError
            models[slug] = {'slug': slug, 'display_name': display,
                            'default_reasoning_level': default,
                            'supported_reasoning_levels': normalized,
                            'reasoning_adapter': adapter}
            for field in ('description', 'alias_of'):
                if field in entry:
                    if not isinstance(entry[field], str) or not entry[field]:
                        raise ValueError
                    models[slug][field] = entry[field]
            if 'status' in entry:
                if entry['status'] not in {'active', 'compatibility_alias'}:
                    raise ValueError
                models[slug]['status'] = entry['status']
            for field, allowed in (('input_modalities', {'text', 'image'}),
                                   ('output_modalities', {'text'})):
                if field in entry:
                    modalities = entry[field]
                    if (not isinstance(modalities, list) or not modalities
                            or any(not isinstance(item, str) or item not in allowed for item in modalities)
                            or len(set(modalities)) != len(modalities)):
                        raise ValueError
                    models[slug][field] = modalities
            for field in ('context_window', 'max_output_tokens'):
                if field in entry:
                    if type(entry[field]) is not int or entry[field] <= 0:
                        raise ValueError
                    models[slug][field] = entry[field]
        for entry in models.values():
            alias = entry.get('alias_of')
            if alias is not None and (alias not in models or alias == entry['slug']
                                      or models[alias].get('alias_of')):
                raise ValueError
        return models
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError('无法读取模型目录 models.json，请检查模型和推理强度定义。') from exc


def effort_values(model):
    return [level['effort'] for level in model['supported_reasoning_levels']]


def output_token_limit(entry=None):
    """Return the model service's documented capacity, without a project fallback cap."""
    return entry.get('max_output_tokens') if entry else None
