"""A single formatted transcript per agent job, divided into inputs and outputs."""
from __future__ import annotations

import ast
import asyncio
import hashlib
import json
from pathlib import Path
from pprint import pformat

from cap_policy.agents.agent_client import AgentError, ModelResponseError, RelayClient

BAR = '=' * 78


def _container_end(text, start):
    """Find a literal boundary, respecting quoted brackets; never execute its contents."""
    stack, quote, index = [], None, start
    pairs = {'}': '{', ']': '['}
    while index < len(text):
        char = text[index]
        if quote:
            if char == '\\':
                index += 2
                continue
            if text.startswith(quote, index):
                index += len(quote)
                quote = None
                continue
        elif char in ('"', "'"):
            quote = char * 3 if text.startswith(char * 3, index) else char
            index += len(quote)
            continue
        elif char in '{[':
            stack.append(char)
            if len(stack) > 100:
                return None
        elif char in '}]':
            if not stack or stack.pop() != pairs[char]:
                return None
            if not stack:
                return index + 1
        elif char == '#':
            newline = text.find('\n', index)
            if newline < 0:
                return None
            index = newline
        index += 1
    return None


def json_view(text):
    """Render every JSON/Python dict literal in context, preserving surrounding prose.

    Index expressions such as context["task"] are not standalone data. Successful
    outer containers include their nested data; subsequent containers are rendered
    too. Invalid fragments stay unchanged, and Python parsing uses literal_eval only.
    """
    parts, cursor, index, found = [], 0, 0, False
    while index < len(text):
        char = text[index]
        if char not in '{[':
            index += 1
            continue
        if char == '[' and index and (text[index - 1].isalnum() or text[index - 1] in '_])'):
            index += 1
            continue
        end = _container_end(text, index)
        if end is None:
            index += 1
            continue
        literal = text[index:end]
        try:
            value = json.loads(literal)
        except (ValueError, RecursionError):
            try:
                value = ast.literal_eval(literal)
            except (ValueError, SyntaxError, TypeError, RecursionError):
                index += 1
                continue
        if not isinstance(value, (dict, list)):
            index += 1
            continue
        try:
            pretty = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
        except (ValueError, TypeError):
            pretty = pformat(value, width=88, sort_dicts=False)
        parts.extend((text[cursor:index], pretty))
        cursor = index = end
        found = True
    if not found:
        return None
    parts.append(text[cursor:])
    return ''.join(parts)


class ModelIO:
    def __init__(self, directory, secrets=()):
        self.path = Path(directory) / 'model-io.txt'
        self.secrets = tuple(value for value in secrets if value)
        self.number = 0
        self.pending = False
        self.last_output = None
        self.timeouts = []

    def _append(self, text):
        if any(secret in text for secret in self.secrets):
            raise AgentError('Model record contained credential material and was not saved.')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('ab') as stream:
            offset = stream.tell()
            stream.write(text.encode('utf-8'))
        return offset

    def input(self, stage, system, user, images):
        self.number += 1
        text = (f'\n{BAR}\n[输入 {self.number}]\n{BAR}\n'
                f'[SYSTEM]\n{json_view(system) or system}\n'
                f'[USER]\n{json_view(user) or user}\n'
                '[IMAGES]\n' + json.dumps(images, ensure_ascii=False, indent=2) + '\n')
        self._append(text)
        self.pending = True
        self.last_output = None

    def output(self, raw):
        if not isinstance(raw, str):
            raise AgentError('Model response is not text.')
        readable = json_view(raw) or raw
        prefix = f'\n{BAR}\n[输出 {self.number}]\n{BAR}\n'
        start = self._append(prefix + readable + '\n') + len(prefix.encode('utf-8'))
        payload = readable.encode('utf-8')
        self.last_output = {'artifact_ref': 'model-io.txt', 'call_number': self.number,
                            'byte_offset': start, 'byte_length': len(payload),
                            'sha256': hashlib.sha256(payload).hexdigest()}
        self.pending = False
        return self.last_output

    def interrupted(self, reason):
        if self.pending:
            self._append(f'\n{BAR}\n[输出 {self.number}]\n{BAR}\n{reason}\n')
            self.pending = False

    def timeout(self, event):
        self.timeouts.append(dict(event))

    def request(self, event):
        """Audit actual HTTP requests separately from logical model calls."""
        payload = {'call_number': self.number, **event}
        text = json.dumps(payload, ensure_ascii=False) + '\n'
        if any(secret in text for secret in self.secrets):
            raise AgentError('Model request record contained credential material and was not saved.')
        with (self.path.parent / 'model-requests.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(text)

    def searches(self, records):
        payload = json.dumps(records, ensure_ascii=False, indent=2) + '\n'
        if any(secret in payload for secret in self.secrets):
            raise AgentError('Search record contained credential material and was not saved.')
        (self.path.parent / f'web-search-{self.number}.json').write_text(payload)


class RecordingClient:
    """Record the projected call as a single readable transcript."""
    def __init__(self, client, log, stage):
        self.client, self.log, self.stage = client, log, stage

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def generate(self, system, user, images, *, output_schema=None):
        config = getattr(self.client, 'config', None)
        images = images if getattr(config, 'supports_images', True) else []
        refs = []
        for index, data in enumerate(images):
            name = f'input-{index}.jpg' if self.log.number == 0 else f'input-{self.log.number + 1}-{index}.jpg'
            (self.log.path.parent / name).write_bytes(data)
            refs.append({'image_index': index, 'artifact_ref': name,
                         'sha256': hashlib.sha256(data).hexdigest()})
        self.log.input(self.stage, system, user, refs)
        try:
            options = {'on_timeout': self.log.timeout, 'on_request': self.log.request} if isinstance(self.client, RelayClient) else {}
            if output_schema is not None:
                options['output_schema'] = output_schema
            response = await self.client.generate(system, user, images, **options)
            if response.get('web_searches'):
                self.log.searches(response['web_searches'])
            self.log.output(response['text'])
            return response
        except asyncio.CancelledError:
            self.log.interrupted('调用已取消，未收到完整回复。')
            raise
        except ModelResponseError as exc:
            self.log.interrupted(json.dumps({'error': str(exc), 'response': exc.diagnostics},
                                            ensure_ascii=False, indent=2))
            raise
        except Exception:
            self.log.interrupted('调用失败，未保存完整回复；错误详情见 summary.json。')
            raise
