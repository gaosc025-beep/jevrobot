"""Refresh the GitHub inline translation and frontend (requires markdown-it-py)."""

import re
from pathlib import Path

from markdown_it import MarkdownIt

root = Path(__file__).resolve().parents[1]
readme = root / 'README.md'
static = root / 'src/jev_robot/static'
english = readme.read_text()
title, en = english.split('\n', 1)
_, zh = (root / 'README.zh-CN.md').read_text().split('\n', 1)
pattern = r'<!-- inline-zh -->.*?<!-- /inline-zh -->'
inline = '<!-- inline-zh -->\n<details>\n<summary><strong>简体中文</strong></summary>\n\n' + zh.strip() + '\n\n</details>\n<!-- /inline-zh -->'
assert len(re.findall(pattern, en, re.S)) == 1
readme.write_text(re.sub(pattern, lambda _: inline, english, flags=re.S))
en = re.sub(pattern, '', en, flags=re.S)
md = MarkdownIt('commonmark', {'html': True}).enable('table')
def render(text):
    return md.render(text.replace('src/jev_robot/static/project-media/', 'project-media/'))

template = (root / 'scripts/project-page.template.html').read_text()
(static / 'project.html').write_text(template.replace('<!--title-->', title).replace('<!--english-->', render(en)).replace('<!--chinese-->', render(zh)))
