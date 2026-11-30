"""Render the bilingual project page from the READMEs (requires markdown-it-py)."""

from pathlib import Path

from markdown_it import MarkdownIt

root = Path(__file__).resolve().parents[1]
readme = root / 'README.md'
static = root / 'src/jev_robot/static'
english = readme.read_text()
title, en = english.split('\n', 1)
_, zh = (root / 'README.zh-CN.md').read_text().split('\n', 1)
md = MarkdownIt('commonmark', {'html': True}).enable('table')
def render(text):
    # The project page provides its own language controls above both articles.
    selector, text = text.lstrip().split('\n', 1)
    assert '<kbd>' in selector and 'href="README' in selector
    return md.render(text.replace('src/jev_robot/static/project-media/', 'project-media/'))

template = (root / 'scripts/project-page.template.html').read_text()
(static / 'project.html').write_text(template.replace('<!--title-->', title).replace('<!--english-->', render(en)).replace('<!--chinese-->', render(zh)))
