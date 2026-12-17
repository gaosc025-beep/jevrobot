"""Render the workbench's bilingual project page from the two GitHub READMEs."""

import re
from pathlib import Path

from markdown_it import MarkdownIt

repo = 'https://github.com/gaosc025-beep/jevrobot/blob/main/'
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
    tokens = md.parse(text.replace('src/jev_robot/static/project-media/', 'project-media/'))
    for index, token in enumerate(tokens):
        if token.type == 'heading_open' and token.tag == 'h2':
            title = tokens[index + 1].content.lower()
            token.attrSet('id', re.sub(r'[^\w -]', '', title).replace(' ', '-'))
        for child in token.children or []:
            if child.type != 'link_open':
                continue
            href = child.attrGet('href')
            if href.startswith(('docs/', 'config/')):
                child.attrSet('href', repo + href)
            elif href == 'http://127.0.0.1:8096/':
                child.attrSet('href', '/')
    return md.renderer.render(tokens, md.options, {})


template = (root / 'scripts/project-page.template.html').read_text()
page = (template.replace('<!--title-->', title)
        .replace('<!--english-->', render(en))
        .replace('<!--chinese-->', render(zh)))
(static / 'project.html').write_text(page)
