"""Portable HTML galleries shared by the mode-choice analysis stages."""
from html import escape
from pathlib import Path
from urllib.parse import quote


def implementation_token(*paths):
    from hashlib import sha256
    return sha256(b''.join(Path(path).read_bytes() for path in paths)).hexdigest()


def configure_output(context):
    context.config('output_path')
    context.config('output_id')
    context.config('analysis.mode_choice.output_path', '')


def destination(context, section=''):
    configured = context.config('analysis.mode_choice.output_path')
    root = (Path(configured).expanduser() if configured else
            Path(context.config('output_path')) / str(context.config('output_id')) / 'analysis/mode_choice')
    return root / section


def write_index(directory, title, notes, figures=(), links=(), table=()):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    items = ''.join(f'<li>{escape(note)}</li>' for note in notes)
    gallery = ''.join(f'<figure><a href="{quote(str(name))}"><img loading="lazy" src="{quote(str(name))}" '
                      f'alt="{escape(Path(name).stem)}"></a></figure>' for name in figures)
    navigation = ' · '.join(f'<a href="{quote(str(path))}">{escape(label)}</a>' for label, path in links)
    summary = ''
    if table:
        headers = ''.join(f'<th>{escape(str(key))}</th>' for key in table[0])
        rows = ''.join('<tr>' + ''.join(f'<td>{escape(str(value))}</td>' for value in row.values()) + '</tr>' for row in table)
        summary = f'<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>'
    path = directory / 'index.html'
    path.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
                    f'content="width=device-width,initial-scale=1"><title>{escape(title)}</title>'
                    '<style>body{font:16px/1.55 system-ui;max-width:1250px;margin:32px auto;padding:0 20px;'
                    'color:#20323d}img{max-width:100%}figure{margin:25px 0}a{color:#006c83}'
                    'table{border-collapse:collapse}td,th{padding:8px 16px;border-bottom:1px solid #ddd;text-align:right}'
                    'td:first-child,th:first-child{text-align:left}</style>'
                    f'<h1>{escape(title)}</h1><p>{navigation}</p>{summary}<ul>{items}</ul>{gallery}</html>', encoding='utf-8')
    return str(path)
