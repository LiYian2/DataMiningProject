"""Build the editable course draft using the supplied course DOCX styles.

Only the document body, its relationships and content types are replaced.
All other original package parts remain byte-identical to the template.
Run with python-docx installed; the authoring run uses the bundled runtime.
"""
from argparse import ArgumentParser
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

TEMPLATE_SHA = 'e9bbc608969d0c0e405491af1383cbf430a779de6b8494d25f41699e9105d8c8'
MEMBERS = [('Boyi Zhang', '50013590'), ('Enji Xiong', '50012443'),
           ('Weifeng Chen', '50013332'), ('Weiran Chen', '50026341')]


def inline(paragraph, text):
    # All reference URLs are also written out in the bibliography.
    text = re.sub(r'\[([^]]+)\]\(([^)]+)\)', r'\1 (\2)', text)
    for i, token in enumerate(re.split(r'(\*\*.*?\*\*|`[^`]+`)', text)):
        if not token:
            continue
        run = paragraph.add_run(token[2:-2] if token.startswith('**') else
                                token[1:-1] if token.startswith('`') else token)
        if token.startswith('**'):
            run.bold = True
        if token.startswith('`'):
            run.italic = True
        run.font.color.rgb = RGBColor(0, 0, 0)


def table(doc, rows):
    grid = doc.add_table(rows=0, cols=len(rows[0]))
    grid.autofit = False
    # Short numeric comparison tables are the only tabular body components.
    widths = [2.0] + [(6.27 - 2.0) / (len(rows[0]) - 1)] * (len(rows[0]) - 1)
    for column, width in zip(grid.columns, widths):
        column.width = Inches(width)
    for n, row in enumerate(rows):
        cells = grid.add_row().cells
        for cell, text, width in zip(cells, row, widths):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.line_spacing = 1.05
            inline(p, text)
            for run in p.runs:
                run.font.size = Pt(10)
                run.bold = n == 0
            props = cell._tc.get_or_add_tcPr()
            borders = OxmlElement('w:tcBorders')
            for edge in ('top', 'left', 'bottom', 'right'):
                line = OxmlElement('w:' + edge)
                for key, val in [('val', 'single'), ('sz', '4'), ('color', 'D9D9D9')]:
                    line.set(qn('w:' + key), val)
                borders.append(line)
            props.append(borders)
            margins = OxmlElement('w:tcMar')
            for side in ('top', 'left', 'bottom', 'right'):
                child = OxmlElement('w:' + side)
                child.set(qn('w:w'), '80'); child.set(qn('w:type'), 'dxa')
                margins.append(child)
            props.append(margins)
            if n == 0:
                shade = OxmlElement('w:shd'); shade.set(qn('w:fill'), 'E9EEF4')
                props.append(shade)
        if n == 0:
            grid.rows[n]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def main():
    parser = ArgumentParser()
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert hashlib.sha256(args.template.read_bytes()).hexdigest() == TEMPLATE_SHA
    doc = Document(args.template)
    members = deepcopy(doc.tables[0]._tbl)
    section = deepcopy(doc._element.body.sectPr)
    for node in list(doc._element.body):
        doc._element.body.remove(node)
    doc._element.body.append(section)
    lines = args.source.read_text().splitlines()
    i = 0; figure_count = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1; continue
        if line == '<!-- pagebreak -->':
            doc.add_page_break(); i += 1; continue
        if line == '<!-- members -->':
            doc._element.body.insert(len(doc._element.body) - 1, members)
            for cell, (name, student) in zip(doc.tables[-1]._cells, MEMBERS):
                paragraph = cell.paragraphs[0]
                paragraph.clear()
                paragraph.add_run(name).bold = True
                paragraph.add_run().add_break()
                paragraph.add_run(student)
            i += 1; continue
        if line.startswith('# '):
            p = doc.add_paragraph(style='Title'); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            inline(p, line[2:]); i += 1; continue
        if line.startswith('## '):
            p = doc.add_paragraph(style='Heading 1'); inline(p, line[3:]); i += 1; continue
        if line.startswith('### '):
            p = doc.add_paragraph(style='Heading 2'); inline(p, line[4:]); i += 1; continue
        match = re.fullmatch(r'!\[([^]]+)\]\(([^)]+)\)', line)
        if match:
            caption, rel = match.groups(); image = args.source.parent / rel
            assert image.exists(), image
            p = doc.add_paragraph(); p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_after = Pt(2)
            picture = p.add_run().add_picture(str(image), width=Inches(6.27))
            picture._inline.docPr.set('descr', caption)
            p = doc.add_paragraph(style='Caption'); inline(p, caption)
            figure_count += 1; i += 1; continue
        if line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                row = [v.strip() for v in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', v) for v in row): rows.append(row)
                i += 1
            table(doc, rows); continue
        paragraph = [line]; i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(('#', '|', '![', '<!--')):
            paragraph.append(lines[i].strip()); i += 1
        p = doc.add_paragraph(); inline(p, ' '.join(paragraph))
    temporary = BytesIO(); doc.save(temporary)
    editable = {'word/document.xml', 'word/_rels/document.xml.rels', '[Content_Types].xml'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.template) as original, ZipFile(temporary) as generated:
        with ZipFile(args.out, 'w', ZIP_DEFLATED) as final:
            for name in original.namelist():
                final.writestr(name, generated.read(name) if name in editable else original.read(name))
            for name in generated.namelist():
                if name not in original.namelist():
                    assert name.startswith('word/media/'), name
                    final.writestr(name, generated.read(name))
    with ZipFile(args.template) as original, ZipFile(args.out) as final:
        preserved = [n for n in original.namelist() if n not in editable]
        assert all(original.read(n) == final.read(n) for n in preserved)
    assert hashlib.sha256(args.template.read_bytes()).hexdigest() == TEMPLATE_SHA
    receipt = dict(template_sha256=TEMPLATE_SHA, source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                   output_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
                   preserved_parts=preserved, figures=figure_count,
                   template_unmodified=True, requires_render_review=True)
    args.out.with_suffix('.build.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(dict(figures=figure_count, preserved_parts=len(preserved), output=str(args.out))))


if __name__ == '__main__':
    main()
