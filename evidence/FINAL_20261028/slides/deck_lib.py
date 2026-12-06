"""Small layout toolkit for the academic deck (python-pptx)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

# --------------------------------------------------------------------------
# palette / type
# --------------------------------------------------------------------------
INK = RGBColor(0x16, 0x23, 0x3A)
MUTED = RGBColor(0x5B, 0x66, 0x75)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
TEAL_DARK = RGBColor(0x0B, 0x5C, 0x55)
TEAL_TINT = RGBColor(0xE8, 0xF1, 0xEF)
AMBER = RGBColor(0xB4, 0x53, 0x09)
PANEL = RGBColor(0xF4, 0xF6, 0xF8)
PANEL_2 = RGBColor(0xEC, 0xEF, 0xF2)
RULE = RGBColor(0xD8, 0xDD, 0xE3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0xA7, 0xB0, 0xBA)

EA = "Microsoft YaHei"
LATIN = "Arial"
MATH = "Cambria Math"

SW, SH = 13.333, 7.5
ML, MR = 0.78, 0.78
CW = SW - ML - MR

ALIGN = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT,
         "j": PP_ALIGN.JUSTIFY}


# --------------------------------------------------------------------------
# low level text
# --------------------------------------------------------------------------
def _style_run(run, size: float, color: RGBColor = INK, bold: bool = False,
               italic: bool = False, font: str = LATIN,
               spacing: float | None = None):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = font
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
    ea.set("typeface", EA)
    if spacing is not None:
        rPr.set("spc", str(int(spacing * 100)))


def _bullet(p, color: RGBColor = TEAL, char: str = "•", indent: float = 0.22,
            size_pct: int = 78):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(-int(Inches(indent))))
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    srgb = etree.SubElement(buClr, qn("a:srgbClr"))
    srgb.set("val", str(color))
    buSz = etree.SubElement(pPr, qn("a:buSzPct"))
    buSz.set("val", str(size_pct * 1000))
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", "Arial")
    buChar = etree.SubElement(pPr, qn("a:buChar"))
    buChar.set("char", char)


def textbox(slide, x, y, w, h, paras: Sequence[dict],
            anchor: str = "t", margins=(0, 0, 0, 0), name: str | None = None):
    """paras: list of dicts with keys runs / size / color / bold / italic /
    font / align / space_before / space_after / line / bullet / bullet_color.
    runs: list of (text, overrides-dict)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE,
                          "b": MSO_ANCHOR.BOTTOM}[anchor]
    l, t, r, b = margins
    tf.margin_left = Inches(l)
    tf.margin_right = Inches(r)
    tf.margin_top = Inches(t)
    tf.margin_bottom = Inches(b)
    for i, spec in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = ALIGN[spec.get("align", "l")]
        if spec.get("space_before") is not None:
            p.space_before = Pt(spec["space_before"])
        if spec.get("space_after") is not None:
            p.space_after = Pt(spec["space_after"])
        p.line_spacing = spec.get("line", 1.0)
        if spec.get("bullet"):
            _bullet(p, spec.get("bullet_color", TEAL),
                    spec.get("bullet_char", "•"))
        size = spec.get("size", 14)
        color = spec.get("color", INK)
        bold = spec.get("bold", False)
        italic = spec.get("italic", False)
        font = spec.get("font", LATIN)
        runs = spec.get("runs")
        if runs is None:
            runs = [(spec.get("text", ""), {"spacing": spec.get("spacing")})]
        for text, over in runs:
            run = p.add_run()
            run.text = text
            _style_run(run,
                       over.get("size", size),
                       over.get("color", color),
                       over.get("bold", bold),
                       over.get("italic", italic),
                       over.get("font", font),
                       over.get("spacing"))
    return tb


def para(text: str, size: float, color: RGBColor = INK, bold: bool = False,
         italic: bool = False, font: str = LATIN, align: str = "l",
         space_before: float | None = None, space_after: float | None = None,
         line: float = 1.0, bullet: bool = False,
         bullet_color: RGBColor = TEAL, spacing: float | None = None) -> dict:
    return dict(text=text, size=size, color=color, bold=bold, italic=italic,
                font=font, align=align, space_before=space_before,
                space_after=space_after, line=line, bullet=bullet,
                bullet_color=bullet_color, spacing=spacing)


def rich(runs: Iterable[tuple[str, dict]], size: float = 14,
         color: RGBColor = INK, align: str = "l", line: float = 1.0,
         space_before: float | None = None,
         space_after: float | None = None, bullet: bool = False) -> dict:
    return dict(runs=list(runs), size=size, color=color, align=align,
                line=line, space_before=space_before, space_after=space_after,
                bullet=bullet)


# --------------------------------------------------------------------------
# shapes
# --------------------------------------------------------------------------
def rect(slide, x, y, w, h, fill: RGBColor = PANEL, line=None,
         radius: float | None = None, shape=MSO_SHAPE.RECTANGLE):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w),
                                 Inches(h))
    shp.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.9)
    if shp.has_text_frame:
        shp.text_frame.text = ""
    return shp


def hline(slide, x, y, w, color: RGBColor = RULE, width: float = 0.75):
    shp = slide.shapes.add_connector(1, Inches(x), Inches(y), Inches(x + w),
                                     Inches(y))
    shp.line.color.rgb = color
    shp.line.width = Pt(width)
    return shp


def vline(slide, x, y, h, color: RGBColor = RULE, width: float = 0.75):
    shp = slide.shapes.add_connector(1, Inches(x), Inches(y), Inches(x),
                                     Inches(y + h))
    shp.line.color.rgb = color
    shp.line.width = Pt(width)
    return shp


def arrow(slide, x, y, w=0.20, h=0.20, color: RGBColor = GREY):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.shadow.inherit = False
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


# --------------------------------------------------------------------------
# page furniture
# --------------------------------------------------------------------------
def header(slide, kicker: str, title: str, title_size: float = 27):
    textbox(slide, ML, 0.40, CW, 0.24,
            [para(kicker, 9.5, TEAL, bold=True, spacing=1.4)])
    textbox(slide, ML, 0.66, CW, 0.70,
            [para(title, title_size, INK, bold=True, line=1.05)])
    rect(slide, ML, 1.44, 1.05, 0.030, fill=TEAL)


def footer(slide, page: int, source: str | None = None):
    hline(slide, ML, 7.03, CW, RULE, 0.6)
    textbox(slide, ML, 7.12, CW - 0.6, 0.20,
            [para(source or "量子特征增强的位姿重打分  ·  2026",
                  8, MUTED)])
    textbox(slide, SW - MR - 0.5, 7.12, 0.5, 0.20,
            [para(f"{page:02d}", 8, MUTED, align="r")])


def source_note(slide, text: str, y: float = 6.62, size: float = 7.8):
    textbox(slide, ML, y, CW, 0.34,
            [para(text, size, MUTED, line=1.15)])


# --------------------------------------------------------------------------
# table
# --------------------------------------------------------------------------
def _border(cell, edges=("b",), color: RGBColor = RULE, width: float = 0.6):
    tcPr = cell._tc.get_or_add_tcPr()
    tags = {"l": "a:lnL", "r": "a:lnR", "t": "a:lnT", "b": "a:lnB"}
    for key in ("l", "r", "t", "b"):
        old = tcPr.find(qn(tags[key]))
        if old is not None:
            tcPr.remove(old)
    for key in ("b", "t", "r", "l"):
        if key not in edges:
            continue
        ln = etree.Element(qn(tags[key]))
        ln.set("w", str(int(width * 12700)))
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        fill = etree.SubElement(ln, qn("a:solidFill"))
        clr = etree.SubElement(fill, qn("a:srgbClr"))
        clr.set("val", str(color))
        tcPr.insert(0, ln)


def _no_style(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    existing = tblPr.find(qn("a:tableStyleId"))
    if existing is None:
        existing = etree.SubElement(tblPr, qn("a:tableStyleId"))
    existing.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    table.first_row = False
    table.horz_banding = False
    table.vert_banding = False


def table(slide, x, y, col_widths: Sequence[float], rows: Sequence[Sequence],
          row_h: float = 0.34, font: float = 9.2, header_font: float = 9.0,
          header: bool = True, align: Sequence[str] | None = None,
          first_col_bold: bool = False, header_color: RGBColor = INK,
          zebra: bool = False, name: str | None = None):
    n_rows, n_cols = len(rows), len(col_widths)
    w = sum(col_widths)
    gf = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y),
                                Inches(w), Inches(row_h * n_rows))
    if name:
        gf.name = name
    tb = gf.table
    _no_style(tb)
    for j, cw in enumerate(col_widths):
        tb.columns[j].width = Inches(cw)
    for i in range(n_rows):
        tb.rows[i].height = Inches(row_h)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = tb.cell(i, j)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if header and i == 0:
                cell.fill.fore_color.rgb = WHITE
            elif zebra and i % 2 == 0:
                cell.fill.fore_color.rgb = PANEL
            else:
                cell.fill.fore_color.rgb = WHITE
            _border(cell, ("b",) if (header and i == 0) else ("b",),
                    INK if (header and i == 0) else RULE,
                    0.9 if (header and i == 0) else 0.4)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = ALIGN[(align[j] if align else ("l" if j == 0 else "c"))]
            p.line_spacing = 0.95
            if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], dict):
                runs = [value]
            elif (isinstance(value, (list, tuple)) and value
                  and isinstance(value[0], tuple)):
                runs = list(value)
            else:
                runs = [(str(value), {})]
            for text, over in runs:
                run = p.add_run()
                run.text = text
                is_header = header and i == 0
                _style_run(run,
                           over.get("size", header_font if is_header else font),
                           over.get("color", header_color if is_header else INK),
                           over.get("bold", is_header or (first_col_bold and j == 0)),
                           over.get("italic", False),
                           over.get("font", LATIN))
    return gf


# --------------------------------------------------------------------------
# fit report
# --------------------------------------------------------------------------
def _font(size_pt, bold=False):
    from PIL import ImageFont
    path = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold
            else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    return ImageFont.truetype(path, max(6, int(round(size_pt * 4))), index=2)


def estimated_height(tf, width_in: float) -> float:
    """Rough height (inches) of wrapped text, ignoring autofit."""
    total = 0.0
    for p in tf.paragraphs:
        text = "".join(r.text for r in p.runs)
        if not text:
            total += 0.08
            continue
        size = max((r.font.size.pt if r.font.size else 12) for r in p.runs)
        bold = any(bool(r.font.bold) for r in p.runs)
        f = _font(size, bold)
        # font measured at 4x to reduce integer rounding; divide back
        limit = width_in * 72 * 4
        lines, cur = 1, 0.0
        for ch in text:
            if ch == "\n":
                lines += 1
                cur = 0.0
                continue
            w = f.getlength(ch)
            if cur + w > limit:
                lines += 1
                cur = w
            else:
                cur += w
        spacing = p.line_spacing if p.line_spacing else 1.0
        total += lines * size * 1.30 * spacing / 72
        if p.space_before:
            total += p.space_before.pt / 72
        if p.space_after:
            total += p.space_after.pt / 72
    return total


def fit_report(prs, verbose=True):
    rows = []
    for idx, slide in enumerate(prs.slides, start=1):
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            tf = shape.text_frame
            if not tf.text.strip():
                continue
            w = Emu(shape.width).inches
            h = Emu(shape.height).inches
            need = estimated_height(tf, max(0.2, w - 0.02))
            if need > h + 0.04:
                rows.append((idx, shape.name, round(need, 2), round(h, 2),
                             tf.text[:36].replace("\n", " ")))
    if verbose:
        if not rows:
            print("FIT: all text boxes fit")
        else:
            print(f"FIT: {len(rows)} possible overflow(s)")
            for r in rows:
                print("  slide %02d  need %.2f / box %.2f  %s  %r" % r)
    return rows
