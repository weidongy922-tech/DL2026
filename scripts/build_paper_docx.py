"""
Generate an academic Word paper (.docx) for DemoCache
with native Microsoft Word OMML equations, academic three-line tables,
an Algorithm 1 pseudocode box, and high-resolution multi-baseline figures.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import List, Optional, Tuple

import latex2mathml.converter
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "figures"
OUT_DOCX = ROOT / "paper" / "Adaptive_Caching_Flow_Matching_Paper.docx"
MML2OMML_XSL = Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL")

NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x2B, 0x4C, 0x7E)
DARK_TEXT = RGBColor(0x1A, 0x1A, 0x1A)
MUTED_TEXT = RGBColor(0x55, 0x55, 0x55)

_XSLT = etree.XSLT(etree.parse(str(MML2OMML_XSL)))


# ---------------------------------------------------------------------------
# Low-level XML helpers (fonts, OMML equations, borders, page numbers)
# ---------------------------------------------------------------------------

def set_run_font(
    run,
    font_name: str = "Times New Roman",
    size_pt: float = 10.5,
    bold: bool = False,
    italic: bool = False,
    color: Optional[RGBColor] = DARK_TEXT,
) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:cs"), font_name)
    rFonts.set(qn("w:eastAsia"), font_name)


def _sanitize_latex_for_omml(latex_str: str) -> str:
    """
    Fix MML2OMML.XSL quirks:
      1. Wrap paired \\|...\\| as \\left\\|...\\right\\| so MML2OMML never drops
         leading variables inside norm expressions.
      2. Render \\sup upright via \\mathrm{sup}.
    """
    s = re.sub(r"(?<!\\left)(?<!\\right)\\\|([^|]+?)\\\|", r"\\left\|\1\\right\|", latex_str)
    s = re.sub(r"\\sup\b", r"\\mathrm{sup}", s)
    return s


def latex_to_omml_element(latex_str: str) -> etree._Element:
    """Convert LaTeX math string to native Word OMML <m:oMath> element."""
    safe_latex = _sanitize_latex_for_omml(latex_str)
    mml_str = latex2mathml.converter.convert(safe_latex)
    mml_root = etree.fromstring(mml_str.encode("utf-8"))
    omml_tree = _XSLT(mml_root)
    return omml_tree.getroot()


def append_rich_text(
    paragraph,
    text: str,
    font_name: str = "Times New Roman",
    size_pt: float = 10.5,
    bold: bool = False,
    italic: bool = False,
    color: Optional[RGBColor] = DARK_TEXT,
) -> None:
    """
    Single-pass rich text parser supporting:
      - **bold** spans (including across $inline math$)
      - *italic* spans (single asterisks not adjacent to another asterisk)
      - $inline math$ rendered as native Word OMML
      - `code` rendered in clean Consolas monospace
    """
    token_re = re.compile(r"(\*\*|\*|\$[^$]+\$|`[^`]+`)")
    tokens = token_re.split(text)
    cur_bold = bold
    cur_italic = italic

    for tok in tokens:
        if not tok:
            continue
        if tok == "**":
            cur_bold = not cur_bold
            continue
        if tok == "*":
            cur_italic = not cur_italic
            continue
        if tok.startswith("$") and tok.endswith("$") and len(tok) >= 2:
            latex = tok[1:-1].strip()
            omml = latex_to_omml_element(latex)
            sz_val = str(int(round(size_pt * 2)))
            for r_el in omml.xpath(".//*[local-name()='r']"):
                w_rpr = r_el.find(qn("w:rPr"))
                if w_rpr is None:
                    w_rpr = etree.Element(qn("w:rPr"))
                    r_el.insert(0, w_rpr)
                w_sz = w_rpr.find(qn("w:sz"))
                if w_sz is None:
                    w_sz = etree.SubElement(w_rpr, qn("w:sz"))
                w_sz.set(qn("w:val"), sz_val)
                w_szcs = w_rpr.find(qn("w:szCs"))
                if w_szcs is None:
                    w_szcs = etree.SubElement(w_rpr, qn("w:szCs"))
                w_szcs.set(qn("w:val"), sz_val)
            paragraph._p.append(omml)
        elif tok.startswith("`") and tok.endswith("`") and len(tok) >= 2:
            r = paragraph.add_run(tok[1:-1])
            set_run_font(r, font_name="Consolas", size_pt=max(size_pt - 0.8, 8.0), bold=cur_bold, italic=False, color=color)
        else:
            r = paragraph.add_run(tok)
            set_run_font(r, font_name, size_pt, bold=cur_bold, italic=cur_italic, color=color)

    assert cur_bold == bold, f"Unmatched '**' bold marker in paragraph: {text[:80]}..."
    assert cur_italic == italic, f"Unmatched '*' italic marker in paragraph: {text[:80]}..."


def add_body_p(
    doc: Document,
    text: str,
    space_after: float = 5.0,
    space_before: float = 0.0,
    size_pt: float = 10.5,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = 1.18
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    append_rich_text(p, text, size_pt=size_pt)
    return p


def add_bullet_p(doc: Document, text: str, space_after: float = 3.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing = 1.16
    pf.left_indent = Cm(0.65)
    pf.first_line_indent = Cm(-0.35)
    pf.tab_stops.add_tab_stop(Cm(0.65))
    pf.space_before = Pt(1.0)
    pf.space_after = Pt(space_after)
    r_bul = p.add_run("•\t")
    set_run_font(r_bul, "Times New Roman", 10.5, bold=True, color=NAVY)
    append_rich_text(p, text, size_pt=10.5)
    return p


def add_h1(doc: Document, title: str):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(12)
    pf.space_after = Pt(5.0)
    pf.keep_with_next = True
    r = p.add_run(title)
    set_run_font(r, font_name="Times New Roman", size_pt=13.0, bold=True, color=NAVY)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="2" w:color="D0D7DE"/></w:pBdr>')
    p._p.get_or_add_pPr().append(pBdr)
    return p


def add_h2(doc: Document, title: str):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(8.5)
    pf.space_after = Pt(3.0)
    pf.keep_with_next = True
    r = p.add_run(title)
    set_run_font(r, font_name="Times New Roman", size_pt=11.0, bold=True, color=SLATE)
    return p


def set_cell_borders(cell, **kwargs) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "bottom", "left", "right"):
        if edge in kwargs:
            val, sz, color = kwargs[edge]
            el = tcBorders.find(qn(f"w:{edge}"))
            if el is None:
                el = OxmlElement(f"w:{edge}")
                tcBorders.append(el)
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=44, bottom=44, left=52, right=52) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def remove_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def add_display_equation(doc: Document, latex_str, eq_num: Optional[str] = None) -> None:
    """Add a centered native OMML display equation (single- or multi-line) with right-aligned (n) number."""
    lines = latex_str if isinstance(latex_str, list) else [latex_str]
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    remove_table_borders(tbl)
    set_table_fixed_width(tbl, [1.4, 13.6, 1.4])
    set_row_cant_split(tbl.rows[0])

    c_pad, c_eq, c_num = tbl.rows[0].cells
    set_cell_width_cm(c_pad, 1.4)
    set_cell_width_cm(c_eq, 13.6)
    set_cell_width_cm(c_num, 1.4)
    c_pad.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c_eq.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c_num.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    set_cell_margins(c_pad, top=24, bottom=24, left=0, right=0)
    set_cell_margins(c_eq, top=24, bottom=24, left=20, right=20)
    set_cell_margins(c_num, top=24, bottom=24, left=0, right=0)

    m_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    for idx, line_latex in enumerate(lines):
        p_eq = c_eq.paragraphs[0] if idx == 0 else c_eq.add_paragraph()
        p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_eq.paragraph_format.space_before = Pt(1.5)
        p_eq.paragraph_format.space_after = Pt(2.0 if idx < len(lines) - 1 else 1.5)
        omml = latex_to_omml_element(line_latex)
        omath_para = etree.Element(f"{{{m_ns}}}oMathPara")
        pr = etree.SubElement(omath_para, f"{{{m_ns}}}oMathParaPr")
        jc = etree.SubElement(pr, f"{{{m_ns}}}jc")
        jc.set(f"{{{m_ns}}}val", "center")
        omath_para.append(omml)
        p_eq._p.append(omath_para)

    p_num = c_num.paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(1.5)
    p_num.paragraph_format.space_after = Pt(1.5)
    if eq_num:
        r = p_num.add_run(f"({eq_num})")
        set_run_font(r, "Times New Roman", 10.5, color=DARK_TEXT)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2.5)
    sp.paragraph_format.line_spacing = 1.0
    r_sp = sp.add_run("")
    r_sp.font.size = Pt(2)


def set_table_fixed_width(table, col_widths_cm: List[float]) -> None:
    """Enforce exact fixed column widths and full table width in Word XML."""
    total_dxa = int(round(sum(col_widths_cm) * 566.929))
    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout", "w:tblCellMar"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)

    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        for child in list(tblGrid):
            tblGrid.remove(child)
        for w_cm in col_widths_cm:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(int(round(w_cm * 566.929))))
            tblGrid.append(gc)


def set_cell_width_cm(cell, width_cm: float) -> None:
    dxa = int(round(width_cm * 566.929))
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW")
        tcPr.insert(0, tcW)
    tcW.set(qn("w:w"), str(dxa))
    tcW.set(qn("w:type"), "dxa")


def add_three_line_table(
    doc: Document,
    caption: str,
    headers: List[str],
    rows: List[List[str]],
    col_widths_cm: List[float],
    highlight_rows: Optional[List[int]] = None,
    group_divider_after: Optional[List[int]] = None,
    left_align_cols: Optional[List[int]] = None,
    font_size: float = 8.4,
    cell_pad_v: int = 26,
    keep_together: bool = True,
) -> None:
    """
    Create a top-conference (CVPR / NeurIPS / ICLR) LaTeX booktabs-style table:
      - Pure black rules: heavy top/bottom (1.25 pt), crisp midrule under header (0.75 pt),
        and thin light rules (0.5 pt) separating logical groups.
      - Pure white header with crisp black bold text (no colored fills).
      - Subtle neutral gray (#F2F2F2) row tint for highlighted rows (equivalent to \\rowcolor{gray!12}).
      - Supports full-width italic group subheader rows passed as single-element lists [label].
      - Exact fixed column layout aligned flush with body text margins (16.40 cm).
    """
    highlight_set = set(highlight_rows or [])
    divider_set = set(group_divider_after or [])
    left_set = set(left_align_cols if left_align_cols is not None else [0])
    n_cols = len(headers)
    total_width_cm = sum(col_widths_cm)
    BLACK = RGBColor(0x00, 0x00, 0x00)
    GROUP_COLOR = RGBColor(0x1F, 0x1F, 0x1F)

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.left_indent = Cm(0.0)
    p_cap.paragraph_format.right_indent = Cm(0.0)
    p_cap.paragraph_format.space_before = Pt(7.0)
    p_cap.paragraph_format.space_after = Pt(3.5)
    p_cap.paragraph_format.line_spacing = 1.14
    p_cap.paragraph_format.keep_with_next = True
    append_rich_text(p_cap, caption, font_name="Times New Roman", size_pt=9.1, bold=False, color=BLACK)

    tbl = doc.add_table(rows=1 + len(rows), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    remove_table_borders(tbl)
    set_table_fixed_width(tbl, col_widths_cm)

    # Header row: pure booktabs (white background, black bold text, heavy toprule + crisp midrule)
    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_width_cm(cell, col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        pad_l = 42 if j == 0 else 28
        pad_r = 42 if j == n_cols - 1 else 28
        set_cell_margins(cell, top=cell_pad_v + 18, bottom=cell_pad_v + 16, left=pad_l, right=pad_r)
        set_cell_borders(
            cell,
            top=("single", 10, "000000"),
            bottom=("single", 6, "000000"),
            left=("none", 0, "auto"),
            right=("none", 0, "auto"),
        )
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_set else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        if keep_together:
            p.paragraph_format.keep_with_next = True
        append_rich_text(p, h_text, font_name="Times New Roman", size_pt=font_size, bold=True, color=BLACK)

    n_rows = len(rows)
    for i, r_data in enumerate(rows):
        row = tbl.rows[i + 1]
        set_row_cant_split(row)
        is_last = i == n_rows - 1
        is_group_row = len(r_data) == 1

        if is_group_row:
            # Merge across all columns for a clean LaTeX \multicolumn{N}{l}{\textit{...}} subheader
            merged = row.cells[0].merge(row.cells[n_cols - 1])
            set_cell_width_cm(merged, total_width_cm)
            merged.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            top_border = ("none", 0, "auto") if i == 0 else ("single", 4, "000000")
            bot_border = ("single", 10, "000000") if is_last else ("none", 0, "auto")
            set_cell_margins(merged, top=44 if i > 0 else 36, bottom=18, left=42, right=42)
            set_cell_borders(
                merged,
                top=top_border,
                bottom=bot_border,
                left=("none", 0, "auto"),
                right=("none", 0, "auto"),
            )
            p = merged.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            if keep_together and not is_last:
                p.paragraph_format.keep_with_next = True
            append_rich_text(
                p,
                r_data[0],
                font_name="Times New Roman",
                size_pt=font_size,
                bold=False,
                italic=True,
                color=GROUP_COLOR,
            )
            continue

        is_hl = i in highlight_set
        has_div = i in divider_set
        next_is_group = (i + 1 < n_rows) and (len(rows[i + 1]) == 1)

        for j, val in enumerate(r_data):
            cell = row.cells[j]
            set_cell_width_cm(cell, col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            pad_l = 42 if j == 0 else 28
            pad_r = 42 if j == n_cols - 1 else 28
            pad_top = cell_pad_v + (6 if i == 0 else 0)
            pad_bot = cell_pad_v + (12 if is_last else (8 if (has_div or next_is_group) else 0))
            set_cell_margins(cell, top=pad_top, bottom=pad_bot, left=pad_l, right=pad_r)
            if is_hl:
                set_cell_shading(cell, "F2F2F2")
            b_bottom = (
                ("single", 10, "000000")
                if is_last
                else (("single", 4, "000000") if has_div else ("none", 0, "auto"))
            )
            set_cell_borders(
                cell,
                top=("none", 0, "auto"),
                bottom=b_bottom,
                left=("none", 0, "auto"),
                right=("none", 0, "auto"),
            )
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_set else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.06
            if keep_together and not is_last:
                p.paragraph_format.keep_with_next = True
            append_rich_text(p, val, font_name="Times New Roman", size_pt=font_size, bold=False, color=BLACK)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5.0)
    sp.paragraph_format.line_spacing = 1.0
    r_sp = sp.add_run("")
    r_sp.font.size = Pt(2)


def add_figure(
    doc: Document,
    img_name: str,
    caption: str,
    width_cm: float = 15.6,
    jpeg_optimize: bool = False,
) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5.0)
    p_img.paragraph_format.space_after = Pt(2.5)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    img_path = FIG_DIR / img_name
    if jpeg_optimize:
        im = Image.open(img_path).convert("RGB")
        if im.width > 2200:
            new_h = int(round(im.height * 2200 / im.width))
            im = im.resize((2200, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=95, subsampling=0)
        buf.seek(0)
        run.add_picture(buf, width=Cm(width_cm))
    else:
        run.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.left_indent = Cm(0.25)
    p_cap.paragraph_format.right_indent = Cm(0.25)
    p_cap.paragraph_format.space_before = Pt(1)
    p_cap.paragraph_format.space_after = Pt(6.0)
    p_cap.paragraph_format.line_spacing = 1.15
    append_rich_text(p_cap, caption, font_name="Times New Roman", size_pt=9.2, color=DARK_TEXT)


def add_algorithm_box(doc: Document) -> None:
    """Create a LaTeX-style Algorithm 1 pseudocode float aligned to full body width."""
    BLACK = RGBColor(0x00, 0x00, 0x00)
    tbl = doc.add_table(rows=2, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    remove_table_borders(tbl)
    set_table_fixed_width(tbl, [16.4])

    c_title = tbl.rows[0].cells[0]
    set_cell_width_cm(c_title, 16.4)
    set_row_cant_split(tbl.rows[0])
    set_cell_margins(c_title, top=55, bottom=50, left=60, right=60)
    set_cell_borders(
        c_title,
        top=("single", 10, "000000"),
        bottom=("single", 6, "000000"),
        left=("none", 0, "auto"),
        right=("none", 0, "auto"),
    )
    p_t = c_title.paragraphs[0]
    p_t.paragraph_format.space_before = Pt(0)
    p_t.paragraph_format.space_after = Pt(0)
    p_t.paragraph_format.keep_with_next = True
    append_rich_text(
        p_t,
        "**Algorithm 1** DemoCache",
        font_name="Times New Roman",
        size_pt=9.6,
        color=BLACK,
    )

    c_body = tbl.rows[1].cells[0]
    set_cell_width_cm(c_body, 16.4)
    set_row_cant_split(tbl.rows[1])
    set_cell_margins(c_body, top=55, bottom=60, left=60, right=60)
    set_cell_borders(
        c_body,
        top=("none", 0, "auto"),
        bottom=("single", 10, "000000"),
        left=("none", 0, "auto"),
        right=("none", 0, "auto"),
    )

    lines: List[Tuple[int, str]] = [
        (0, "**Input:** Pre-trained Flow Matching network $v_\\theta$, initial noise $x_0 \\sim \\mathcal{N}(0, I)$, class label $y$, time grid $0 = t_0 < t_1 < \\dots < t_N = 1$, error tolerance $\\tau > 0$, warmup evaluations $W \\ge 3$, EMA decay $\\beta = 0.5$, cooldown evaluations $C = 1$."),
        (0, "**Output:** Sampled latent $x_{t_N}$."),
        (0, "1: Initialize anchors $(t_a, v_a), (t_b, v_b) \\leftarrow \\varnothing$ and curvature estimate $\\hat{c} \\leftarrow \\varnothing$."),
        (0, "2: **for** evaluation index $k = 0, 1, \\dots, N-1$ (timestep $t_k$, step size $h_k$) **do**"),
        (1, "3: **if** $k < W$ **or** $k \\ge N - C$ **or** $\\hat{c} = \\varnothing$ **then** $\\mathrm{refresh} \\leftarrow \\mathrm{True}$"),
        (1, "4: **else** compute $\\hat{e}_k = \\frac{\\frac{1}{2}\\hat{c}\\,|t_k - t_a|\\cdot|t_k - t_b|}{\\|v_a\\|_2 + 10^{-6}}$ and set $\\mathrm{refresh} \\leftarrow (\\hat{e}_k \\ge \\tau)$"),
        (1, "5: **if** $\\mathrm{refresh}$ **then**"),
        (2, "6: Evaluate velocity $v_k \\leftarrow v_\\theta(x_{t_k}, t_k, y)$ via the neural network"),
        (2, "7: **if** two distinct anchors exist **and** $|t_k - t_a| > 10^{-4}$ **then**"),
        (3, "8: Compute prior linear prediction $P(t_k) = v_a + \\frac{v_a - v_b}{t_a - t_b}(t_k - t_a)$"),
        (3, "9: Compute online curvature observation $c_{\\mathrm{obs}} = \\frac{2\\|v_k - P(t_k)\\|_2}{|t_k - t_a|\\cdot|t_k - t_b|}$"),
        (3, "10: Update $\\hat{c} \\leftarrow c_{\\mathrm{obs}}$ if $\\hat{c} = \\varnothing$, else $\\hat{c} \\leftarrow \\beta \\hat{c} + (1 - \\beta)c_{\\mathrm{obs}}$"),
        (2, "11: **end if**"),
        (2, "12: **if** $|t_k - t_a| > 10^{-4}$ **then** shift $(t_b, v_b) \\leftarrow (t_a, v_a)$; set $(t_a, v_a) \\leftarrow (t_k, v_k)$"),
        (1, "13: **else**  *(skip neural network evaluation)*"),
        (2, "14: Output linear extrapolation $v_k \\leftarrow v_a + \\frac{v_a - v_b}{t_a - t_b}(t_k - t_a)$"),
        (1, "15: **end if**"),
        (1, "16: Advance ODE state using $v_k$ (Euler step $x_{t_{k+1}} = x_{t_k} + h_k v_k$ or Heun predictor–corrector)"),
        (0, "17: **end for**"),
        (0, "18: **return** $x_{t_N}$"),
    ]

    for idx, (lvl, line_txt) in enumerate(lines):
        p = c_body.paragraphs[0] if idx == 0 else c_body.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.left_indent = Cm(0.45 * lvl)
        pf.space_before = Pt(1.0)
        pf.space_after = Pt(1.3)
        pf.line_spacing = 1.13
        append_rich_text(p, line_txt, font_name="Times New Roman", size_pt=9.1, color=DARK_TEXT)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 1.0
    r_sp = sp.add_run("")
    r_sp.font.size = Pt(2)


def add_page_number_to_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r_pg = p.add_run()
    set_run_font(r_pg, "Times New Roman", 9.0, color=MUTED_TEXT)
    r_pg._r.append(fldChar1)
    r_pg._r.append(instrText)
    r_pg._r.append(fldChar2)
    r_pg._r.append(fldChar3)


def setup_header_footer(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.1)
    sec.left_margin = Cm(2.3)
    sec.right_margin = Cm(2.3)
    sec.different_first_page_header_footer = True

    header = sec.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_h = hp.add_run("Adaptive Feature Caching for Efficient Flow Matching Inference")
    set_run_font(r_h, font_name="Times New Roman", size_pt=8.5, italic=True, color=MUTED_TEXT)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="2" w:color="D0D7DE"/></w:pBdr>')
    hp._p.get_or_add_pPr().append(pBdr)

    add_page_number_to_footer(sec)

    fp = sec.first_page_footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_f1 = fp.add_run("1")
    set_run_font(r_f1, "Times New Roman", 9.0, color=MUTED_TEXT)


# ---------------------------------------------------------------------------
# Build full English paper content
# ---------------------------------------------------------------------------

def build_paper() -> None:
    doc = Document()
    setup_header_footer(doc)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)

    # ==================== TITLE BLOCK ====================
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(2)
    p_title.paragraph_format.space_after = Pt(6)
    p_title.paragraph_format.line_spacing = 1.15
    r_t = p_title.add_run("Adaptive Feature Caching for Efficient\nFlow Matching Inference")
    set_run_font(r_t, font_name="Times New Roman", size_pt=15.5, bold=True, color=NAVY)

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_before = Pt(0)
    p_meta.paragraph_format.space_after = Pt(2.5)
    append_rich_text(
        p_meta,
        "[Your Name] (Student ID: [ID])   |   Course Project: Diffusion Models and Flow Matching   |   December 2026",
        font_name="Times New Roman",
        size_pt=9.5,
        color=MUTED_TEXT,
    )

    p_repo = doc.add_paragraph()
    p_repo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_repo.paragraph_format.space_before = Pt(0)
    p_repo.paragraph_format.space_after = Pt(8)
    append_rich_text(
        p_repo,
        "Code & Reproducibility: https://github.com/[your-username]/DemoCache",
        font_name="Times New Roman",
        size_pt=9.2,
        color=SLATE,
    )

    # ==================== ABSTRACT BOX ====================
    abs_tbl = doc.add_table(rows=1, cols=1)
    abs_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    abs_tbl.autofit = False
    remove_table_borders(abs_tbl)
    c_abs = abs_tbl.rows[0].cells[0]
    c_abs.width = Cm(16.2)
    set_cell_shading(c_abs, "F7F9FC")
    set_cell_margins(c_abs, top=90, bottom=90, left=130, right=130)
    set_cell_borders(
        c_abs,
        top=("single", 8, "1B365D"),
        bottom=("single", 8, "1B365D"),
        left=("none", 0, "auto"),
        right=("none", 0, "auto"),
    )

    p_abs = c_abs.paragraphs[0]
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.line_spacing = 1.17
    p_abs.paragraph_format.space_before = Pt(0)
    p_abs.paragraph_format.space_after = Pt(4.5)
    append_rich_text(
        p_abs,
        "**Abstract.** Flow Matching models achieve strong image generation quality, yet their sequential ODE sampling makes inference computationally expensive. Among training-free acceleration methods, feature caching speeds up sampling by skipping selected network computations, but balancing approximation accuracy with adaptive skip decisions remains challenging. We present a lightweight adaptive caching method for Flow Matching inference. At skipped steps, the method estimates the velocity linearly from the two most recently evaluated outputs; to decide per sample when to skip or recompute, it estimates local prediction error online from the discrepancy between the actual and predicted velocities at each refresh step. On pre-trained SiT-XL/2 for ImageNet 256×256 generation, our method outperforms feature caching baselines across matched 2.1×, 2.5×, and 3.1× compute budgets, improving PSNR by over 2.5 dB at 2.5× with negligible memory overhead.",
        size_pt=9.5,
    )

    p_kw = c_abs.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_kw.paragraph_format.space_before = Pt(0)
    p_kw.paragraph_format.space_after = Pt(0)
    append_rich_text(
        p_kw,
        "**Keywords:** Flow Matching; Diffusion Transformers; Feature Caching; Inference Acceleration",
        size_pt=9.2,
        color=NAVY,
    )

    # ==================== SECTION 1: INTRODUCTION ====================
    add_h1(doc, "1. Introduction")

    add_body_p(
        doc,
        "Diffusion models [1, 2] and Flow Matching [4, 5] have achieved remarkable success in high-quality image and video generation. Built on latent autoencoders [3] and Transformer backbones such as DiT [6] and SiT [7], these models gradually transform Gaussian noise into data over multiple steps. However, iterative sampling requires dozens of sequential evaluations of a large network, making inference slow and costly."
    )

    add_body_p(
        doc,
        "A variety of methods have been proposed to reduce this sampling cost. Step distillation [9–11] compresses sampling into a few steps, but requires expensive retraining on large datasets. Fast ODE solvers [12–17] lower discretization error without retraining, yet image quality still drops when the step budget becomes very small. Training-free feature caching [47] offers a complementary path by exploiting the temporal smoothness of network representations across adjacent timesteps. By saving features computed at selected steps and reusing or extrapolating them at skipped steps, caching speeds up pre-trained models directly without modifying model weights."
    )

    add_body_p(
        doc,
        "Existing feature caching methods adopt diverse strategies for skipping and approximating steps. Static caching methods reuse intermediate features at predefined intervals [19–22], whereas dynamic caching policies decide at runtime when to recompute based on calibrated input or sensitivity criteria [26, 27, 31], runtime feature differences [32–34], or shallow-layer probes [42]. Feature forecasting methods predict skipped representations from cached history using polynomial or ODE extrapolation across Transformer layers [36–41], and can also incorporate final-block verification for dynamic control [43]. However, these methods still face practical limitations, including growing approximation error under direct reuse, offline calibration overhead that can degrade across ODE solvers [26, 27, 31], heavy per-layer cache memory [37, 40], or extra partial forward passes on skipped steps [42, 43]."
    )

    add_body_p(
        doc,
        "We introduce DemoCache, a lightweight dynamic feature caching method for Flow Matching inference. At skipped steps, DemoCache linearly extrapolates the velocity from the two most recently evaluated outputs, keeping cache storage minimal while avoiding the approximation error of direct reuse. Before each step, it decides per sample whether to skip or recompute using the second-order interpolation remainder bound of this linear predictor [46], which reflects both the forward skip horizon and the spacing between cached anchors. Whenever a refresh occurs, the discrepancy between the evaluated velocity and its prior linear prediction provides an online estimate of local trajectory curvature at zero extra network cost, smoothed per sample with an exponential moving average (EMA)."
    )

    add_body_p(
        doc,
        "Evaluated on pre-trained SiT-XL/2 for ImageNet 256×256 generation against six caching baselines, DemoCache achieves stronger visual fidelity across matched 2.1×, 2.5×, and 3.1× compute budgets while generalizing cleanly across ODE solvers. Our main contributions are summarized as follows:"
    )

    add_bullet_p(
        doc,
        "**Lightweight adaptive velocity caching:** We combine two-anchor linear velocity extrapolation with an online skip criterion derived from its second-order interpolation remainder, updating local curvature directly from refresh-step residuals without offline calibration or internal layer hooks."
    )
    add_bullet_p(
        doc,
        "**Unified benchmark and efficiency analysis:** We evaluate SOTA caching methods under matched compute budgets across first- and second-order solvers, analyze component sensitivity, and profile GPU latency and memory trade-offs."
    )

    # ==================== SECTION 2: RELATED WORK ====================
    add_h1(doc, "2. Related Work")

    add_h2(doc, "2.1 Diffusion and Flow Matching Models")
    add_body_p(
        doc,
        "Diffusion models [1, 2] generate data by reversing a gradual noising process through iterative denoising, and Latent Diffusion Models [3] improve scalability by operating in a compressed autoencoder latent space. Flow Matching [4] and Rectified Flow [5] formulate generative modeling as regressing a continuous-time velocity field along linear probability paths between noise and data. Replacing U-Net backbones with scalable Diffusion Transformers such as DiT [6] and SiT [7] has further advanced high-resolution image and video synthesis. Because iterative sampling still requires dozens of sequential network evaluations per sample, extensive work has studied acceleration via step distillation [9–11], which reduces sampling to a few steps through retraining, and fast ODE solvers [12–18], which lower discretization error while still requiring a full forward pass at every retained step."
    )

    add_h2(doc, "2.2 Feature Caching")
    add_body_p(
        doc,
        "Feature caching accelerates pre-trained diffusion and flow models without retraining by exploiting temporal redundancy across adjacent timesteps to skip selected network evaluations [47]. Static caching methods reuse cached internal representations at predefined intervals: DeepCache [19] caches high-level U-Net branches, $\\Delta$-DiT [20] and FORA [21] reuse Transformer block residuals and attention or MLP features, and ToCa [22] and DuCa [23] select token-level subsets. Training-based caching methods such as Learning-to-Cache [24] and HarmoniCa [25] instead optimize layer- or step-level reuse policies offline. Dynamic caching methods decide at runtime when to recompute, most commonly caching full-trunk residuals or model outputs. For example, TeaCache [26] rescales timestep-modulated input differences via fitted polynomials, MagCache [27] tracks residual magnitude decay, and SenCache [31] gates skips via input-sensitivity analysis, while OmniCache [28], ERTACache [29], and LeMiCa [30] optimize caching schedules globally across the trajectory. Other online controllers, including AdaptiveDiffusion [32], AdaCache [33], EasyCache [34], and SADA [35], trigger refreshes from runtime feature differences or ODE stability cues, whereas DiCache [42] executes shallow Transformer blocks as online probes with trajectory alignment."
    )
    add_body_p(
        doc,
        "To reduce the error of directly reusing stale features across wider intervals, feature forecasting methods extrapolate skipped representations from cached history. FasterCache [36] linearly extrapolates attention features alongside CFG caching, and TaylorSeer [37] applies multi-step finite-difference Taylor expansion across internal Transformer blocks. Related predictors employ Adams–Bashforth multistep rules in AB-Cache [38], feature-ODE predictor–corrector calibration in FoCa [39], and scaled Hermite polynomials in HiCache [40] and FreqCa [41], while SpeCa [43] combines multi-layer Taylor forecasting with final-block speculative verification. Compared with methods that rely on direct reuse, offline calibration, multi-layer activation caches, or extra probe and verification passes, DemoCache linearly extrapolates the two most recent velocity outputs and gates refreshes online per sample via the predictor's second-order remainder bound."
    )

    # ==================== SECTION 3: METHODOLOGY ====================
    add_h1(doc, "3. Methodology")

    add_h2(doc, "3.1 Preliminaries")
    add_body_p(
        doc,
        "Given initial Gaussian noise $x_0 \\sim \\mathcal{N}(0, I)$ and a clean latent $x_1$ [3], linear-interpolant Flow Matching [4, 7] defines $x_t = t x_1 + (1-t)x_0$ for $t \\in [0, 1]$ and generates samples by integrating the deterministic velocity ODE from $t = 0$ to $t = 1$:"
    )
    add_display_equation(doc, r"\frac{dx_t}{dt} = v_{\theta}(x_t, t, y), \qquad x_0 \sim \mathcal{N}(0, I)", "1")

    add_body_p(
        doc,
        "When Classifier-Free Guidance (CFG) [8] is applied, $v_{\\theta}$ denotes the guided velocity combining conditional and unconditional predictions (2 network NFEs per evaluation). Over a discrete time grid $0 = t_0 < t_1 < \\dots < t_N = 1$, first-order Euler updates $x_{t_{k+1}} = x_{t_k} + (t_{k+1} - t_k)v_{\\theta}(x_{t_k}, t_k, y)$, while second-order Heun [13] performs a predictor–corrector step."
    )

    add_h2(doc, "3.2 Linear Velocity Extrapolation and Remainder Criterion")
    add_body_p(
        doc,
        "Along a sample's ODE trajectory $x(t)$, write $v(t) := v_{\\theta}(x(t), t, y)$ for the network velocity. Let $(t_a, v_a)$ and $(t_b, v_b)$ ($t_b < t_a$) denote the two most recently refreshed velocity anchors for that sample, where $t_a$ is the latest refresh. At a subsequent evaluation time $t_k > t_a$, DemoCache predicts the skipped velocity via linear extrapolation:"
    )
    add_display_equation(
        doc,
        r"P(t_k) = v_a + \frac{v_a - v_b}{t_a - t_b}\,(t_k - t_a)",
        "2",
    )
    add_body_p(
        doc,
        "This predictor is the first-order ($O=1$) continuous-time secant counterpart of finite-difference forecasting in TaylorSeer [37], applied directly to the final velocity output over arbitrary (possibly non-uniform) anchor intervals rather than across internal Transformer blocks on a fixed stride. Because the error bound below applies directly to the network velocity $v(t)$ rather than to individual internal layers, approximation error enters the ODE update directly without nonlinear propagation across Transformer depth."
    )

    add_body_p(
        doc,
        "To decide before evaluating $v_{\\theta}$ at $t_k$ whether $P(t_k)$ is sufficiently accurate, consider $v \\in C^2([t_b, t_k])$ and expand both $v(t_k)$ and $v(t_b)$ around $t_a$ to second order [46]:"
    )
    add_display_equation(
        doc,
        [
            r"v(t_k) = v(t_a) + v'(t_a)(t_k - t_a) + R_2(t_k),",
            r"v(t_b) = v(t_a) - v'(t_a)(t_a - t_b) + R_2(t_b),",
        ],
        "3",
    )
    add_body_p(
        doc,
        "where $\\|R_2(t_k)\\|_2 \\le \\frac{1}{2}M_2(t_k - t_a)^2$ and $\\|R_2(t_b)\\|_2 \\le \\frac{1}{2}M_2(t_a - t_b)^2$ with $M_2 := \\sup_{\\xi \\in [t_b, t_k]} \\|v''(\\xi)\\|_2$. Rearranging the second expansion in Eq. (3) gives the secant slope:"
    )
    add_display_equation(
        doc,
        r"\frac{v_a - v_b}{t_a - t_b} = v'(t_a) - \frac{R_2(t_b)}{t_a - t_b}",
        "4",
    )
    add_body_p(
        doc,
        "Substituting Eq. (4) into Eq. (2) cancels the first-order term $v'(t_a)(t_k - t_a)$ identically, leaving:"
    )
    add_display_equation(
        doc,
        r"v(t_k) - P(t_k) = R_2(t_k) + \frac{t_k - t_a}{t_a - t_b}\,R_2(t_b)",
        "5",
    )
    add_body_p(
        doc,
        "Applying the triangle inequality and factoring $(t_k - t_a)^2 + (t_k - t_a)(t_a - t_b) = (t_k - t_a)(t_k - t_b)$ yields the second-order interpolation remainder bound:"
    )
    add_display_equation(
        doc,
        r"\|v(t_k) - P(t_k)\|_2 \le \frac{1}{2}\,M_2\,(t_k - t_a)(t_k - t_b)",
        "6",
    )
    add_body_p(
        doc,
        "The geometric factor $(t_k - t_a)(t_k - t_b) = (t_k - t_a)^2 + (t_k - t_a)(t_a - t_b)$ captures both quadratic error growth over the forward skip horizon $(t_k - t_a)$ and secant-slope staleness when the preceding anchor spacing $(t_a - t_b)$ is wide. Normalizing Eq. (6) by the latest anchor norm gives our dimensionless skip criterion:"
    )
    add_display_equation(
        doc,
        r"\hat{e}_k = \frac{\frac{1}{2}\,\hat{c}\,|t_k - t_a|\,|t_k - t_b|}{\|v_a\|_2 + 10^{-6}} < \tau",
        "7",
    )
    add_body_p(
        doc,
        "where $\\hat{c}$ is an online estimate of local velocity curvature and $\\tau > 0$ is a single threshold trading speed against fidelity. If $\\hat{e}_k < \\tau$, DemoCache skips the network evaluation and outputs $P(t_k)$; otherwise it refreshes the velocity before large approximation error enters the ODE state."
    )

    add_h2(doc, "3.3 Online Curvature Estimation and Implementation")
    add_body_p(
        doc,
        "Whenever Eq. (7) triggers a refresh at step $t_k$, the network evaluates the actual velocity $v(t_k)$. Before shifting the two cached anchors, DemoCache evaluates the prior linear prediction $P(t_k)$ from $(t_a, t_b)$, measures the realized extrapolation residual $\\|v(t_k) - P(t_k)\\|_2$ at zero extra network cost, and inverts Eq. (6):"
    )
    add_display_equation(
        doc,
        r"c_{\mathrm{obs}} = \frac{2\,\|v(t_k) - P(t_k)\|_2}{|t_k - t_a|\,|t_k - t_b|}",
        "8",
    )
    add_body_p(
        doc,
        "To dampen step-to-step variance, we smooth $c_{\\mathrm{obs}}$ independently for each sample with an exponential moving average (EMA, $\\beta = 0.5$):"
    )
    add_display_equation(
        doc,
        r"\hat{c} \leftarrow \beta\,\hat{c} + (1 - \beta)\,c_{\mathrm{obs}}",
        "9",
    )

    add_body_p(
        doc,
        "**Implementation Details.** At least $W = 3$ initial evaluations are required to populate two anchors and one curvature estimate. Following the 20% warmup convention in prior caching methods [27, 31, 42], we set $W = 10$ on 50-step trajectories (Section 4.3 ablates $W \\in \\{3, 6, 10, 14\\}$) with $C = 1$ final cooldown evaluation. For multi-stage solvers such as second-order Heun—where a corrector at $t_{k+1}$ and the next predictor share the same timestamp—anchor shifts and curvature updates are guarded by $|t_k - t_a| > 10^{-4}$. Storing only two latent velocity tensors ($v_a, v_b \\in \\mathbb{R}^{4 \\times 32 \\times 32}$ in `float32`) requires 32 KB (0.031 MiB) per image, independent of Transformer depth. For batched inference, dynamic subset-batching packs only samples with $\\mathrm{refresh} = \\mathrm{True}$ into the DiT forward pass. Algorithm 1 summarizes the complete method."
    )

    add_algorithm_box(doc)

    # ==================== SECTION 4: EXPERIMENTAL RESULTS ====================
    add_h1(doc, "4. Experimental Results")

    add_h2(doc, "4.1 Experimental Setup")
    add_body_p(
        doc,
        "**Model and Evaluation.** We evaluate on pre-trained SiT-XL/2 [7] (675M parameters, 28 DiT blocks) for ImageNet 256×256 class-conditional generation with `stabilityai/sd-vae-ft-ema` [3], using `bfloat16` network inference and `float32` ODE integration on a single NVIDIA GeForce RTX 5060 GPU (8 GB). Following standard SiT settings [7], we use Classifier-Free Guidance (`CFG=4.0`), adopt a 50-step Euler ODE solver (100 NFE) as our default sampler unless otherwise specified, and generate 64 distinct ImageNet classes (`seed=2026`). Generation fidelity against unaccelerated Full ODE trajectories is measured by LPIPS [44] (AlexNet, ↓), PSNR (dB, ↑), SSIM [45] (↑), and Latent RMSE (↓), while efficiency is measured by effective NFE, wall-clock GPU latency, and memory usage."
    )
    add_body_p(
        doc,
        "**Baselines.** We compare DemoCache against six caching methods under matched effective compute budgets (~2.1×, ~2.5×, and ~3.1× NFE reduction), sharing identical 20% warmup ($W = 10$) and final cooldown ($C = 1$): (1) TeaCache [26], using Block-0 adaLN modulated-input relative $L_1$ distances rescaled by degree-4 polynomials fitted on 16 calibration trajectories (separate conditional/unconditional streams); (2) TaylorSeer [37], 28-layer block-level attention/MLP first-order Taylor forecasting (`O=1`, fixed stride $N \\in \\{3, 4, 7\\}$); (3) MagCache [27], two-stream trunk-residual caching with 1-sample magnitude-ratio calibration ($K=6$ at 2.1×–2.5× and $K=8$ at 3.1×, `nearest_interp` for solver transfer); (4) DiCache [42], calibration-free Block-0 online probing (`d=1`, resuming through blocks `1..27` on refresh and accounting for $+1/28$ effective NFE per skipped stream) with dynamic trajectory alignment ($\\gamma \\in [1.0, 1.5]$); (5) HiCache [40], 28-layer block-level dual-scaled Hermite polynomial forecasting (`O=2, σ=0.5`); and (6) SenCache [31], trunk-residual caching gated by 16-sample offline Jacobian sensitivities ($J_x, J_t$, $K=10$). Calibration costs and cache sizes are reported in Table 1. Thresholds for all adaptive methods are bisected on an independent 8-sample validation set (`seed=9999`). We additionally report three controls: *Reduced Steps*, *Static Periodic* (0th-order reuse), and *Fixed Linear Extrap.* (fixed-stride $P(t_k)$ prediction without adaptive gating)."
    )

    add_h2(doc, "4.2 Main Results")
    add_body_p(
        doc,
        "Table 1 and Figure 1 summarize fidelity across ~2.1×, ~2.5×, and ~3.1× effective speedup. DemoCache achieves the best score on all four metrics in every regime. At ~2.1× (~47–49 effective NFE), DemoCache reaches 0.0318 LPIPS and 34.10 dB PSNR, outperforming Fixed Linear Extrap. (0.0407 / 31.68 dB) and all six baselines by +2.65 to +7.18 dB PSNR (−22.8% to −60.3% LPIPS). At ~2.5× (~40 effective NFE), DemoCache achieves 0.0495 LPIPS, 30.27 dB PSNR, 0.9230 SSIM, and 0.1062 Latent RMSE, outperforming Fixed Linear Extrap. by +2.92 dB PSNR and −26.1% LPIPS and surpassing all six baselines by +2.56 to +6.27 dB PSNR (−21.4% to −59.3% LPIPS). At ~3.1× (~32 NFE), DemoCache maintains the lead across every metric (0.1078 LPIPS, 24.14 dB PSNR), reducing LPIPS by 17.5% relative to the runner-up HiCache (0.1306 LPIPS, 22.95 dB) and improving PSNR by +0.91 dB over SenCache (23.23 dB)."
    )
    add_body_p(
        doc,
        "Three further trends emerge in Table 1. First, under fixed strides on SiT-XL/2, extrapolating only the final velocity (*Fixed Linear Extrap.*) closely matches 28-layer *TaylorSeer (`O=1`)* across all regimes (e.g., 0.0670 vs. 0.0647 LPIPS at 2.5× and 0.1351 vs. 0.1377 at 3.1×) without caching internal Transformer layers; we also verified second-order TaylorSeer (`O=2`), which underperforms `O=1` across all regimes (0.0431 / 0.0826 / 0.2168 LPIPS). Second, scaled-Hermite second-order forecasting (*HiCache `O=2, σ=0.5`*) stabilizes `O=2` extrapolation and becomes the strongest baseline at 2.5× (0.0630 LPIPS, 27.71 dB) and 3.1× (0.1306 LPIPS, 22.95 dB), yet still trails DemoCache across all regimes. Third, adaptive trunk-residual baselines degrade more rapidly at 2.5×–3.1×: TeaCache is limited by the correlation between Block-0 modulated inputs and full-trunk residual shifts; MagCache and SenCache accumulate truncation error from zeroth-order reuse; and DiCache's Block-0 probe overhead reduces its full-pass budget to 29.7 NFE at 3.11× effective speedup. We also validated the standard ImageNet FID guidance scale (`CFG=1.5`, ~2.5× / 40 NFE, recalibrating offline baselines), where DemoCache again leads all methods across every metric (0.0139 LPIPS, 36.88 dB PSNR, 0.9784 SSIM, 0.0358 Latent RMSE vs. runner-up TaylorSeer `O=1` at 0.0206 / 35.28 dB and HiCache at 0.0278 / 33.05 dB)."
    )

    add_three_line_table(
        doc,
        "**Table 1:** Quantitative comparison on SiT-XL/2 (ImageNet 256×256, 50-step Euler, CFG=4.0, $N=64$, $W=10$). DiCache reports `Full / Eff` NFE (+1/28 NFE per skipped Block-0 probe stream). Best fidelity metrics within each speedup regime are in **bold**; shaded rows indicate DemoCache.",
        headers=["Method", "Calib.\nNFE", "Cache\n(MiB)", "Full / Eff.\nNFE", "Eff.\nSpeedup", "LPIPS ↓", "PSNR\n(dB) ↑", "SSIM ↑", "Lat.\nRMSE ↓"],
        rows=[
            ["Full ODE", "0", "0.00", "100.0", "1.00×", "0.0000", "∞", "1.0000", "0.0000"],
            ["~2.1× Effective Speedup"],
            ["Reduced Steps", "0", "0.00", "48.0", "2.08×", "0.1482", "22.32", "0.8054", "0.2652"],
            ["Fixed Linear Extrap.", "0", "0.031", "48.0", "2.08×", "0.0407", "31.68", "0.9413", "0.0941"],
            ["TeaCache", "1600", "2.25", "48.4", "2.07×", "0.0800", "26.92", "0.8759", "0.1481"],
            ["TaylorSeer", "0", "126.0", "48.0", "2.08×", "0.0412", "31.45", "0.9402", "0.0952"],
            ["MagCache", "100", "1.12", "48.0", "2.08×", "0.0667", "27.75", "0.8995", "0.1295"],
            ["DiCache", "0", "5.62", "46.5 / 48.4", "2.07×", "0.0592", "29.29", "0.9099", "0.1232"],
            ["HiCache", "0", "189.0", "48.0", "2.08×", "0.0438", "30.80", "0.9345", "0.1000"],
            ["SenCache", "3200", "1.14", "49.5", "2.02×", "0.0581", "28.64", "0.9102", "0.1217"],
            ["DemoCache", "0", "0.031", "47.2", "2.12×", "**0.0318**", "**34.10**", "**0.9543**", "**0.0719**"],
            ["~2.5× Effective Speedup"],
            ["Reduced Steps", "0", "0.00", "40.0", "2.50×", "0.1848", "20.61", "0.7555", "0.3139"],
            ["Fixed Linear Extrap.", "0", "0.031", "40.0", "2.50×", "0.0670", "27.35", "0.9015", "0.1429"],
            ["TeaCache", "1600", "2.25", "40.5", "2.47×", "0.1216", "24.27", "0.8219", "0.1919"],
            ["TaylorSeer", "0", "126.0", "40.0", "2.50×", "0.0647", "27.25", "0.9039", "0.1415"],
            ["MagCache", "100", "1.12", "40.0", "2.50×", "0.1182", "24.00", "0.8263", "0.1981"],
            ["DiCache", "0", "5.62", "38.5 / 40.7", "2.46×", "0.0953", "25.50", "0.8607", "0.1740"],
            ["HiCache", "0", "189.0", "40.0", "2.50×", "0.0630", "27.71", "0.9044", "0.1350"],
            ["SenCache", "3200", "1.14", "40.7", "2.46×", "0.0875", "25.99", "0.8671", "0.1616"],
            ["DemoCache", "0", "0.031", "40.2", "2.49×", "**0.0495**", "**30.27**", "**0.9230**", "**0.1062**"],
            ["~3.1× Effective Speedup"],
            ["Reduced Steps", "0", "0.00", "32.0", "3.12×", "0.2345", "19.12", "0.7038", "0.3680"],
            ["Fixed Linear Extrap.", "0", "0.031", "32.0", "3.12×", "0.1351", "22.33", "0.8054", "0.2444"],
            ["TeaCache", "1600", "2.25", "32.5", "3.08×", "0.2209", "21.60", "0.7245", "0.2698"],
            ["TaylorSeer", "0", "126.0", "32.0", "3.12×", "0.1377", "22.07", "0.7997", "0.2485"],
            ["MagCache", "100", "1.12", "32.0", "3.12×", "0.1504", "22.86", "0.7838", "0.2287"],
            ["DiCache", "0", "5.62", "29.7 / 32.2", "3.11×", "0.2040", "21.33", "0.7219", "0.2865"],
            ["HiCache", "0", "189.0", "32.0", "3.12×", "0.1306", "22.95", "0.8164", "0.2256"],
            ["SenCache", "3200", "1.14", "32.4", "3.09×", "0.1464", "23.23", "0.7916", "0.2204"],
            ["DemoCache", "0", "0.031", "32.2", "3.10×", "**0.1078**", "**24.14**", "**0.8378**", "**0.1984**"],
        ],
        col_widths_cm=[3.50, 1.35, 1.45, 2.00, 1.50, 1.65, 1.65, 1.65, 1.65],
        highlight_rows=[10, 20, 30],
        group_divider_after=[],
        left_align_cols=[0],
        font_size=8.3,
        cell_pad_v=20,
    )

    add_figure(
        doc,
        "fig2_pareto_democache_euler50.png",
        "**Figure 1: Speed–quality Pareto frontiers on SiT-XL/2 ($N=64$, CFG=4.0, $W=10$).** DemoCache achieves the strongest Pareto frontier across all three fidelity metrics from 2.1× to 3.1×.",
        width_cm=15.8,
    )

    add_h2(doc, "4.3 Ablation Studies and Adaptive Allocation Analysis")
    add_body_p(
        doc,
        "**Component Ablation.** Table 2 and Figure 2 isolate each component of DemoCache at ~2.5× speedup. Replacing zeroth-order Static Periodic reuse with Fixed Linear Extrapolation lowers LPIPS from 0.0834 to 0.0670 (+1.15 dB PSNR). Driving Eq. (7) with an offline dataset-averaged single-step second difference (*Offline 2nd-Diff*, $\\mathbb{E}[\\|v_{k+1} - 2v_k + v_{k-1}\\|_2 / h^2]$) degrades fidelity severely to 20.68 dB PSNR / 0.1964 LPIPS at $W=3$, and even with matched $W=10$ warmup remains at 24.23 dB / 0.1045 LPIPS (−6.04 dB behind DemoCache). As Figure 3 shows, dividing small late-stage fluctuations by $h^2 = 4 \\times 10^{-4}$ amplifies noise near $t \\to 1$ while averaging away 3×–5× per-sample curvature variation. Substituting unsmoothed online multi-step residuals (*Online Residual Raw*, $W=3, \\beta=0$) yields the largest single improvement (+7.26 dB PSNR, −64.2% LPIPS over Offline 2nd-Diff $W=3$). Adding EMA smoothing ($\\beta=0.5$) improves stability and lifts minimal-warmup DemoCache ($W=3$) to 28.10 dB / 0.0667 LPIPS, already ahead of TeaCache, MagCache, DiCache, and SenCache. Applying the unified 20% warmup ($W=10$) further improves fidelity to 30.27 dB / 0.0495 LPIPS at ~2.5× and yields consistent gains across 2.1×–3.1× (Figure 2)."
    )

    add_three_line_table(
        doc,
        "**Table 2:** Component ablation at matched ~2.5× speedup on SiT-XL/2 ($N=64$). Best fidelity values are in **bold**; shaded row indicates the default DemoCache configuration.",
        headers=["Variant", "Skip Criterion / Curvature Source", "EMA\nβ", "Warmup", "Mean\nNFE", "Speedup", "LPIPS ↓", "PSNR\n(dB) ↑", "SSIM ↑"],
        rows=[
            ["Static Periodic", "Fixed stride N=4 (0th-order reuse)", "—", "W=10", "40.0", "2.50×", "0.0834", "26.20", "0.8722"],
            ["Fixed Linear Extrap.", "Fixed stride N=4 (1st-order extrap.)", "—", "W=10", "40.0", "2.50×", "0.0670", "27.35", "0.9015"],
            ["Offline 2nd-Diff (W=3)", "Offline 1-step 2nd-diff α₂(t)", "—", "W=3", "38.0±2.4", "2.63×", "0.1964", "20.68", "0.7616"],
            ["Offline 2nd-Diff (W=10)", "Offline 1-step 2nd-diff α₂(t)", "—", "W=10", "38.8±1.5", "2.58×", "0.1045", "24.23", "0.8524"],
            ["Online Residual Raw", "Online multi-step residual", "0.0", "W=3", "39.8±5.2", "2.51×", "0.0703", "27.94", "0.9013"],
            ["DemoCache (W=3)", "Online multi-step residual + EMA", "0.5", "W=3", "38.7±4.1", "2.58×", "0.0667", "28.10", "0.9013"],
            ["DemoCache (W=10)", "Online multi-step residual + EMA", "0.5", "W=10", "40.2±2.5", "2.49×", "**0.0495**", "**30.27**", "**0.9230**"],
        ],
        col_widths_cm=[3.15, 4.15, 0.95, 1.25, 1.50, 1.30, 1.35, 1.45, 1.30],
        highlight_rows=[6],
        group_divider_after=[1],
        left_align_cols=[0, 1],
        font_size=8.3,
        cell_pad_v=24,
    )

    add_figure(
        doc,
        "fig3_pareto_ablation_democache_euler50.png",
        "**Figure 2: Component ablation Pareto curves on SiT-XL/2 ($N=64$).** Replacing offline 1-step second differences (brown/olive) with online multi-step residuals (cyan), EMA smoothing (green), and 20% warmup (red) yields consistent gains across speedups.",
        width_cm=15.6,
    )

    add_figure(
        doc,
        "fig1_motivation_democache.png",
        "**Figure 3: Curvature estimation diagnostic on SiT-XL/2 (CFG=4.0).** (a) Offline 1-step second differences (brown dashed) suffer $1/h^2$ noise inflation near $t \\to 1$, whereas online multi-step residual estimates (red solid, mean ± 1 std across 16 samples) decay smoothly. (b) Individual ImageNet trajectories exhibit wide per-sample curvature variation.",
        width_cm=15.6,
    )

    add_body_p(
        doc,
        "**Warmup Sensitivity ($W$).** Sweeping $W \\in \\{3, 6, 10, 14\\}$ (6%–28% of 50 steps) at matched ~2.5× speedup (Table 3 and Figure 4) reveals an inverted-U trend: $W = 6$ (12%) attains the lowest LPIPS and highest SSIM (0.0442 LPIPS, 0.9260 SSIM, 30.13 dB PSNR), $W = 10$ (20%, used as the unified benchmark default) achieves the highest PSNR and lowest Latent RMSE (30.50 dB, 0.1044 RMSE, 0.0486 LPIPS), whereas extending warmup to $W = 14$ (28%) starves mid-to-late refreshes under a fixed ~40 NFE budget (0.0515 LPIPS, 28.09 dB). Moderate warmups in $W \\in [6, 10]$ consistently perform best."
    )

    add_three_line_table(
        doc,
        "**Table 3:** Sensitivity to warmup length $W$ at matched ~2.5× speedup ($N=64$). Best fidelity values are in **bold**.",
        headers=["Warmup W", "Step Ratio", "Matched τ", "Mean NFE", "Speedup", "LPIPS ↓", "PSNR (dB) ↑", "SSIM ↑", "Lat. RMSE ↓"],
        rows=[
            ["W = 3", "6%", "0.265", "38.7±3.9", "2.58×", "0.0656", "28.16", "0.9036", "0.1415"],
            ["W = 6", "12%", "0.299", "40.1±3.0", "2.49×", "**0.0442**", "30.13", "**0.9260**", "0.1091"],
            ["W = 10 (default)", "20%", "0.471", "40.4±2.6", "2.48×", "0.0486", "**30.50**", "0.9249", "**0.1044**"],
            ["W = 14", "28%", "1.428", "39.8±1.5", "2.51×", "0.0515", "28.09", "0.9080", "0.1174"],
        ],
        col_widths_cm=[2.65, 1.55, 1.65, 1.80, 1.50, 1.65, 1.95, 1.65, 2.00],
        highlight_rows=[],
        left_align_cols=[0],
        font_size=8.4,
        cell_pad_v=28,
    )

    add_figure(
        doc,
        "fig3b_warmup_ablation_euler50.png",
        "**Figure 4: Warmup sensitivity ($W \\in \\{3, 6, 10, 14\\}$) at matched ~2.5× speedup.** Retaining 12%–20% of early steps balances early structure formation against the remaining refresh budget.",
        width_cm=15.4,
    )

    add_body_p(
        doc,
        "**Adaptive Refresh Schedules.** Figure 5 visualizes the refresh schedules produced automatically by DemoCache (~2.53×) across eight ImageNet classes. Two behaviors emerge without explicit temporal heuristics: (1) *temporal tapering*, where refreshes occur every 2–3 steps during mid-stage refinement ($k \\in [12, 30]$) and widen to 4–6 step skips as trajectories straighten near $t = 1$; and (2) *content-adaptive allocation*, where smoother scenes such as Valley (7 intermediate refreshes) require fewer evaluations than detailed subjects such as Macaw and Balloon (10 intermediate refreshes each)."
    )

    add_figure(
        doc,
        "fig4_skip_heatmap_democache_euler50.png",
        "**Figure 5: Per-sample adaptive refresh schedule across 8 ImageNet classes (~2.53× speedup, $W=10$).** Dark blue denotes full network evaluations (refresh and online curvature update); light blue denotes skipped steps using linear extrapolation.",
        width_cm=15.0,
    )

    add_h2(doc, "4.4 Qualitative Comparisons")
    add_body_p(
        doc,
        "Figure 6 and Figure 7 present 256×256 generations from shared initial noise comparing Full ODE against all six baselines and DemoCache at ~2.5× and ~3.1× speedups. At ~2.5× (Figure 6), trunk-reuse baselines (TeaCache, MagCache, DiCache, SenCache) soften fine fur, whiskers, and foliage (e.g., Golden Retriever, Otter, and Arctic Fox grass), while TaylorSeer (`O=1`) and HiCache (`O=2, σ=0.5`) preserve sharper edges with slight color shifts on the Golden Retriever and Balloon; DemoCache closely reproduces Full ODE across all eight classes. At ~3.1× (Figure 7), artifacts become more pronounced: TeaCache washes out fine texture across the Golden Retriever, Otter, and Arctic Fox; MagCache, DiCache, and SenCache blur fur and background foliage; TaylorSeer (`O=1`) exhibits visible painterly overshoot on the Golden Retriever coat and Balloon panels, while HiCache (`O=2, σ=0.5`) reduces overshoot relative to `O=1` yet still softens fine fur and grass. DemoCache maintains clean structure, faithful colors, and sharp detail across all eight scenes."
    )

    add_figure(
        doc,
        "fig5_visual_compare_2.5x_democache.png",
        "**Figure 6: Qualitative comparison at ~2.5× speedup across 8 ImageNet classes (identical initial noise, CFG=4.0, $W=10$).** Column headers report mean effective speedup across the 8 displayed samples.",
        width_cm=15.4,
        jpeg_optimize=True,
    )

    add_figure(
        doc,
        "fig5_visual_compare_3.1x_democache.png",
        "**Figure 7: Qualitative comparison at ~3.1× speedup across 8 ImageNet classes (identical initial noise, CFG=4.0, $W=10$).** DemoCache avoids both the texture blur of reuse/probe methods and the color/detail drift of fixed-stride TaylorSeer and HiCache.",
        width_cm=15.4,
        jpeg_optimize=True,
    )

    add_h2(doc, "4.5 Generalization to Second-Order Solvers")
    add_body_p(
        doc,
        "To evaluate solver generalization, we directly apply all methods to a 25-step second-order Heun solver (49 evaluations / 98 NFE; step size $h = 0.04$) without recalibration, so TeaCache, MagCache, and SenCache reuse their original calibrations (Table 4 and Figure 8). At mild ~2.1× speedup (~46 NFE), fixed-stride TaylorSeer (`O=1`) slightly leads in LPIPS and SSIM (0.0336 / 0.9471), while DemoCache achieves the highest PSNR (33.29 dB, +1.88 dB over HiCache and +2.02 dB over TaylorSeer) and lowest Latent RMSE (0.0864). At ~2.7× (~36 NFE), DemoCache achieves the best score on all four metrics (0.0776 LPIPS, 27.50 dB PSNR, 0.8842 SSIM, 0.1480 Latent RMSE), outperforming TaylorSeer (`O=1`, 0.0816 / 25.53 dB) and HiCache (`O=2, σ=0.5`, 0.0824 / 26.21 dB) by +1.29 to +1.97 dB PSNR and all offline-calibrated trunk baselines by +2.30 to +3.56 dB PSNR."
    )

    add_three_line_table(
        doc,
        "**Table 4:** Quantitative comparison on second-order Heun-25 without recalibration (SiT-XL/2, ImageNet 256×256, CFG=4.0, $N=64$, $W=10$). Best fidelity metrics within each speedup regime are in **bold**; shaded rows indicate DemoCache.",
        headers=["Method", "Calib.\nNFE", "Full / Eff.\nNFE", "Eff.\nSpeedup", "LPIPS ↓", "PSNR\n(dB) ↑", "SSIM ↑", "Lat.\nRMSE ↓"],
        rows=[
            ["Full ODE", "0", "98.0", "1.00×", "0.0000", "∞", "1.0000", "0.0000"],
            ["~2.1× Effective Speedup"],
            ["Reduced Steps", "0", "46.0", "2.13×", "0.2231", "19.58", "0.7292", "0.3732"],
            ["Fixed Linear Extrap.", "0", "46.0", "2.13×", "0.0346", "31.22", "0.9457", "0.0907"],
            ["TeaCache", "1600", "46.7", "2.10×", "0.0934", "25.65", "0.8634", "0.1674"],
            ["TaylorSeer", "0", "46.0", "2.13×", "**0.0336**", "31.27", "**0.9471**", "0.0887"],
            ["MagCache", "100", "46.0", "2.13×", "0.0699", "27.22", "0.8913", "0.1365"],
            ["DiCache", "0", "44.4 / 46.3", "2.12×", "0.0679", "28.34", "0.9011", "0.1335"],
            ["HiCache", "0", "46.0", "2.13×", "0.0358", "31.41", "0.9426", "0.0892"],
            ["SenCache", "3200", "47.6", "2.06×", "0.0680", "28.58", "0.8978", "0.1308"],
            ["DemoCache", "0", "46.6", "2.10×", "0.0401", "**33.29**", "0.9427", "**0.0864**"],
            ["~2.7× Effective Speedup"],
            ["Reduced Steps", "0", "34.0", "2.88×", "0.3060", "17.03", "0.6389", "0.4724"],
            ["Fixed Linear Extrap.", "0", "36.0", "2.72×", "0.0841", "25.71", "0.8713", "0.1663"],
            ["TeaCache", "1600", "36.4", "2.69×", "0.1231", "23.94", "0.8248", "0.2053"],
            ["TaylorSeer", "0", "36.0", "2.72×", "0.0816", "25.53", "0.8762", "0.1654"],
            ["MagCache", "100", "36.0", "2.72×", "0.1169", "24.26", "0.8276", "0.1929"],
            ["DiCache", "0", "34.3 / 36.6", "2.68×", "0.1358", "23.19", "0.7982", "0.2208"],
            ["HiCache", "0", "36.0", "2.72×", "0.0824", "26.21", "0.8775", "0.1558"],
            ["SenCache", "3200", "36.4", "2.69×", "0.1084", "25.20", "0.8420", "0.1784"],
            ["DemoCache", "0", "35.9", "2.73×", "**0.0776**", "**27.50**", "**0.8842**", "**0.1480**"],
        ],
        col_widths_cm=[3.80, 1.45, 2.25, 1.60, 1.80, 1.85, 1.80, 1.85],
        highlight_rows=[10, 20],
        group_divider_after=[],
        left_align_cols=[0],
        font_size=8.4,
        cell_pad_v=23,
    )

    add_figure(
        doc,
        "fig6_pareto_democache_heun25.png",
        "**Figure 8: Speed–quality Pareto curves on second-order Heun-25 (SiT-XL/2, $N=64$, $W=10$).** DemoCache adapts cleanly to predictor–corrector integration without recalibration, leading PSNR and Latent RMSE at ~2.1× and ranking first across all metrics at ~2.7×.",
        width_cm=15.8,
    )

    add_h2(doc, "4.6 System Efficiency: Latency, Cache Memory, and Peak VRAM")
    add_body_p(
        doc,
        "To evaluate practical runtime and memory efficiency beyond NFE counts, we profile all methods at the matched ~2.5× operating points on an RTX 5060 (8 GB) across the same 8 showcase classes for both single-sample (`batch_size=1`, averaged sequentially) and batched (`batch_size=8`) inference using interleaved CUDA-synchronized timing, together with exact per-sample cache footprints and peak allocated GPU memory (Table 5 and Figure 9)."
    )

    add_three_line_table(
        doc,
        "**Table 5:** Interleaved steady-state GPU latency, cache footprint, and peak VRAM at ~2.5× effective NFE on RTX 5060 8 GB (8 showcase classes, SiT-XL/2 + cache without VAE). Best values among caching methods per batch size are in **bold**; shaded rows indicate DemoCache.",
        headers=["Method", "Eff.\nNFE", "Eff.\nSpeedup", "Latency\n(s/img)", "Wall\nSpeedup", "Cache\n(MiB/img)", "Peak VRAM\n(GiB)"],
        rows=[
            ["Batch Size = 1 (Single-Sample)"],
            ["Full ODE", "100.0", "1.00×", "2.291", "1.00×", "0.000", "1.326"],
            ["Reduced Steps", "40.0", "2.50×", "0.913", "2.51×", "0.000", "1.326"],
            ["Fixed Linear Extrap.", "40.0", "2.50×", "0.952", "2.41×", "**0.031**", "**1.326**"],
            ["TeaCache", "40.2", "2.48×", "0.980", "2.34×", "2.250", "1.333"],
            ["TaylorSeer", "40.0", "2.50×", "1.389", "1.65×", "126.00", "1.477"],
            ["MagCache", "40.0", "2.50×", "0.909", "2.52×", "1.125", "1.329"],
            ["DiCache", "40.5", "2.47×", "1.070", "2.14×", "5.625", "1.340"],
            ["HiCache", "40.0", "2.50×", "1.658", "1.38×", "189.00", "1.541"],
            ["SenCache", "40.0", "2.50×", "**0.895**", "**2.56×**", "1.141", "1.329"],
            ["DemoCache", "39.8", "2.52×", "1.009", "2.27×", "**0.031**", "**1.326**"],
            ["Batch Size = 8 (Batched)"],
            ["Full ODE", "100.0", "1.00×", "1.261", "1.00×", "0.000", "1.409"],
            ["Reduced Steps", "40.0", "2.50×", "0.450", "2.80×", "0.000", "1.409"],
            ["Fixed Linear Extrap.", "40.0", "2.50×", "0.466", "2.71×", "**0.031**", "**1.409**"],
            ["TeaCache", "40.2", "2.48×", "0.484", "2.61×", "2.250", "1.444"],
            ["TaylorSeer", "40.0", "2.50×", "0.717", "1.76×", "126.00", "2.402"],
            ["MagCache", "40.0", "2.50×", "**0.450**", "**2.81×**", "1.125", "1.426"],
            ["DiCache", "40.5", "2.47×", "0.568", "2.22×", "5.625", "1.471"],
            ["HiCache", "40.0", "2.50×", "0.930", "1.36×", "189.00", "2.894"],
            ["SenCache", "40.0", "2.50×", "0.498", "2.53×", "1.141", "1.426"],
            ["DemoCache", "39.8", "2.52×", "0.590", "2.14×", "**0.031**", "**1.409**"],
        ],
        col_widths_cm=[3.70, 1.80, 1.95, 2.25, 2.05, 2.35, 2.30],
        highlight_rows=[10, 21],
        group_divider_after=[],
        left_align_cols=[0],
        font_size=8.4,
        cell_pad_v=22,
    )

    add_figure(
        doc,
        "fig7_system_tradeoff_democache.png",
        "**Figure 9: System-level trade-offs at ~2.5× effective NFE (`batch_size=8`, RTX 5060 8 GB).** (a) Perceptual fidelity (inverted LPIPS, higher is better) vs. measured GPU wall-clock speedup. (b) Peak GPU VRAM and per-sample cache footprint: DemoCache adds negligible cache memory (0.031 MiB/img), whereas 28-layer block caches (TaylorSeer, HiCache) add +0.99 to +1.49 GiB.",
        width_cm=15.8,
    )

    add_body_p(
        doc,
        "Table 5 and Figure 9 highlight a three-way trade-off among visual fidelity, wall-clock latency, and GPU memory. First, compared with 28-layer block-level forecasters, caching velocity outputs yields substantial memory and speed advantages: TaylorSeer (`O=1`) and HiCache (`O=2`) store 126.0–189.0 MiB/image, more than doubling `batch_size=8` peak VRAM from 1.409 GiB to 2.402–2.894 GiB, while executing 28 `adaLN` gate modulations and polynomial evaluations on skipped steps limits wall-clock speedup to 1.76× (`0.717 s/img`) and 1.36× (`0.930 s/img`). DemoCache incurs no measurable peak VRAM overhead (0.031 MiB/image) and runs 1.22×–1.58× faster (`0.590 s/img`, 2.14× wall speedup) while achieving higher fidelity."
    )
    add_body_p(
        doc,
        "Second, in batched inference (`batch_size=8`), DemoCache's wall-clock speedup (2.14×) trails batch-synchronized or lower-variance schedules—MagCache (2.81×), Fixed Linear Extrap. (2.71×), TeaCache (2.61×), SenCache (2.53×), and DiCache (2.22×)—by 4%–24%. This gap arises from *subset-batching fragmentation*: because DemoCache triggers refreshes independently per sample (Figure 5), many intermediate steps execute small sub-batches of 1–3 samples, increasing the total number of memory-bound DiT weight loads relative to synchronized batches. At `batch_size=1`, where subset fragmentation is absent, NFE reduction converts directly into wall-clock speedup (2.27× from 2.52× NFE, 90.1% conversion efficiency), outperforming DiCache (2.14×), TaylorSeer (1.65×), and HiCache (1.38×)."
    )

    # ==================== SECTION 5: LIMITATIONS AND FUTURE WORK ====================
    add_h1(doc, "5. Limitations and Future Work")

    add_body_p(
        doc,
        "Our evaluation identifies three primary avenues for future improvement. First, **batched scheduling efficiency**: asynchronous per-sample refreshes introduce subset-batching fragmentation that narrows `batch_size=8` wall-clock gains relative to synchronized schedules. Extending DemoCache with dual-threshold coalesced refreshing—grouping near-threshold samples into steps that already trigger a network pass—or integrating cross-request continuous batching in serving pipelines could recover full GPU utilization without sacrificing adaptive quality. Second, **mild-acceleration regimes**: at ~2.1× speedup on Heun-25, fixed-stride forecasting (TaylorSeer) slightly outperforms adaptive gating in LPIPS and SSIM, suggesting hybrid strategies that transition smoothly from fixed strides to adaptive error control at higher acceleration targets. Third, **model and benchmark scale**: extending this study to 50K-image FID evaluation and large text-to-image or video Flow Matching architectures (e.g., FLUX and Wan 2.1) remains for future work."
    )

    # ==================== SECTION 6: CONCLUSION ====================
    add_h1(doc, "6. Conclusion")

    add_body_p(
        doc,
        "We presented DemoCache, a training-free adaptive feature caching method for Flow Matching ODE inference. By pairing two-anchor linear velocity extrapolation with a skip criterion derived from its second-order remainder bound—and estimating local trajectory curvature online from refresh-step residuals—DemoCache requires neither offline calibration nor internal layer caching, controlled by a single threshold $\\tau$. Across a unified benchmark against six recent caching methods on SiT-XL/2, DemoCache achieves the strongest overall fidelity across 2.1×–3.1× speedups and generalizes cleanly to second-order Heun sampling without recalibration, while our ablations and hardware profiling characterize the practical trade-offs among accuracy, memory footprint, and batched throughput."
    )

    # ==================== REFERENCES ====================
    add_h1(doc, "References")

    refs = [
        "[1] J. Ho, A. Jain, and P. Abbeel. Denoising Diffusion Probabilistic Models. In *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 6840–6851, 2020.",
        "[2] Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, and B. Poole. Score-Based Generative Modeling through Stochastic Differential Equations. In *International Conference on Learning Representations (ICLR)*, 2021.",
        "[3] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer. High-Resolution Image Synthesis with Latent Diffusion Models. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 10684–10695, 2022.",
        "[4] Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le. Flow Matching for Generative Modeling. In *International Conference on Learning Representations (ICLR)*, 2023.",
        "[5] X. Liu, C. Gong, and Q. Liu. Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. In *International Conference on Learning Representations (ICLR)*, 2023.",
        "[6] W. Peebles and S. Xie. Scalable Diffusion Models with Transformers. In *IEEE/CVF International Conference on Computer Vision (ICCV)*, pp. 4195–4205, 2023.",
        "[7] N. Ma, M. Goldstein, M. S. Albergo, N. M. Boffi, E. Vanden-Eijnden, and S. Xie. SiT: Exploring Flow and Diffusion-Based Generative Models with Scalable Interpolant Transformers. In *European Conference on Computer Vision (ECCV)*, 2024.",
        "[8] J. Ho and T. Salimans. Classifier-Free Diffusion Guidance. In *NeurIPS Workshop on Deep Generative Models and Downstream Applications*, 2021 (arXiv:2207.12598).",
        "[9] T. Salimans and J. Ho. Progressive Distillation for Fast Sampling of Diffusion Models. In *International Conference on Learning Representations (ICLR)*, 2022.",
        "[10] Y. Song, P. Dhariwal, M. Chen, and I. Sutskever. Consistency Models. In *International Conference on Machine Learning (ICML)*, 2023.",
        "[11] S. Luo, Y. Tan, L. Huang, J. Li, and H. Zhao. Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference. *arXiv preprint arXiv:2310.04378*, 2023.",
        "[12] J. Song, C. Meng, and S. Ermon. Denoising Diffusion Implicit Models. In *International Conference on Learning Representations (ICLR)*, 2021.",
        "[13] T. Karras, M. Aittala, T. Aila, and S. Laine. Elucidating the Design Space of Diffusion-Based Generative Models. In *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, pp. 26565–26577, 2022.",
        "[14] L. Liu, Y. Ren, Z. Lin, and Z. Zhao. Pseudo Numerical Methods for Diffusion Models on Manifolds. In *International Conference on Learning Representations (ICLR)*, 2022.",
        "[15] C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, and J. Zhu. DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2022.",
        "[16] C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, and J. Zhu. DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models. *arXiv preprint arXiv:2211.01095*, 2022.",
        "[17] W. Zhao, L. Bai, Y. Rao, J. Zhou, and J. Lu. UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.",
        "[18] A. Jolicoeur-Martineau, K. Li, R. Piché-Taillefer, T. Kachman, and I. Mitliagkas. Gotta Go Fast When Generating Data with Score-Based Models. *arXiv preprint arXiv:2105.14080*, 2021.",
        "[19] X. Ma, G. Fang, and X. Wang. DeepCache: Accelerating Diffusion Models for Free. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 15762–15772, 2024.",
        "[20] P. Chen, M. Shen, P. Ye, J. Cao, C. Tu, C.-S. Bouganis, Y. Zhao, and T. Chen. $\\Delta$-DiT: A Training-Free Acceleration Method Tailored for Diffusion Transformers. *arXiv preprint arXiv:2406.01125*, 2024.",
        "[21] P. Selvaraju, T. Ding, T. Chen, I. Zharkov, and L. Liang. FORA: Fast-Forward Caching in Diffusion Transformer Acceleration. *arXiv preprint arXiv:2407.01425*, 2024.",
        "[22] C. Zou, X. Liu, T. Liu, S. Huang, and L. Zhang. Accelerating Diffusion Transformers with Token-wise Feature Caching. In *International Conference on Learning Representations (ICLR)*, 2025 (arXiv:2410.05317).",
        "[23] C. Zou, X. Liu, T. Liu, S. Huang, and L. Zhang. Accelerating Diffusion Transformers with Dual Feature Caching. *arXiv preprint arXiv:2412.18911*, 2024.",
        "[24] X. Ma, G. Fang, M. B. Mi, and X. Wang. Learning-to-Cache: Accelerating Diffusion Transformer via Layer Caching. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024 (arXiv:2406.01733).",
        "[25] Y. Huang, Z. Wang, R. Gong, J. Liu, X. Zhang, J. Guo, X. Liu, and J. Zhang. HarmoniCa: Harmonizing Training and Inference for Better Feature Caching in Diffusion Transformer Acceleration. In *International Conference on Machine Learning (ICML)*, 2025 (arXiv:2410.01723).",
        "[26] F. Liu, S. Zhang, X. Wang, Y. Wei, H. Qiu, Y. Zhao, Y. Zhang, Q. Ye, and F. Wan. Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2025 (arXiv:2411.19108).",
        "[27] Z. Ma, L. Wei, F. Wang, S. Zhang, and Q. Tian. MagCache: Fast Video Generation with Magnitude-Aware Cache. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025 (arXiv:2506.09045).",
        "[28] H. Chu, W. Wu, G. Fen, and Y. Zhang. OmniCache: A Trajectory-Oriented Global Perspective on Training-Free Cache Reuse for Diffusion Transformer Models. In *IEEE/CVF International Conference on Computer Vision (ICCV)*, 2025 (arXiv:2508.16212).",
        "[29] X. Peng, C. Yan, H. Liu, R. Ma, F. Chen, X. Wang, Z. Wu, S. Liu, and M. Lin. ERTACache: Error Rectification and Timesteps Adjustment for Efficient Diffusion. In *International Conference on Learning Representations (ICLR)*, 2026 (arXiv:2508.21091).",
        "[30] H. Gao, P. Chen, F. Shi, C. Tan, Z. Liu, F. Zhao, K. Wang, and S. Lian. LeMiCa: Lexicographic Minimax Path Caching for Efficient Diffusion-Based Video Generation. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025 (arXiv:2511.00090).",
        "[31] Y. Haghighi and A. Alahi. SenCache: Accelerating Diffusion Model Inference via Sensitivity-Aware Caching. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2026 (arXiv:2602.24208).",
        "[32] H. Ye, J. Yuan, R. Xia, X. Yan, T. Chen, J. Yan, B. Shi, and B. Zhang. Training-Free Adaptive Diffusion with Bounded Difference Approximation Strategy. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024 (arXiv:2410.09873).",
        "[33] K. Kahatapitiya, H. Liu, S. He, D. Liu, M. Jia, C. Zhang, M. S. Ryoo, and T. Xie. Adaptive Caching for Faster Video Generation with Diffusion Transformers. *arXiv preprint arXiv:2411.02397*, 2024.",
        "[34] X. Zhou, D. Liang, K. Chen, T. Feng, X. Chen, H. Lin, Y. Ding, F. Tan, H. Zhao, and X. Bai. Less is Enough: Training-Free Video Diffusion Acceleration via Runtime-Adaptive Caching. *arXiv preprint arXiv:2507.02860*, 2025.",
        "[35] T. Jiang, Y. Wang, H. Ye, Z. Shao, J. Sun, J. Zhang, Z. Chen, J. Zhang, Y. Chen, and H. Li. SADA: Stability-guided Adaptive Diffusion Acceleration. In *International Conference on Machine Learning (ICML)*, 2025.",
        "[36] Z. Lv, C. Si, J. Song, Z. Yang, Y. Qiao, Z. Liu, and K.-Y. K. Wong. FasterCache: Training-Free Video Diffusion Model Acceleration with High Quality. In *International Conference on Learning Representations (ICLR)*, 2025 (arXiv:2410.19355).",
        "[37] J. Liu, C. Zou, Y. Lyu, J. Chen, and L. Zhang. From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers. In *IEEE/CVF International Conference on Computer Vision (ICCV)*, 2025 (arXiv:2503.06923).",
        "[38] Z. Yu, Z. Zou, G. Shao, C. Zhang, S. Xu, J. Huang, F. Zhao, X. Cun, and W. Zhang. AB-Cache: Training-Free Acceleration of Diffusion Models via Adams-Bashforth Cached Feature Reuse. *arXiv preprint arXiv:2504.10540*, 2025.",
        "[39] S. Zheng, L. Feng, X. Wang, Q. Zhou, P. Cai, C. Zou, J. Liu, Y. Lin, J. Chen, Y. Ma, and L. Zhang. Forecast then Calibrate: Feature Caching as ODE for Efficient Diffusion Transformers. In *AAAI Conference on Artificial Intelligence (AAAI)*, 2026 (arXiv:2508.16211).",
        "[40] L. Feng, S. Zheng, J. Liu, Y. Lin, Q. Zhou, P. Cai, X. Wang, J. Chen, C. Zou, Y. Ma, and L. Zhang. HiCache: A Plug-in Scaled-Hermite Upgrade for Taylor-Style Cache-then-Forecast Diffusion Acceleration. In *International Conference on Learning Representations (ICLR)*, 2026 (arXiv:2508.16984).",
        "[41] J. Liu, P. Cai, Q. Zhou, Y. Lin, D. Kong, B. Huang, Y. Pan, H. Xu, C. Zou, J. Tang, S. Zheng, and L. Zhang. FreqCa: Accelerating Diffusion Models via Frequency-Aware Caching. *arXiv preprint arXiv:2510.08669*, 2025.",
        "[42] J. Bu, P. Ling, Y. Zhou, Y. Wang, Y. Zang, T. Wu, D. Lin, and J. Wang. DiCache: Let Diffusion Model Determine Its Own Cache. In *International Conference on Learning Representations (ICLR)*, 2026 (arXiv:2508.17356).",
        "[43] J. Liu, C. Zou, Y. Lyu, F. Ren, S. Wang, K. Li, and L. Zhang. SpeCa: Accelerating Diffusion Transformers with Speculative Feature Caching. In *ACM International Conference on Multimedia (ACM MM)*, 2025 (arXiv:2509.11628).",
        "[44] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 586–595, 2018.",
        "[45] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE Transactions on Image Processing*, 13(4):600–612, 2004.",
        "[46] E. Hairer, S. P. Nørsett, and G. Wanner. *Solving Ordinary Differential Equations I: Nonstiff Problems* (2nd ed.). Springer-Verlag, Berlin, 1993.",
        "[47] J. Liu et al. A Survey on Cache Methods in Diffusion Models: Toward Efficient Multi-Modal Generation. *arXiv preprint arXiv:2510.19755*, 2025.",
    ]

    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.left_indent = Cm(0.75)
        pf.first_line_indent = Cm(-0.75)
        pf.space_before = Pt(0.5)
        pf.space_after = Pt(2.0)
        pf.line_spacing = 1.14
        append_rich_text(p, ref, font_name="Times New Roman", size_pt=9.0, color=DARK_TEXT)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Successfully generated: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_paper()
