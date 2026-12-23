#!/usr/bin/env python3
"""
AquaSonic v1.0.0 (2027) — Reproducible Publication-Grade Tutorial Builder (PDF + DOCX)
Converts `docs/TUTORIAL_AND_COMPLETE_GUIDE.md` + `assets/logo.svg` + `assets/screenshots/*.png`
into:
  1. `docs/AquaSonic_v1.0.0_Complete_Tutorial.pdf` (via Playwright Chromium HTML/CSS -> PDF)
  2. `docs/AquaSonic_v1.0.0_Complete_Tutorial.docx` (via python-docx)
"""

import base64
import html
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
ASSETS = ROOT / "assets"
MD_PATH = DOCS / "TUTORIAL_AND_COMPLETE_GUIDE.md"
PDF_PATH = DOCS / "AquaSonic_v1.0.0_Complete_Tutorial.pdf"
DOCX_PATH = DOCS / "AquaSonic_v1.0.0_Complete_Tutorial.docx"


def img_to_data_uri(img_path: Path) -> str:
    data = img_path.read_bytes()
    ext = img_path.suffix.lower().lstrip(".")
    mime = "image/svg+xml" if ext == "svg" else f"image/{'jpeg' if ext == 'jpg' else ext}"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def inline_md_to_html(text: str) -> str:
    text = html.escape(text)
    # Code spans
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    # Bold + italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    # Links [label](url)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    return text


def markdown_to_html_body(md_text: str):
    lines = md_text.splitlines()
    out = []
    toc = []
    i = 0
    n = len(lines)
    in_code = False
    code_buf = []
    in_ul = False
    in_ol = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < n:
        line = lines[i]
        # Fenced code block
        if line.strip().startswith("```"):
            close_lists()
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                out.append(f"<pre><code>{html.escape(chr(10).join(code_buf))}</code></pre>")
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        stripped = line.strip()
        if not stripped:
            close_lists()
            i += 1
            continue

        if stripped == "---":
            close_lists()
            out.append("<hr/>")
            i += 1
            continue

        # Image line ![alt](relpath)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            close_lists()
            alt, rel = m_img.group(1), m_img.group(2)
            img_path = (DOCS / rel).resolve()
            if img_path.exists():
                uri = img_to_data_uri(img_path)
                out.append(
                    f'<figure class="shot"><img src="{uri}" alt="{html.escape(alt)}"/><figcaption>{html.escape(alt)}</figcaption></figure>'
                )
            i += 1
            continue

        # Headings
        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            close_lists()
            lvl = len(m_h.group(1))
            title = m_h.group(2)
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            if lvl == 2:
                toc.append((title, slug))
                out.append(f'<h2 id="{slug}" class="chapter">{inline_md_to_html(title)}</h2>')
            else:
                out.append(f'<h{lvl} id="{slug}">{inline_md_to_html(title)}</h{lvl}>')
            i += 1
            continue

        # Callout / Blockquote
        if stripped.startswith(">"):
            close_lists()
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f'<div class="callout">{inline_md_to_html(" ".join(q_lines))}</div>')
            continue

        # Markdown Table
        if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:\-|]+\|?$", lines[i + 1].strip()):
            close_lists()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            t_html = ["<table><thead><tr>"]
            for h in headers:
                t_html.append(f"<th>{inline_md_to_html(h)}</th>")
            t_html.append("</tr></thead><tbody>")
            for r in rows:
                t_html.append("<tr>" + "".join(f"<td>{inline_md_to_html(c)}</td>" for c in r) + "</tr>")
            t_html.append("</tbody></table>")
            out.append("".join(t_html))
            continue

        # Unordered list
        if stripped.startswith(("- ", "* ")):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline_md_to_html(stripped[2:])}</li>")
            i += 1
            continue

        # Ordered list
        m_ol = re.match(r"^\d+\.\s+(.*)$", stripped)
        if m_ol:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{inline_md_to_html(m_ol.group(1))}</li>")
            i += 1
            continue

        close_lists()
        out.append(f"<p>{inline_md_to_html(stripped)}</p>")
        i += 1

    close_lists()
    return "\n".join(out), toc


def build_pdf(md_text: str):
    body_html, toc = markdown_to_html_body(md_text)
    logo_uri = img_to_data_uri(ASSETS / "logo.svg")
    toc_items = "\n".join(
        f'<li><a href="#{slug}">{html.escape(title)}</a></li>' for title, slug in toc
    )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #0f172a;
    font-size: 9.8pt;
    line-height: 1.48;
    margin: 0;
  }}
  .cover {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    min-height: 245mm;
    background: linear-gradient(160deg, #0b1120 0%, #112240 55%, #0e3a5c 100%);
    color: #f8fafc;
    border-radius: 10px;
    padding: 28mm 18mm;
    box-sizing: border-box;
  }}
  .cover img {{ width: 110px; height: 110px; margin-bottom: 16px; }}
  .cover h1 {{ font-size: 28pt; margin: 6px 0; letter-spacing: 0.4px; color: #38bdf8; }}
  .cover .sub {{ font-size: 13pt; color: #cbd5e1; max-width: 440px; margin: 10px auto 24px; }}
  .cover .pill {{
    display: inline-block; padding: 5px 14px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.16); border: 1px solid rgba(56, 189, 248, 0.45);
    color: #7dd3fc; font-size: 9.5pt; margin: 4px;
  }}
  .cover .meta-box {{
    margin-top: 34px; padding: 14px 22px; background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 8px; font-size: 9.5pt; color: #e2e8f0;
    line-height: 1.7;
  }}
  .cover a {{ color: #38bdf8; text-decoration: none; }}
  .toc {{ page-break-after: always; padding-top: 6mm; }}
  .toc h2 {{ color: #0369a1; border-bottom: 2px solid #38bdf8; padding-bottom: 6px; }}
  .toc ol {{ font-size: 10.5pt; line-height: 1.85; }}
  .toc a {{ color: #0f172a; text-decoration: none; }}
  h1 {{ font-size: 18pt; color: #0c4a6e; }}
  h2.chapter {{
    font-size: 14.5pt; color: #0369a1; border-bottom: 1.6px solid #38bdf8;
    padding-bottom: 4px; margin-top: 18px; page-break-after: avoid;
  }}
  h3 {{ font-size: 11.2pt; color: #1e3a5f; margin-top: 13px; page-break-after: avoid; }}
  p {{ margin: 6px 0; }}
  code {{
    font-family: "Cascadia Code", Consolas, monospace; font-size: 8.6pt;
    background: #f1f5f9; color: #0c4a6e; padding: 1px 4px; border-radius: 3px;
  }}
  pre {{
    background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 6px;
    font-size: 8.2pt; overflow-x: auto; page-break-inside: avoid;
  }}
  pre code {{ background: none; color: inherit; padding: 0; }}
  table {{
    width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 8.5pt;
    page-break-inside: avoid;
  }}
  th {{ background: #0c4a6e; color: #ffffff; text-align: left; padding: 6px 8px; }}
  td {{ border-bottom: 1px solid #cbd5e1; padding: 5px 8px; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .callout {{
    background: #f0f9ff; border-left: 4px solid #0284c7; padding: 8px 12px;
    margin: 10px 0; border-radius: 0 6px 6px 0; font-size: 9.2pt; page-break-inside: avoid;
  }}
  figure.shot {{
    margin: 10px 0 14px; text-align: center; page-break-inside: avoid;
  }}
  figure.shot img {{
    max-width: 100%; border-radius: 6px; border: 1px solid #cbd5e1;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.14);
  }}
  figure.shot figcaption {{
    font-size: 8.4pt; color: #475569; margin-top: 4px; font-style: italic;
  }}
  ul, ol {{ margin: 5px 0 8px 18px; padding: 0; }}
  li {{ margin: 2.5px 0; }}
  hr {{ border: none; border-top: 1px solid #e2e8f0; margin: 14px 0; }}
</style>
</head>
<body>
  <section class="cover">
    <img src="{logo_uri}" alt="AquaSonic Logo"/>
    <h1>AquaSonic v1.0.0</h1>
    <div class="sub">Complete Researcher &amp; Colleague Tutorial Guide<br/>MATLAB-Independent Native Rust Bioacoustics &amp; Marine PAM Workstation</div>
    <div>
      <span class="pill">Windows • macOS • Linux</span>
      <span class="pill">Live WebAssembly App</span>
      <span class="pill">Triton • Raven • PAMGuard • BirdNET</span>
    </div>
    <div class="meta-box">
      <strong>Author:</strong> Anbu Saravanan (ORCID: 0009-0009-1770-7700)<br/>
      <strong>Version:</strong> v1.0.0 (2027) &nbsp;|&nbsp; <strong>License:</strong> MIT<br/>
      <strong>Zenodo DOI:</strong> <a href="https://doi.org/10.5281/zenodo.25562296">10.5281/zenodo.25562296</a><br/>
      <strong>Repository:</strong> <a href="https://github.com/Alphalite07/AquaSonic">https://github.com/Alphalite07/AquaSonic</a><br/>
      <strong>Live Web App:</strong> <a href="https://alphalite07.github.io/AquaSonic/">https://alphalite07.github.io/AquaSonic/</a>
    </div>
  </section>

  <section class="toc">
    <h2>Table of Contents</h2>
    <ol>{toc_items}</ol>
  </section>

  <main>
    {body_html}
  </main>
</body>
</html>
"""
    tmp_html = DOCS / "_tmp_tutorial_render.html"
    tmp_html.write_text(full_html, encoding="utf-8")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(tmp_html.as_uri(), wait_until="load")
            page.pdf(
                path=str(PDF_PATH),
                format="A4",
                print_background=True,
                display_header_footer=True,
                header_template='<div style="font-size:7.5pt;color:#64748b;width:100%;text-align:right;padding-right:16mm;">AquaSonic v1.0.0 (2027) — Complete Tutorial Guide</div>',
                footer_template='<div style="font-size:7.5pt;color:#64748b;width:100%;display:flex;justify-content:space-between;padding:0 16mm;"><span>Anbu Saravanan • DOI: 10.5281/zenodo.25562296</span><span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span></div>',
                margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"},
            )
            browser.close()
    finally:
        tmp_html.unlink(missing_ok=True)
    print(f"[PDF ] Built {PDF_PATH} ({PDF_PATH.stat().st_size / 1e6:.2f} MB)")


def build_docx(md_text: str):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    # Cover Page
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_title.add_run("\n\nAquaSonic v1.0.0 (2027)\n")
    r.bold = True
    r.font.size = Pt(28)
    r.font.color.rgb = RGBColor(0x03, 0x69, 0xA1)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = p_sub.add_run(
        "Complete Researcher & Colleague Tutorial Guide\n"
        "MATLAB-Independent Native Rust Bioacoustics & Marine PAM Workstation\n\n"
        "Author: Anbu Saravanan (ORCID: 0009-0009-1770-7700)\n"
        "Zenodo DOI: 10.5281/zenodo.25562296\n"
        "GitHub: https://github.com/Alphalite07/AquaSonic\n"
        "Live Web App: https://alphalite07.github.io/AquaSonic/"
    )
    rs.font.size = Pt(11.5)
    doc.add_page_break()

    lines = md_text.splitlines()
    i = 0
    n = len(lines)
    in_code = False
    code_buf = []

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                p = doc.add_paragraph()
                rc = p.add_run("\n".join(code_buf))
                rc.font.name = "Consolas"
                rc.font.size = Pt(8.5)
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue
        if not stripped or stripped == "---":
            i += 1
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            alt, rel = m_img.group(1), m_img.group(2)
            img_path = (DOCS / rel).resolve()
            if img_path.exists():
                doc.add_picture(str(img_path), width=Inches(6.2))
                cap = doc.add_paragraph(alt)
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.runs[0].italic = True
                cap.runs[0].font.size = Pt(9)
            i += 1
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            lvl = min(len(m_h.group(1)), 3)
            doc.add_heading(m_h.group(2), level=lvl)
            i += 1
            continue

        if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:\-|]+\|?$", lines[i + 1].strip()):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
            tbl.style = "Light Grid Accent 1"
            for ci, h in enumerate(headers):
                tbl.rows[0].cells[ci].text = re.sub(r"[`*]", "", h)
            for ri, rdata in enumerate(rows):
                for ci, val in enumerate(rdata[: len(headers)]):
                    tbl.rows[ri + 1].cells[ci].text = re.sub(r"[`*]", "", val)
            continue

        clean = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", stripped)
        clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", clean).replace("`", "")
        if stripped.startswith(("- ", "* ")):
            doc.add_paragraph(clean[2:], style="List Bullet")
        elif re.match(r"^\d+\.\s+", stripped):
            doc.add_paragraph(re.sub(r"^\d+\.\s+", "", clean), style="List Number")
        elif stripped.startswith(">"):
            p = doc.add_paragraph(clean.lstrip("> ").strip())
            p.runs[0].italic = True
        else:
            doc.add_paragraph(clean)
        i += 1

    doc.save(str(DOCX_PATH))
    print(f"[DOCX] Built {DOCX_PATH} ({DOCX_PATH.stat().st_size / 1e6:.2f} MB)")


def main():
    md_text = MD_PATH.read_text(encoding="utf-8")
    build_pdf(md_text)
    build_docx(md_text)


if __name__ == "__main__":
    main()
