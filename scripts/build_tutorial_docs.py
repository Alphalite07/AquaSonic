#!/usr/bin/env python3
"""
Soniclet v1.0.0 (2027) — Reproducible Publication-Grade Documentation Builder (3 PDFs + DOCX)
Builds in one command (using atomic .tmp writes) and syncs PDFs into `ui/public/docs/`:
  1. `docs/Tutorial.pdf` (from `docs/Tutorial.md`)
  2. `docs/Tutorial.docx` (from `docs/Tutorial.md`)
  3. `docs/Verification_Dossier.pdf` (from `docs/Verification_Dossier.md`)
  4. `docs/Engineering_Chronicle.pdf` (from `docs/Engineering_Chronicle.md`)
"""

import base64
import html
import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
ASSETS = ROOT / "assets"
UI_PUBLIC_DOCS = ROOT / "ui" / "public" / "docs"

MD_PATH = DOCS / "Tutorial.md"
PDF_PATH = DOCS / "Tutorial.pdf"
DOCX_PATH = DOCS / "Tutorial.docx"

DOSSIER_MD_PATH = DOCS / "Verification_Dossier.md"
DOSSIER_PDF_PATH = DOCS / "Verification_Dossier.pdf"

CHRONICLE_MD_PATH = DOCS / "Engineering_Chronicle.md"
CHRONICLE_PDF_PATH = DOCS / "Engineering_Chronicle.pdf"


def img_to_data_uri(img_path: Path) -> str:
    data = img_path.read_bytes()
    ext = img_path.suffix.lower().lstrip(".")
    mime = "image/svg+xml" if ext == "svg" else f"image/{'jpeg' if ext == 'jpg' else ext}"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def inline_md_to_html(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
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

        if stripped.startswith(">"):
            close_lists()
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f'<div class="callout">{inline_md_to_html(" ".join(q_lines))}</div>')
            continue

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


BASE_CSS = """
  @page {
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
  }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #0f172a;
    font-size: 9.6pt;
    line-height: 1.46;
    margin: 0;
  }
  .cover {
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
    padding: 26mm 18mm;
    box-sizing: border-box;
  }
  .cover.metrology {
    background: linear-gradient(155deg, #050b18 0%, #0a192f 52%, #0f294a 100%);
    border: 1.5px solid rgba(56, 189, 248, 0.35);
  }
  .cover.chronicle {
    background: linear-gradient(155deg, #090d16 0%, #111827 50%, #1e293b 100%);
    border: 1.5px solid rgba(52, 211, 153, 0.38);
  }
  .cover.chronicle h1 { font-size: 24pt; color: #f8fafc; }
  .cover.chronicle .kicker { color: #34d399; }
  .cover.chronicle .pill {
    background: rgba(52, 211, 153, 0.14); border-color: rgba(52, 211, 153, 0.45);
    color: #6ee7b7;
  }
  .cover .kicker {
    font-size: 8.5pt;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    color: #fbbf24;
    font-weight: 700;
    margin-bottom: 10px;
  }
  .cover img { width: 108px; height: 108px; margin-bottom: 14px; }
  .cover h1 { font-size: 26pt; margin: 6px 0; letter-spacing: 0.4px; color: #38bdf8; }
  .cover.metrology h1 { font-size: 24pt; color: #f8fafc; }
  .cover .sub { font-size: 12.2pt; color: #cbd5e1; max-width: 470px; margin: 10px auto 20px; }
  .cover .pill {
    display: inline-block; padding: 5px 13px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.16); border: 1px solid rgba(56, 189, 248, 0.45);
    color: #7dd3fc; font-size: 9pt; margin: 4px;
  }
  .cover.metrology .pill {
    background: rgba(251, 191, 36, 0.12); border-color: rgba(251, 191, 36, 0.45);
    color: #fde68a;
  }
  .cover .kpi-strip {
    display: flex; justify-content: center; gap: 12px; margin-top: 20px; flex-wrap: wrap;
  }
  .cover .kpi {
    background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 8px; padding: 10px 14px; min-width: 112px;
  }
  .cover .kpi .val { font-size: 12pt; font-weight: 700; color: #34d399; font-family: "Cascadia Code", Consolas, monospace; }
  .cover .kpi .lbl { font-size: 7.6pt; color: #94a3b8; margin-top: 2px; }
  .cover .meta-box {
    margin-top: 28px; padding: 14px 22px; background: rgba(15, 23, 42, 0.62);
    border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 8px; font-size: 9.2pt; color: #e2e8f0;
    line-height: 1.68;
  }
  .cover a { color: #38bdf8; text-decoration: none; }
  .toc { page-break-after: always; padding-top: 6mm; }
  .toc h2 { color: #0369a1; border-bottom: 2px solid #38bdf8; padding-bottom: 6px; }
  .toc ol { font-size: 10.2pt; line-height: 1.82; }
  .toc a { color: #0f172a; text-decoration: none; }
  h1 { font-size: 17.5pt; color: #0c4a6e; }
  h2.chapter {
    font-size: 14pt; color: #0369a1; border-bottom: 1.6px solid #38bdf8;
    padding-bottom: 4px; margin-top: 18px; page-break-after: avoid;
  }
  h3 { font-size: 11pt; color: #1e3a5f; margin-top: 12px; page-break-after: avoid; }
  p { margin: 5.5px 0; }
  code {
    font-family: "Cascadia Code", Consolas, monospace; font-size: 8.3pt;
    background: #f1f5f9; color: #0c4a6e; padding: 1px 4px; border-radius: 3px;
  }
  pre {
    background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 6px;
    font-size: 8.1pt; overflow-x: auto; white-space: pre-wrap; word-break: break-word; page-break-inside: avoid;
  }
  pre code { background: none; color: inherit; padding: 0; }
  table {
    width: 100%; border-collapse: collapse; margin: 9px 0; font-size: 8.2pt;
    page-break-inside: avoid;
  }
  th { background: #0c4a6e; color: #ffffff; text-align: left; padding: 5.5px 7px; }
  td { border-bottom: 1px solid #cbd5e1; padding: 4.8px 7px; vertical-align: top; }
  tr:nth-child(even) td { background: #f8fafc; }
  .callout {
    background: #f0f9ff; border-left: 4px solid #0284c7; padding: 8px 12px;
    margin: 9px 0; border-radius: 0 6px 6px 0; font-size: 9pt; page-break-inside: avoid;
  }
  figure.shot {
    margin: 10px 0 14px; text-align: center; page-break-inside: avoid;
  }
  figure.shot img {
    max-width: 100%; border-radius: 6px; border: 1px solid #cbd5e1;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.14);
  }
  figure.shot figcaption {
    font-size: 8.4pt; color: #475569; margin-top: 4px; font-style: italic;
  }
  ul, ol { margin: 5px 0 8px 18px; padding: 0; }
  li { margin: 2.5px 0; }
  hr { border: none; border-top: 1px solid #e2e8f0; margin: 13px 0; }
"""


def render_pdf(browser, html_content: str, out_pdf: Path, header_label: str, tmp_name: str):
    tmp_html = DOCS / tmp_name
    tmp_pdf = out_pdf.with_suffix(".tmp.pdf")
    tmp_html.write_text(html_content, encoding="utf-8")
    try:
        page = browser.new_page()
        page.goto(tmp_html.as_uri(), wait_until="load")
        page.pdf(
            path=str(tmp_pdf),
            format="A4",
            print_background=True,
            display_header_footer=True,
            header_template=f'<div style="font-size:7.5pt;color:#64748b;width:100%;text-align:right;padding-right:16mm;">{html.escape(header_label)}</div>',
            footer_template='<div style="font-size:7.5pt;color:#64748b;width:100%;display:flex;justify-content:space-between;padding:0 16mm;"><span>Anbu Saravanan • ORCID: 0009-0009-1770-7700 • DOI: 10.5281/zenodo.25562296</span><span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span></div>',
            margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"},
        )
        page.close()
        tmp_pdf.replace(out_pdf)
    finally:
        tmp_html.unlink(missing_ok=True)
        tmp_pdf.unlink(missing_ok=True)
    print(f"[PDF ] Built {out_pdf} ({out_pdf.stat().st_size / 1e6:.2f} MB)")


def build_tutorial_html(md_text: str) -> str:
    body_html, toc = markdown_to_html_body(md_text)
    logo_uri = img_to_data_uri(ASSETS / "logo.svg")
    toc_items = "\n".join(
        f'<li><a href="#{slug}">{html.escape(title)}</a></li>' for title, slug in toc
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>{BASE_CSS}</style>
</head>
<body>
  <section class="cover">
    <img src="{logo_uri}" alt="Soniclet Logo"/>
    <h1>Soniclet v1.0.0</h1>
    <div class="sub">Complete Researcher Tutorial Guide<br/>MATLAB-Independent Bioacoustics &amp; Marine PAM Workstation</div>
    <div>
      <span class="pill">Windows • macOS • Linux</span>
      <span class="pill">Tauri v2 + React 19 + WebGL2</span>
      <span class="pill">Triton • Raven • PAMGuard • ROCCA • BirdNET</span>
    </div>
    <div class="meta-box">
      <strong>Author:</strong> Anbu Saravanan (ORCID: 0009-0009-1770-7700)<br/>
      <strong>Version:</strong> v1.0.0 (2027) &nbsp;|&nbsp; <strong>License:</strong> MIT<br/>
      <strong>Zenodo DOI:</strong> <a href="https://doi.org/10.5281/zenodo.25562296">10.5281/zenodo.25562296</a><br/>
      <strong>Repository:</strong> <a href="https://github.com/Alphalite07/Soniclet">https://github.com/Alphalite07/Soniclet</a><br/>
      <strong>Live Web App:</strong> <a href="https://alphalite07.github.io/Soniclet/">https://alphalite07.github.io/Soniclet/</a>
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


def build_dossier_html(md_text: str) -> str:
    body_html, toc = markdown_to_html_body(md_text)
    logo_uri = img_to_data_uri(ASSETS / "logo.svg")
    toc_items = "\n".join(
        f'<li><a href="#{slug}">{html.escape(title)}</a></li>' for title, slug in toc
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>{BASE_CSS}</style>
</head>
<body>
  <section class="cover metrology">
    <img src="{logo_uri}" alt="Soniclet Logo"/>
    <div class="kicker">Formal Metrology &amp; Scientific Audit Report</div>
    <h1>Soniclet v1.0.0 (2027)<br/>Verification Dossier</h1>
    <div class="sub">Independent Cross-Software Quantitative Verification on Real NOAA DCLDE, SanctSound, Scripps HARP, Cornell BirdNET &amp; scikit-maad Bioacoustic Recordings</div>
    <div>
      <span class="pill">12/12 Live 1-to-1 Cross-Tool Proof</span>
      <span class="pill">10/10 Live Self-Test</span>
      <span class="pill">ISO 18405 / MANTA HMS</span>
      <span class="pill">98/98 Passing Tests</span>
    </div>
    <div class="kpi-strip">
      <div class="kpi"><div class="val">7.105e-15 dB</div><div class="lbl">Welch PSD vs SciPy/Triton</div></div>
      <div class="kpi"><div class="val">1.421e-14 dB</div><div class="lbl">Real HARP .tf Parity</div></div>
      <div class="kpi"><div class="val">5.059e-12 dB</div><div class="lbl">ISO 18405 SPL / SEL</div></div>
      <div class="kpi"><div class="val">5.960e-08</div><div class="lbl">ONNX Runtime Parity</div></div>
    </div>
    <div class="meta-box">
      <strong>Author:</strong> Anbu Saravanan (ORCID: 0009-0009-1770-7700)<br/>
      <strong>Version:</strong> v1.0.0 (2027) &nbsp;|&nbsp; <strong>License:</strong> MIT &nbsp;|&nbsp; <strong>Audit Status:</strong> ALL CHECKS PASS<br/>
      <strong>Zenodo DOI:</strong> <a href="https://doi.org/10.5281/zenodo.25562296">10.5281/zenodo.25562296</a><br/>
      <strong>Repository:</strong> <a href="https://github.com/Alphalite07/Soniclet">https://github.com/Alphalite07/Soniclet</a><br/>
      <strong>Live Web App:</strong> <a href="https://alphalite07.github.io/Soniclet/">https://alphalite07.github.io/Soniclet/</a>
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


def build_chronicle_html(md_text: str) -> str:
    body_html, toc = markdown_to_html_body(md_text)
    logo_uri = img_to_data_uri(ASSETS / "logo.svg")
    toc_items = "\n".join(
        f'<li><a href="#{slug}">{html.escape(title)}</a></li>' for title, slug in toc
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>{BASE_CSS}</style>
</head>
<body>
  <section class="cover chronicle">
    <img src="{logo_uri}" alt="Soniclet Logo"/>
    <div class="kicker">Complete Engineering Chronicle &amp; Architectural Defense</div>
    <h1>Soniclet v1.0.0 (2027)<br/>Engineering Chronicle</h1>
    <div class="sub">Genesis, Tauri v2 + React 19 + WebGL2 + React Flow Architecture, Arabian Sea &amp; Regional Marine Suite, 6 Visual Benchmarks, Honest Limitations &amp; 18-Question Viva Q&amp;A</div>
    <div>
      <span class="pill">11-Crate Rust Core</span>
      <span class="pill">98/98 Passing Tests</span>
      <span class="pill">12/12 1-to-1 Proof</span>
      <span class="pill">69 Verified References</span>
    </div>
    <div class="kpi-strip">
      <div class="kpi"><div class="val">5.7x–25.5x</div><div class="lbl">Faster vs Python/SciPy</div></div>
      <div class="kpi"><div class="val">3.7x–4.9x</div><div class="lbl">Less Peak RAM</div></div>
      <div class="kpi"><div class="val">93.1% / 1.00</div><div class="lbl">2D CNN Acc / ROC-AUC</div></div>
      <div class="kpi"><div class="val">7.105e-15 dB</div><div class="lbl">Triton / SciPy Parity</div></div>
    </div>
    <div class="meta-box">
      <strong>Author:</strong> Anbu Saravanan (ORCID: 0009-0009-1770-7700)<br/>
      <strong>Version:</strong> v1.0.0 (2027) &nbsp;|&nbsp; <strong>License:</strong> MIT &nbsp;|&nbsp; <strong>Verification:</strong> 20 Real-Data Benchmarks<br/>
      <strong>Zenodo DOI:</strong> <a href="https://doi.org/10.5281/zenodo.25562296">10.5281/zenodo.25562296</a><br/>
      <strong>Repository:</strong> <a href="https://github.com/Alphalite07/Soniclet">https://github.com/Alphalite07/Soniclet</a><br/>
      <strong>Live Web App:</strong> <a href="https://alphalite07.github.io/Soniclet/">https://alphalite07.github.io/Soniclet/</a>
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


def build_docx(md_text: str):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_title.add_run("\n\nSoniclet v1.0.0 (2027)\n")
    r.bold = True
    r.font.size = Pt(28)
    r.font.color.rgb = RGBColor(0x03, 0x69, 0xA1)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = p_sub.add_run(
        "Complete Researcher Tutorial Guide\n"
        "MATLAB-Independent Bioacoustics & Marine PAM Workstation\n\n"
        "Author: Anbu Saravanan (ORCID: 0009-0009-1770-7700)\n"
        "Zenodo DOI: 10.5281/zenodo.25562296\n"
        "GitHub: https://github.com/Alphalite07/Soniclet\n"
        "Live Web App: https://alphalite07.github.io/Soniclet/"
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

    tmp_docx = DOCX_PATH.with_suffix(".tmp.docx")
    doc.save(str(tmp_docx))
    tmp_docx.replace(DOCX_PATH)
    print(f"[DOCX] Built {DOCX_PATH} ({DOCX_PATH.stat().st_size / 1e6:.2f} MB)")


def main():
    tutorial_md = MD_PATH.read_text(encoding="utf-8")
    dossier_md = DOSSIER_MD_PATH.read_text(encoding="utf-8")
    chronicle_md = CHRONICLE_MD_PATH.read_text(encoding="utf-8")

    tutorial_html = build_tutorial_html(tutorial_md)
    dossier_html = build_dossier_html(dossier_md)
    chronicle_html = build_chronicle_html(chronicle_md)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        render_pdf(
            browser,
            tutorial_html,
            PDF_PATH,
            "Soniclet v1.0.0 (2027) — Complete Tutorial Guide",
            "_tmp_tutorial_render.html",
        )
        render_pdf(
            browser,
            dossier_html,
            DOSSIER_PDF_PATH,
            "Soniclet v1.0.0 (2027) — Verification Dossier",
            "_tmp_dossier_render.html",
        )
        render_pdf(
            browser,
            chronicle_html,
            CHRONICLE_PDF_PATH,
            "Soniclet v1.0.0 (2027) — Engineering Chronicle",
            "_tmp_chronicle_render.html",
        )
        browser.close()

    build_docx(tutorial_md)

    # Sync built PDFs into ui/public/docs/ atomically
    UI_PUBLIC_DOCS.mkdir(parents=True, exist_ok=True)
    for pdf in (PDF_PATH, DOSSIER_PDF_PATH, CHRONICLE_PDF_PATH):
        dest = UI_PUBLIC_DOCS / pdf.name
        tmp = dest.with_suffix(".tmp.pdf")
        shutil.copy2(pdf, tmp)
        tmp.replace(dest)
        print(f"[SYNC] Copied {pdf.name} -> {dest}")


if __name__ == "__main__":
    main()
