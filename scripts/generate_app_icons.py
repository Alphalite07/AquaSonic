#!/usr/bin/env python3
"""
AquaSonic v1.0.0 (2027) — Native App Icon Generator
Rasterizes `assets/logo.svg` via Playwright Chromium at high DPI (transparent background,
crisp anti-aliased vector curves) into:
  - `assets/logo.png` (512x512 RGBA)
  - `assets/logo.ico` (multi-resolution 16, 24, 32, 48, 64, 128, 256 px RGBA)
"""

from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SVG_PATH = ROOT / "assets" / "logo.svg"
PNG_PATH = ROOT / "assets" / "logo.png"
ICO_PATH = ROOT / "assets" / "logo.ico"

ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def main() -> None:
    svg_text = SVG_PATH.read_text(encoding="utf-8")
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 512px;
    height: 512px;
    background: transparent;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  svg {{
    width: 512px;
    height: 512px;
    display: block;
  }}
</style>
</head>
<body>
{svg_text}
</body>
</html>
"""

    with sync_playwright() as p:
        browser = p.chromium.launch()
        # Render at 2x device scale factor (1024x1024) then Lanczos downsample to 512x512 for razor-sharp AA
        page = browser.new_page(viewport={"width": 512, "height": 512}, device_scale_factor=2)
        page.set_content(html, wait_until="load")
        raw_png = page.screenshot(omit_background=True, clip={"x": 0, "y": 0, "width": 512, "height": 512})
        browser.close()

    tmp_1024 = ROOT / "assets" / "_logo_1024_tmp.png"
    tmp_1024.write_bytes(raw_png)
    try:
        with Image.open(tmp_1024) as im:
            im = im.convert("RGBA")
            im_512 = im.resize((512, 512), Image.Resampling.LANCZOS)
            im_512.save(PNG_PATH, format="PNG", optimize=True)
            im_512.save(ICO_PATH, format="ICO", sizes=ICO_SIZES)
    finally:
        if tmp_1024.exists():
            tmp_1024.unlink()

    with Image.open(PNG_PATH) as check_png:
        print(f"Generated {PNG_PATH}: {check_png.size} {check_png.mode} ({PNG_PATH.stat().st_size:,} bytes)")
    with Image.open(ICO_PATH) as check_ico:
        sizes_in_ico = sorted(check_ico.ico.sizes()) if hasattr(check_ico, "ico") else ICO_SIZES
        print(f"Generated {ICO_PATH}: sizes={sizes_in_ico} ({ICO_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
