#!/usr/bin/env python3
"""
AquaSonic v1.0.0 (2027) — Live WebAssembly Verification & High-DPI Screenshot Capture
Serves `crates/aquasonic-app/dist/` locally, opens AquaSonic in Playwright Chromium (WebGL2),
asserts ZERO browser/WASM console errors, and captures all 8 high-DPI real-data screenshots
into `assets/screenshots/`.
"""

import http.server
import socketserver
import threading
import time
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "crates" / "aquasonic-app" / "dist"
OUT = ROOT / "assets" / "screenshots"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIST), **kwargs)

    def log_message(self, format, *args):
        pass


def start_server():
    httpd = socketserver.TCPServer(("127.0.0.1", 0), QuietHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def capture_one(page, base_url: str, query: str, dest: Path, wait_sec: float = 4.5, click_train: bool = False):
    errors = []
    page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))
    page.on("console", lambda msg: errors.append(f"CONSOLE_ERR: {msg.text}") if msg.type == "error" else None)

    url = f"{base_url}/?{query}"
    print(f"[CAPTURE] {dest.name:30s} <- {url}")
    page.goto(url, wait_until="networkidle", timeout=30000)
    page.wait_for_selector("#loading_overlay.hidden", state="attached", timeout=20000)
    time.sleep(wait_sec)
    page.screenshot(path=str(dest))
    if errors:
        print(f"  [WARN] Console/page errors on {dest.name}: {errors}")
    return errors


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (DIST / "index.html").exists():
        raise FileNotFoundError(f"Trunk dist not found at {DIST}. Run `trunk build --release` first.")

    httpd, port = start_server()
    base_url = f"http://127.0.0.1:{port}"
    all_errors = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--enable-unsafe-swiftshader",
                    "--ignore-gpu-blocklist",
                ],
            )
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                device_scale_factor=1.5,
            )

            shots = [
                ("welcome_studio.png", "welcome=1&theme=obsidian", 3.5),
                ("hero_studio_pro.png", "demo=2&workspace=studio&autorun=1&theme=obsidian", 4.5),
                ("triton_4panel.png", "demo=2&workspace=triton&theme=ocean", 4.5),
                ("surface_3d.png", "demo=2&workspace=surface3d&theme=obsidian", 4.5),
                ("flowchart_builder.png", "demo=1&workspace=flowchart&autorun=1&theme=obsidian", 5.0),
                ("labelvis_click_qa.png", "demo=1&workspace=labelvis&autorun=1&theme=obsidian", 5.0),
                ("pamguard_bearing_time.png", "demo=2&workspace=pamguard&autorun=1&theme=ocean", 5.0),
                ("ai_studio.png", "demo=1&workspace=ai&autorun=1&theme=obsidian", 5.5),
                ("gold_standard_hub.png", "demo=1&workspace=goldstandard&autorun=1&theme=obsidian", 4.5),
                ("in_app_user_guide.png", "demo=1&workspace=guide&theme=obsidian", 4.0),
            ]
            for fname, query, wait_s in shots:
                page = context.new_page()
                errs = capture_one(page, base_url, query, OUT / fname, wait_sec=wait_s)
                all_errors.extend(errs)
                page.close()

            # Capture 4 themes for a crisp 2x2 studio theme showcase
            theme_imgs = []
            for th, demo in [("obsidian", 1), ("ocean", 2), ("light", 3), ("night", 1)]:
                page = context.new_page()
                tmp = OUT / f"_tmp_theme_{th}.png"
                errs = capture_one(page, base_url, f"demo={demo}&workspace=studio&theme={th}", tmp, wait_sec=4.0)
                all_errors.extend(errs)
                page.close()
                theme_imgs.append(Image.open(tmp).convert("RGB"))
                tmp.unlink(missing_ok=True)

            # Assemble crisp 2x2 grid for themes_and_multiwindow.png
            w, h = theme_imgs[0].size
            tw, th = w // 2, h // 2
            grid = Image.new("RGB", (w + 16, h + 16), (11, 17, 32))
            positions = [(0, 0), (tw + 16, 0), (0, th + 16), (tw + 16, th + 16)]
            for im, (x, y) in zip(theme_imgs, positions):
                grid.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x, y))
            grid.save(OUT / "themes_and_multiwindow.png", optimize=True)
            print(f"[CREATED] {(OUT / 'themes_and_multiwindow.png').name} ({grid.size})")

            browser.close()
    finally:
        httpd.shutdown()

    if all_errors:
        print(f"\n[FAIL] {len(all_errors)} console/page error(s) detected!")
        for e in all_errors:
            print(" ", e)
        raise SystemExit(1)
    print("\n[PASS] All 11 high-DPI screenshots captured with ZERO browser/WASM errors!")


if __name__ == "__main__":
    main()
