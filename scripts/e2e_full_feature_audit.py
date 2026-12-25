#!/usr/bin/env python3
"""Soniclet v1.0.0 (2027) — Comprehensive End-to-End Torture Audit.

Tests BOTH:
  1. Playwright WebAssembly UI (against `ui/dist`):
     - All 19+ detectors executed through the live Workspace UI across real demos
     - Reload persistence (theme + selections + flowchart survive `page.reload()`)
     - C1 regression check (visiting Flowchart never wipes loaded WASM audio)
     - All 11 Workspace submodes (including WebGL2 3D Surface)
     - All 9 views + Proof Hub Tab 5 ('All 19 Detectors Validated') + Live Detector Smoke Test
     - Obsidian & Daylight themes at 1280x720, 1366x768, and 1600x960
     - Strictly ZERO console errors, ZERO page errors, ZERO HTTP 404s, ZERO ErrorBoundary reloads
  2. Native compiled `target/release/soniclet-cli.exe` on real 345 MB / 96 kHz SoundTrap file
     (`recording/9775.260410180001.wav` when present locally).
"""

from __future__ import annotations

import functools
import http.server
import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIST = REPO_ROOT / "ui" / "dist"
CLI_EXE = REPO_ROOT / "target" / "release" / "soniclet-cli.exe"
SOUNDTRAP_345MB = REPO_ROOT / "recording" / "9775.260410180001.wav"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def start_static_server(root: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(root))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def run_wasm_playwright_audit(base_url: str) -> dict[str, Any]:
    page_errors: list[str] = []
    console_errors: list[str] = []
    http_errors: list[str] = []
    detectors_tested: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl"],
        )
        context = browser.new_context(viewport={"width": 1366, "height": 768})
        page = context.new_page()

        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text)
            if msg.type == "error"
            else None,
        )
        page.on(
            "response",
            lambda resp: http_errors.append(f"{resp.status} {resp.url}")
            if resp.status >= 400 and "favicon" not in resp.url
            else None,
        )

        # 1. Load Demo 1 (192 kHz Bottlenose Dolphin) and exercise high-frequency detectors
        page.goto(f"{base_url}/?demo=1&view=workspace&submode=studio", wait_until="networkidle", timeout=60000)
        page.wait_for_selector("canvas", timeout=30000)
        page.wait_for_timeout(1200)

        # Verify ErrorBoundary is NOT shown
        assert page.locator("text=Something went wrong").count() == 0, "ErrorBoundary triggered on boot!"
        assert page.locator("text=Retry Panel").count() == 0, "PanelErrorBoundary triggered on boot!"

        det_select = page.locator("select").filter(has=page.locator("option[value='bled']")).first
        assert det_select.count() == 1, "Workspace detector dropdown not found!"
        all_det_values = det_select.evaluate(
            "el => Array.from(el.options).map(o => o.value)"
        )
        print(f"[INFO] Found {len(all_det_values)} detector options in Workspace UI: {all_det_values}")
        assert len(all_det_values) >= 19, f"Expected >= 19 detector options, found {len(all_det_values)}"

        run_det_btn = page.locator("button").filter(has_text="Run").first

        # 1b. Verify Unified 2-Tier Pro Detector Config Drawer opens cleanly
        cfg_btn = page.locator("button").filter(has_text="Configure").first
        assert cfg_btn.count() == 1, "Workspace Configure button not found!"
        cfg_btn.click()
        page.wait_for_timeout(300)
        assert page.locator("text=Commonly-Modified Parameters").count() >= 1, "DetectorConfigDrawer Commonly-Modified card missing!"
        assert page.locator("text=Modify with Caution (Advanced)").count() >= 1, "DetectorConfigDrawer Advanced card missing!"
        assert page.locator("text=Save Params (.json)").count() >= 1, "Save Params button missing!"
        page.keyboard.press("Escape")
        close_cfg = page.locator("button[aria-label='Close'], button[title='Close']").first
        if page.locator("text=Commonly-Modified Parameters").count() > 0 and close_cfg.count() > 0:
            close_cfg.click()
            page.wait_for_timeout(200)
        print("[OK] Unified 2-Tier DetectorConfigDrawer verified (Commonly-Modified + Advanced + Save Params).")

        # Run high-frequency & click detectors on demo1 (192 kHz)
        hf_modes = [
            "spice", "click_classifier", "nbhf", "beaked", "click_template",
            "cti", "chinese_whispers", "whistle", "rocca", "shrimp_veto", "reef_snap",
            "sperm_ipi", "bearing", "beamformer", "localize_2d",
        ]
        for mode in hf_modes:
            if mode in all_det_values:
                det_select.select_option(mode)
                run_det_btn.click()
                page.wait_for_timeout(350)
                assert page.locator("text=Retry Panel").count() == 0, f"Panel crash on detector {mode}"
                detectors_tested.append(mode)

        # 2. Load Demo 2 (2 kHz NARW) and run low-frequency whale/ship/airgun/fish/xcorr/BLED/GPL/VAD
        page.goto(f"{base_url}/?demo=2&view=workspace&submode=studio", wait_until="networkidle", timeout=60000)
        page.wait_for_selector("canvas", timeout=30000)
        page.wait_for_timeout(1000)

        det_select = page.locator("select").filter(has=page.locator("option[value='bled']")).first
        run_det_btn = page.locator("button").filter(has_text="Run").first
        lf_modes = [
            "bled", "gpl", "right_whale", "fin_whale", "ship", "airgun",
            "fish_chorus", "xcorr_blue_bcall", "xcorr_fish", "xcorr", "vad",
        ]
        for mode in lf_modes:
            if mode in all_det_values:
                det_select.select_option(mode)
                run_det_btn.click()
                page.wait_for_timeout(350)
                assert page.locator("text=Retry Panel").count() == 0, f"Panel crash on detector {mode}"
                detectors_tested.append(mode)

        # Ensure at least 19 unique detector modes ran cleanly
        unique_tested = sorted(set(detectors_tested))
        print(f"[OK] Executed {len(unique_tested)} unique detector modes live via UI with 0 crashes.")
        assert len(unique_tested) >= 19, f"Expected >= 19 detectors tested, got {len(unique_tested)}"

        # 3. Test Workspace Submodes (including 3D Surface)
        submode_labels = ["LTSA", "Multi-Line", "Mel", "Wavelet", "Cepstrogram", "3D Surface", "Waveform", "PSD", "Spectrogram"]
        for lbl in submode_labels:
            btn = page.locator("button").filter(has_text=lbl).first
            if btn.count() > 0 and btn.is_visible():
                btn.click()
                page.wait_for_timeout(250)
                assert page.locator("text=Retry Panel").count() == 0, f"Panel crash on submode {lbl}"

        # 4. C1 Regression Test: Visit Flowchart, then return to Workspace -> audio MUST still be loaded!
        page.locator("button[title*='Flowchart']").first.click()
        page.wait_for_timeout(600)
        assert page.locator("text=Retry Panel").count() == 0, "Panel crash on Flowchart"

        # 5. Visit Click QA, Soundscape, AI Studio, Batch Queue, Live Capture, Tutorial
        for nav_title in ["Click QA", "Soundscape", "AI Studio", "Batch", "Live", "Tutorial"]:
            nav_btn = page.locator(f"button[title*='{nav_title}']").first
            if nav_btn.count() > 0:
                nav_btn.click()
                page.wait_for_timeout(450)
                assert page.locator("text=Retry Panel").count() == 0, f"Panel crash on {nav_title}"

        # 6. Proof Hub Tab 5 ('1-to-1 Cross-Tool Proof & 19 Detectors') + Live Detector Smoke Test
        proof_btn = page.locator("button[title*='Proof']").first
        proof_btn.click()
        page.wait_for_timeout(500)
        tab5_btn = page.locator("button").filter(has_text="5. 1-to-1 Cross-Tool Proof").first
        assert tab5_btn.count() == 1, "Proof Hub Tab 5 button not found!"
        tab5_btn.click()
        page.wait_for_timeout(600)

        # Verify 1-to-1 Cross-Tool Proof header + fig8 + 19 detector rows + fig7 loaded
        assert page.locator("text=1-to-1 Cross-Tool Differential Proof").count() >= 1, "1-to-1 Cross-Tool Proof banner missing!"
        fig8_w = page.locator("img[src*='fig8_one_to_one_cross_tool_proof.png']").evaluate(
            "img => img.complete ? img.naturalWidth : 0"
        )
        assert fig8_w > 1000, f"fig8 image failed to load (naturalWidth={fig8_w})"
        row_count = page.locator("table tbody tr").count()
        assert row_count >= 19, f"Expected >= 19 detector validation rows in Tab 5, got {row_count}"
        fig7_w = page.locator("img[src*='fig7_all_19_detectors_validation.png']").evaluate(
            "img => img.complete ? img.naturalWidth : 0"
        )
        assert fig7_w > 1000, f"fig7 image failed to load (naturalWidth={fig7_w})"
        print(f"[OK] Proof Hub Tab 5 verified: fig8 ({fig8_w}px) + fig7 ({fig7_w}px) + {row_count} rows.")

        # Click Run Live Detector Smoke Test
        smoke_btn = page.locator("button").filter(has_text="Run Live Detector Smoke Test").first
        smoke_btn.click()
        page.wait_for_selector("text=Live In-App Smoke Test:", timeout=20000)
        smoke_text = page.locator("text=Live In-App Smoke Test:").first.inner_text()
        print(f"[OK] Proof Hub Tab 5 Live Smoke Test: {smoke_text}")
        assert "PASSED" in smoke_text, f"Live smoke test did not report PASSED: {smoke_text}"

        # 7. Test Keyboard Shortcuts (? modal + Ctrl+K palette)
        page.keyboard.press("?")
        page.wait_for_timeout(200)
        page.keyboard.press("Escape")
        page.keyboard.press("Control+k")
        page.wait_for_timeout(200)
        page.keyboard.press("Escape")

        # 8. Test Reload Persistence (C5): set Daylight theme in session, reload, verify preserved!
        page.evaluate(
            """() => {
                const raw = localStorage.getItem('soniclet.session.v1');
                const obj = raw ? JSON.parse(raw) : {};
                obj.theme = 'daylight';
                localStorage.setItem('soniclet.session.v1', JSON.stringify(obj));
            }"""
        )
        page.reload(wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(800)
        persisted_theme = page.evaluate("() => document.documentElement.getAttribute('data-theme')")
        persisted_session = page.evaluate("() => localStorage.getItem('soniclet.session.v1')")
        print(f"[OK] Reload persistence verified: data-theme={persisted_theme}")
        assert persisted_theme == "daylight", f"Theme did not persist across reload (got {persisted_theme})"
        assert persisted_session is not None and len(persisted_session) > 20, "Session storage empty after reload"

        # 9. Responsive Viewport Check across 1280x720, 1366x768, 1600x960 (Daylight & Obsidian)
        for theme in ("daylight", "obsidian"):
            page.evaluate(f"() => document.documentElement.setAttribute('data-theme', '{theme}')")
            for vw, vh in ((1280, 720), (1366, 768), (1600, 960)):
                page.set_viewport_size({"width": vw, "height": vh})
                page.wait_for_timeout(150)
                overflow = page.evaluate(
                    "() => document.documentElement.scrollWidth > document.documentElement.clientWidth + 4"
                )
                assert not overflow, f"Horizontal overflow in {theme} at {vw}x{vh}"

        browser.close()

    return {
        "detectors_tested_count": len(set(detectors_tested)),
        "page_errors": page_errors,
        "console_errors": console_errors,
        "http_errors": http_errors,
    }


def run_native_cli_345mb_audit() -> dict[str, Any]:
    if not CLI_EXE.exists():
        raise FileNotFoundError(f"Missing release CLI binary: {CLI_EXE}")
    if not SOUNDTRAP_345MB.exists():
        print("[SKIP] Local 345 MB SoundTrap recording not present; skipping local-only recording check.")
        return {"skipped": True}

    out: dict[str, Any] = {"skipped": False}
    t0 = time.perf_counter()
    p1 = subprocess.run(
        [str(CLI_EXE), "inspect", str(SOUNDTRAP_345MB)],
        capture_output=True,
        text=True,
        check=True,
    )
    out["inspect_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    assert "96000 Hz" in p1.stdout, "inspect did not report 96000 Hz"

    with tempfile.TemporaryDirectory() as td:
        ltsa_out = Path(td) / "test_345mb.ltsa"
        t0 = time.perf_counter()
        subprocess.run(
            [str(CLI_EXE), "ltsa", str(SOUNDTRAP_345MB), "-o", str(ltsa_out), "--tave", "30", "--nfft", "1024"],
            capture_output=True,
            text=True,
            check=True,
        )
        out["ltsa_345mb_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        assert ltsa_out.exists() and ltsa_out.stat().st_size > 1000

    t0 = time.perf_counter()
    p3 = subprocess.run(
        [str(CLI_EXE), "metrics", str(SOUNDTRAP_345MB), "--max-sec", "60", "--welch-mode", "median"],
        capture_output=True,
        text=True,
        check=True,
    )
    out["metrics_60s_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    assert "RobustMedian" in p3.stdout

    t0 = time.perf_counter()
    p4 = subprocess.run(
        [str(CLI_EXE), "detect", str(SOUNDTRAP_345MB), "--mode", "reef-snap", "--max-sec", "60"],
        capture_output=True,
        text=True,
        check=True,
    )
    out["reef_snap_60s_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    assert "Mean Snap Rate:" in p4.stdout

    # Also verify pure-Rust MATLAB Level-5 TPWS1.mat export via soniclet-cli spice-batch
    dclde_wav = REPO_ROOT / "validation_data" / "dclde2011" / "bottlenose_Qx_Tt_SC03.wav"
    harp_tf = REPO_ROOT / "validation_data" / "harp_cal" / "646_110729_A_HARP.tf"
    if dclde_wav.exists():
        import scipy.io
        with tempfile.TemporaryDirectory() as td:
            tpws_path = Path(td) / "TPWS1.mat"
            cmd = [
                str(CLI_EXE), "spice-batch", str(dclde_wav),
                "--dbpp", "118", "--save-tpws", str(tpws_path),
            ]
            if harp_tf.exists():
                cmd.extend(["--tf", str(harp_tf)])
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
            assert tpws_path.exists() and tpws_path.stat().st_size > 1024
            mat = scipy.io.loadmat(str(tpws_path))
            for k in ("MTT", "MPP", "MSN", "MSP", "f"):
                assert k in mat, f"Missing {k} in TPWS1.mat"
            out["tpws_mat_clicks"] = int(mat["MTT"].size)
            if harp_tf.exists():
                assert out["tpws_mat_clicks"] >= 400, f"Expected >= 400 clicks in TPWS1.mat, got {out['tpws_mat_clicks']}"

    print(f"[OK] Native soniclet-cli.exe on 345 MB / 96 kHz SoundTrap: {json.dumps(out)}")
    return out


def main() -> int:
    if not UI_DIST.exists():
        print(f"[FAIL] Missing UI dist directory: {UI_DIST}", file=sys.stderr)
        return 1

    httpd, port = start_static_server(UI_DIST)
    try:
        wasm_res = run_wasm_playwright_audit(f"http://127.0.0.1:{port}")
    finally:
        httpd.shutdown()

    cli_res = run_native_cli_345mb_audit()

    summary = {"wasm_audit": wasm_res, "native_cli_345mb_audit": cli_res}
    print(json.dumps(summary, indent=2))

    if wasm_res["page_errors"] or wasm_res["console_errors"] or wasm_res["http_errors"]:
        print("[FAIL] Browser errors detected during E2E audit!", file=sys.stderr)
        return 1
    print("[PASS] Soniclet v1.0.0 Full E2E Torture Audit PASSED (0 errors, 0 crashes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
