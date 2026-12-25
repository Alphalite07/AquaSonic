#!/usr/bin/env python3
"""Soniclet v1.0.0 (2027) — Gold-Standard Provenance Registry Verifier & Sync Tool.

Reads real measured validation outputs from:
  - validation_data/soniclet_validation_results.json
  - validation_data/cross_validation_summary.json

and verifies or synchronizes:
  - crates/soniclet-core/data/gold_standard_provenance.json
  - docs/REFERENCES.bib (when --write-bib is passed, or checked in --check mode)

Hard Invariants:
  - Version: 1.0.0 (2027)
  - Author: Anbu Saravanan (ORCID: 0009-0009-1770-7700)
  - Zenodo DOI: 10.5281/zenodo.25562296
  - Zero fabricated numbers: every synced metric comes strictly from measured JSON outputs.

Usage:
  python scripts/sync_provenance_registry.py --check
  python scripts/sync_provenance_registry.py --sync
  python scripts/sync_provenance_registry.py --write-bib
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PROVENANCE_PATH = REPO_ROOT / "crates" / "soniclet-core" / "data" / "gold_standard_provenance.json"
RAW_VALIDATION_PATH = REPO_ROOT / "validation_data" / "soniclet_validation_results.json"
LEGACY_RAW_VALIDATION_PATH = REPO_ROOT / "validation_data" / "aquasonic_validation_results.json"
CROSS_VALIDATION_PATH = REPO_ROOT / "validation_data" / "cross_validation_summary.json"
REFERENCES_BIB_PATH = REPO_ROOT / "docs" / "REFERENCES.bib"

EXPECTED_INVARIANTS = {
    "version": "1.0.0",
    "release_year": 2027,
    "author": "Anbu Saravanan",
    "orcid": "0009-0009-1770-7700",
    "zenodo_doi": "10.5281/zenodo.25562296",
}

REQUIRED_TOP_LEVEL_KEYS = (
    "version",
    "release_year",
    "author",
    "orcid",
    "zenodo_doi",
    "repo_url",
    "web_app_url",
    "pillars",
    "datasets",
    "methodology",
    "validation_results",
    "references",
)

REQUIRED_REF_CATEGORIES = {
    "Soniclet",
    "Standards",
    "Papers",
    "Datasets",
    "Software & Crates",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return data


def validate_schema_and_invariants(prov: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in prov:
            errors.append(f"Missing top-level schema key: '{key}'")

    for key, expected in EXPECTED_INVARIANTS.items():
        actual = prov.get(key)
        if actual != expected:
            errors.append(f"Invariant mismatch for '{key}': expected {expected!r}, got {actual!r}")

    if len(prov.get("pillars", [])) < 5:
        errors.append(f"Expected >= 5 pillars, found {len(prov.get('pillars', []))}")
    if len(prov.get("datasets", [])) < 10:
        errors.append(f"Expected >= 10 datasets, found {len(prov.get('datasets', []))}")
    if len(prov.get("methodology", [])) < 5:
        errors.append(f"Expected >= 5 methodology steps, found {len(prov.get('methodology', []))}")
    if len(prov.get("validation_results", [])) < 15:
        errors.append(
            f"Expected >= 15 validation_results, found {len(prov.get('validation_results', []))}"
        )

    refs = prov.get("references", [])
    if len(refs) < 40:
        errors.append(f"Expected >= 40 references, found {len(refs)}")

    seen_ref_ids: set[str] = set()
    seen_categories: set[str] = set()
    for ref in refs:
        rid = ref.get("id", "")
        if not rid or rid in seen_ref_ids:
            errors.append(f"Missing or duplicate reference id: {rid!r}")
        seen_ref_ids.add(rid)
        cat = ref.get("category", "")
        seen_categories.add(cat)
        if cat not in REQUIRED_REF_CATEGORIES:
            errors.append(f"Unexpected reference category {cat!r} for reference {rid!r}")
        bibtex = str(ref.get("bibtex", "")).strip()
        if not bibtex.startswith("@"):
            errors.append(f"Invalid BibTeX entry for reference {rid!r}")

    missing_cats = REQUIRED_REF_CATEGORIES - seen_categories
    if missing_cats:
        errors.append(f"Missing reference categories: {sorted(missing_cats)}")

    return errors


def compute_expected_metrics(
    raw: dict[str, Any] | None, cross: dict[str, Any] | None
) -> dict[str, dict[str, str]]:
    """Build expected measured_value / runtime_ms strings purely from measured validation JSONs."""
    expected: dict[str, dict[str, str]] = {}

    if cross is not None:
        physics = cross.get("physics", {})
        if physics:
            expected["val-welch-triton"] = {
                "measured_value": (
                    f"{physics['welch_triton_max_err_db']:.3e} dB max "
                    f"({physics['welch_triton_rms_err_db']:.3e} dB RMS)"
                )
            }
            expected["val-welch-periodic"] = {
                "measured_value": f"{physics['welch_hann_max_err_db']:.3e} dB max"
            }
            expected["val-welch-harp-tf"] = {
                "measured_value": f"{physics['welch_tf_max_err_db']:.3e} dB max"
            }
            expected["val-spec-f32"] = {
                "measured_value": f"{physics['spec_col0_f32_max_err_db']:.3e} dB max"
            }
            iso_max = max(
                physics["iso_spl_rms_err_db"],
                physics["iso_spl_peak_err_db"],
                physics["iso_spl_pkpk_err_db"],
                physics["iso_sel_err_db"],
            )
            expected["val-iso18405-spl"] = {"measured_value": f"{iso_max:.3e} dB max"}
            expected["val-fir-filtfilt"] = {
                "measured_value": f"{physics['fir_filtfilt_rms_rel_diff']:.3e} rel RMS diff"
            }
            expected["val-sos-filtfilt"] = {
                "measured_value": f"{physics['sos_filtfilt_rms_rel_diff']:.3e} rel RMS diff"
            }
            expected["val-iec-hms"] = {
                "measured_value": (
                    f"{physics['decidecade_bands']} decidecades, {physics['hms_bins']} HMS bins"
                )
            }

        eco_by_file = {item["file"]: item for item in cross.get("ecoacoustic", [])}
        eco_map = {
            "val-eco-cold-forest": "terrestrial/cold_forest_daylight.wav",
            "val-eco-spinetail": "terrestrial/spinetail.wav",
            "val-eco-birdnet": "terrestrial/birdnet_soundscape.wav",
        }
        for metric_id, rel_file in eco_map.items():
            if rel_file in eco_by_file:
                aq = eco_by_file[rel_file].get("soniclet") or eco_by_file[rel_file]["aquasonic"]
                sm = eco_by_file[rel_file]["scikit_maad"]
                expected[metric_id] = {
                    "measured_value": (
                        f"ACI {aq['aci']:.2f}/{sm['aci']:.2f}, "
                        f"ADI {aq['adi']:.3f}/{sm['adi']:.3f}, "
                        f"AEI {aq['aei']:.3f}/{sm['aei']:.3f}, "
                        f"NDSI {aq['ndsi']:.3f}/{sm['ndsi']:.3f}"
                    )
                }

        ex = cross.get("export_integrity", {})
        if ex:
            checks = [
                ex.get("sqlite_verified_rows", 0) > 0,
                ex.get("raven_roundtrip_rows", 0) > 0,
                bool(ex.get("tethys_xml_root_tag")),
                bool(ex.get("xlsx_valid_ooxml")),
                bool(ex.get("pdf_valid_1_4")),
                len(ex.get("png_dimensions", [])) == 2
                and all(d > 0 for d in ex.get("png_dimensions", [])),
                bool(ex.get("ltsa_v4_roundtrip_ok")) and bool(ex.get("ltsa64_roundtrip_ok")),
                bool(ex.get("xwav_harp_roundtrip_ok")),
                (ex.get("sletflow_nodes", 0) or ex.get("aqflow_nodes", 0)) > 0,
            ]
            verified = sum(1 for ok in checks if ok)
            png_w, png_h = ex["png_dimensions"]
            expected["val-exports-all"] = {
                "measured_value": (
                    f"{verified}/9 formats verified "
                    f"({ex['sqlite_verified_rows']} SQLite/Raven rows, "
                    f"{png_w}x{png_h} PNG, byte-exact LTSA)"
                )
            }

    if raw is not None:
        det = raw.get("detectors", {})
        if "bled_dclde2013" in det:
            d = det["bled_dclde2013"]
            expected["val-det-bled"] = {
                "measured_value": f"{d['count']} upcall/baleen events",
                "runtime_ms": f"{d['runtime_ms']:.2f} ms",
            }
        if "gpl_dclde2013" in det:
            d = det["gpl_dclde2013"]
            expected["val-det-gpl"] = {
                "measured_value": f"{d['count']} tonal/transient whale events",
                "runtime_ms": f"{d['runtime_ms']:.2f} ms",
            }
        if "airgun_dclde2013" in det:
            d = det["airgun_dclde2013"]
            expected["val-det-airgun"] = {
                "measured_value": f"{d['count']} impulsive airgun sequences",
                "runtime_ms": f"{d['runtime_ms']:.2f} ms",
            }
        if "spice_dclde2011" in det and "pamguard_clicks_dclde2011" in det:
            sp = det["spice_dclde2011"]
            pg = det["pamguard_clicks_dclde2011"]
            cw_n = pg["cw_clusters"]
            cw_word = "CW cluster" if cw_n == 1 else "CW clusters"
            expected["val-det-spice"] = {
                "measured_value": (
                    f"{sp['clicks']} clicks, {pg['cti_trains']} trains, "
                    f"{cw_n} {cw_word}"
                ),
                "runtime_ms": f"{sp['runtime_ms']:.2f} ms + {pg['runtime_ms']:.2f} ms",
            }
        if "flowchart_odontocete" in det:
            fc = det["flowchart_odontocete"]
            excerpt_note = fc.get("excerpt_type")
            whistle_str = (
                f"{fc['whistles']} whistles ({excerpt_note})"
                if fc["whistles"] == 0 and excerpt_note
                else f"{fc['whistles']} whistles"
            )
            expected["val-det-flowchart"] = {
                "measured_value": (
                    f"{fc['nodes_run']} nodes executed -> "
                    f"{fc['clicks']} clicks, {whistle_str}"
                ),
                "runtime_ms": f"{fc['runtime_ms']:.2f} ms",
            }
        if "vad_birdnet" in det:
            vad = det["vad_birdnet"]
            expected["val-det-vad"] = {
                "measured_value": f"{vad['segments']} vocal activity segments",
                "runtime_ms": f"{vad['runtime_ms']:.2f} ms",
            }

        ai = raw.get("ai_studio", {})
        ort = cross.get("onnxruntime_parity", {}) if cross is not None else {}
        if "agile_mlp" in ai and "agile_mlp_ort_max_diff" in ort:
            mlp = ai["agile_mlp"]
            expected["val-ai-agile-mlp"] = {
                "measured_value": (
                    f"Val Acc {mlp['val_accuracy'] * 100.0:.1f}%, "
                    f"Macro-F1 {mlp['macro_f1']:.3f}, "
                    f"ROC-AUC {mlp['roc_auc']:.3f}, "
                    f"ONNX diff {ort['agile_mlp_ort_max_diff']:.3e} (py) / "
                    f"{mlp['tract_onnx_max_diff']:.3e} (tract)"
                ),
                "runtime_ms": f"{mlp['train_ms']:.1f} ms",
            }
        if "spec_cnn" in ai and "spec_cnn_ort_max_diff" in ort:
            cnn = ai["spec_cnn"]
            expected["val-ai-spec-cnn"] = {
                "measured_value": (
                    f"Val Acc {cnn['val_accuracy'] * 100.0:.1f}%, "
                    f"Macro-F1 {cnn['macro_f1']:.3f}, "
                    f"ROC-AUC {cnn['roc_auc']:.3f}, "
                    f"ONNX diff {ort['spec_cnn_ort_max_diff']:.3e} (py) / "
                    f"{cnn['tract_onnx_max_diff']:.3e} (tract)"
                ),
                "runtime_ms": f"{cnn['train_ms']:.1f} ms",
            }

    return expected


def format_references_bibtex(refs: list[dict[str, Any]]) -> str:
    header = (
        "% Soniclet v1.0.0 (2027) — Authoritative Scientific References & Open-Source Credits\n"
        "% Author: Anbu Saravanan (ORCID: 0009-0009-1770-7700)\n"
        "% Zenodo DOI: https://doi.org/10.5281/zenodo.25562296\n\n"
    )
    entries = [str(r["bibtex"]).strip() for r in refs]
    return header + "\n\n".join(entries) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify or synchronize Soniclet's Gold-Standard provenance registry against real validation outputs."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="CI check mode: exit non-zero if any invariant, measured metric, or docs/REFERENCES.bib is out of sync.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Update crates/soniclet-core/data/gold_standard_provenance.json with latest measured validation values.",
    )
    parser.add_argument(
        "--write-bib",
        action="store_true",
        help="Regenerate docs/REFERENCES.bib cleanly from the provenance registry.",
    )
    args = parser.parse_args()

    if not PROVENANCE_PATH.is_file():
        print(f"[ERROR] Provenance registry not found: {PROVENANCE_PATH}", file=sys.stderr)
        return 1

    prov = load_json(PROVENANCE_PATH)
    schema_errors = validate_schema_and_invariants(prov)
    if schema_errors:
        print("[FAIL] Provenance registry schema/invariant violations:", file=sys.stderr)
        for err in schema_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    raw_data: dict[str, Any] | None = None
    cross_data: dict[str, Any] | None = None
    if RAW_VALIDATION_PATH.is_file():
        raw_data = load_json(RAW_VALIDATION_PATH)
    elif LEGACY_RAW_VALIDATION_PATH.is_file():
        raw_data = load_json(LEGACY_RAW_VALIDATION_PATH)
    else:
        print(f"[INFO] Optional raw validation file not present: {RAW_VALIDATION_PATH}")

    if CROSS_VALIDATION_PATH.is_file():
        cross_data = load_json(CROSS_VALIDATION_PATH)
    else:
        print(f"[INFO] Optional cross-validation summary not present: {CROSS_VALIDATION_PATH}")

    expected_metrics = compute_expected_metrics(raw_data, cross_data)
    mismatches: list[str] = []
    updated_count = 0

    for entry in prov["validation_results"]:
        eid = entry.get("id")
        if eid not in expected_metrics:
            continue
        for field, exp_val in expected_metrics[eid].items():
            actual_val = entry.get(field)
            if actual_val != exp_val:
                if args.sync and not args.check:
                    entry[field] = exp_val
                    updated_count += 1
                else:
                    mismatches.append(
                        f"{eid}.{field}: registry={actual_val!r} != measured={exp_val!r}"
                    )

    bib_text = format_references_bibtex(prov["references"])
    bib_out_of_sync = False
    if REFERENCES_BIB_PATH.is_file():
        existing_bib = REFERENCES_BIB_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing_bib.strip() != bib_text.strip():
            bib_out_of_sync = True
    elif args.check:
        bib_out_of_sync = True

    if args.check:
        if mismatches:
            print("[FAIL] Validation metrics out of sync with measured outputs:", file=sys.stderr)
            for m in mismatches:
                print(f"  - {m}", file=sys.stderr)
            return 1
        if bib_out_of_sync:
            print(
                f"[FAIL] {REFERENCES_BIB_PATH} is out of sync with {PROVENANCE_PATH} "
                "(run with --write-bib to regenerate).",
                file=sys.stderr,
            )
            return 1
        print(
            f"[OK] Gold-Standard Provenance Registry v{prov['version']} ({prov['release_year']}) verified: "
            f"{len(expected_metrics)}/{len(prov['validation_results'])} measured metrics matched, "
            f"{len(prov['references'])} references & REFERENCES.bib in sync."
        )
        return 0

    if args.sync and updated_count > 0:
        PROVENANCE_PATH.write_text(
            json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[SYNC] Updated {updated_count} field(s) in {PROVENANCE_PATH}")
    elif args.sync:
        print(f"[SYNC] {PROVENANCE_PATH} is already up to date ({len(expected_metrics)} metrics checked).")

    if args.write_bib:
        REFERENCES_BIB_PATH.parent.mkdir(parents=True, exist_ok=True)
        REFERENCES_BIB_PATH.write_text(bib_text, encoding="utf-8")
        print(f"[BIB] Wrote {len(prov['references'])} references to {REFERENCES_BIB_PATH}")

    if not args.sync and not args.write_bib:
        # Default dry-run summary
        if mismatches:
            print(f"[WARN] {len(mismatches)} metric(s) differ (re-run with --sync to update):")
            for m in mismatches:
                print(f"  - {m}")
            return 1
        print(
            f"[OK] Provenance registry verified ({len(expected_metrics)} measured metrics matched, "
            f"{len(prov['references'])} references)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
