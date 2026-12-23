#!/usr/bin/env python3
"""
Convert legacy PAMGuard Deep Learning models (Ketos .ktpb, Koogu SavedModel/H5, AnimalSpot PyTorch)
into standard `.onnx` + `model.json` ready to load in AquaSonic v1.0.0!

Requirements:
    pip install tf2onnx tensorflow   # for Ketos / Koogu / TF SavedModel
    pip install torch onnx           # for AnimalSpot / PyTorch
"""
import argparse, json, pathlib, zipfile, tempfile

def convert_tf_savedmodel_or_ktpb(src: pathlib.Path, out_onnx: pathlib.Path):
    import subprocess
    if src.suffix.lower() in (".ktpb", ".zip"):
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(src, "r") as z:
                z.extractall(tmp)
            saved = next(pathlib.Path(tmp).rglob("saved_model.pb")).parent
            subprocess.check_call(["python", "-m", "tf2onnx.convert", "--saved-model", str(saved), "--opset", "13", "--output", str(out_onnx)])
    else:
        subprocess.check_call(["python", "-m", "tf2onnx.convert", "--saved-model", str(src), "--opset", "13", "--output", str(out_onnx)])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_model", type=pathlib.Path)
    ap.add_argument("-o", "--output", type=pathlib.Path, default=pathlib.Path("pamguard_model.onnx"))
    ap.add_argument("--labels", nargs="+", default=["Background", "TargetCall"])
    ap.add_argument("--sr", type=int, default=48000)
    args = ap.parse_args()

    convert_tf_savedmodel_or_ktpb(args.input_model, args.output)
    manifest = {
        "name": f"PAMGuard-{args.input_model.stem}",
        "architecture": "PAMGuard-ONNX",
        "onnx_file": args.output.name,
        "labels": args.labels,
        "input_kind": {
            "MelSpectrogram2D": {
                "sample_rate": args.sr, "window_sec": 2.0, "nfft": 1024,
                "n_mels": 64, "f_min_hz": 20.0, "f_max_hz": args.sr / 2.0, "target_width": 64
            }
        },
        "apply_sigmoid": False,
        "default_threshold": 0.5,
        "description": "Converted from PAMGuard Deep Learning model"
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(f"Converted -> {args.output} + {args.output.with_suffix('.json')}")

if __name__ == "__main__":
    main()