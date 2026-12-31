"""Add the locally held Breeze weights to the unsigned build, then sign on this device."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("base", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--signer", type=Path, required=True)
    cli.add_argument("--keystore", type=Path, required=True)
    cli.add_argument("--password-file", type=Path, required=True)
    args = cli.parse_args()
    model = Path(__file__).resolve().parents[1] / "local/mss-model.onnx"
    expected = "b21bff58ac453a3b7716828938aab135281bedf206627d422762f46a6cd9e87a"
    if hashlib.sha256(model.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected separator")
    if args.output.exists():
        raise FileExistsError(args.output)
    work = args.output.with_suffix(".unsigned.apk")
    if work.exists():
        raise FileExistsError(work)
    shutil.copyfile(args.base, work)
    cmd = ["java", "-jar", str(args.signer)]
    try:
        with ZipFile(work, "a") as apk:
            for entry in ["classes.dex", "lib/arm64-v8a/librubberband.so", "lib/arm64-v8a/libonnxruntime.so"]:
                apk.getinfo(entry)
            if "assets/mss-model.onnx" in apk.namelist():
                raise ValueError("The input APK already contains a model")
            apk.write(model, "assets/mss-model.onnx", compress_type=ZIP_DEFLATED)
        subprocess.run(cmd + ["sign", "--ks", str(args.keystore), "--ks-pass",
                              "file:" + str(args.password_file), "--out", str(args.output),
                              "--v4-signing-enabled", "false", str(work)], check=True)
        subprocess.run(cmd + ["verify", "--verbose", "--print-certs", str(args.output)], check=True)
        with ZipFile(args.output) as apk:
            assert apk.testzip() is None
            assert hashlib.sha256(apk.read("assets/mss-model.onnx")).hexdigest() == expected
        print("SHA-256", hashlib.file_digest(args.output.open("rb"), "sha256").hexdigest())
    finally:
        work.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
