"""Set up, check and start the GeoProbe demonstration.

    python demo.py setup    once, with internet: install, build, download models
    python demo.py check    verify that everything needed offline is present
    python demo.py          start the demo and open the browser

Uses only the standard library. `setup` creates backend/.venv, and the other
two commands re-run themselves inside it.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
VENV = BACKEND / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CLIP_REPO = "openai/clip-vit-large-patch14"
# Named rather than "everything": the repository also holds TensorFlow and Flax
# copies of the same weights, which would add several gigabytes.
CLIP_FILES = ["*.json", "merges.txt", "model.safetensors"]
PORT = 8000


def run(command, cwd=ROOT):
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, check=True)


def fail(message):
    sys.exit(f"\nNOT READY: {message}")


def setup(skip_proposals):
    if sys.version_info < (3, 11):
        fail(f"Python 3.11 or newer is required, this is {sys.version.split()[0]}")
    npm = shutil.which("npm")
    if not npm:
        fail("npm was not found; install Node.js 22 LTS (22.12 or newer) from https://nodejs.org")
    if not (ROOT / "third_party/geo-clip/geoclip").is_dir():
        run(["git", "submodule", "update", "--init", "--recursive"])
    if not VENV_PYTHON.exists():
        run([sys.executable, "-m", "venv", VENV])
    run([VENV_PYTHON, "-m", "pip", "install", "-r", BACKEND / "requirements.txt"])
    run([npm, "ci"], cwd=FRONTEND)
    run([npm, "run", "build"], cwd=FRONTEND)
    run([VENV_PYTHON, "-c",
         "from huggingface_hub import snapshot_download as d; "
         f"d({CLIP_REPO!r}, allow_patterns={CLIP_FILES!r})"])
    if not skip_proposals:
        try:
            run([VENV_PYTHON, BACKEND / "scripts/setup_wedetect_uni.py"])
        except subprocess.CalledProcessError:
            print("\nWARNING: the optional region proposals could not be set up; "
                  "drawing regions by hand still works.")
    run([VENV_PYTHON, __file__, "check"])


def check():
    """Load the real model with the Hugging Face client forced offline."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(BACKEND))
    if not (FRONTEND / "dist/index.html").is_file():
        fail("the web page is not built; run: python demo.py setup")
    print("Loading the model without internet...", flush=True)
    try:
        from PIL import Image

        from app import geoclip_loader, intervention, wedetect_proposals

        model = geoclip_loader.get_model()
        state = intervention.patch_vision_tower(model.image_encoder.CLIP)
        geoclip_loader.warm_gallery_cache(model)
    except Exception as exc:  # noqa: BLE001 -- report whatever is missing
        fail(f"the model does not load offline: {exc}")

    image = Image.open(ROOT / "demo-images/kauai-hanalei.png").convert("RGB")
    started = time.perf_counter()
    baseline, _, near = geoclip_loader.predict_cached(model, image, 5)
    state.layer_ab = {layer: (2.0, -2.0) for layer in range(24)}
    state.in_region_mask = intervention.build_in_region_mask(
        [{"x": 0.3, "y": 0.3, "w": 0.4, "h": 0.4}], *image.size, 16)
    moved, _, near_moved = geoclip_loader.predict_cached(model, image, 5)
    seconds = time.perf_counter() - started
    before, after = baseline[0].tolist(), moved[0].tolist()
    print(f"  baseline      {before[0]:.4f}, {before[1]:.4f}   (expected 22.1980, -159.6219)")
    print(f"  intervention  {after[0]:.4f}, {after[1]:.4f}   (expected 20.7696, -156.2893)")
    for name, places, cosines in (("baseline", baseline, near), ("intervention", moved, near_moved)):
        print(f"  {name}, photo-place similarity (cosine):")
        for (lat, lon), cosine in zip(places.tolist(), cosines.tolist()):
            print(f"    {lat:.4f}, {lon:.4f}   {cosine:.5f}")
    print(f"  one run takes {seconds:.1f} s on this machine")
    if abs(before[0] - 22.1980) > 0.01 or abs(before[1] + 159.6219) > 0.01:
        fail("the sample image gives a different place than demo-images/README.md")
    if abs(after[0] - 20.7696) > 0.01 or abs(after[1] + 156.2893) > 0.01:
        fail("the intervention gives a different place than demo-images/README.md")

    proposer = wedetect_proposals.get_proposer()
    if proposer.configured:
        count = len(proposer.generate(image, score_threshold=0.05, top_k=4))
        print(f"  region proposals ready ({count} boxes at threshold 0.05)")
    else:
        print("  region proposals NOT set up (optional); draw regions by hand")
    print("\nREADY: this machine can run the demo without internet.")


def open_when_ready():
    url = f"http://127.0.0.1:{PORT}"
    while True:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as response:
                status = json.load(response)
        except OSError:
            time.sleep(1)
            continue
        if status["state"] == "error":
            print(f"\nThe model failed to load: {status['detail']}\nRun: python demo.py check")
            return
        if status["state"] != "loading":
            print(f"\nGeoProbe is ready at {url}   (press Ctrl+C here to stop)\n", flush=True)
            webbrowser.open(url)
            return
        time.sleep(1)


def start():
    if not (FRONTEND / "dist/index.html").is_file():
        fail("the web page is not built; run: python demo.py setup")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            fail(f"port {PORT} is already in use; GeoProbe may already be running at "
                 f"http://127.0.0.1:{PORT}")
    # The weights are cached by now. Without this, Transformers still contacts
    # Hugging Face at start-up and can stall on a slow or captive network.
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(BACKEND))
    import uvicorn

    print("Loading the model, the browser opens by itself when it is ready...", flush=True)
    threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run("app.main:app", host="127.0.0.1", port=PORT, log_level="warning")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=["setup", "check", "start"], default="start")
    parser.add_argument("--skip-proposals", action="store_true",
                        help="do not download and export WeDetect-Uni during setup")
    args = parser.parse_args()
    if args.command == "setup":
        try:
            setup(args.skip_proposals)
        except subprocess.CalledProcessError as exc:
            fail(f"a setup step stopped with code {exc.returncode}; see the message above")
        return
    if not VENV_PYTHON.exists():
        fail("the demo is not installed yet; run: python demo.py setup")
    if Path(sys.prefix).resolve() != VENV.resolve():
        # Not exec: on Windows that detaches the new process from the console.
        try:
            sys.exit(subprocess.run([str(VENV_PYTHON), __file__, args.command]).returncode)
        except KeyboardInterrupt:
            return
    check() if args.command == "check" else start()


if __name__ == "__main__":
    main()
