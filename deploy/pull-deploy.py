"""Deploy the upstream main commit after its GitHub-hosted smoke check passes."""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


REPO = "Le-Anh-Duy/geoprobe"
ROOT = Path.home() / ".local/share/geoprobe-host"
RELEASES = ROOT / "releases"
CURRENT = ROOT / "current"
PREVIOUS = ROOT / "previous"
WEB_UNIT = "geoprobe-host-web.service"
COMMIT = re.compile(r"[a-f0-9]{40}")


def github(path):
    request = Request(
        f"https://api.github.com/repos/{REPO}/{path}",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "geoprobe-host"},
    )
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def ci_passed(commit):
    try:
        result = github(f"actions/workflows/ci.yml/runs?branch=main&event=push&head_sha={commit}&per_page=1")
    except HTTPError as error:
        if error.code == 404:
            return False
        raise
    runs = result["workflow_runs"]
    if not runs:
        return False
    run = runs[0]
    return (
        run["event"] == "push"
        and run["head_branch"] == "main"
        and run["head_sha"] == commit
        and run["head_repository"]["full_name"].lower() == REPO.lower()
        and run["conclusion"] == "success"
    )


def stage(commit):
    release = RELEASES / commit
    marker = release / ".geoprobe-ready"
    if marker.is_file() and marker.read_text().strip() == commit:
        return release
    if release.exists():
        shutil.rmtree(release)

    subprocess.run(
        ["git", "clone", "--depth=1", "--branch=main", f"https://github.com/{REPO}.git", release],
        check=True,
    )
    checked_out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=release, text=True).strip()
    if checked_out != commit:
        raise RuntimeError("main moved while staging. The next timer run will check the new commit.")
    subprocess.run(["git", "submodule", "update", "--init", "--recursive", "--depth=1"], cwd=release, check=True)

    venv = release / "backend/.venv"
    env = dict(os.environ)
    env.update(
        PATH=f"{ROOT / 'node/bin'}:{os.defpath}",
        PIP_CONSTRAINT=str(release / "deploy/requirements-cpu.txt"),
        PIP_NO_CACHE_DIR="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        HF_HUB_DISABLE_XET="1",
        npm_config_cache=str(ROOT / "npm-cache"),
        OMP_NUM_THREADS="6",
    )
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", venv], check=True, env=env)
    subprocess.run([sys.executable, "-m", "pip", "--python", venv, "install", "pip"], check=True, env=env)
    subprocess.run([sys.executable, "demo.py", "setup", "--skip-proposals"], cwd=release, check=True, env=env)
    marker.write_text(f"{commit}\n")
    return release


def point(link, release):
    pending = link.with_suffix(".next")
    pending.unlink(missing_ok=True)
    pending.symlink_to(release, target_is_directory=True)
    pending.replace(link)


def restart_and_check():
    subprocess.run(["systemctl", "--user", "restart", WEB_UNIT], check=True, timeout=30)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            with urlopen("http://127.0.0.1:8000/health", timeout=3) as response:
                status = json.load(response)
            if status["state"] in {"ready", "busy"}:
                return
            if status["state"] == "error":
                raise RuntimeError(f"GeoProbe failed to load: {status['detail']}")
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("GeoProbe did not become ready within 60 seconds")


def handle_stop(*_):
    raise SystemExit("Deployment interrupted")


def main():
    signal.signal(signal.SIGTERM, handle_stop)
    previous = CURRENT.resolve(strict=True)
    commit = github("git/ref/heads/main")["object"]["sha"]
    if not COMMIT.fullmatch(commit):
        raise RuntimeError("Invalid main branch commit received from GitHub")
    if previous == RELEASES / commit:
        print(f"Already running {commit}")
        return
    if not ci_passed(commit):
        print(f"Awaiting successful push CI for {commit}")
        return

    RELEASES.mkdir(exist_ok=True)
    if shutil.disk_usage(RELEASES).free < 4 * 1024**3:
        raise RuntimeError("The host needs at least 4 GiB free to stage a release")
    release = stage(commit)
    if github("git/ref/heads/main")["object"]["sha"] != commit:
        print("main changed during staging. Keeping the running release.")
        return

    point(CURRENT, release)
    try:
        restart_and_check()
    except BaseException:
        point(CURRENT, previous)
        restart_and_check()
        raise
    point(PREVIOUS, previous)
    print(f"Deployed {commit}", flush=True)
    for old_release in RELEASES.iterdir():
        if old_release not in {release, previous} and COMMIT.fullmatch(old_release.name):
            if old_release.is_dir() and not old_release.is_symlink():
                shutil.rmtree(old_release)


if __name__ == "__main__":
    main()
