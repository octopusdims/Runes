#!/usr/bin/env python3
"""Exercise X11 and native Wayland presentation with software-only servers."""

import argparse
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import time


def stop(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-test", type=Path, required=True)
    parser.add_argument("--cpu-test", type=Path)
    parser.add_argument("--log-directory", type=Path, required=True)
    args = parser.parse_args()
    for program in ("Xvfb", "weston"):
        if shutil.which(program) is None:
            parser.error(f"{program} is required for software-only window validation")
    args.log_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="runes-software-window-") as directory:
        runtime = Path(directory)
        runtime.chmod(0o700)
        environment = os.environ.copy()
        environment["XDG_RUNTIME_DIR"] = str(runtime)
        environment["WAYLAND_DISPLAY"] = "runes-wayland"
        environment["LIBGL_ALWAYS_SOFTWARE"] = "1"
        xvfb = weston = None
        reader, writer = os.pipe()
        try:
            with (args.log_directory / "xvfb.log").open("w") as log:
                xvfb = subprocess.Popen(
                    ["Xvfb", "-displayfd", str(writer), "-screen", "0", "1280x960x24",
                     "-nolisten", "tcp", "-noreset"],
                    pass_fds=(writer,), stdout=log, stderr=subprocess.STDOUT,
                )
            os.close(writer)
            writer = None
            if not select.select([reader], [], [], 15)[0]:
                raise RuntimeError("Xvfb did not report a display within 15 seconds; inspect xvfb.log. "
                                   "WSLg may require a private mount namespace for /tmp/.X11-unix.")
            display = os.read(reader, 64).decode("ascii").strip()
            if not display.isdecimal():
                raise RuntimeError("Xvfb did not report a valid display number")
            environment["DISPLAY"] = ":" + display
            subprocess.run([str(args.window_test.resolve()), "x11"], env=environment, check=True, timeout=30)
            if args.cpu_test:
                subprocess.run([str(args.cpu_test.resolve()), "x11"], env=environment, check=True, timeout=30)
            with (args.log_directory / "weston.log").open("w") as log:
                weston = subprocess.Popen(
                    ["weston", "--backend=x11-backend.so", "--use-pixman", "--no-config",
                     "--socket=runes-wayland", "--width=640", "--height=480", "--scale=2", "--idle-time=0"],
                    env=environment, stdout=log, stderr=subprocess.STDOUT,
                )
            deadline = time.monotonic() + 15
            while not (runtime / "runes-wayland").exists():
                if weston.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("software Weston did not create its Wayland socket; inspect weston.log")
                time.sleep(0.05)
            subprocess.run([str(args.window_test.resolve()), "wayland"], env=environment, check=True, timeout=30)
            if args.cpu_test:
                subprocess.run([str(args.cpu_test.resolve()), "wayland"], env=environment, check=True, timeout=30)
        finally:
            if writer is not None:
                os.close(writer)
            os.close(reader)
            stop(weston)
            stop(xvfb)
    print("Software-only X11 and native Wayland (scale 2) validation passed")


if __name__ == "__main__":
    main()
