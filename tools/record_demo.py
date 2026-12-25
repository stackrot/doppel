"""Record the README demo GIF.

Runs doppel in a headless cage session, so nothing appears on screen, presses
keys with wtype, records it with wf-recorder and encodes it with gifski. The
scan is sped up. Needs cage, wtype, wf-recorder, ffmpeg and gifski. LIBRARY
must contain Photos/ and Videos/; marked files from the first group end up in
LIBRARY/../data/Trash.

python -I tools/record_demo.py LIBRARY OUT.gif
"""

import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SPEEDUP = 4
FPS = 15
WIDTH = 1280
# Seconds before the window is up.
OPENING = 0.8


def running(pid):
	"""Whether pid is alive. doppel inherits the recorder from the launch
	script and never reaps it, so a finished recorder stays a zombie."""
	try:
		stat = Path(f"/proc/{pid}/stat").read_text()
	except FileNotFoundError:
		return False
	return stat.rsplit(")", 1)[1].split()[0] != "Z"


def main():
	lib, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
	work = Path(tempfile.mkdtemp(prefix="doppel-demo-"))
	raw = work / "raw.mkv"
	cache = work / "cache"
	(cache / "doppel").mkdir(parents=True)
	# Tuned GPU kernels, so that the scan shown is an ordinary one.
	own = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
	kernels = own / "doppel/kernels"
	if kernels.exists():
		shutil.copytree(kernels, cache / "doppel/kernels")
	weights = (own / "doppel/dinov2-base.safetensors").resolve()
	if weights.exists():
		(cache / "doppel" / weights.name).symlink_to(weights)
	inner = work / "inner.sh"
	inner.write_text(f"""#!/bin/sh
echo "$WAYLAND_DISPLAY" > '{work}/display'
date +%s.%N > '{work}/rec.start'
wf-recorder -y -r {FPS * 2} -f '{raw}' -c libx264 -p crf=10 \\
	-p preset=veryfast >/dev/null 2>&1 &
echo $! > '{work}/rec.pid'
cd '{lib}'
XDG_CACHE_HOME='{cache}' XDG_DATA_HOME='{lib.parent}/data' \\
	exec doppel Photos Videos
""")
	inner.chmod(0o755)
	env = dict(os.environ, WLR_BACKENDS="headless",
		WLR_HEADLESS_OUTPUTS="1", WLR_LIBINPUT_NO_DEVICES="1")
	env.pop("WAYLAND_DISPLAY", None)
	env.pop("DISPLAY", None)
	cage = subprocess.Popen(["cage", "-d", "--", str(inner)], env=env,
		stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

	def key(name, pause):
		display = (work / "display").read_text().strip()
		subprocess.run(["wtype", "-k", name], check=True,
			env=dict(env, WAYLAND_DISPLAY=display))
		time.sleep(pause)

	def scanned():
		"""Whether the results are in: the last thing a scan does is
		compare pictures, and it saves what it finds."""
		db = cache / "doppel/cache.sqlite"
		if not db.exists():
			return False
		with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
			try:
				return c.execute("SELECT count(*) FROM pairs"
					).fetchone()[0] > 0
			except sqlite3.OperationalError:
				return False

	give_up = time.time() + 300
	while not scanned():
		if time.time() > give_up:
			raise SystemExit("timed out waiting for the scan")
		time.sleep(0.05)
	review = time.time() + 0.5
	time.sleep(3.0)
	# The first key only introduces the virtual keyboard.
	key("Shift_L", 1.0)
	for k, pause in [
		("Down", 1.6), ("Down", 1.6),
		("Right", 2.4), ("Down", 1.4), ("Down", 1.4),
		("Right", 2.4), ("Down", 1.6),
		("End", 2.6), ("Down", 1.6), ("Home", 2.0),
		("t", 2.0), ("Return", 2.6),
		# Nothing is recorded while nothing changes, so end on a change.
		("Down", 0.5),
	]:
		key(k, pause)
	end = time.time()
	pid = int((work / "rec.pid").read_text())
	# The recording is finalised on SIGINT, but in a headless session
	# wf-recorder can then wait forever for another frame.
	os.kill(pid, signal.SIGINT)
	deadline = time.time() + 5
	while running(pid) and time.time() < deadline:
		time.sleep(0.1)
	if running(pid):
		os.kill(pid, signal.SIGKILL)
	cage.terminate()
	cage.wait(timeout=10)

	rec = float((work / "rec.start").read_text())
	a, b, c = OPENING, review - rec, end - rec
	cut = work / "cut.mp4"
	subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw),
		"-filter_complex",
		f"[0:v]trim={a}:{b},setpts=(PTS-STARTPTS)/{SPEEDUP}[x];"
		f"[0:v]trim={b}:{c},setpts=PTS-STARTPTS[y];"
		f"[x][y]concat=n=2:v=1,fps={FPS}[v]",
		"-map", "[v]", "-c:v", "libx264", "-crf", "8", str(cut)],
		check=True)
	subprocess.run(["gifski", "--quiet", "--fps", str(FPS), "--width",
		str(WIDTH), "--quality", "90", "--motion-quality", "100",
		"--lossy-quality", "100", "-o", str(out), str(cut)], check=True)
	print(f"{out} ({out.stat().st_size / 2**20:.1f} MiB), "
		f"scan of {b - a:.0f} s shown at {SPEEDUP}x; work files in {work}")


if __name__ == "__main__":
	main()
