"""Tells which shader source the running game is really using.

    python scripts-common/live_shader.py [timeout_s]    wait until the game runs the current source

compile_shaders.py stamps every live reload with a hash of the source it compiled,
and the game uses a reloaded shader from its next frame on. So the source on disk is
live exactly when the newest stamp in the log is its hash and that reload ended "ok".
"""
import hashlib, os, pathlib, re, sys, time

REPO = pathlib.Path(__file__).resolve().parent.parent
SHADERS = REPO / "src/dxvk/shaders/rtx"
LOG = pathlib.Path(r"C:\Users\Friss\Downloads\Titanfall2.v2.0.11.0\rtx-remix\logs\remix-dxvk.log")


def source_stamp(root=SHADERS):
    """Hash of the names and contents of every shader source file."""
    h = hashlib.sha1()
    for path in sorted(pathlib.Path(root).rglob("*")):
        if path.is_file():
            h.update(path.relative_to(root).as_posix().encode() + b"\0")
            h.update(hashlib.sha1(path.read_bytes()).digest())
    return h.hexdigest()[:12]


def state(text, stamp):
    """'live', 'failed' or 'waiting' for this source, from the text of the log."""
    marks = [(m.start(), m[1]) for m in re.finditer(r"\[ShaderSource\] (\w+)", text)]
    if not marks or marks[-1][1] != stamp:
        return "waiting"
    result = re.search(r"\[ShaderLiveEdit\] reload (ok|INCOMPLETE|FAILED)", text[marks[-1][0]:])
    return "waiting" if not result else "live" if result[1] == "ok" else "failed"


def wait_live(timeout=90):
    """Block until the game runs the source on disk. Raises if it cannot."""
    stamp, start = source_stamp(), time.time()
    while time.time() - start < timeout:
        text = LOG.read_text(encoding="utf-8", errors="replace")
        now = state(text, stamp)
        if now == "failed":
            at = text.rindex("[ShaderSource] " + stamp)
            raise SystemExit("shader compile FAILED, the old shaders stay in use:\n" + text[at:][:3000])
        if now == "live":
            waiting = re.search(r"new inputs, run live_patch\.py:(.*)", text[text.rindex("[ShaderSource] " + stamp):])
            if waiting:
                raise SystemExit("NOT live: the C++ does not bind the new inputs of%s yet. Run live_patch.py." % waiting[1])
            time.sleep(0.5)     # a few frames, so that the picture shows it
            return stamp
        time.sleep(0.3)
    raise SystemExit("REFUSED: the game is not running the source on disk (%s) after %ds" % (stamp, timeout))


if __name__ == "__main__":
    a, b = "[ShaderSource] aaa\n", "[ShaderLiveEdit] reload "
    assert state(a, "aaa") == "waiting" and state(a + b + "ok", "aaa") == "live"
    assert state(a + b + "ok", "bbb") == "waiting" and state(a + b + "FAILED: x", "aaa") == "failed"
    assert state(a + b + "ok\n[ShaderSource] bbb\n", "bbb") == "waiting"
    print("live:", wait_live(float(sys.argv[1]) if len(sys.argv) > 1 else 90))
