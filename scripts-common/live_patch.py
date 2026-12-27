"""Compile the modified C++ files and patch them into the running game (Live++).

    python scripts-common/live_patch.py [timeout_s]     patch
    python scripts-common/live_patch.py --rebuild       only destroy and rebuild the state

Refuses when the running game is not the last build: a patch is linked against
the build folder's objects, so applying it to any other DLL corrupts the game.
What a patch may change is documented in src/d3d11/d3d11_livepp.h.
"""
import collections, ctypes, hashlib, json, os, pathlib, re, struct, subprocess, sys, time

REPO = pathlib.Path(__file__).resolve().parent.parent
GAME = pathlib.Path(r"C:\Users\Friss\Downloads\Titanfall2.v2.0.11.0")
BUILD = REPO / "_Comp64Release"
BUILT = BUILD / "src/d3d11/d3d11.dll"
PCH = BUILD / "src/dxvk/libdxvk.a.p/dxvk.pch.pch"
SCOPES = BUILD / ".live_patch_scopes.json"  # per_thread_places of every source as the game runs it
INSTALLED = GAME / "bin/x64_retail/d3d11.dll"
CONF = GAME / "rtx-remix/live.conf"
LOG = GAME / "rtx-remix/logs/remix-dxvk.log"


def bump(text, key):
    """Raise rtx.liveTweak.<key> by one, adding it at 1 if absent."""
    pat = re.compile(rf"^(rtx\.liveTweak\.{key}\s*=\s*)(\d+)", re.M)
    if pat.search(text):
        return pat.sub(lambda m: m[1] + str(int(m[2]) + 1), text)
    return text.rstrip("\r\n") + f"\nrtx.liveTweak.{key} = 1\n"


def read_ninja_deps(data):
    """{output: [inputs]} from ninja's binary dependency log."""
    pos, paths, deps = data.index(b"\n") + 5, [], {}
    while pos < len(data):
        size, = struct.unpack_from("<I", data, pos)
        is_deps, size = size >> 31, size & 0x7FFFFFFF
        record = data[pos + 4:pos + 4 + size]
        pos += 4 + size
        if is_deps:
            ids = struct.unpack("<%dI" % (size // 4), record)
            deps[paths[ids[0]]] = [paths[i] for i in ids[3:]]
        else:
            paths.append(record[:-4].rstrip(b"\0").decode())
    return deps


def refuse_changed_shared_headers(since):
    """Refuse if a header inside the precompiled header, such as rtx_options.h, changed after since.

    Every renderer file is built on that header, so one word in it means patching about
    200 files at once. That crashed the game twice (2026-12-24, 2026-12-25), and patching
    only some of them leaves the rest with the old layout, which crashes it too.
    """
    deps = read_ninja_deps((BUILD / ".ninja_deps").read_bytes())
    through_pch = next(v for k, v in deps.items() if k.endswith("dxvk.pch.pch"))
    changed = sorted(p.relative_to(REPO).as_posix() for p in {(BUILD / d).resolve() for d in through_pch}
                     if REPO in p.parents and p.is_file() and p.stat().st_mtime > since)
    if changed:
        sys.exit("REFUSED before compiling. These headers are part of the precompiled header and changed since the build:\n  "
                 + "\n  ".join(changed) + "\nPatching that many files at once crashes the game. It needs a normal build.")


def compile_new_shaders():
    """Compile the shaders the C++ includes that have never been compiled.

    The game recompiles shaders it has loaded, but a brand new one has to exist before
    the C++ that uses it runs. Its header is empty, and the shader is not in the package
    the game was built with, so ShaderManager::getSpirvCode reads the .spv made here.
    Uses the build's own command, limited to those shaders and without the package.
    Once patched in, the shader is edited live like any other.
    """
    out = BUILD / "src/dxvk/rtx_shaders"
    wanted = set()
    for top in ("src/dxvk", "src/d3d11"):
        for p in (REPO / top).rglob("*"):
            if p.suffix in (".cpp", ".h"):
                wanted |= set(re.findall(r'#include\s*[<"]rtx_shaders/(\w+)\.h[>"]', p.read_text(encoding="utf-8", errors="replace")))
    new = sorted(n for n in wanted if not (out / (n + ".h")).exists())
    if not new:
        return
    print("compiling new shaders: " + ", ".join(new), flush=True)
    ninja = (BUILD / "build.ninja").read_text(encoding="utf-8", errors="replace")
    command = re.search(r"build src/dxvk/rtx_shaders\.dat .*\n(?: .*\n)*? COMMAND = (.*)", ninja)[1]
    names = out / "_new_shaders.txt"
    names.write_text("\n".join(new) + "\n")
    done = subprocess.run(command + ' "-package" "" "-binary" "-only" "%s"' % names, capture_output=True, text=True, cwd=BUILD)
    missing = [n for n in new if not (out / (n + ".spv")).exists()]
    if done.returncode or missing:
        sys.exit("REFUSED: a new shader did not compile:\n" + done.stdout[-3000:] + done.stderr[-1000:])
    for n in new:
        (out / (n + ".h")).touch()


def per_thread_names(path):
    """Names of the thread_local variables in a COFF object, plain or /bigobj."""
    data = path.read_bytes()
    big = data[:4] == b"\0\0\xff\xff"
    if big:
        sections, symbols, count = struct.unpack_from("<III", data, 44)
        table, record = 56, struct.Struct("<8sIiHBB")
    else:
        sections, _, symbols, count, optional = struct.unpack_from("<HIIIH", data, 2)
        table, record = 20 + optional, struct.Struct("<8sIHHBB")
    tls = {i + 1 for i in range(sections) if data.startswith(b".tls", table + 40 * i)}
    if not big and tls and max(tls) > 32767:
        sys.exit("REFUSED: %s has per-thread variables past section 32767, which Live++ gets wrong. "
                 "Compile it with /bigobj." % path.name)
    strings, names, aux = symbols + count * record.size, set(), 0
    if not tls:
        return names
    for name, _, section, _, _, extra in record.iter_unpack(data[symbols:strings]):
        if aux:
            aux -= 1
            continue
        aux = extra
        if section in tls and not name.startswith(b".tls"):
            if name[:4] == b"\0\0\0\0":
                at = strings + struct.unpack("<I", name[4:])[0]
                name = data[at:data.index(b"\0", at)]
            names.add(name.rstrip(b"\0").decode())
    return names


def new_per_thread_names(since):
    """thread_locals that the compiled patch has and the running game does not.

    Live++ cannot add one, and using it crashes. A thread_local inside a function
    is named after the number of scopes before it, so adding an `if` above one
    renames it: that was the crash of 2026-12-24.
    """
    found = []
    for patched in (BUILD / "src").rglob("*.obj.lpp_patch"):
        original = patched.with_name(patched.name[:-len(".lpp_patch")])
        if patched.stat().st_mtime > since and original.exists():
            found += sorted(per_thread_names(patched) - per_thread_names(original))
    return found


def per_thread_places(text):
    """[declaration, scopes opened before it in its function] for each thread_local in a source.

    new_per_thread_names finds a renamed one for certain, but only after minutes of
    compiling. This finds the usual cause, an `if` or block added above one, before.
    ponytail: a function ends at a `}` indented by at most 2, as this code is written.
    """
    if "thread_local" not in text:
        return []
    text = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])+\'',
                  lambda m: "\n" * m[0].count("\n") or " ", text, flags=re.S)
    places, scopes = [], 0
    for line in text.split("\n"):
        if "thread_local" in line:
            places.append([" ".join(line.split()), scopes])
        scopes += len(re.findall(r"\b(?:if|for|while|switch|else|do|try|catch)\b|^\s*\{", line))
        if re.match(r" {0,2}\}", line):
            scopes = 0
    return places


def source_places():
    """per_thread_places of every source. For a header also its constants: a `static constexpr`
    member with two helpers added to rtx_uv_distortion.h renumbered the thread_locals of
    d3d11_rtx.cpp (2026-12-25). Which of them did it was not separated."""
    places = {}
    for p in (REPO / "src").rglob("*"):
        if p.suffix in (".cpp", ".h"):
            text = p.read_text(encoding="utf-8", errors="replace")
            places[p.relative_to(REPO).as_posix()] = per_thread_places(text) + (
                [[" ".join(l.split()), 0] for l in re.findall(r"^\s*static constexpr[^\n]*", text, re.M)] if p.suffix == ".h" else [])
    return places


def moved_per_thread(before, now):
    """Descriptions of the thread_locals in `now` that `before` does not have in the same place."""
    moved = []
    for name, places in now.items():
        if name in before:
            count = lambda p: collections.Counter(map(tuple, p))
            moved += ["%s: %s" % (name, line[:110]) for line, _ in count(places) - count(before[name])]
    return moved


def check_before_compiling(built):
    """Refuse at once an edit that new_per_thread_names would refuse minutes later."""
    now = source_places()
    known = json.loads(SCOPES.read_text()) if SCOPES.exists() and SCOPES.stat().st_mtime > built else {}
    for name in now:    # not edited since the build, so it is what the game runs
        if name not in known and (REPO / name).stat().st_mtime < built:
            known[name] = now[name]
    SCOPES.write_text(json.dumps(known))
    moved = moved_per_thread(known, now)
    if moved:
        sys.exit("REFUSED before compiling. These thread_local variables are new, or have an added or removed "
                 "if/else/for/{} above them in their function (or it is a new constant in a header):\n  "
                 + "\n  ".join(moved) + "\nPut the new code in a function of its own, a constant in the .cpp.")


class ProcessEntry(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("usage", ctypes.c_uint32), ("pid", ctypes.c_uint32),
                ("heap", ctypes.c_void_p), ("module", ctypes.c_uint32), ("threads", ctypes.c_uint32),
                ("parent", ctypes.c_uint32), ("priority", ctypes.c_int32), ("flags", ctypes.c_uint32),
                ("name", ctypes.c_wchar * 260)]


def end_children(name, parent_name):
    """End, as failed, every process called name that a parent_name started. Returns how many."""
    k, ptr = ctypes.WinDLL("kernel32"), ctypes.c_void_p
    k.CreateToolhelp32Snapshot.restype = k.OpenProcess.restype = ptr
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [ptr, ptr]
    k.TerminateProcess.argtypes, k.CloseHandle.argtypes = [ptr, ctypes.c_uint32], [ptr]
    snapshot, entry, found = k.CreateToolhelp32Snapshot(2, 0), ProcessEntry(), []
    entry.size = ctypes.sizeof(entry)
    more = k.Process32FirstW(snapshot, ctypes.byref(entry))
    while more:
        found.append((entry.pid, entry.parent, entry.name.lower()))
        more = k.Process32NextW(snapshot, ctypes.byref(entry))
    k.CloseHandle(snapshot)
    parents, ended = {pid for pid, _, n in found if n == parent_name.lower()}, 0
    for pid, parent, n in found:
        if n == name.lower() and parent in parents:
            process = k.OpenProcess(1, False, pid)
            if process:
                ended += bool(k.TerminateProcess(process, 1))
                k.CloseHandle(process)
    return ended


class PatchGate:
    """Makes the linker wait for our check of the compiled files.

    Live++ links as soon as it has compiled, a linked patch cannot be dropped, and
    no new one is taken while one waits. So hold the files that the linker may
    write, with an oplock: Windows pauses whoever opens such a file until it is
    let go (the patch links) or refused as in use (the link fails, and Live++
    carries on as after any failed link).
    """
    REQUEST_BATCH, ACKNOWLEDGE = 0x90008, 0x9000C

    class Overlapped(ctypes.Structure):
        _fields_ = [("internal", ctypes.c_void_p * 2), ("offset", ctypes.c_uint64), ("event", ctypes.c_void_p)]

    def __init__(self):
        k, ptr, u32 = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.c_void_p, ctypes.c_uint32
        k.CreateFileW.restype = k.CreateEventW.restype = ptr
        k.CreateFileW.argtypes = [ctypes.c_wchar_p, u32, u32, ptr, u32, u32, ptr]
        k.CreateEventW.argtypes = [ptr, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
        k.DeviceIoControl.argtypes = [ptr, u32, ptr, u32, ptr, u32, ptr, ptr]
        k.WaitForSingleObject.argtypes = [ptr, u32]
        k.CloseHandle.argtypes = [ptr]
        self.k, self.held, self.refused = k, [], set()
        folder = BUILT.parent
        used = [int(m[1]) for p in folder.iterdir() if (m := re.match(r"d3d11\.patch_(\d+)\.exe", p.name))]
        for n in range(1, max(used, default=0) + 21):   # the next number depends on when the game started
            path = folder / ("d3d11.patch_%d.exe" % n)
            handle = k.CreateFileW(str(path), 0x80000000, 0, None, 4, 0x40000000, None)
            if handle == ptr(-1).value:
                continue    # loaded in the game
            self.held.append((path, handle, self._control(handle, self.REQUEST_BATCH)))

    def _control(self, handle, code):
        state = self.Overlapped(event=self.k.CreateEventW(None, True, False, None))
        for attempt in range(50):
            if self.k.DeviceIoControl(handle, code, None, 0, None, 0, None, ctypes.byref(state)) \
                    or ctypes.get_last_error() == 997:
                return state
            if ctypes.get_last_error() != 300:    # 300: someone has it open, such as a virus scan of the new file
                break
            time.sleep(0.2)
        sys.exit("REFUSED: cannot hold the patch files, error %d" % ctypes.get_last_error())

    def linker_waits(self):
        return any(self.k.WaitForSingleObject(s.event, 0) == 0 for _, _, s in self.held)

    def refuse(self):
        """Call until the link fails. Live++ skips the files refused here and links into
        the first free number, so what makes the link fail is ending its linker."""
        end_children("link.exe", "LPP_Broker.exe")
        for path, handle, state in self.held:
            if path not in self.refused and self.k.WaitForSingleObject(state.event, 0) == 0:
                self._control(handle, self.ACKNOWLEDGE)
                self.refused.add(path)
                print("refused " + path.name, flush=True)

    def release(self):
        for path, handle, _ in self.held:
            opened = self.k.WaitForSingleObject(_.event, 0) == 0
            self.k.CloseHandle(handle)
            if not opened and path.stat().st_size == 0:    # ours
                for attempt in range(10):    # an empty file left here fails the next build's install step
                    try:
                        path.unlink()
                        break
                    except PermissionError:    # someone has it open, such as a virus scan of the new file
                        time.sleep(0.2)
                else:
                    print("could not delete the empty " + str(path), flush=True)
        self.held = []


def game_start():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "[DateTimeOffset]::new((Get-Process Titanfall2 -EA Stop | sort StartTime | select -First 1).StartTime).ToUnixTimeSeconds()"],
                         capture_output=True, text=True).stdout.strip()
    if not out:
        sys.exit("REFUSED: the game is not running.")
    return int(out)


def main():
    assert bump("a = 1\nrtx.liveTweak.patchCode = 9\n", "patchCode") == "a = 1\nrtx.liveTweak.patchCode = 10\n"
    assert bump("a = 1", "patchCode") == "a = 1\nrtx.liveTweak.patchCode = 1\n"
    body = "void f() {\n  thread_local int a;\n%s  static thread_local int b = 0;\n}\n"
    before, same, added = ({"x": per_thread_places(body % s)} for s in ("", "  g(); // if\n", "  if (x)\n    g();\n"))
    assert not moved_per_thread(before, same) and len(moved_per_thread(before, added)) == 1
    rebuild = "--rebuild" in sys.argv
    args =[a for a in sys.argv[1:] if not a.startswith("--")]
    limit = float(args[0]) if args else (60 if rebuild else 900)

    if not rebuild:
        digests = {hashlib.sha256(p.read_bytes()).digest() for p in (BUILT, INSTALLED)}
        if len(digests) != 1:
            sys.exit("REFUSED: the game's d3d11.dll is not the last build. Deploy it and restart the game.")
        built, started = BUILT.stat().st_mtime, game_start()
        if built < PCH.stat().st_mtime < started:
            sys.exit("REFUSED: a live patch changed the build folder and the game was restarted since. Build first.")
        # The precompiled header's own time: an edit made while the build ran is older than the DLL but not in it.
        refuse_changed_shared_headers(min(built, PCH.stat().st_mtime))
        check_before_compiling(built)
        places = source_places()    # as compiled; the source may change meanwhile
        compile_new_shaders()
        # Live++ only notices a file that changes while it is attached.
        touch = {p for p in (REPO / "src").rglob("*.cpp") if built < p.stat().st_mtime < started}
        for p in touch:
            os.utime(p)
        if touch:
            print("recompiling %d more files that would have been missed" % len(touch))

    gate = None if rebuild else PatchGate()
    with open(LOG, encoding="utf-8", errors="replace") as log:
        log.seek(0, 2)
        text = CONF.read_bytes().decode()
        CONF.write_bytes(bump(text, "recycleState" if rebuild else "patchCode").encode())
        start, line, failed = time.time(), "", None
        request = re.search(r"patchCode\s*=\s*(\d+)", CONF.read_text())
        while time.time() - start < limit:
            if failed and time.time() - failed > 1:
                return 1    # here, not when the log goes quiet: the game writes to it all the time
            if failed and gate:
                gate.refuse()
            if gate and gate.held and not failed and gate.linker_waits():
                renamed = new_per_thread_names(start)
                if renamed:
                    print("REFUSED: not applied. It adds or renames these thread_local variables:\n  "
                          + "\n  ".join(renamed) + "\nMove the new code into its own function, or below them."
                          + "\nThe LINK FAILED below is this script throwing the patch away.", flush=True)
                    gate.refuse()
                    failed = time.time() + 20    # until the link error arrives
                else:
                    text = re.sub(r"(?m)^rtx\.liveTweak\.patchApproved.*\r?\n?", "", CONF.read_bytes().decode())
                    CONF.write_bytes((text.rstrip("\r\n") + "\nrtx.liveTweak.patchApproved = %s\n" % request[1]).encode())
                    gate.release()
            chunk = log.readline()
            if not chunk:
                if failed and time.time() - failed > 1:
                    return 1
                time.sleep(0.05)
                continue
            line += chunk
            if not line.endswith("\n"):
                continue
            done, line = line.rstrip(), ""
            if (failed and failed <= time.time()) or re.search(r"\[LiveCode\]|\[StateRecycle\]|UnhandledEx", done):
                print("+%.1fs %s" % (time.time() - start, done[:600]), flush=True)
            if "[LiveCode]" in done and "FAILED" in done:
                failed = time.time()
            if "UnhandledEx" in done:
                return 1
            if "[StateRecycle]" in done and " done" in done and (rebuild or " patch=1" in done):
                if not rebuild:
                    SCOPES.write_text(json.dumps(places))
                return 0
    print("TIMEOUT after %.0fs" % limit)
    return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")    # log lines hold characters a Windows console cannot print
    sys.exit(main())
