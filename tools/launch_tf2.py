"""Start Titanfall 2 straight in a level, or in the last save.

    launch_tf2.py                 pick from a list
    launch_tf2.py s2s             a level, by any unique part of its name
    launch_tf2.py s2s 15          the same, at start point 15 (SRMM's warp numbers)
    launch_tf2.py continue        the menu's Continue
    launch_tf2.py s2s 0 -windowed -noborder    what follows the start point goes to the game
    launch_tf2.py --check         test the menu patch in memory, change nothing

The game ignores +map, so the level is started by the main menu's own script.
That needs SRMM 2.4.2 (github.com/zweek/TF2SR-Menu-Mod), whose copy of the menu
script is stored uncompressed and is patched here, once, without moving a byte.
"""
import pathlib, shutil, struct, subprocess, sys, time, zlib

REPO = pathlib.Path(__file__).resolve().parent.parent
SAVE = pathlib.Path.home() / "Documents/Respawn/Titanfall2/profile/savegames/savegame.sav"
SCRIPT = ("nut", "scripts/vscripts/ui", "menu_main")

NAMES = {
    "sp_training": "The Pilot's Gauntlet", "sp_crashsite": "BT-7274",
    "sp_sewers1": "Blood and Rust", "sp_boomtown_start": "Into the Abyss 1",
    "sp_boomtown": "Into the Abyss 2", "sp_boomtown_end": "Into the Abyss 3",
    "sp_hub_timeshift": "Effect and Cause 1/3", "sp_timeshift_spoke02": "Effect and Cause 2",
    "sp_beacon": "The Beacon 1/3", "sp_beacon_spoke0": "The Beacon 2",
    "sp_tday": "Trial by Fire", "sp_s2s": "The Ark", "sp_skyway_v1": "The Fold Weapon",
}

# The parameter is removed once used, so quitting to the menu stays in the menu.
HOOK = b"""
	if ( Dev_CommandLineHasParm( "-bootlevel" ) )
		thread BootLevel()
"""
BOOT = b"""
void function BootLevel()
{
	string level = Dev_CommandLineParmValue( "-bootlevel" )
	int point = Dev_CommandLineParmValue( "-bootpoint" ).tointeger()
	Dev_CommandLineRemoveParm( "-bootlevel" )
	wait 1.0
	if ( level == "continue" )
	{
		SaveGame_LoadWithStartPointFallback( DETENT_FORCE_DISABLE, false )
		return
	}
	SetConVarInt( "sp_titanLoadoutCurrent", -1 )
	SetLevelNameForLoading( level )
	ExecuteLoadingClientCommands_SetStartPoint( level, point, DETENT_FORCE_DISABLE, false )
	ClientCommand( "map " + level )
}
"""


def patch_script(src):
    """The menu script with the boot hook, at exactly its old length."""
    def once(text, old, new):
        if text.count(old) != 1:
            sys.exit("The game's menu script is not the SRMM 2.4.2 one; nothing was changed.")
        return text.replace(old, new)

    hook, boot = (t.replace(b"\n", b"\r\n") for t in (HOOK, BOOT))
    anchor = b'\tActivatePanel( GetPanel( "MainMenuPanel" ) )\r\n'
    out = once(src, anchor, anchor + hook)
    # Room comes from the console-only sign-in block, which PC compiles out.
    first = b"\t#if CONSOLE_PROG\r\n\t\tif ( !Console_IsSignedIn() )"
    last = b"\t#endif // CONSOLE_PROG\r\n"
    once(out, first, b"")
    start = out.index(first)
    end = out.index(last, start) + len(last)
    out = out[:start] + out[end:] + boot
    if len(out) > len(src):
        sys.exit(f"Boot hook is {len(out) - len(src)} bytes too long.")
    return out + b"\n" * (len(src) - len(out))


def find_entry(d, want):
    """(offset of its CRC, archive number, offset, size) of one uncompressed VPK file."""
    pos = 16

    def text():
        nonlocal pos
        end = d.index(b"\0", pos)
        s, pos = d[pos:end].decode("latin1"), end + 1
        return s

    while ext := text():
        while path := text():
            while name := text():
                entry = pos
                _, preload, archive = struct.unpack_from("<IHH", d, pos)
                pos += 8
                parts = []
                while True:
                    parts.append(struct.unpack_from("<IHQQQ", d, pos))
                    pos += 32
                    if struct.unpack_from("<H", d, pos - 2)[0] == 0xFFFF:
                        break
                pos += preload
                if (ext, path, name) == want:
                    _, _, offset, packed, size = parts[0]
                    if len(parts) == 1 and packed == size:
                        return entry, archive, offset, size
                    return None
    return None


def patch_menu(game, write=True):
    directory = game / "vpk/englishclient_frontend.bsp.pak000_dir.vpk"
    d = bytearray(directory.read_bytes())
    found = find_entry(d, SCRIPT)
    if not found:
        sys.exit("SRMM is not installed. Unpack SRMM-v2.4.2-main.zip into " + str(game))
    entry, archive, offset, size = found
    data = game / f"vpk/client_frontend.bsp.pak000_{archive:03}.vpk"
    with open(data, "r+b" if write else "rb") as f:
        f.seek(offset)
        src = f.read(size)
        out = src if b"-bootlevel" in src else patch_script(src)
        crc = struct.pack("<I", zlib.crc32(out))
        if write and out != src:
            f.seek(offset)
            f.write(out)
        # Also repairs a run that was stopped between the two writes.
        if write and d[entry:entry + 4] != crc:
            d[entry:entry + 4] = crc
            directory.write_bytes(d)
    return src, out


def keep_save(game):
    """Starting a level replaces the one save that Continue loads, so copy it first."""
    if not SAVE.exists():
        return
    stamp = time.strftime("%Y-%m-%d_%H%M%S", time.localtime(SAVE.stat().st_mtime))
    copy = game / "_save_backups" / f"savegame_{stamp}.sav"
    if not copy.exists():
        copy.parent.mkdir(exist_ok=True)
        shutil.copy2(SAVE, copy)  # ponytail: ~27 MB each and never pruned
        print("Saved your checkpoint to", copy)


def choose(levels):
    print("  0  Continue")
    for i, level in enumerate(levels, 1):
        print(f"{i:3}  {level:22} {NAMES.get(level, '')}")
    pick = input("Number or name: ").strip()
    if pick.isdigit() and int(pick) <= len(levels):
        return "continue" if pick == "0" else levels[int(pick) - 1]
    return pick


def resolve(pick, levels):
    pick = pick.lower()
    if pick == "continue" or pick in levels:
        return pick
    if "sp_" + pick in levels:
        return "sp_" + pick
    hits = [l for l in levels if pick and (pick in l or pick in NAMES.get(l, "").lower())]
    if len(hits) != 1:
        sys.exit(f"'{pick}' matches {', '.join(hits) or 'no level'}.")
    return hits[0]


def main(args):
    conf = (REPO / "remix-build.cfg").read_text(encoding="utf-8-sig")
    game = pathlib.Path(next(l[9:].strip() for l in conf.splitlines() if l.startswith("GAME_DIR=")))
    installed = {p.stem for p in (game / "r2/maps").glob("sp_*.stbsp")}
    levels = [l for l in NAMES if l in installed] + sorted(installed - NAMES.keys())

    if args == ["--check"]:
        src, out = patch_menu(game, write=False)
        assert len(src) == len(out) and out.count(b"thread BootLevel()") == 1
        assert out.count(b"{") == out.count(b"}")
        assert out.count(b"#if") - out.count(b"#endif") == src.count(b"#if") - src.count(b"#endif")
        assert resolve("s2s", levels) == "sp_s2s" and resolve("beacon", levels) == "sp_beacon"
        print("OK:", len(out), "bytes,", len(levels), "levels")
        return

    level = resolve(args[0] if args else choose(levels), levels)
    point = args[1] if len(args) > 1 else "0"
    if not point.isdigit():
        sys.exit("The start point must be a number.")
    if b"titanfall2.exe" in subprocess.run(["tasklist"], capture_output=True).stdout.lower():
        sys.exit("Titanfall 2 is already running. Close it first.")
    if level == "continue" and not SAVE.exists():
        sys.exit("There is no save to continue.")
    patch_menu(game)
    if level != "continue":
        keep_save(game)
    subprocess.Popen([game / "Titanfall2.exe", "-bootlevel", level, "-bootpoint", point, *args[2:]], cwd=game)
    print("Starting", level)


if __name__ == "__main__":
    main(sys.argv[1:])
