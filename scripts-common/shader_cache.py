"""Cache and scheduling for compile_shaders.py, after OpenRemix's scripts/shaders/stage_cache.py.

A shader's SPIR-V depends only on its preprocessed source, the compiler and its flags, and
preprocessing takes 1-2 s where a compile takes 10 or more. So finished shaders are kept under a hash of
those: an edit that does not reach a variant (a comment, code under another variant's #if, a branch
switch, an edit undone) is a lookup. Each shader's last time and peak memory are kept too: the longest
start first, and as many run at once as memory holds.

The cache is _ShaderCache in the repository. REMIX_SHADER_CACHE moves it, empty turns it off.
It keeps REMIX_SHADER_CACHE_MB (2048) of the most recently used shaders.

    python scripts-common/shader_cache.py      checks this file
"""
import ctypes, hashlib, json, os, re, subprocess, sys, threading, time

FORMAT = 1      # Change it when what a cached shader holds changes.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_lock = threading.Lock()


def _replace(path, data):
    temporary = f'{path}.{os.getpid()}.{threading.get_ident()}.tmp'
    try:
        with open(temporary, 'wb') as file:
            file.write(data)
        os.replace(temporary, path)
    except OSError:
        pass    # Only a cache.


def hash_files(paths):
    digest = hashlib.sha256()
    for path in paths:
        if os.path.exists(path):
            with open(path, 'rb') as file:
                digest.update(os.path.basename(path).encode() + b'\0' + hashlib.sha256(file.read()).digest())
    return digest.hexdigest()


class Cache:
    def __init__(self, path=os.environ.get('REMIX_SHADER_CACHE', os.path.join(_REPO, '_ShaderCache'))):
        self.path = path
        self.stats = {}     # shader name -> [seconds, peak bytes] of its last compile
        if path:
            os.makedirs(path, exist_ok=True)
            try:
                with open(os.path.join(path, 'stats.json')) as file:
                    self.stats = json.load(file)
            except (OSError, ValueError):
                pass

    def _file(self, key):
        return os.path.join(self.path, key[:2], key)

    def get(self, key):
        if not self.path:
            return None
        try:
            with open(self._file(key), 'rb') as file:
                data = file.read()
            os.utime(self._file(key))
            return data
        except OSError:
            return None

    def put(self, key, data):
        if self.path:
            os.makedirs(os.path.dirname(self._file(key)), exist_ok=True)
            _replace(self._file(key), data)

    def measured(self, name, seconds, peak):
        with _lock:
            self.stats[name] = [round(seconds, 1), peak]

    def seconds(self, name):
        """Expected compile time. A shader never measured may be a long one, so it goes first."""
        return self.stats[name][0] if name in self.stats else float('inf')

    def memory(self, name):
        """Expected peak memory: the last one with a margin, or the largest seen."""
        if name in self.stats:
            return int(self.stats[name][1] * 1.15)
        return max([1 << 30] + [peak for _, peak in self.stats.values()])

    def close(self):
        """Saves the measurements and drops the least recently used shaders over the limit."""
        if not self.path:
            return
        _replace(os.path.join(self.path, 'stats.json'), json.dumps(self.stats, indent=1, sort_keys=True).encode())
        files = []
        for root, _, names in os.walk(self.path):
            for name in names:
                if name != 'stats.json':
                    try:
                        status = os.stat(os.path.join(root, name))
                        files.append((status.st_mtime, status.st_size, os.path.join(root, name)))
                    except OSError:
                        pass
        total = sum(size for _, size, _ in files)
        for _, size, path in sorted(files):
            if total <= int(os.environ.get('REMIX_SHADER_CACHE_MB', '2048')) << 20:
                break
            try:
                os.remove(path)
                total -= size
            except OSError:
                pass


def _process_memory(process):
    """(now, peak) committed bytes of a process."""
    if os.name != 'nt':
        return 0, 0
    # PROCESS_MEMORY_COUNTERS: two 32 bit values, then sizes. The last two are the committed bytes and their peak.
    counters = (ctypes.c_size_t * 9)()
    size = ctypes.sizeof(counters)
    ctypes.cast(counters, ctypes.POINTER(ctypes.c_uint32))[0] = size
    ok = ctypes.WinDLL('psapi').GetProcessMemoryInfo(ctypes.c_void_p(int(process._handle)), counters, size)
    return (counters[7], counters[8]) if ok else (0, 0)


def free_memory():
    """Bytes of memory a new process can still get."""
    if os.name != 'nt':
        return sys.maxsize
    # MEMORYSTATUSEX: length and load as 32 bit, then total/free for physical, page file, virtual, and extended.
    status = (ctypes.c_uint64 * 8)()
    ctypes.cast(status, ctypes.POINTER(ctypes.c_uint32))[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(status):
        return sys.maxsize
    return min(status[2], status[4])


class Pool:
    """Holds a process back until its expected peak fits in the memory that is free, less what the running
    ones will still grow by. slangc crashes without a message when memory runs out. One always runs."""

    def __init__(self, reserve=4 << 30, free=free_memory):
        self.reserve = reserve      # Stays free for everything else.
        self.free = free
        self.running = {}   # ticket -> [expected peak, process or None]
        self.waiting = {}   # ticket -> expected seconds

    def fits(self, size):
        """Call with the lock held, or before anything runs."""
        growth = sum(max(0, peak - (_process_memory(process)[0] if process else 0))
                     for peak, process in self.running.values())
        return not self.running or size + growth + self.reserve <= self.free()

    def _start(self, ticket, size):
        with _lock:
            if self.waiting[ticket] < max(self.waiting.values()) or not self.fits(size):
                return False
            del self.waiting[ticket]
            self.running[ticket] = [size, None]
            return True

    def run(self, command, size, seconds=0, stopped=lambda: False):
        """Runs a command once it fits, the longest waiting one first.
        Returns (exit code, output, seconds, peak bytes)."""
        ticket = object()
        with _lock:
            self.waiting[ticket] = seconds
        while not self._start(ticket, size):
            if stopped():
                with _lock:
                    del self.waiting[ticket]
                return 1, '', 0, 0
            time.sleep(0.1)
        try:
            start = time.time()
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            with _lock:
                self.running[ticket][1] = process
            output = process.communicate()[0].decode('utf-8', errors='replace').strip()
            return process.returncode, output, time.time() - start, _process_memory(process)[1]
        finally:
            with _lock:
                del self.running[ticket]


_includes = {}


def _read_includes(path):
    if path not in _includes:
        with open(path, encoding='utf-8', errors='replace') as file:
            _includes[path] = re.findall(r'^[ \t]*#[ \t]*include[ \t]*["<]([^">]+)[">]', file.read(), re.M)
    return _includes[path]


def scan_dependencies(source, include_paths):
    """Every file the source can include, whatever its #if says. slangc writes no dependencies when it only
    preprocesses. A file too many costs a lookup, one too few would leave a shader out of date."""
    found, queue = {}, [os.path.abspath(source)]
    while queue:
        path = queue.pop()
        if os.path.normcase(path) in found:
            continue
        found[os.path.normcase(path)] = path
        for name in _read_includes(path):
            for directory in [os.path.dirname(path), *include_paths]:
                candidate = os.path.abspath(os.path.join(directory, name))
                if os.path.isfile(candidate):
                    queue.append(candidate)
                    break
    return list(found.values())


def write_depfile(path, target, dependencies):
    escape = lambda name: re.sub(r'([\\: ])', r'\\\1', name)
    with open(path, 'w') as file:
        file.write(escape(target) + ': ' + ' '.join(escape(name) for name in dependencies) + '\n')


if __name__ == '__main__':
    import tempfile
    import depfile
    with tempfile.TemporaryDirectory() as directory:
        cache = Cache(os.path.join(directory, 'cache'))
        assert cache.get('abcd') is None
        cache.put('abcd', b'spirv')
        assert cache.get('abcd') == b'spirv'
        assert cache.seconds('new') == float('inf') and cache.memory('new') == 1 << 30
        cache.measured('known', 12.34, 1000)
        cache.close()
        assert Cache(cache.path).seconds('known') == 12.3 and Cache(cache.path).memory('known') == 1150
        os.environ['REMIX_SHADER_CACHE_MB'] = '0'
        cache.close()
        assert cache.get('abcd') is None

        a, b, c = (os.path.join(directory, name) for name in ('a.slang', 'b b.h', 'c.h'))
        for path, text in ((a, '#if 0\n#include "b b.h"\n#endif\n#include "missing.h"\n'), (b, ' # include <c.h>\n'), (c, '#include "a.slang"')):
            with open(path, 'w') as file:
                file.write(text)
        dependencies = scan_dependencies(a, [directory])
        assert set(dependencies) == {a, b, c}
        write_depfile(os.path.join(directory, 'a.d'), 'x/a.spv', dependencies)
        with open(os.path.join(directory, 'a.d')) as file:
            assert depfile.parse(file.readlines(), 'a.spv') == dependencies

    pool = Pool(free=lambda: 6 << 30)
    assert pool.fits(100 << 30)                     # nothing runs, so it may
    pool.running[1] = [1 << 30, None]
    assert pool.fits(1 << 30) and not pool.fits(2 << 30)
    pool.running.clear()
    code, output, _, peak = pool.run([sys.executable, '-c', 'x = bytearray(200 << 20); print("hi"); raise SystemExit(3)'], 0)
    assert (code, output) == (3, 'hi') and (os.name != 'nt' or 200 << 20 < peak < 400 << 20), (code, output, peak)
    print('shader_cache: OK')
