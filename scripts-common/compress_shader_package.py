"""Compresses the shader package on every core, in the format of external/shader_blob_compress.

That tool uses one thread at the highest level: 211 s for 656 MB, where this takes 8 s for a file
about twice the size (119 MB, not 55). Both split the DWORDs into 4 byte arrays, last byte first, and write one .xz stream.
This one has a block for every 32 MB, which rtx_shader_package.cpp also unpacks in parallel.

    python scripts-common/compress_shader_package.py      checks this file
"""
import ctypes, os

LIBLZMA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'external/shader_blob_compress/bin/liblzma.dll')
PRESET = 1
BLOCK_SIZE = 32 << 20
_FINISH, _OK, _STREAM_END, _CHECK_CRC32 = 3, 0, 1, 1


class _Stream(ctypes.Structure):    # lzma_stream
    _fields_ = [('next_in', ctypes.c_void_p), ('avail_in', ctypes.c_size_t), ('total_in', ctypes.c_uint64),
                ('next_out', ctypes.c_void_p), ('avail_out', ctypes.c_size_t), ('total_out', ctypes.c_uint64),
                ('reserved', ctypes.c_uint64 * 16)]


class _Threads(ctypes.Structure):   # lzma_mt
    _fields_ = [('flags', ctypes.c_uint32), ('threads', ctypes.c_uint32), ('block_size', ctypes.c_uint64),
                ('timeout', ctypes.c_uint32), ('preset', ctypes.c_uint32), ('filters', ctypes.c_void_p),
                ('check', ctypes.c_int), ('reserved', ctypes.c_uint64 * 16)]


def compress(source, destination, liblzma=LIBLZMA):
    lzma = ctypes.CDLL(os.path.abspath(liblzma))
    lzma.lzma_end.restype = None
    with open(source, 'rb') as file:
        data = file.read()
    data += b'\0' * (-len(data) % 4)
    data = b''.join(data[3 - plane::4] for plane in range(4))

    stream = _Stream(next_in=ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p).value, avail_in=len(data))
    # Half the threads: C++ compiles at the same time.
    options = _Threads(threads=max(1, (os.cpu_count() or 1) // 2), block_size=BLOCK_SIZE, preset=PRESET, check=_CHECK_CRC32)
    result = lzma.lzma_stream_encoder_mt(ctypes.byref(stream), ctypes.byref(options))
    if result != _OK:
        raise RuntimeError(f'liblzma could not start (error {result})')
    try:
        chunk = ctypes.create_string_buffer(1 << 20)
        with open(destination, 'wb') as file:
            while result == _OK:
                stream.next_out, stream.avail_out = ctypes.addressof(chunk), len(chunk)
                result = lzma.lzma_code(ctypes.byref(stream), _FINISH)
                file.write(memoryview(chunk)[:len(chunk) - stream.avail_out])
        if result != _STREAM_END:
            raise RuntimeError(f'liblzma failed (error {result})')
    except BaseException:
        os.remove(destination)      # A partial file would look up to date.
        raise
    finally:
        lzma.lzma_end(ctypes.byref(stream))


if __name__ == '__main__':
    import lzma, tempfile
    with tempfile.TemporaryDirectory() as directory:
        source, packed = os.path.join(directory, 'in'), os.path.join(directory, 'out')
        original = os.urandom(3 << 20) + bytes(range(256)) * (300 << 10) + b'abc'    # over two blocks, not whole DWORDs
        with open(source, 'wb') as file:
            file.write(original)
        compress(source, packed)
        with open(packed, 'rb') as file:
            planes = lzma.decompress(file.read())
        count, unpacked = len(planes) // 4, bytearray(len(planes))
        for plane in range(4):
            unpacked[3 - plane::4] = planes[plane * count:(plane + 1) * count]
        assert unpacked == original + b'\0'
    print('compress_shader_package: OK')
