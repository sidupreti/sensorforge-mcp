"""A .tflite compiled into firmware as a C array, found by its contents (bytes 4-7 "TFL3"), whatever the file is called and
whether it is written as bytes or 32-bit words: the same reading as the service's (sfopt/c_array.py), so a firmware zip the
service takes is not refused here first. Standard library only.

0.1.1 (12-06 review, P1): one regex over the whole file, quadratic (30 KB of nested braces took 4.3 s, 60 KB 18 s), and a list of
every value (~250 bytes of memory per model byte, with no size cap when the model was read): now as the service reads it, linear
and bounded. has_tflite() reads only the first values of each array (the check before an upload); tflite_in() reads one whole
array once its first bytes say TFL3, up to MAX_MODEL_BYTES (ArrayTooLarge). A zip member is read from memory when small, else
from a temporary file through mmap."""
import mmap
import os
import re

C_EXT = (".cc", ".c", ".cpp", ".h", ".hpp")
MAX_TEXT_BYTES = 400 * 1024 * 1024          # a 100 MB model written as "0x00, " is about 600 MB of text: larger files are not read
MAX_MODEL_BYTES = 256 * 1024 * 1024         # the most one array is read to (the hosted service takes 100 MB models)
DECL_BYTES = 1024                           # how far back from "=" a declaration is read

HEAD_TEXT = 4096                            # how far into a block its first values are looked for (the header check)
HEAD_STEPS = 24                             # and how many tokens (values, braces, comments) at most
HEAD_BRACES = 3                             # leading "{" before the first value (x[1][N] = {{...}})
MAX_BLOCKS = 200_000                        # "= {" looked at in one search (a file, a folder): firmware sources hold a few each
CHUNK_TEXT = 1 << 20                        # the text of a flat block is read a megabyte at a time
MAX_DIGITS = 24                             # a value with more digits is no array element (and int() of a long decimal is slow)

_OPEN = re.compile(rb"=\s*\{")
# what a block's values are scanned for: braces (a nested block, the block's end), comments (skipped), numbers
_TOK = re.compile(rb"([{}])|(/\*|//)|(?<![\w.])([-+]?)(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)[uUlL]*(?![\w.])")
_NUM = re.compile(rb"(?<![\w.])([-+]?)(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)[uUlL]*(?![\w.])")
_HEX_DIGITS = b"0123456789abcdefABCDEF"
_COMMENT_START = re.compile(rb"/\*|//")


class ArrayTooLarge(ValueError):
    """An array that reads TFL3 but holds more than MAX_MODEL_BYTES."""


def _width(decl):
    """Bytes per element of the array declared in decl: 4 for 32-bit words, 2 for 16-bit, 8 for 64-bit, else 1 (char, uint8_t)."""
    d = " ".join(decl.split())
    if re.search(r"\b(u?int64_t|uint64|int64|long\s+long)\b", d):
        return 8
    if re.search(r"\b(u?int32_t|uint32|int32|unsigned\s+int|unsigned\s+long|signed\s+int|int|long)\b(?!\s*\*)", d) and \
            not re.search(r"\b(char|u?int8_t|uint8|int8)\b", d):
        return 4
    if re.search(r"\b(u?int16_t|uint16|int16|short)\b", d):
        return 2
    return 1


def _int(v):
    return int(v, 16) if v[:2] in (b"0x", b"0X") else int(v, 8) if len(v) > 1 and v[:1] == b"0" else int(v)


def _no_comments(d):
    """d without its comments (linear: each comment's end is found with one search). A comment still open at the end is cut."""
    out, i, n = [], 0, len(d)
    while i < n:
        m = _COMMENT_START.search(d, i)
        if m is None:
            out.append(d[i:]); break
        out.append(d[i:m.start()]); out.append(b" ")
        if m.group() == b"//":
            e = d.find(b"\n", m.end())
        else:
            e = d.find(b"*/", m.end())
            e = e + 2 if e >= 0 else -1
        if e < 0:
            break
        i = e
    return b"".join(out)


def _decl(buf, eq):
    """The declaration before the "=" at eq: back to the previous ";", "{" or "}" (at most DECL_BYTES), without comments or
    preprocessor lines, as text."""
    lo = max(0, eq - DECL_BYTES)
    start = max(buf.rfind(b";", lo, eq), buf.rfind(b"{", lo, eq), buf.rfind(b"}", lo, eq))
    cut = start < 0 and lo > 0                 # the window starts inside something longer: its first line is a fragment
    d = bytes(buf[(start + 1 if start >= 0 else lo):eq])
    if b"*/" in d:                             # the end of a comment that opened before the window (or inside it: stripped below)
        head, _, rest = d.rpartition(b"*/")
        if b"/*" not in head:
            d, cut = rest, False
    d = _no_comments(d)
    lines = d.split(b"\n")
    if cut and len(lines) > 1:
        lines = lines[1:]
    return b" ".join(l for l in lines if not l.strip().startswith(b"#")).decode("latin-1")


class _Budget:
    """How many more "= {" one search looks at (MAX_BLOCKS over a folder's files): a file of nothing but "x[] = {" costs a bounded
    time, not one proportional to its size times the number of such files."""
    def __init__(self, n=None):
        self.left = MAX_BLOCKS if n is None else n


def _blocks(buf, budget=None):
    """(body start, element width) of each "<declaration>[...] = {" of a source, in order (as many as the budget allows)."""
    budget = budget or _Budget()
    for m in _OPEN.finditer(buf):
        if budget.left <= 0:
            return
        budget.left -= 1
        decl = _decl(buf, m.start())
        if "[" in decl or "array<" in decl:         # x[N], x[1][N], std::array<uint8_t, N> x
            yield m.end(), _width(decl.split("array<", 1)[-1] if "array<" in decl else decl)


def _skip_comment(buf, m, n):
    """Where the text resumes after the comment that m starts (n when it does not end before n)."""
    if m.group(2) == b"//":
        e = buf.find(b"\n", m.end(), n)
        return e if e >= 0 else n
    e = buf.find(b"*/", m.end(), n)
    return e + 2 if e >= 0 else n


def _head(buf, pos, w):
    """The first 8 bytes of the block opening at pos (just after its "{"), or fewer when it holds fewer values before it ends or
    turns into something else: at most HEAD_STEPS tokens within HEAD_TEXT bytes are looked at, whatever the file holds."""
    out = bytearray()
    mask = (1 << (8 * w)) - 1
    n, steps, braces = min(len(buf), pos + HEAD_TEXT), 0, 0
    while pos < n and steps < HEAD_STEPS:
        m = _TOK.search(buf, pos, n)
        steps += 1
        if m is None:
            break
        pos = m.end()
        if m.group(1) is not None:
            braces += 1
            if m.group(1) == b"}" or out or braces > HEAD_BRACES:     # the block ends, or nests: not an array's start
                break
            continue                               # a leading "{" (x[1][N] = {{...}})
        if m.group(2) is not None:
            pos = _skip_comment(buf, m, n)
            continue
        digits = m.group(4)
        if len(digits) > MAX_DIGITS:
            break
        v = -_int(digits) if m.group(3) == b"-" else _int(digits)
        out += (v & mask).to_bytes(w, "little")
        if len(out) >= 8:
            return bytes(out[:8])
    return bytes(out)


def _read(buf, pos, w):
    """The whole block opening at pos (just after its "{") as bytes, nested braces read through; None when it does not end or holds
    something that is not a value. ArrayTooLarge past MAX_MODEL_BYTES. A flat block without comments (xxd, TensorFlow's generator)
    is read a chunk of text at a time; anything else value by value."""
    n = len(buf)
    end = buf.find(b"}", pos)
    if end < 0:
        return None
    if buf.find(b"{", pos, end) < 0 and buf.find(b"/", pos, end) < 0:
        return _read_flat(buf, pos, end, w)
    out = bytearray()
    mask = (1 << (8 * w)) - 1
    depth = 1
    while pos < n:
        m = _TOK.search(buf, pos)
        if m is None:
            return None                            # the text ends inside the block
        pos = m.end()
        if m.group(1) is not None:
            depth += 1 if m.group(1) == b"{" else -1
            if depth == 0:
                return bytes(out)
            continue
        if m.group(2) is not None:
            pos = _skip_comment(buf, m, n)
            continue
        digits = m.group(4)
        if len(digits) > MAX_DIGITS:
            return None
        v = -_int(digits) if m.group(3) == b"-" else _int(digits)
        out += (v & mask).to_bytes(w, "little")
        if len(out) > MAX_MODEL_BYTES:
            raise ArrayTooLarge(f"its C array holds more than {MAX_MODEL_BYTES // (1024 * 1024)} MB")
    return None


def _hex_bytes(chunk):
    """The bytes of text that is nothing but "0xNN" values and commas (xxd -i, TensorFlow's generator), else None: checked and
    converted by slicing (a regex over a megabyte of repeated groups held ~20 MB of backtracking state)."""
    t = chunk.translate(None, b" \t\r\n").rstrip(b",")
    if (len(t) + 1) % 5:
        return None
    if t[0::5].strip(b"0") or t[1::5].strip(b"xX") or t[4::5].strip(b",") or \
            t[2::5].translate(None, _HEX_DIGITS) or t[3::5].translate(None, _HEX_DIGITS):
        return None
    pairs = bytearray(2 * ((len(t) + 1) // 5))
    pairs[0::2], pairs[1::2] = t[2::5], t[3::5]
    return bytes.fromhex(pairs.decode("ascii"))


def _read_flat(buf, pos, end, w):
    """The values between pos and end (a block without braces or comments inside) as bytes, CHUNK_TEXT bytes of text at a time:
    "0xNN" bytes straight through bytes.fromhex, anything else value by value."""
    out = bytearray()
    mask = (1 << (8 * w)) - 1
    a = pos
    while a < end:
        b = min(a + CHUNK_TEXT, end)
        if b < end:
            c = buf.rfind(b",", a, b)
            b = c + 1 if c > a else b
        hx = _hex_bytes(bytes(buf[a:b])) if w == 1 else None
        if hx is not None:
            out += hx
        else:
            for m in _NUM.finditer(buf, a, b):         # (one value at a time: a list of them held ~100 bytes a value)
                digits = m.group(2)
                if len(digits) > MAX_DIGITS:
                    return None
                v = -_int(digits) if m.group(1) == b"-" else _int(digits)
                out += (v & mask).to_bytes(w, "little")
        a = b
        if len(out) > MAX_MODEL_BYTES:
            raise ArrayTooLarge(f"its C array holds more than {MAX_MODEL_BYTES // (1024 * 1024)} MB")
    return bytes(out)


def _as_buf(text):
    return text.encode("latin-1", "replace") if isinstance(text, str) else text


def has_tflite(text, budget=None):
    """Whether a C source holds an array whose bytes 4-7 are "TFL3": only the first values of each block are read (the web
    process's check; bounded in time and memory whatever the file holds)."""
    buf = _as_buf(text)
    for pos, w in _blocks(buf, budget):
        if _head(buf, pos, w)[4:8] == b"TFL3":
            return True
    return False


def tflite_in(text, budget=None):
    """The first array of a C source that is a .tflite (bytes 4-7 "TFL3"), or None. ArrayTooLarge past MAX_MODEL_BYTES."""
    buf = _as_buf(text)
    for pos, w in _blocks(buf, budget):
        if _head(buf, pos, w)[4:8] == b"TFL3":
            # read once: a block that does not end holds every later "= {" of the file, so nothing after it is read again
            return _read(buf, pos, w)
    return None


def _open_source(path):
    """An mmap of a C source to read, or None (not C source, empty, too large, unreadable)."""
    if not str(path).lower().endswith(C_EXT):
        return None
    try:
        size = os.path.getsize(path)
        if size == 0 or size > MAX_TEXT_BYTES:
            return None
        with open(path, "rb") as f:
            return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError):
        return None


def _in_file(path, read, budget=None):
    mm = _open_source(path)
    if mm is None:
        return None
    try:
        if mm.find(b"{") < 0:
            return None
        return read(mm, budget)
    finally:
        mm.close()


def tflite_in_file(path, budget=None):
    """tflite_in() of a file, or None when it is not C source or is too large to read."""
    return _in_file(path, tflite_in, budget)


def has_tflite_file(path, budget=None):
    """has_tflite() of a file (False when it is not C source or is too large to read)."""
    return bool(_in_file(path, has_tflite, budget))


IN_MEMORY_BYTES = 8 * 1024 * 1024           # a zip member up to this size is read in memory; a larger one from a temporary file


def _member(z, name, read, budget):
    """read(buffer, budget) of a zip member's text (None when it is larger than MAX_TEXT_BYTES)."""
    import shutil
    import tempfile
    info = z.getinfo(name)
    if info.file_size == 0 or info.file_size > MAX_TEXT_BYTES:
        return None
    if info.file_size <= IN_MEMORY_BYTES:
        return read(z.read(info), budget)
    with tempfile.TemporaryDirectory(prefix="sf_carray_") as d:
        p = os.path.join(d, "member.c")
        with z.open(info) as src, open(p, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        return _in_file(p, read, budget)


def sources_in_zip(names):
    """The C sources among a zip's names, in the order the service reads them (files whose name says model first)."""
    return sorted((n for n in names if n.lower().endswith(C_EXT) and not os.path.basename(n).startswith("._")
                   and not n.startswith("__MACOSX/")),
                  key=lambda n: ("model" not in os.path.basename(n).lower(), n.count("/"), n))


def zip_has_tflite(z, names):
    """The first C source of a zip whose array reads as a .tflite at its start (its first values only), or None."""
    budget = _Budget()
    for n in sources_in_zip(names):
        if _member(z, n, has_tflite, budget):
            return n
        if budget.left <= 0:
            break
    return None


def zip_tflite(z, names):
    """(name, bytes) of the first C source of a zip holding a .tflite array, or (None, None). ArrayTooLarge past MAX_MODEL_BYTES."""
    budget = _Budget()
    for n in sources_in_zip(names):
        try:
            data = _member(z, n, tflite_in, budget)
        except ArrayTooLarge as e:
            raise ArrayTooLarge(f"{os.path.basename(n)}: {e}") from None
        if data is not None:
            return n, data
        if budget.left <= 0:
            break
    return None, None
