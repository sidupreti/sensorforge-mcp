"""A .tflite compiled into firmware as a C array, found by its contents (bytes 4-7 "TFL3"), whatever the file is called and
whether it is written as bytes or 32-bit words: the same reading as the service's (sfopt/c_array.py, of which this is a copy with
zip members in place of a folder), so a firmware zip the service takes is not refused here first. Standard library only.

0.1.1 (12-06 reviews): one regex over the whole file was quadratic (30 KB of nested braces took 4.3 s, 60 KB 18 s), held about 250
bytes of memory per model byte, and read_model had no size cap; a bounded rewrite still took 34 s on a 205 MB source with an array
every 1 KB, and missed a model in a later file once its budget ran out. Now as the service reads it: each "{" found with a plain
search, an array's first values only for the check before an upload (zip_has_tflite, the service's WEB limits), one whole array up
to 256 MB for read_model (zip_tflite, JOB limits); files over their own limit are left for the next one, and a search over its
limits says so (TooLargeToScan). A zip member is read from memory when small, else from a temporary file through mmap. 12-06 third
review: the shallowest sources first (a vendored example model was taken for the project's own), the zip's one top folder not filtered
as the service does not (a zip of build/ was refused), two different models at the same level refused as the service's run refuses
them, the count limits deciding as in the service (whose time limit is a backstop of its thread's CPU)."""
import mmap
import os
import re
import time

C_EXT = (".cc", ".c", ".cpp", ".h", ".hpp")
MAX_TEXT_BYTES = 400 * 1024 * 1024          # a 100 MB model written as "0x00, " is about 600 MB of text: larger files are not read
MAX_MODEL_BYTES = 256 * 1024 * 1024         # the most one array is read to (the hosted service takes 100 MB models)
DECL_BYTES = 512                            # how far back from "=" a declaration is read
EQ_BYTES = 256                              # how far back from "{" its "=" is looked for (whitespace and comments between them)
HEAD_TEXT = 512                             # an array's first values are looked for this far into it (comments skipped apart) ...
HEAD_GAP = 64                               # ... each value at most this far (after whitespace) from the one before
HEAD_STEPS = 24                             # ... in at most this many tokens (values, braces, comments)
HEAD_BRACES = 3                             # leading "{" before the first value (x[1][N] = {{...}})
COMMENT_SKIP = 64 * 1024                    # a comment at an array's start is skipped up to this long
FIND_WINDOW = 4 << 20                       # "{" is searched for this much text at a time (one regex or search call holds the GIL)
CHUNK_TEXT = 1 << 20                        # the text of a flat block is read a megabyte at a time
MAX_DIGITS = 24                             # a value with more digits is no array element (and int() of a long decimal is slow)
MAX_DEPTH = 8                               # nested braces inside an array (x[1][N] = {{...}} is 2)

# a search's limits: "{" looked at and blocks ("= {") read, in one file and in all; and a backstop in seconds of this thread's own CPU
# (time.thread_time: not the folder walk, not other threads, not page faults' waits), None: none. The counts decide, the same on every
# machine and in the MCP server's check; the backstop only bounds a machine far slower than measured (12-06 third review: a 0.3 s
# wall-clock limit refused the ESP-IDF tree's model on an idle Mac, and anything with one busy thread beside it). Measured: the count
# limits cost at most ~0.4 s of CPU on real trees (Zephyr, ESP-IDF, an Edge Impulse SDK, no model in them), and a CPU-bound Python
# thread beside the check inflates this thread's own CPU about 3x (its waits for the GIL): 2 s keeps the counts deciding there too
WEB = dict(braces=100_000, blocks=8_000, file_braces=50_000, file_blocks=1_000, seconds=2.0)
JOB = dict(braces=4_000_000, blocks=400_000, file_braces=1_000_000, file_blocks=100_000, seconds=None)

# what a block's values are scanned for: braces (a nested block, the block's end), comments (skipped), numbers
_TOK = re.compile(rb"([{}])|(/\*|//)|(?<![\w.])([-+]?)(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)[uUlL]*(?![\w.])")
_NUM = re.compile(rb"(?<![\w.])([-+]?)(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)[uUlL]*(?![\w.])")
_HEX_DIGITS = b"0123456789abcdefABCDEF"
_COMMENT_START = re.compile(rb"/\*|//")
_W8 = re.compile(r"\b(u?int64_t|uint64|int64|long\s+long)\b")
_W4 = re.compile(r"\b(u?int32_t|uint32|int32|unsigned\s+int|unsigned\s+long|signed\s+int|int|long)\b(?!\s*\*)")
_W1 = re.compile(r"\b(char|u?int8_t|uint8|int8)\b")
_W2 = re.compile(r"\b(u?int16_t|uint16|int16|short)\b")


class ArrayTooLarge(ValueError):
    """An array that reads TFL3 but holds more than MAX_MODEL_BYTES."""


class ArrayUnreadable(ValueError):
    """An array whose first bytes say TFL3 but which cannot be read to its end (it does not end, nests too deep, or holds something
    that is not a value)."""


class SeveralModels(ValueError):
    """Two different arrays that read as a .tflite at the same folder depth, the shallowest that holds one: which is meant is not said."""


SEVERAL_MODELS = ("the C sources hold several different models at the same level ({names}): one model per zip, so that the figures are for "
                  "the one you mean")


class TooLargeToScan(ValueError):
    """A search that ran out of its limits before it found a model: the sources were not all read, so it cannot say there is none."""


def _width(decl):
    """Bytes per element of the array declared in decl: 4 for 32-bit words, 2 for 16-bit, 8 for 64-bit, else 1 (char, uint8_t)."""
    d = " ".join(decl.split())
    if _W8.search(d):
        return 8
    if _W4.search(d) and not _W1.search(d):
        return 4
    if _W2.search(d):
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


def _eq_before(buf, p):
    """Where the "=" of an initializer whose "{" is at p is, whitespace and comments between them skipped (`x[] = /* data */ {`),
    else -1."""
    lo = max(0, p - EQ_BYTES)
    seg = bytes(buf[lo:p])
    for _ in range(4):
        s = seg.rstrip()
        if s.endswith(b"="):
            return lo + len(s) - 1
        if s.endswith(b"*/"):
            k = s.rfind(b"/*", 0, len(s) - 2)
            if k < 0:
                return -1
            seg = s[:k]
            continue
        k = s.find(b"//", s.rfind(b"\n") + 1)          # a line comment between them: `= // data` + newline + `{`
        if k < 0:
            return -1
        seg = s[:k]
    return -1


class _Text:
    """One source's text, with its last search for each comment end remembered: a search never covers text an earlier one passed (a
    file of `x[]={//` with no newline cost one scan of the file per block), and none goes further than its limit (one call holds the
    GIL)."""
    def __init__(self, buf):
        self.buf, self.n, self._last, self._close, self._open_from = buf, len(buf), {}, None, None

    def next(self, sub, start, limit):
        """The first sub in [start, start + limit), else -1."""
        end = min(self.n, start + limit)
        s0, e0, r = self._last.get(sub, (-1, -1, -1))
        if 0 <= s0 <= start:
            if r >= 0 and start <= r:
                return r if r + len(sub) <= end else -1           # (none between start and r: [s0, r) held none)
            if r < 0 and start <= e0:
                if end <= e0:
                    return -1
                r = self.buf.find(sub, max(start, e0 - len(sub) + 1), end)     # (only the text past the last search)
                self._last[sub] = (s0, end, r)
                return r
        r = self.buf.find(sub, start, end)
        self._last[sub] = (start, end, r)
        return r

    def closes(self, pos):
        """Whether a "}" follows pos (an array that never ends is not taken, by the upload check as by the run): searched forward from pos
        FIND_WINDOW at a time, the answer kept (12-06 third review: one rfind over a 380 MB file held the GIL 180 ms)."""
        if self._close is not None and pos <= self._close:
            return True
        if self._open_from is not None and pos >= self._open_from:
            return False
        s_ = pos
        while s_ < self.n:
            r = self.buf.find(b"}", s_, min(self.n, s_ + FIND_WINDOW))
            if r >= 0:
                self._close = r
                return True
            s_ += FIND_WINDOW
        self._open_from = pos                      # (no "}" at or after pos)
        return False


class _Budget:
    """A search's limits (WEB, JOB) as it goes: what is left in all, the files left before their end (cut), and whether the search
    itself ran out (out)."""
    def __init__(self, limits=None):
        L = dict(limits or JOB)
        self.braces, self.blocks = L["braces"], L["blocks"]
        self.file_braces, self.file_blocks = L["file_braces"], L["file_blocks"]
        self.deadline = time.thread_time() + L["seconds"] if L.get("seconds") else None
        self.cut, self.out = [], False

    def late(self):
        if self.deadline is not None and time.thread_time() > self.deadline:
            self.out = True
        return self.out


def _blocks(T, budget, name=None):
    """(body start, element width) of each "<declaration>[...] = {" of a source, in order, as far as the budget allows."""
    buf, n = T.buf, T.n
    fb, fk, pos, i = budget.file_braces, budget.file_blocks, 0, 0
    while pos < n:
        end = min(n, pos + FIND_WINDOW)
        p = buf.find(b"{", pos, end)
        if p < 0:
            pos = end
            if budget.late():
                return
            continue
        pos = p + 1
        i += 1
        budget.braces -= 1; fb -= 1
        if budget.braces < 0 or (i & 63 == 0 and budget.late()):
            budget.out = True
            return
        if fb < 0:
            budget.cut.append(name); return
        eq = _eq_before(buf, p)
        if eq < 0:
            continue
        budget.blocks -= 1; fk -= 1
        if budget.blocks < 0:
            budget.out = True
            return
        if fk < 0:
            budget.cut.append(name); return
        decl = _decl(buf, eq)
        if "[" in decl or "array<" in decl:         # x[N], x[1][N], std::array<uint8_t, N> x
            yield p + 1, _width(decl.split("array<", 1)[-1] if "array<" in decl else decl)


def _comment_end(T, m):
    """Where the text resumes after the comment m starts, or -1 when it does not end within COMMENT_SKIP."""
    if m.group(2) == b"//":
        return T.next(b"\n", m.end(), COMMENT_SKIP)
    e = T.next(b"*/", m.end(), COMMENT_SKIP)
    return e + 2 if e >= 0 else -1


def _head(T, pos, w):
    """The first 8 bytes of the block opening at pos (just after its "{"), or fewer when it holds fewer values before it ends or
    turns into something else. Bounded whatever the file holds: whitespace is skipped by slicing, each token is looked for at most
    HEAD_GAP bytes on, at most HEAD_STEPS of them within HEAD_TEXT bytes (a comment's length apart, up to COMMENT_SKIP)."""
    buf = T.buf
    out = bytearray()
    mask = (1 << (8 * w)) - 1
    n, steps, braces = min(T.n, pos + HEAD_TEXT), 0, 0
    while pos < n and steps < HEAD_STEPS:
        seg = bytes(buf[pos:min(n, pos + HEAD_GAP)])
        pos += len(seg) - len(seg.lstrip())
        if len(seg.lstrip()) == 0 and pos < n:      # a run of whitespace as long as the gap: looked at again from its end
            steps += 1
            continue
        win = min(n, pos + HEAD_GAP)
        m = _TOK.search(buf, pos, win)
        steps += 1
        if m is None:
            break
        if m.group(4) is not None and m.end() == win < T.n:
            m = _TOK.match(buf, m.start(), min(T.n, m.start() + HEAD_GAP))      # (a value the window's end cut short: read whole)
            if m is None:
                break
        pos = m.end()
        if m.group(1) is not None:
            braces += 1
            if m.group(1) == b"}" or out or braces > HEAD_BRACES:     # the block ends, or nests: not an array's start
                break
            continue                               # a leading "{" (x[1][N] = {{...}})
        if m.group(2) is not None:
            e = _comment_end(T, m)
            if e < 0:
                break
            pos, n = e, min(T.n, e + HEAD_TEXT)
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
    """The whole block opening at pos (just after its "{") as a bytearray, nested braces read through (at most MAX_DEPTH deep).
    ArrayUnreadable when it does not end or holds something that is not a value; ArrayTooLarge past MAX_MODEL_BYTES. A flat block
    without comments (xxd, TensorFlow's generator) is read a chunk of text at a time; anything else value by value."""
    n = len(buf)
    end = buf.find(b"}", pos)
    if end < 0:
        raise ArrayUnreadable("its C array starts like a .tflite model but does not end (no closing brace)")
    if buf.find(b"{", pos, end) < 0 and buf.find(b"/", pos, end) < 0:
        return _read_flat(buf, pos, end, w)
    out = bytearray()
    mask = (1 << (8 * w)) - 1
    depth = 1
    while pos < n:
        m = _TOK.search(buf, pos)
        if m is None:
            break                                  # the text ends inside the block
        pos = m.end()
        if m.group(1) is not None:
            depth += 1 if m.group(1) == b"{" else -1
            if depth == 0:
                return out
            if depth > MAX_DEPTH:
                raise ArrayUnreadable(f"its C array starts like a .tflite model but nests more than {MAX_DEPTH} braces deep")
            continue
        if m.group(2) is not None:
            if m.group(2) == b"//":
                e = buf.find(b"\n", pos)
            else:
                e = buf.find(b"*/", pos)
                e = e + 2 if e >= 0 else -1
            if e < 0:
                break
            pos = e
            continue
        digits = m.group(4)
        if len(digits) > MAX_DIGITS:
            raise ArrayUnreadable("its C array starts like a .tflite model but holds a number too long to be one of its bytes")
        v = -_int(digits) if m.group(3) == b"-" else _int(digits)
        out += (v & mask).to_bytes(w, "little")
        if len(out) > MAX_MODEL_BYTES:
            raise ArrayTooLarge(f"its C array holds more than {MAX_MODEL_BYTES // (1024 * 1024)} MB")
    raise ArrayUnreadable("its C array starts like a .tflite model but does not end (its braces do not close)")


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
    """The values between pos and end (a block without braces or comments inside) as a bytearray, CHUNK_TEXT bytes of text at a time:
    "0xNN" bytes straight through bytes.fromhex, anything else value by value. (A bytearray, not a copy of it as bytes: at the size
    cap the copy was another 256 MB.)"""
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
                    raise ArrayUnreadable("its C array starts like a .tflite model but holds a number too long to be one of its bytes")
                v = -_int(digits) if m.group(1) == b"-" else _int(digits)
                out += (v & mask).to_bytes(w, "little")
        a = b
        if len(out) > MAX_MODEL_BYTES:
            raise ArrayTooLarge(f"its C array holds more than {MAX_MODEL_BYTES // (1024 * 1024)} MB")
    return out


def _as_buf(text):
    return text.encode("latin-1", "replace") if isinstance(text, str) else text


def has_tflite(text, budget=None, name=None):
    """Whether a C source holds an array whose bytes 4-7 are "TFL3" and that a "}" follows: only its first values are read (the web
    process's check; bounded in time and memory whatever the file holds)."""
    T = _Text(_as_buf(text))
    budget = budget or _Budget(WEB)
    for pos, w in _blocks(T, budget, name):
        if _head(T, pos, w)[4:8] == b"TFL3" and T.closes(pos):
            return True
    return False


def tflite_in(text, budget=None, name=None):
    """The first array of a C source that is a .tflite (bytes 4-7 "TFL3", a "}" after it), as a bytearray, or None. ArrayTooLarge
    past MAX_MODEL_BYTES; ArrayUnreadable for one that cannot be read to its end (nothing after it is read: it holds the rest)."""
    T = _Text(_as_buf(text))
    budget = budget or _Budget(JOB)
    for pos, w in _blocks(T, budget, name):
        if _head(T, pos, w)[4:8] == b"TFL3" and T.closes(pos):
            return _read(T.buf, pos, w)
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
        return read(mm, budget, os.path.basename(path))
    finally:
        mm.close()


def tflite_in_file(path, budget=None):
    """tflite_in() of a file, or None when it is not C source or is too large to read."""
    return _in_file(path, tflite_in, budget)


def has_tflite_file(path, budget=None):
    """has_tflite() of a file (False when it is not C source or is too large to read)."""
    return bool(_in_file(path, has_tflite, budget))


def _depth(p):
    return p.replace("\\", "/").count("/")


def order(paths, size):
    """C sources in the order they are searched: the shallowest first, and at one depth files whose name says model first, then the
    largest (a model's array is most of its file). 12-06 third review: model-named files of any depth came first, largest first, so a
    TensorFlow Lite Micro tree's example model (lib/tflm/examples/magic_wand/magic_wand_model_data.cpp) was taken for the project's own
    (src/model.cpp), and a vendored test model for an application's wand_data.cc."""
    return sorted(paths, key=lambda p: (_depth(p), "model" not in os.path.basename(p).lower(), -size(p), p))


TOO_LARGE_TO_SCAN = ("the C sources are too many or too large to find the model's array in ({why}): give only the folder that holds the "
                     "model's C file (model_data.cc or the like), or the .tflite")


def too_large(budget):
    """TooLargeToScan for a search that ran out of its limits, or left files before their end, without finding a model."""
    why = ("the search's limit was reached" if budget.out else
           "not read to the end: " + ", ".join(str(c) for c in budget.cut[:3]) + (", ..." if len(budget.cut) > 3 else ""))
    return TooLargeToScan(TOO_LARGE_TO_SCAN.format(why=why))




IN_MEMORY_BYTES = 8 * 1024 * 1024           # a zip member up to this size is read in memory; a larger one from a temporary file
SKIP_DIRS = ("__MACOSX", "build", "node_modules", "__pycache__")       # (as the service's sfopt.c_array._sources, with hidden folders)


def _member(z, name, read, budget):
    """read(buffer, budget, name) of a zip member's text (None when it is larger than MAX_TEXT_BYTES)."""
    import shutil
    import tempfile
    info = z.getinfo(name)
    if info.file_size == 0 or info.file_size > MAX_TEXT_BYTES:
        return None
    if info.file_size <= IN_MEMORY_BYTES:
        return read(z.read(info), budget, os.path.basename(name))
    with tempfile.TemporaryDirectory(prefix="sf_carray_") as d:
        p = os.path.join(d, "member.c")
        with z.open(info) as src, open(p, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        mm = _open_source(p)
        if mm is None:
            return None
        try:
            return read(mm, budget, os.path.basename(name))
        finally:
            mm.close()


def _root(names):
    """The zip's one top folder, which the service unpacks into and searches from (service.runner.single_root), else "": it is not
    filtered (a zip of a folder named build/ was refused here and taken there)."""
    tops = {n.replace("\\", "/").split("/", 1)[0] for n in names if n and not n.startswith(".")}
    if len(tops) != 1:
        return ""
    top = next(iter(tops))
    return top + "/" if any(n.replace("\\", "/").startswith(top + "/") for n in names) else ""


def sources_in_zip(names, z=None):
    """The C sources among a zip's names, in the order the service reads them (order(): the shallowest first, at one depth files whose
    name says model first, then the largest), leaving out the folders the service leaves out (build/, node_modules/, hidden ones, ...)
    below the zip's one top folder."""
    root = _root(names)

    def kept(n):
        rel = n.replace("\\", "/")[len(root):] if root and n.replace("\\", "/").startswith(root) else n.replace("\\", "/")
        parts = rel.split("/")
        return (n.lower().endswith(C_EXT) and not parts[-1].startswith("._")
                and not any(p_.startswith(".") or p_ in SKIP_DIRS for p_ in parts[:-1]))
    size = (lambda n: z.getinfo(n).file_size) if z is not None else (lambda n: 0)
    return order([n for n in names if kept(n)], size)


def zip_has_tflite(z, names, limits=None):
    """The first C source of a zip whose array reads as a .tflite at its start (its first values only, a "}" after it), or None.
    TooLargeToScan when the service's count limits (WEB; its time limit is a backstop of its own) ran out first."""
    budget = _Budget(limits or dict(WEB, seconds=None))
    for n in sources_in_zip(names, z):
        if _member(z, n, has_tflite, budget):
            return n
        if budget.out:
            break
    if budget.out or budget.cut:
        raise too_large(budget)
    return None


def zip_tflite(z, names, limits=None):
    """(name, bytearray) of the first C source of a zip holding a .tflite array, or (None, None). SeveralModels when another source at
    the same depth holds a different one (as the service's run); ArrayTooLarge past MAX_MODEL_BYTES; ArrayUnreadable when the only
    arrays that start like a model cannot be read; TooLargeToScan when the limits ran out first."""
    budget = _Budget(limits or JOB)
    unreadable, found = None, None
    for n in sources_in_zip(names, z):
        if found is not None and _depth(n) > _depth(found[0]):
            break
        try:
            data = _member(z, n, tflite_in, budget)
        except ArrayTooLarge as e:
            raise ArrayTooLarge(f"{os.path.basename(n)}: {e}") from None
        except ArrayUnreadable as e:
            unreadable = unreadable or ArrayUnreadable(f"{os.path.basename(n)}: {e}")
            continue
        if data is not None and found is None:
            found = (n, data)
        elif data is not None and data != found[1]:
            raise SeveralModels(SEVERAL_MODELS.format(names=f"{os.path.basename(found[0])}, {os.path.basename(n)}"))
        if budget.out:
            break
    if found is not None:
        return found
    if unreadable is not None:
        raise unreadable
    if budget.out or budget.cut:
        raise too_large(budget)
    return None, None
