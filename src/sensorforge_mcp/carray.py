"""A .tflite compiled into firmware as a C array, found by its contents (bytes 4-7 "TFL3"), whatever the file is called and
whether it is written as bytes or 32-bit words: the same reading as the service's (sfopt/c_array.py), so a firmware zip the
service takes is not refused here first. Standard library only."""
import os
import re

C_EXT = (".cc", ".c", ".cpp", ".h", ".hpp")
MAX_TEXT_BYTES = 400 * 1024 * 1024          # a 100 MB model written as "0x00, " is about 600 MB of text: larger files are not read

# an array's initializer: "<declaration> = { <values> }" (no braces inside); the declaration is what precedes "=" back to the
# end of the previous statement
_BLOCK = re.compile(r"([^;{}]*)=\s*\{([^{}]*)\}", re.S)
_NUM = re.compile(r"(?<![\w.])([-+]?)(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)[uUlL]*(?![\w.])")
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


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
    return int(v, 16) if v[:2] in ("0x", "0X") else int(v, 8) if len(v) > 1 and v[0] == "0" else int(v)


def arrays(text):
    """Every brace-initialized array of a C source as bytes (little-endian, as a Cortex-M or RISC-V core holds it), in order."""
    text = _COMMENT.sub(" ", text)
    for m in _BLOCK.finditer(text):
        decl = " ".join(l for l in m.group(1).splitlines() if not l.strip().startswith("#"))     # an #include or #define above it
        body = m.group(2)
        if "[" not in decl:
            continue
        w = _width(decl)
        vals = _NUM.findall(body)
        if len(vals) < 8:
            continue
        mask = (1 << (8 * w)) - 1
        try:
            yield b"".join(((-_int(v) if s == "-" else _int(v)) & mask).to_bytes(w, "little") for s, v in vals)
        except ValueError:
            continue


def tflite_in(text):
    """The first array of a C source that is a .tflite (bytes 4-7 "TFL3"), or None."""
    for data in arrays(text):
        if data[4:8] == b"TFL3":
            return data
    return None
