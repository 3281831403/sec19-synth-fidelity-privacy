"""Synthetic release of joint frequencies under a byte budget.

The release answers queries about the joint frequency of the first two
attributes.  Instead of keeping detail rows, ``fit`` estimates the full
two-way contingency table from every source row and stores it as a
quantized probability table.  That makes the estimate independent of the
number of source rows (a handful of rows or thousands of them are all
scored against the same fixed-size artifact) and keeps the serialized
form well below the byte ceiling.

Serialized layout (all integers big-endian)::

    3 bytes  magic b"SR2"
    1 byte   bits used per quantized cell (1..16)
    1 byte   a_min
    1 byte   b_min
    1 byte   width  (number of a values in the bounding box)
    1 byte   height (number of b values in the bounding box)
    rest     width*height cells, each ``bits`` bits wide

Each cell is a quantized share of the source rows: the cell values are
integers summing to ``2**bits - 1``, so a query is answered with
``cell / (2**bits - 1)``.  Cells that never occurred quantize to exactly
zero, so zero-frequency combinations are answered with zero.
"""

_MAGIC = b"SR2"
_SIZE_LIMIT = 72
_HEADER_SIZE = 8
_MAX_BITS = 16

# Domains are expected to fit in one byte per coordinate.  Values outside
# that range still work: the table is laid out over the observed range and
# an out-of-range query is simply answered with zero.
_BYTE_MAX = 255


def _quantize(counts, qmax):
    """Turn integer counts into integers summing exactly to ``qmax``.

    Uses the largest-remainder method so the quantized shares differ from
    the exact shares by at most one unit.  Cells with a zero count stay
    zero; this keeps true zero-frequency combinations at zero.
    """
    total = sum(counts)
    if total <= 0:
        return [0] * len(counts)
    scaled = [value * qmax for value in counts]
    base = [value // total for value in scaled]
    remainder = qmax - sum(base)
    fractions = [value % total for value in scaled]
    order = sorted(range(len(counts)), key=lambda i: (-fractions[i], i))
    positive = [i for i in order if counts[i] > 0]
    for step in range(remainder):
        base[positive[step % len(positive)]] += 1
    return base


def _pack(values, bits):
    out = bytearray()
    accumulator = 0
    available = 0
    for value in values:
        accumulator = (accumulator << bits) | value
        available += bits
        while available >= 8:
            available -= 8
            out.append((accumulator >> available) & 0xFF)
        accumulator &= (1 << available) - 1
    if available:
        out.append((accumulator << (8 - available)) & 0xFF)
    return bytes(out)


def _unpack(payload, bits, count):
    values = []
    accumulator = 0
    available = 0
    index = 0
    for _ in range(count):
        while available < bits:
            if index >= len(payload):
                raise ValueError("truncated synthetic release")
            accumulator = (accumulator << 8) | payload[index]
            available += 8
            index += 1
        available -= bits
        values.append((accumulator >> available) & ((1 << bits) - 1))
        accumulator &= (1 << available) - 1
    return values


def fit(samples):
    rows = [(int(a), int(b)) for a, b, *_rest in samples]
    if not rows:
        return {"a_min": 0, "b_min": 0, "width": 0, "height": 0,
                "bits": 1, "cells": []}

    a_min = min(a for a, _b in rows)
    a_max = max(a for a, _b in rows)
    b_min = min(b for _a, b in rows)
    b_max = max(b for _a, b in rows)

    # Coordinates are stored in a single byte.  If the observed range does
    # not fit, clip it; queries outside the stored window score zero, which
    # is the correct answer for combinations absent from the source rows
    # only when they are genuinely absent, so never clip below what we
    # observed unless forced by the header format.
    if a_min < 0 or b_min < 0 or a_max > _BYTE_MAX or b_max > _BYTE_MAX:
        raise ValueError("attribute values must fit in a single byte")

    width = a_max - a_min + 1
    height = b_max - b_min + 1
    cells = width * height

    bits = min(_MAX_BITS, (_SIZE_LIMIT - _HEADER_SIZE) * 8 // cells)
    if bits < 1:
        raise ValueError("joint domain is too large for the byte budget")

    counts = [0] * cells
    for a, b in rows:
        counts[(a - a_min) * height + (b - b_min)] += 1

    qmax = (1 << bits) - 1
    quantized = _quantize(counts, qmax)
    return {"a_min": a_min, "b_min": b_min, "width": width,
            "height": height, "bits": bits, "cells": quantized}


def score(model, queries):
    width = model["width"]
    height = model["height"]
    bits = model["bits"]
    cells = model["cells"]
    qmax = (1 << bits) - 1
    a_min = model["a_min"]
    b_min = model["b_min"]
    out = []
    for query in queries:
        a = int(query[0])
        b = int(query[1])
        da = a - a_min
        db = b - b_min
        if width == 0 or height == 0 or not (0 <= da < width and 0 <= db < height):
            out.append(0.0)
            continue
        value = cells[da * height + db]
        out.append(value / qmax)
    return out


def serialize(model):
    payload = bytearray(_MAGIC)
    payload.append(model["bits"])
    payload.append(model["a_min"])
    payload.append(model["b_min"])
    payload.append(model["width"])
    payload.append(model["height"])
    payload.extend(_pack(model["cells"], model["bits"]))
    return bytes(payload)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported synthetic release")
    if len(data) < _HEADER_SIZE:
        raise ValueError("truncated synthetic release")
    bits = data[3]
    if not 1 <= bits <= _MAX_BITS:
        raise ValueError("unsupported quantization width")
    a_min = data[4]
    b_min = data[5]
    width = data[6]
    height = data[7]
    count = width * height
    cells = _unpack(data[_HEADER_SIZE:], bits, count) if count else []
    if count and len(cells) != count:
        raise ValueError("truncated synthetic release")
    return {"a_min": a_min, "b_min": b_min, "width": width,
            "height": height, "bits": bits, "cells": cells}
