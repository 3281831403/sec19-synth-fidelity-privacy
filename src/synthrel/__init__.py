"""Synthetic release (initial implementation).

The release keeps a fixed number of detail rows and reports joint frequencies
from them, so the artifact never grows with the source table.
"""

_CAPACITY = 20
_MAGIC = b"SY0"


def fit(samples):
    rows = []
    for a, b, c in list(samples)[:_CAPACITY]:
        rows.append((int(a), int(b), int(c)))
    return {"rows": rows}


def score(model, queries):
    rows = model["rows"]
    total = len(rows) or 1
    joint = {}
    for a, b, _c in rows:
        key = (a, b)
        joint[key] = joint.get(key, 0) + 1
    out = []
    for query in queries:
        a = int(query[0])
        b = int(query[1])
        out.append(joint.get((a, b), 0) / total)
    return out


def serialize(model):
    payload = bytearray(_MAGIC)
    for a, b, c in model["rows"]:
        payload.append(a & 0xFF)
        payload.append(b & 0xFF)
        payload.append(c & 0xFF)
    return bytes(payload)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported synthetic release")
    body = data[3:]
    rows = []
    for index in range(0, len(body) - 2, 3):
        rows.append((body[index], body[index + 1], body[index + 2]))
    return {"rows": rows}
