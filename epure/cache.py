"""Decode once, memory-map forever.

Entropy decode is ~93% of load time, and it is deterministic: the container is
frozen, so the indices it yields on the five-hundredth load are byte-for-byte
the ones it yielded on the first. Recomputing them every start is the whole
cost, and it buys nothing.

So this module does the decode once and keeps the result:

    .ebin    entropy-coded, small, what gets downloaded
    .ecache  packed indices laid out contiguously, memory-mapped afterwards

The container keeps its entropy coding -- that is what makes it small enough to
distribute. The cache is a local artifact, not a replacement, and deleting it
costs a rebuild and nothing else.

The trade is disk for time. A cache holds nibble-packed indices where the
container holds entropy-coded ones, so it lands at roughly twice the .ebin.

Two things this deliberately does not do. It does not approximate: "close" on a
decompression is a corrupted weight, so there is no cheaper-but-inexact path to
take. And it does not trust a cache it cannot tie to the container it came
from -- silently serving a previous model's weights would be far worse than the
wait this exists to remove.
"""
import hashlib
import json
import mmap
import os
import struct
import sys

import numpy as np

from . import container

MAGIC = b"ECACHE01"
VERSION = 1


def pack4(idx, levels):
    """Indices as the store wants them: one nibble each at 16 levels or fewer."""
    idx = np.ascontiguousarray(idx, dtype=np.uint8).ravel()
    if levels > 16:
        return idx
    if idx.size % 2:
        idx = np.append(idx, 0)
    return (idx[0::2] | (idx[1::2] << 4)).astype(np.uint8)


def fingerprint(path):
    """Identity of a container: cheap to compute, specific enough to trust.

    The header carries every tensor name, shape, offset and length, so a
    container rewritten with different contents cannot keep the same digest.
    Size is folded in as a second, near-free check.
    """
    header = container.read_header(path)
    blob = json.dumps(header, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:32], os.path.getsize(path)


def cache_path_for(path):
    """Where the cache lives: beside the container, or a user directory.

    Alongside is best -- it travels with the model and is obvious to delete.
    But containers are routinely served out of read-only mounts and shared
    model caches, so a writable fallback keyed by fingerprint keeps the feature
    working there instead of silently doing nothing.
    """
    d = os.path.dirname(os.path.abspath(path)) or "."
    if os.access(d, os.W_OK):
        return path + ".ecache"
    fp, _ = fingerprint(path)
    home = os.environ.get("EPURE_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "epure")
    os.makedirs(home, exist_ok=True)
    return os.path.join(home, fp + ".ecache")


def _packed_tensors(header):
    return [t for t in header["tensors"] if t.get("kind") != "raw"]


# --------------------------------------------------------------------------
# Decode workers. Each opens the container itself and seeks: sending blobs
# through the pool would copy every byte twice and defeat the point.
# --------------------------------------------------------------------------
_STATE = {}


def _init(path, levels):
    _STATE["f"] = open(path, "rb")
    _STATE["levels"] = levels


def _decode_one(task):
    rec, chunks, counts = task
    blob = container.read_blob(_STATE["f"], rec)
    return pack4(container.rans_decode(blob, chunks, counts), _STATE["levels"])


def _decode_all(path, header, workers):
    """Every packed tensor indices array, in container order.

    The tensors are independent, but the decoder is a Rust extension that holds
    the GIL, so threads gained nothing measurable (0.99x) and processes gained
    4.68x. Order is preserved because the store is assigned by position.
    """
    tensors = _packed_tensors(header)
    levels = header["levels"]

    # Spawn-based starts (Windows, and any interpreter without fork) re-import
    # the parent module to build each child, which is a poor thing to trigger
    # from inside a library call. Decode serially there; it is slower, not
    # wrong.
    if workers <= 1 or not hasattr(os, "fork") or sys.platform == "win32":
        with open(path, "rb") as f:
            return [pack4(container.rans_decode(container.read_blob(f, t["idx"]),
                                                t["chunks"], t["counts"]), levels)
                    for t in tensors]

    from multiprocessing import Pool
    tasks = [(t["idx"], t["chunks"], t["counts"]) for t in tensors]
    with Pool(workers, initializer=_init, initargs=(path, levels)) as pool:
        # chunksize=1 keeps peak memory near one tensor per worker rather than
        # letting a worker accumulate a batch of decoded arrays.
        return list(pool.imap(_decode_one, tasks, chunksize=1))


def build(path, cache_path=None, workers=8):
    """Decode the container once and write the packed indices contiguously."""
    header = container.read_header(path)
    cache_path = cache_path or cache_path_for(path)
    packed = _decode_all(path, header, workers)

    index, off = [], 0
    for t, arr in zip(_packed_tensors(header), packed):
        index.append({"name": t["name"], "off": off, "len": int(arr.nbytes)})
        off += int(arr.nbytes)

    fp, size = fingerprint(path)
    meta = json.dumps({"v": VERSION, "fp": fp, "size": size,
                       "levels": header["levels"], "index": index}).encode()

    # Write to a temporary name and rename into place. A cache half-written by
    # a killed process must not be picked up as valid by the next one, and
    # rename is atomic on every filesystem we care about.
    tmp = cache_path + ".tmp" + str(os.getpid())
    try:
        with open(tmp, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<Q", len(meta)))
            f.write(meta)
            for arr in packed:
                f.write(arr.tobytes())
        os.replace(tmp, cache_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return cache_path, packed


def open_cache(path, cache_path=None):
    """Map a cache if it matches the container, else None. Reads no payload."""
    cache_path = cache_path or cache_path_for(path)
    if not os.path.exists(cache_path):
        return None
    try:
        fp, size = fingerprint(path)
        f = open(cache_path, "rb")
    except OSError:
        return None
    try:
        if f.read(8) != MAGIC:
            return None
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))
        if meta.get("v") != VERSION or meta.get("fp") != fp or meta.get("size") != size:
            return None                  # stale: rebuild, never serve
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError, struct.error):
        return None                      # truncated or foreign file
    finally:
        f.close()
    return _Cache(mm, meta, 16 + n)


class _Cache:
    """A mapped cache. Tensors come back as views; the mapping outlives them."""

    def __init__(self, mm, meta, base):
        self.mm, self.meta, self.base = mm, meta, base
        self._by_name = {r["name"]: r for r in meta["index"]}

    def get(self, name):
        rec = self._by_name.get(name)
        if rec is None:
            return None
        # A view, not a copy: the kernel pages in only what is touched, so a
        # model that never runs a tensor never reads it off disk. The caller
        # copies when it needs ownership.
        return np.frombuffer(self.mm, np.uint8, count=rec["len"],
                             offset=self.base + rec["off"])

    def close(self):
        # mmap.close() raises BufferError while any exported view survives, so
        # this is only safe once callers have released theirs. Failing quietly
        # here is right: an unclosed mapping is reclaimed at exit, whereas
        # raising from a loader teardown would mask the real work that
        # succeeded.
        try:
            self.mm.close()
        except BufferError:
            pass
