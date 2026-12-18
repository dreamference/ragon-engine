"""The kernel fixtures' file format (.g53): named arrays, read by tests/glm53/g53bin.hpp.

Layout, little-endian: b"G53\\0", u32 count, then per array: u16 name length, name (ASCII), u8 dtype
(0 f32, 1 i32, 2 u8, 3 bf16 as its 16 bits), u8 ndim, u32 dims[ndim], the data in C order.
One rule for every kernel kind: a case is one file, its inputs and expected outputs side by side.
"""
from __future__ import annotations

import struct

import numpy as np

MAGIC = b"G53\0"
F32, I32, U8, BF16 = 0, 1, 2, 3
_NP = {F32: np.float32, I32: np.int32, U8: np.uint8, BF16: np.uint16}


def bf16_bits(x):
    """float -> BF16 bits, round to nearest even (the value must already be BF16 to be stored exactly)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)


class Bf16:
    """Marks an array to be stored as BF16 (its values are rounded to BF16 bits)."""

    def __init__(self, a):
        self.a = np.asarray(a)


def write(path: str, arrays: dict) -> None:
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(arrays)))
        for name, a in arrays.items():
            if isinstance(a, Bf16):
                code, data = BF16, bf16_bits(a.a)
            else:
                a = np.asarray(a)
                code = {np.dtype(np.float32): F32, np.dtype(np.float64): F32, np.dtype(np.int32): I32,
                        np.dtype(np.int64): I32, np.dtype(np.uint8): U8, np.dtype(np.bool_): U8}[a.dtype]
                data = a.astype(_NP[code])
            data = np.ascontiguousarray(data)
            f.write(struct.pack("<H", len(name)) + name.encode() + struct.pack("<BB", code, data.ndim))
            f.write(struct.pack(f"<{data.ndim}I", *data.shape) + data.tobytes())


def read(path: str) -> dict:
    out = {}
    with open(path, "rb") as f:
        assert f.read(4) == MAGIC, path
        (n,) = struct.unpack("<I", f.read(4))
        for _ in range(n):
            (ln,) = struct.unpack("<H", f.read(2))
            name = f.read(ln).decode()
            code, nd = struct.unpack("<BB", f.read(2))
            dims = struct.unpack(f"<{nd}I", f.read(4 * nd))
            a = np.frombuffer(f.read(int(np.prod(dims, dtype=np.int64)) * np.dtype(_NP[code]).itemsize), _NP[code])
            a = a.reshape(dims)
            out[name] = (a.astype(np.uint32) << 16).view(np.float32) if code == BF16 else a
    return out
