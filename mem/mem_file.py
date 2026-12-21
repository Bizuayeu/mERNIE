"""MERNIEM1, as serialized by memory.zig. All offsets below are in bytes."""
from dataclasses import dataclass
import math
from pathlib import Path
import struct

HEADER = struct.Struct("<8s4I")
MAX_ROWS, MAX_LAYERS = 2048, 64  # memory.zig decode limits
LATENT, ROTATED = 512, 64  # ERNIE 5.5 MLA kv_lora and rope dimensions


@dataclass(frozen=True)
class MemFile:
    count: int
    layers: tuple[int, ...]
    row_bytes: int
    ident: tuple[str, str, str]
    program: str
    tokens: tuple[int, ...]
    rows: bytes

    @classmethod
    def read(cls, path: Path) -> "MemFile":
        if path.stat().st_size > 1 << 30:  # memory.zig max_file
            raise ValueError("memory file too large")
        return cls.decode(path.read_bytes())

    @classmethod
    def decode(cls, data: bytes) -> "MemFile":
        if len(data) < HEADER.size:
            raise ValueError("short memory header")
        magic, count, n_layers, width, n_tokens = HEADER.unpack_from(data)
        if magic != b"MERNIEM1":
            raise ValueError("invalid memory magic")
        if not (0 < count <= MAX_ROWS and 0 < n_layers <= MAX_LAYERS and width and n_tokens == count):
            raise ValueError("invalid memory shape")
        hashes_at = HEADER.size + 4 * n_layers
        tokens_at = hashes_at + 4 * 32
        rows_at = tokens_at + 4 * count
        if len(data) != rows_at + n_layers * count * width:
            raise ValueError("memory length does not match header")
        layers = struct.unpack_from(f"<{n_layers}I", data, HEADER.size)
        config, index, checkpoint, program = struct.unpack_from("<32s32s32s32s", data, hashes_at)
        ident = (config.hex(), index.hex(), checkpoint.hex())
        tokens = struct.unpack_from(f"<{count}I", data, tokens_at)
        return cls(count, layers, width, ident, program.hex(), tokens, data[rows_at:])

    def vector(self, start: int, end: int) -> tuple[float, ...]:
        """Average the condition tokens [start, end) across all listed layers.

        The caller supplies the span from the exact tokenized prompt. The file
        has token IDs but no boundaries between the template and condition.
        """
        if self.row_bytes != 2 * (LATENT + ROTATED):
            raise ValueError("expected ERNIE 5.5 bf16 latent and rotated columns")
        if not 0 <= start < end <= self.count:
            raise ValueError("invalid condition token range")
        total = [0.0] * LATENT
        floats = bytearray(4 * LATENT)
        for layer in range(len(self.layers)):
            for position in range(start, end):
                offset = (layer * self.count + position) * self.row_bytes
                # bf16 is the high half of a float32. Leave its low half zero.
                latent = self.rows[offset:offset + 2 * LATENT]
                floats[2::4] = latent[0::2]
                floats[3::4] = latent[1::2]
                for i, value in enumerate(struct.unpack(f"<{LATENT}f", floats)):
                    total[i] += value
        size = (end - start) * len(self.layers)
        return tuple(value / size for value in total)


def trim(data: bytes, m: int) -> bytes:
    """Keep the first m tokens and the first m rows of each layer in a MERNIEM1 dump."""
    memory = MemFile.decode(data)
    if type(m) is not int or not 0 < m <= memory.count:
        raise ValueError("invalid trim length")
    if m == memory.count:
        return data
    layers, width = len(memory.layers), memory.row_bytes
    # Preserve the layer IDs, model identity, program digest and token prefix verbatim.
    token_end = len(data) - len(memory.rows) - 4 * (memory.count - m)
    head = HEADER.pack(b"MERNIEM1", m, layers, width, m)
    stride = memory.count * width
    rows = b"".join(memory.rows[i * stride:i * stride + m * width] for i in range(layers))
    return head + data[HEADER.size:token_end] + rows


class RowSimilarity:
    """One collection per prompt template. Keep only unit vectors, not dumps."""
    def __init__(self):
        self._source = None
        self._vectors: dict[str, tuple[float, ...]] = {}

    def add(self, condition: str, memory: MemFile, start: int, end: int) -> None:
        source = memory.ident, memory.layers
        if self._source is not None and self._source != source:
            raise ValueError("memory identity or layer mismatch")
        vector = memory.vector(start, end)
        norm = math.hypot(*vector)
        if not norm or not math.isfinite(norm):
            raise ValueError("invalid condition vector")
        self._source = source
        self._vectors[condition] = tuple(x / norm for x in vector)

    def score(self, new: str, old: str) -> float:
        if new not in self._vectors or old not in self._vectors:
            raise ValueError("missing condition vector")
        a, b = self._vectors[new], self._vectors[old]
        # A rounded unit vector can have a squared length just below one.
        if a == b:
            return 1.0
        dot = math.fsum(x * y for x, y in zip(a, b))
        return min(1.0, max(-1.0, dot))
