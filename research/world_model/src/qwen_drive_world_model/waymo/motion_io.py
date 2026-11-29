"""Read Waymo Motion TFRecords."""
from pathlib import Path
import struct


def _iter_tfrecords(path: Path):
    with path.open("rb") as handle:
        while True:
            header = handle.read(8)
            if len(header) < 8:
                return
            length = struct.unpack("<Q", header)[0]
            handle.read(4)
            payload = handle.read(length)
            handle.read(4)
            if len(payload) < length:
                return
            yield payload
