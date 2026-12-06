#!/usr/bin/env python3
"""Comprehensive round-trip and robustness test suite for PACA Python bindings."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paca  # noqa: E402


class TestPacaPythonBindings(unittest.TestCase):
    def test_empty_all_levels(self) -> None:
        for lvl in (1, 3, 6, 8, 9, 10):
            comp = paca.compress(b"", level=lvl)
            self.assertGreater(len(comp), 0)
            self.assertEqual(paca.decompressed_size(comp), 0)
            self.assertEqual(paca.decompress(comp), b"")

    def test_single_byte(self) -> None:
        for b in (b"\x00", b"\x42", b"\xff"):
            for lvl in (1, 3, 9):
                comp = paca.compress(b, level=lvl)
                self.assertEqual(paca.decompressed_size(comp), 1)
                self.assertEqual(paca.decompress(comp), b)

    def test_text_all_levels(self) -> None:
        text = (
            b"The quick brown fox jumps over the lazy dog. "
            b"PACA multi-domain lossless compression codec.\n"
        ) * 1500
        for lvl in range(paca.MIN_LEVEL, paca.MAX_LEVEL + 1):
            comp = paca.compress(text, level=lvl)
            self.assertLess(len(comp), len(text))
            self.assertEqual(paca.decompressed_size(comp), len(text))
            self.assertEqual(paca.decompress(comp), text)

    def test_random_incompressible(self) -> None:
        # Deterministic SHA-256 CTR stream (incompressible)
        chunks = [hashlib.sha256(f"paca-py-{i}".encode()).digest() for i in range(2050)]
        raw = b"".join(chunks)[:65537]
        for lvl in (1, 3, 6, 9):
            comp = paca.compress(raw, level=lvl)
            self.assertEqual(paca.decompressed_size(comp), len(raw))
            self.assertEqual(paca.decompress(comp), raw)

    def test_buffer_types(self) -> None:
        raw = bytearray(b"bytearray-and-memoryview-support-" * 512)
        c1 = paca.compress(raw, level=3)
        self.assertEqual(paca.decompress(bytearray(c1)), bytes(raw))

        mv = memoryview(raw)[7:5000]
        c2 = paca.compress(mv, level=6)
        self.assertEqual(paca.decompress(memoryview(c2)), mv.tobytes())

        # Empty bytearray and memoryview
        self.assertEqual(paca.decompress(paca.compress(bytearray())), b"")
        self.assertEqual(paca.decompress(paca.compress(memoryview(b""))), b"")

    def test_file_helpers(self) -> None:
        raw = (b'{"key": "value", "nums": [1, 2, 3, 4, 5]}\n') * 1000
        with tempfile.TemporaryDirectory(prefix="paca_py_test_") as tmp:
            src = Path(tmp) / "in.json"
            mid = Path(tmp) / "out.paca"
            dst = Path(tmp) / "dec.json"
            src.write_bytes(raw)
            csz = paca.compress_file(src, mid, level=6)
            self.assertEqual(csz, mid.stat().st_size)
            self.assertLess(csz, len(raw))
            dsz = paca.decompress_file(mid, dst)
            self.assertEqual(dsz, len(raw))
            self.assertEqual(dst.read_bytes(), raw)

    def test_corrupted_stream_rejection(self) -> None:
        raw = b"integrity-check-payload-" * 1024
        comp = paca.compress(raw, level=6)

        # Truncated
        with self.assertRaises(paca.PacaError):
            paca.decompress(comp[: len(comp) // 2])
        with self.assertRaises(paca.PacaError):
            paca.decompressed_size(comp[:10])

        # Header bit flip
        bad_hdr = bytearray(comp)
        bad_hdr[0] ^= 0x01
        with self.assertRaises(paca.PacaError):
            paca.decompress(bad_hdr)

        # Payload bit flip
        bad_pay = bytearray(comp)
        bad_pay[-1] ^= 0xFF
        with self.assertRaises(paca.PacaError):
            paca.decompress(bad_pay)

        # Garbage & empty compressed stream
        with self.assertRaises(paca.PacaError):
            paca.decompress(b"")
        with self.assertRaises(paca.PacaError):
            paca.decompress(os.urandom(64))

    def test_original_crc_mismatch_rejection(self) -> None:
        def crc32c(data: bytes) -> int:
            crc = 0xFFFFFFFF
            for x in data:
                crc ^= x
                for _ in range(8):
                    crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
            return crc ^ 0xFFFFFFFF

        raw = b"original-crc-payload-" * 1024
        for lvl in (3, 9, 10):
            comp = paca.compress(raw, level=lvl)
            self.assertEqual(paca.decompress(comp), raw)
            # Flip the stored original-data CRC32C and re-sign the header CRC.
            bad = bytearray(comp)
            for i in range(16, 20):
                bad[i] ^= 0xFF
            bad[28:32] = crc32c(bytes(bad[:28])).to_bytes(4, "little")
            self.assertEqual(paca.decompressed_size(bad), len(raw))
            with self.assertRaises(paca.PacaError):
                paca.decompress(bad)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            paca.compress(b"abc", level=0)
        with self.assertRaises(ValueError):
            paca.compress(b"abc", level=11)
        with self.assertRaises(TypeError):
            paca.compress("not-bytes")  # type: ignore[arg-type]


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPacaPythonBindings)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    print(f"[Python binding] lib={paca.library_path()}")
    raise SystemExit(0 if result.wasSuccessful() else 1)
