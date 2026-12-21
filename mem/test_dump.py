"""Synthetic fixtures only. No tokenizer, running engine or site settings."""
from dataclasses import replace
import struct
import unittest

from mem.dump import ReadyLine, ReadySettings, dump_ids, ready_ok
from mem.mem_file import MemFile, trim


def encode(tokens, layers):
    """Encode a complete, independent fixture with two bytes per row."""
    n = len(tokens)
    header = b"MERNIEM1" + struct.pack("<4I", n, len(layers), 2, n)
    ids = b"".join(struct.pack("<I", layer) for layer in layers)
    hashes = bytes(range(128))
    words = b"".join(struct.pack("<I", t) for t in tokens)
    return header + ids + hashes + words + b"".join(layers.values())


class DumpTests(unittest.TestCase):
    def test_two_fillers_give_the_same_head(self):
        frame, memory = [2, 9], [77, 88]
        first, m = dump_ids(frame, memory, [31] * 252)
        second, other = dump_ids(tuple(frame), tuple(memory), [32] * 270)
        self.assertEqual((m, other), (4, 4))
        self.assertEqual(first, [2, 9, 77, 88, 10] + [31] * 252)
        self.assertEqual(second[:m + 1], first[:m + 1])
        self.assertNotEqual(first[m + 1:], second[m + 1:])
        self.assertGreaterEqual(len(second), 257)
        self.assertEqual(frame, [2, 9])
        self.assertEqual(memory, [77, 88])

    def test_cache_boundary_includes_the_frame(self):
        for m in (255, 256, 257):
            text = [99] * (m - 2)
            sent, n = dump_ids([2, 9], text, [42])
            self.assertEqual(n, m)
            self.assertEqual(sent, [2, 9] + text + [10] + ([42] if m == 255 else []))

    def test_row_limit_before_and_after_padding(self):
        for size in (2048, 2049):
            for text, pad in (([7]*(size-1), []), ([7], [42]*(size-2))):
                if size == 2048:
                    sent, m = dump_ids([9], text, pad)
                    self.assertEqual(len(sent) - 1, size)
                    self.assertEqual(m, 1 + len(text))
                else:
                    with self.assertRaisesRegex(ValueError, "2048"):
                        dump_ids([9], text, pad)

    def test_invalid_or_ambiguous_prompt(self):
        for frame, memory, pad in (([9], [8], []), ([10], [1], [3]*256),
                                   ([9], [10], [3]*256), ([9], [-1], [3]*256),
                                   ([9], [1], [2**32]*256)):
            with self.subTest(frame=frame, memory=memory), self.assertRaises(ValueError):
                dump_ids(frame, memory, pad)

    def test_trim_keeps_prefix_of_every_layer_and_all_hashes(self):
        tokens = [1, 7, 255, 65536]
        layers = {3: b"abcdefgh", 11: b"12345678", 17: b"ABCDEFGH"}
        full = encode(tokens, layers)
        for m in (1, 2, 3, 4):
            expected = encode(tokens[:m], {k: v[:2*m] for k, v in layers.items()})
            self.assertEqual(trim(full, m), expected)
            self.assertEqual(MemFile.decode(expected).count, m)

    def test_trim_rejects_invalid_shape_and_length(self):
        data = encode([4, 5], {2: b"abcd"})
        for raw, m in ((data, 0), (data, -1), (data, 3), (data, True),
                       (data[:-1], 1), (data + b"x", 1), (b"X" + data[1:], 1)):
            with self.assertRaises(ValueError):
                trim(raw, m)


class ReadyTests(unittest.TestCase):
    sha = "ab" * 32
    line = (f"ernie5_5: memory of 7 rows in 6 DSA layers loaded, sha256 {sha}; "
            "its branch on layers 0x40810204080, alpha 1, q offset 7, merge share")

    def test_defaults_and_log_prefix(self):
        expected = ReadySettings.parse({}).expected(7, self.sha)
        self.assertEqual(expected, ReadyLine(7, self.sha, 0x40810204080, 1.0, 7, "share"))
        self.assertEqual(ready_ok("info: " + self.line + "\n", expected), expected)
        self.assertEqual(ready_ok(self.line.replace("alpha 1", "alpha 1.0"), expected), expected)
        self.assertEqual(ReadySettings.parse({"mask": "", "alpha": "  ", "merge": "\t"}),
                         ReadySettings.parse({}))

    def test_overrides_and_zero_alpha(self):
        opts = ReadySettings.parse({"mask": "0x80", "alpha": "0.5", "merge": "add"})
        self.assertEqual(opts.expected(7, self.sha), ReadyLine(7, self.sha, 128, 0.5, 7, "add"))
        self.assertEqual(ReadySettings.parse({"mask": 128, "alpha": 0}).alpha, 0)

    def test_each_mismatch_names_the_field(self):
        expected = ReadySettings.parse({}).expected(7, self.sha)
        for key, value in dict(rows=8, sha256="cd"*32, mask=128, alpha=0.5, offset=0, merge="add").items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                ready_ok(self.line, replace(expected, **{key: value}))

    def test_bad_settings_name_the_field_and_value(self):
        for key, value in (("mask", 0), ("mask", "0x1"), ("mask", False), ("mask", "xyz"),
                           ("alpha", "nan"), ("alpha", float("inf")), ("alpha", -0.5),
                           ("alpha", True), ("alpha", None), ("merge", "SHARE"),
                           ("merge", "both"), ("merg", "add")):
            with self.subTest(key=key), self.assertRaises(ValueError) as error:
                ReadySettings.parse({key: value})
            self.assertIn(key, str(error.exception))
            self.assertIn(repr(value), str(error.exception))

    def test_malformed_or_ambiguous_ready_line(self):
        expected = ReadySettings.parse({}).expected(7, self.sha)
        for bad in (self.line + " extra", self.line + "\n" + self.line, self.line.replace("6 DSA", "5 DSA"),
                    self.line.replace(self.sha, self.sha[:-1]), self.line.replace("alpha 1", "alpha nan")):
            with self.assertRaises(ValueError):
                ready_ok(bad, expected)
