"""Synthetic memory dumps and restart tests for deferred decisions."""
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from mem.domain import Line, choose_threshold, current_lines
from mem.file_store import FileStore
from mem.mem_file import MemFile, RowSimilarity
from mem.opencode import settings
from mem.test_memory import FakeEngine, FakeStore
from mem.usecase import apply, write


def dump():
    # Layer-major. The first and last tokens are framing. Large rotation
    # components should have no influence even on the middle two tokens.
    head = b"MERNIEM1" + struct.pack("<6I", 4, 2, 1152, 4, 3, 9)
    hashes = b"".join(bytes([i]) * 32 for i in range(1, 5))
    tokens = struct.pack("<4I", 11, 22, 33, 44)
    rows = bytearray()
    for x, y in [(64, 0), (1, -1), (0, 2), (0, 64),
                 (64, 0), (3, -1), (0, 4), (0, 64)]:
        values = [x] + [0] * 510 + [y] + [128] * 64
        rows.extend(b"".join(struct.pack("<f", value)[2:] for value in values))
    return head + hashes + tokens + rows


class VectorTests(unittest.TestCase):
    def test_decode_and_condition_span(self):
        data = dump()
        path = Path(tempfile.mkdtemp()) / "example.mem"
        path.write_bytes(data)
        mem = MemFile.read(path)
        self.assertEqual((mem.count, mem.layers, mem.row_bytes), (4, (3, 9), 1152))
        self.assertEqual(mem.ident, ("01" * 32, "02" * 32, "03" * 32))
        self.assertEqual(mem.program, "04" * 32)
        self.assertEqual(mem.tokens, (11, 22, 33, 44))
        self.assertEqual(mem.rows, data[-8 * 1152:])
        self.assertEqual(mem.vector(1, 3), (1.0,) + (0.0,) * 510 + (1.0,))
        self.assertEqual(mem.vector(1, 2)[::511], (2.0, -1.0))
        self.assertEqual(mem.vector(2, 3)[::511], (0.0, 3.0))
        self.assertNotEqual(mem.vector(0, 4), mem.vector(1, 3))

    def test_invalid_headers_lengths_and_spans(self):
        data = dump()
        for bad in (b"", b"?" + data[1:], data[:23], data[:-1], data + b"\0",
                    data[:20] + struct.pack("<I", 3) + data[24:]):
            with self.assertRaises(ValueError):
                MemFile.decode(bad)
        for start, end in ((-1, 2), (1, 1), (3, 2), (0, 5)):
            with self.assertRaises(ValueError):
                MemFile.decode(data).vector(start, end)

    def test_cosine_and_incompatible_dumps(self):
        mem = MemFile.decode(dump())
        sim = RowSimilarity()
        sim.add("雨の時は", mem, 1, 2)
        sim.add("雪の時は", mem, 2, 3)
        self.assertAlmostEqual(sim.score("雨の時は", "雪の時は"), -1 / math.sqrt(5))
        self.assertAlmostEqual(sim.score("雨の時は", "雨の時は"), 1.0)
        changed = bytearray(dump())
        changed[32] ^= 1
        with self.assertRaises(ValueError):
            sim.add("風の時は", MemFile.decode(bytes(changed)), 1, 3)
        with self.assertRaises(ValueError):
            sim.score("雨の時は", "風の時は")
        zeros = dump()[:-8 * 1152] + bytes(8 * 1152)
        with self.assertRaises(ValueError):
            sim.add("風の時は", MemFile.decode(zeros), 1, 3)

    def test_threshold_needs_strict_separation_and_both_groups(self):
        self.assertEqual(choose_threshold([0.9, 0.8], [0.1, 0.7]), 0.8)
        for same, different in (([0.8, 0.6], [0.7]), ([0.7], [0.7]), ([], [0.7]),
                                ([0.8], []), ([0.8, math.nan], [0.5])):
            self.assertIsNone(choose_threshold(same, different))

    def test_examples_have_both_labels_and_conditions(self):
        path = Path(__file__).with_name("pairs.jsonl")
        pairs = [json.loads(row) for row in path.read_bytes().splitlines()]
        self.assertEqual({p["same"] for p in pairs}, {True, False})
        for pair in pairs:
            for name in ("left", "right"):
                self.assertTrue(Line("思考方式", pair[name]).condition)


class Scores:
    def __init__(self, pairs):
        self.pairs = pairs
        self.calls = []

    def score(self, new, old):
        self.calls.append((new, old))
        return self.pairs[new, old]


class DecisionTests(unittest.TestCase):
    def test_immediate_write_resolves_pending_notes_like_batch_apply(self):
        pairs = {("大雨の時は", "雨の時は"): 0.8,
                 ("豪雨の時は", "雨の時は"): 0.1,
                 ("豪雨の時は", "大雨の時は"): 0.9}
        for immediate in (True, False):
            with self.subTest(immediate=immediate):
                store, engine, sim = FakeStore(), FakeEngine(), Scores(pairs)
                options = {"similarity": sim, "threshold": 0.8}
                write(store, "思考方式", "雨の時は待つ")
                write(store, "思考方式", "大雨の時は休む")
                write(store, "思考方式", "豪雨の時は避難する", **(options if immediate else {}))
                expected = [("大雨の時は", "雨の時は"), ("豪雨の時は", "大雨の時は")]
                self.assertEqual(sim.calls, expected if immediate else [])
                apply(store, engine, **options)
                self.assertEqual(sim.calls, expected)
                self.assertEqual(engine.loads[0][0], "豪雨の時は避難する")

    def test_identical_vectors_at_exact_cutoff_from_independent_replays(self):
        mem = MemFile.decode(dump())
        sim = RowSimilarity()
        for condition in ("雨の時は", "大雨の時は"):
            sim.add(condition, mem, 1, 2)
        original = FakeStore()
        write(original, "思考方式", "雨の時は待つ")
        write(original, "思考方式", "大雨の時は休む")
        outcomes = []
        for _ in range(2):
            store = FakeStore({"notes": original.logs["notes"].copy()})
            engine = FakeEngine()
            apply(store, engine, similarity=sim, threshold=1.0)
            self.assertEqual(engine.loads[0][0], "大雨の時は休む")
            outcomes.append((store.rows("decisions"), engine.loads))
        self.assertEqual(outcomes[0], outcomes[1])

    def test_incomplete_scores_do_not_commit_a_partial_batch(self):
        store, engine = FakeStore(), FakeEngine()
        for text in ("雨の時は待つ", "大雨の時は休む", "雪の時は歩く"):
            write(store, "思考方式", text)
        sim = RowSimilarity()
        for condition in ("雨の時は", "大雨の時は"):
            sim.add(condition, MemFile.decode(dump()), 1, 2)
        with self.assertRaisesRegex(ValueError, "missing condition"):
            apply(store, engine, similarity=sim, threshold=0.5)
        self.assertFalse(store.rows("decisions"))
        self.assertFalse(engine.estimates)

    def test_batch_uses_current_slots_and_replays_after_restart(self):
        store = FakeStore()
        engine = FakeEngine()
        write(store, "思考方式", "朝の時は読む")
        write(store, "性格", "静かに")
        write(store, "思考方式", "昼の時は歩く")
        write(store, "思考方式", "夜の時は眠る")
        apply(store, engine)
        prefix = bytes(store.logs["decisions"])
        write(store, "思考方式", "午後の時は待つ")
        write(store, "思考方式", "休日の時は休む")
        notes = bytes(store.logs["notes"])
        scores = Scores({
            ("午後の時は", "朝の時は"): 0.1, ("午後の時は", "昼の時は"): 0.8,
            ("午後の時は", "夜の時は"): 0.8, ("休日の時は", "朝の時は"): 0.85,
            ("休日の時は", "午後の時は"): 0.9, ("休日の時は", "夜の時は"): 0.8,
        })
        result = apply(store, engine, similarity=scores, threshold=0.8)
        text = "静かに\n朝の時は読む\n休日の時は休む\n夜の時は眠る"
        version = hashlib.sha256(text.encode()).hexdigest()
        self.assertEqual(result.version, version)
        self.assertEqual(engine.loads[-1], (text, version))
        self.assertEqual(scores.calls, list(scores.pairs))
        self.assertEqual(store.logs["notes"], notes)
        self.assertTrue(store.logs["decisions"].startswith(prefix))
        saved = {k: bytes(v) for k, v in store.logs.items()}
        restarted = FakeStore(store.logs)
        apply(restarted, engine, similarity=Scores({}), threshold=0)
        apply(restarted, engine)
        self.assertEqual(saved, restarted.logs)
        self.assertEqual(len(engine.estimates), 2)
        self.assertEqual(len(engine.loads), 2)

    def test_no_cutoff_or_measure_only_adds(self):
        for options in ({"similarity": Scores({})}, {"threshold": 0.1}, {}):
            store, engine = FakeStore(), FakeEngine()
            write(store, "思考方式", "雪の時は待つ")
            write(store, "思考方式", "雪の時は歩く")
            apply(store, engine, **options)
            apply(store, engine, similarity=Scores({}), threshold=0)
            self.assertEqual([text for text, _ in engine.loads], ["雪の時は待つ\n雪の時は歩く"])

    def test_recorded_before_capacity_check_and_reused_by_reinjection(self):
        home = Path(tempfile.mkdtemp())
        engine = FakeEngine(rows=2, max_rows=1)
        with FileStore(home) as store:
            write(store, "思考方式", "雨の時は歩く")
            write(store, "思考方式", "雨の時は待つ")
            sim = Scores({("雨の時は", "雨の時は"): 1.0})
            self.assertTrue(apply(store, engine, similarity=sim, threshold=1.0).reason)
            self.assertFalse(store.rows("applied"))
            self.assertTrue(store.rows("decisions"))
        with patch.dict("os.environ", {"MERNIE_HOME": str(home)}):
            path = settings(True)["instructions"][-1]
            self.assertEqual(Path(path).read_bytes(), "雨の時は待つ".encode())
        with FileStore(home) as store:
            engine.max_rows = 2
            apply(store, engine, similarity=Scores({}), threshold=1.0)
            self.assertEqual(engine.loads[0][0], "雨の時は待つ")

    def test_same_text_replacement_persists_without_reloading(self):
        store, engine = FakeStore(), FakeEngine()
        for _ in range(2):
            write(store, "思考方式", "雨の時は待つ")
            sim = Scores({("雨の時は", "雨の時は"): 1.0})
            apply(store, engine, similarity=sim, threshold=1.0)
        self.assertEqual(len(engine.loads), 1)
        self.assertEqual(len(current_lines(store.rows("notes"), store.rows("decisions"))), 1)
