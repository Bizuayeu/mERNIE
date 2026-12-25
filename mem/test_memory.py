"""Stage 1 contracts, with byte offsets and an engine independent of line breaks."""
import hashlib
import unittest
from datetime import datetime

from mem.domain import Glossary, Index, Line, has_name, read_first
from mem.usecase import apply, recall, write


class FakeStore:
    def __init__(self, logs=None):
        self.logs = {} if logs is None else logs
        self.reads = []

    def append(self, log, row):
        assert isinstance(row, bytes) and row.endswith(b"\n")
        assert row.count(b"\n") == 1 and b"\r" not in row
        data = self.logs.setdefault(log, bytearray())
        offset = len(data)
        data.extend(row)
        return offset

    def rows(self, log):
        return bytes(self.logs.get(log, b"")).splitlines(keepends=True)

    def read_at(self, log, offset):
        self.reads.append((log, offset))
        data = self.logs[log]
        return bytes(data[offset:data.index(b"\n", offset) + 1])


class FakeEngine:
    def __init__(self, rows=1, max_rows=10):
        self.rows = rows
        self.max_rows = max_rows
        self.estimates = []
        self.loads = []

    def count_rows(self, text):
        self.estimates.append(text)
        return self.rows

    def load(self, text, version):
        self.loads.append((text, version))


class FakeSimilarity:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, new, old):
        self.calls.append((new, old))
        return self.scores[old]


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()

    def put(self, kind, body, **options):
        before = {k: bytes(v) for k, v in self.store.logs.items()}
        write(self.store, kind, body, **options)
        for log, prefix in before.items():
            self.assertTrue(self.store.logs[log].startswith(prefix))

    def test_personality_sentence_that_gives_a_name(self):
        for text, want in (("私は青葉。係の者。", True), ("名は青葉", True), ("名前を青葉とする", True), ("青葉と名乗る", True),
                           ("短く答える", False), ("敬語は使わない", False), ("相手の名前で呼びかける", False)):
            self.assertEqual(has_name([Line("性格", text)]), want, text)
        self.assertFalse(has_name([Line("思考方式", "名は青葉")]))

    def test_latest_fact_and_every_matching_episode_newest_first(self):
        old = "春｜朝｜2025-02-01｜係"
        latest = "春｜昼｜2025-02-02｜係"
        first = "2025-02-01｜春｜喜び1｜開花｜水やり"
        last = "2025-02-02｜春｜驚き3｜満開｜予想より早い"
        self.put("事実", old)
        self.put("エピソード", first)
        self.put("事実", "夏｜夜｜2025-02-02｜係")
        self.put("事実", latest)
        self.put("エピソード", last)
        self.put("エピソード", "2025-02-02｜冬｜高揚2｜初雪｜積もった")
        result = recall(self.store, "春", at="2025-02-03T08:00:00+09:00")
        self.assertEqual(result.fact, latest)
        self.assertEqual(result.episodes, (last, first))
        self.assertEqual(len(self.store.reads), 3)
        self.assertEqual(self.store.rows("recalls"), ["2025-02-03T08:00:00+09:00｜春\n".encode()])
        engine = FakeEngine()
        apply(self.store, engine)
        self.assertFalse(engine.estimates)
        self.assertFalse(engine.loads)
        miss = recall(self.store, "秋")
        self.assertIsNone(miss.fact)
        self.assertEqual(miss.episodes, ())

    def test_fact_scan_stops_before_older_index_entries(self):
        latest = Index("庭", "facts", 12, "2025-02-03T08:00:00+09:00")
        rows = [b"must not parse this older entry\n", latest.record()]
        self.assertEqual(read_first(rows, "庭", Glossary([])), latest)

    def test_rename_keeps_key_and_only_current_word_reaches_engine(self):
        self.put("単語帳", "若葉｜庭｜")
        fact = "若葉｜緑｜2025-05-01｜係"
        self.put("事実", fact)
        self.put("単語帳", "青葉｜庭｜若葉")
        self.put("単語帳", "木陰｜庭｜青葉")
        episode = "2025-06-01｜木陰｜喜び2｜涼しい｜剪定"
        self.put("エピソード", episode)
        for term in ("若葉", "青葉", "木陰", "庭"):
            result = recall(self.store, term)
            self.assertEqual((result.fact, result.episodes), (fact, (episode,)))
        self.assertTrue(all(row.startswith("庭｜".encode()) for row in self.store.rows("index")))
        engine = FakeEngine()
        apply(self.store, engine)
        self.assertEqual(engine.loads[0][0], "木陰")

    def test_old_name_indexed_before_first_glossary_entry(self):
        fact = "朝顔｜青｜2025-05-01｜係"
        self.put("事実", fact)
        self.put("単語帳", "あさがお｜花壇｜朝顔")
        self.assertEqual(recall(self.store, "あさがお").fact, fact)

    def test_apply_once_personality_first_stable_sha256(self):
        engine = FakeEngine()
        apply(self.store, engine)
        self.put("単語帳", "若葉｜庭｜")
        self.put("思考方式", "雨の時は閉じる")
        self.put("性格", "短く答える")
        self.put("性格", "丁寧に")
        self.assertFalse(self.store.rows("applied"))
        text = "短く答える\n丁寧に\n雨の時は閉じる\n若葉"
        version = hashlib.sha256(text.encode()).hexdigest()
        self.assertEqual(apply(self.store, engine).version, version)
        [record] = self.store.rows("applied")
        saved, at = record.decode().rstrip("\n").split("｜")
        self.assertEqual(saved, version)
        self.assertIsNotNone(datetime.fromisoformat(at).tzinfo)
        self.put("事実", "庭｜晴れ｜2025-06-01｜係")
        apply(self.store, engine)
        self.assertEqual(engine.estimates, [text])
        self.assertEqual(engine.loads, [(text, version)])
        self.assertEqual(self.store.rows("applied"), [record])

    def test_restart_checks_the_last_successful_version(self):
        self.put("性格", "明るく")
        apply(self.store, FakeEngine())
        first = self.store.rows("applied")
        engine = FakeEngine()
        apply(FakeStore(self.store.logs), engine)
        self.assertFalse(engine.estimates)
        self.assertFalse(engine.loads)
        self.put("単語帳", "若葉｜庭｜")
        apply(FakeStore(self.store.logs), engine)
        apply(FakeStore(self.store.logs), engine)
        text = "明るく\n若葉"
        version = hashlib.sha256(text.encode()).hexdigest()
        self.assertEqual(engine.estimates, [text])
        self.assertEqual(engine.loads, [(text, version)])
        records = self.store.rows("applied")
        self.assertEqual(records[:-1], first)
        self.assertTrue(records[-1].startswith(f"{version}｜".encode()))

    def test_identical_replacement_does_not_reload(self):
        self.put("思考方式", "雨の時は待つ")
        apply(self.store, FakeEngine())
        before = self.store.rows("applied")
        sim = FakeSimilarity({"雨の時は": 1.0})
        self.put("思考方式", "雨の時は待つ", similarity=sim, threshold=1.0)
        engine = FakeEngine()
        apply(self.store, engine)
        self.assertEqual(len(self.store.rows("notes")), 2)
        self.assertFalse(engine.estimates)
        self.assertFalse(engine.loads)
        self.assertEqual(self.store.rows("applied"), before)

    def test_overflow_does_not_record_version_and_limit_is_inclusive(self):
        engine = FakeEngine(rows=7, max_rows=6)
        self.put("性格", "ゆっくり話す")
        result = apply(self.store, engine)
        self.assertIn("7", result.reason)
        self.assertIn("6", result.reason)
        self.assertFalse(engine.loads)
        self.assertFalse(self.store.rows("applied"))
        engine.max_rows = 7
        apply(FakeStore(self.store.logs), engine)
        self.assertEqual(engine.loads[0][0], "ゆっくり話す")
        self.assertEqual(len(self.store.rows("applied")), 1)

    def test_engine_failure_leaves_previous_version_for_retry(self):
        class Broken(FakeEngine):
            def load(self, text, version):
                raise RuntimeError("offline")

        self.put("性格", "明るく")
        apply(self.store, FakeEngine())
        before = self.store.rows("applied")
        self.put("性格", "丁寧に")
        with self.assertRaises(RuntimeError):
            apply(self.store, Broken())
        self.assertEqual(self.store.rows("applied"), before)
        engine = FakeEngine()
        apply(FakeStore(self.store.logs), engine)
        self.assertEqual(engine.loads[0][0], "明るく\n丁寧に")
        self.assertEqual(len(self.store.rows("applied")), 2)

    def test_threshold_inclusive_tie_replaces_first_current_slot(self):
        self.put("思考方式", "朝の時は起きる")
        self.put("性格", "明るく")
        self.put("思考方式", "昼の時は読む")
        self.put("思考方式", "夜の時は眠る")
        apply(self.store, FakeEngine())  # Establish the three candidates before testing the tie.
        sim = FakeSimilarity({"朝の時は": 0.1, "昼の時は": 0.8, "夜の時は": 0.8})
        self.put("思考方式", "午後の時は歩く", similarity=sim, threshold=0.8)
        self.assertEqual(sim.calls, [("午後の時は", old) for old in sim.scores])
        sim = FakeSimilarity({"朝の時は": 0.85, "午後の時は": 0.9, "夜の時は": 0.8})
        self.put("思考方式", "休日の時は遊ぶ", similarity=sim, threshold=0.8)
        engine = FakeEngine()
        apply(self.store, engine)
        self.assertEqual(engine.loads[0][0], "明るく\n朝の時は起きる\n休日の時は遊ぶ\n夜の時は眠る")

    def test_missing_measure_or_cutoff_and_low_score_only_append(self):
        sim = FakeSimilarity({"雨の時は": 0.2})
        self.put("思考方式", "雨の時は待つ")
        self.put("思考方式", "雨の時は読む", similarity=sim)
        self.put("思考方式", "雨の時は休む", threshold=0.5)
        self.assertFalse(sim.calls)
        self.put("思考方式", "雪の時は歩く", similarity=sim, threshold=0.5)
        engine = FakeEngine()
        apply(self.store, engine)
        self.assertEqual(len(engine.loads[0][0].splitlines()), 4)

    def test_malformed_input_cannot_create_rows(self):
        for kind, body in (("性格", "\r"), ("性格", "丁寧に\n追記"), ("事実", "不完全"),
                           ("単語帳", "｜庭｜"), ("エピソード", " "), ("別", "行")):
            with self.subTest(kind=kind, body=body), self.assertRaises(ValueError):
                write(self.store, kind, body)
        self.assertEqual(self.store.logs, {})
