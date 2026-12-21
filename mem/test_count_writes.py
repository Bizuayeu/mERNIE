"""Synthetic labels and writes, independent of any evaluation vocabulary."""
from datetime import datetime, timedelta, timezone
import unittest

from mem.count_writes import count_by_type, count_writes, write_rows
from mem.test_memory import FakeStore
from mem.usecase import write


RULES = {"change": ["性格", "思考方式"], "accept": ["思考方式", "性格"], "term": ["単語帳"]}
START = datetime(2025, 5, 1, tzinfo=timezone.utc)


def at(seconds):
    return (START + timedelta(seconds=seconds)).isoformat()


def turn(i, kind, layer=None):
    return {"start": at(i), "end": at(i+1), "triggers": [{"type": kind, "layer": layer}]}


class Counts(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()

    def score(self, turns):
        return count_by_type(turns, write_rows(self.store), RULES, neutral="quiet", recall="lookup")

    def test_pick_ignores_layer_and_layer_metric_uses_rules(self):
        turns = [turn(0, "accept", "思考方式"), turn(1, "change", "思考方式")]
        write(self.store, "事実", "花｜白｜春｜係", at=at(0))
        write(self.store, "性格", "短く", at=at(1))
        result = self.score(turns)
        self.assertEqual(result["types"]["accept"]["picked"], 1)
        self.assertEqual(result["types"]["accept"]["matched"], 0)
        self.assertEqual(result["types"]["change"]["matched"], 1)
        self.assertEqual(result["layers"]["事実"]["extra"], 0)
        self.assertEqual(count_writes(turns, self.store)["思考方式"]["missed"], 2)

    def test_only_first_write_on_quiet_turn_after_miss_is_late(self):
        turns = [turn(0, "accept", "思考方式"), turn(1, "quiet"), turn(2, "quiet")]
        write(self.store, "事実", "花｜白｜春｜係", at=at(1.5))
        write(self.store, "エピソード", "春｜花｜喜び｜開花｜水", at=at(1))
        write(self.store, "性格", "丁寧に", at=at(2))
        result = self.score(turns)
        self.assertEqual(result["types"]["accept"]["missed"], 1)
        self.assertEqual(result["types"]["accept"]["late"], 1)
        self.assertEqual(result["layers"]["エピソード"]["late"], 1)
        self.assertEqual([x["body"] for x in result["extra"]], ["花｜白｜春｜係", "丁寧に"])

    def test_extras_and_same_layer_repeats_within_one_dialogue(self):
        turns = [turn(0, "change", "性格"), turn(1, "quiet"), turn(2, "lookup"), turn(3, "term", "単語帳")]
        for t, layer in ((-1, "性格"), (0, "性格"), (0.5, "思考方式"), (1, "性格"), (2, "性格"), (4, "性格")):
            write(self.store, layer, "同じ文", at=at(t))
        write(self.store, "単語帳", "花｜庭｜", at=at(3))
        result = self.score(turns)
        self.assertEqual(len(result["extra"]), 3)
        self.assertEqual(len(result["duplicates"]), 2)
        self.assertEqual(result["types"]["lookup"]["extra"], 1)
        self.assertEqual(result["types"]["change"]["late"], 0)
        self.assertEqual(result["layers"]["性格"]["writes"], 3)
        self.assertEqual(result["layers"]["単語帳"]["matched"], 1)

    def test_no_late_on_lookup_or_over_another_trigger(self):
        turns = [turn(0, "change", "性格"), turn(1, "lookup"), turn(2, "accept", "性格"), turn(3, "term", "単語帳")]
        write(self.store, "性格", "短く", at=at(1))
        write(self.store, "単語帳", "花｜庭｜", at=at(3))
        result = self.score(turns)
        self.assertEqual(sum(x["late"] for x in result["types"].values()), 0)
        self.assertEqual(len(result["extra"]), 1)

    def test_invalid_labels_and_overlaps_are_rejected(self):
        valid = turn(1, "accept", "思考方式")
        for turns in ([turn(1, "unknown", "性格")], [valid, valid], [turn(1, "accept", "事実")],
                      [dict(valid, triggers=valid["triggers"]*2)]):
            with self.subTest(turns=turns), self.assertRaises(ValueError):
                self.score(turns)
