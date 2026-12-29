"""Write, list and take back notes without a conversation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mem.domain import current_lines, has_name, Line
from mem.file_store import FileStore
from mem.usecase import apply, forget, write
from mem.test_memory import FakeEngine

ROOT = Path(__file__).resolve().parents[1]


class NoteTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="note-"))

    def note(self, *args, code=0):
        done = subprocess.run([sys.executable, "-B", "-m", "mem.note", *args], cwd=ROOT, capture_output=True,
                              env={**os.environ, "MERNIE_HOME": str(self.home), "PYTHONIOENCODING": "cp932"})
        self.assertEqual(done.returncode, code, done.stderr.decode(errors="replace"))
        return json.loads(done.stdout)

    def test_add_list_recall_and_drop(self):
        self.note("add", "personality", "短く答える")
        self.note("add", "思考方式", "雨の時は待つ")
        self.note("add", "glossary", "青葉｜庭｜若葉")
        self.note("add", "fact", "青葉｜水曜に開く｜2025-05-01｜係")
        listed = self.note("list")
        self.assertEqual(listed["lines"], [[0, "性格", "短く答える"], [1, "思考方式", "雨の時は待つ"]])
        self.assertEqual(listed["glossary"], ["青葉"])
        self.assertEqual(self.note("recall", "若葉")["fact"], "青葉｜水曜に開く｜2025-05-01｜係")
        before = (self.home / "notes.log").read_bytes()
        self.assertEqual(self.note("drop", "0")["dropped"], ["性格", "短く答える"])
        self.assertTrue((self.home / "notes.log").read_bytes().startswith(before))  # taken back by a new row
        self.assertEqual(self.note("list")["lines"], [[0, "思考方式", "雨の時は待つ"]])
        self.assertEqual((self.home / "reinject.md").read_text(encoding="utf-8"), "雨の時は待つ\n青葉")

    def test_refusals_write_nothing(self):
        for args in (("add", "mood", "x"), ("add", "fact", "one field"), ("drop", "0"), ("drop", "-1")):
            with self.subTest(args=args):
                self.assertIn("error", self.note(*args, code=1))
        self.assertEqual(list(self.home.glob("*.log")), [])

    def test_a_sentence_with_fields_is_told_how_to_try_again(self):
        reply = self.note("add", "personality", "短く答える｜2026-01-01｜係", code=1)
        self.assertIn("文だけでもう一度", reply["error"])

    def test_a_drop_survives_apply_and_later_notes(self):
        with FileStore(self.home) as store:
            for text in ("一つ目", "二つ目", "二つ目"):
                write(store, "性格", text)
            engine = FakeEngine()
            apply(store, engine)
            forget(store, 1)
            write(store, "性格", "三つ目")
            apply(store, engine)
            texts = [x.text for x in current_lines(store.rows("notes"), store.rows("decisions"))]
            self.assertEqual(texts, ["一つ目", "二つ目", "三つ目"])
            with self.assertRaises(ValueError):
                forget(store, 3)

    def test_a_name_in_english_counts_as_a_name(self):
        for text, named in (("Your name is Aoba.", True), ("My name's Aoba", True), ("You are Aoba", True),
                            ("Keep answers short.", False), ("名は青葉", True), ("敬語は使わない", False)):
            self.assertEqual(has_name([Line("性格", text)]), named, text)


if __name__ == "__main__":
    unittest.main()
