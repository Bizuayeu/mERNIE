"""The site file: one document for both hosts, checked before anything is contacted."""
import json
from pathlib import Path
import re
import tempfile
import unittest

from mem.dump import dump_ids
from mem.site import FRAME, Remote, Site, code_sha

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((ROOT / "host/site.example.json").read_bytes())


class SiteTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="site-"))
        (self.root / "tokenizer.json").write_bytes(b"{}")

    def read(self, **changes):
        raw = {k: v for k, v in {**EXAMPLE, **changes}.items() if v is not None}
        (self.root / "site.json").write_bytes(json.dumps(raw).encode())
        return Site.read(self.root / "site.json")

    def test_example_is_complete(self):
        site = self.read()
        self.assertEqual(site.remote.rank0, EXAMPLE["rank0"])
        self.assertEqual(site.ready.merge, "share")
        self.assertIsNone(site.ssh_config)
        self.assertEqual(site.tokenizer, (self.root / "tokenizer.json").resolve())
        self.assertEqual(Remote.parse(site.remote.wire()), site.remote)

    def test_optional_settings_have_defaults(self):
        remote = self.read(wrap=None, serve_only=None, state=None).remote
        self.assertEqual((remote.wrap, remote.serve_only, remote.peer_ssh), ((), (), ()))
        self.assertEqual(remote.state, "~/.mernie-host")

    def test_bad_settings_name_themselves(self):
        env = EXAMPLE["env"]
        for field, bad in (
                ("extra", 1), ("rank0", "-bad"), ("rank1", "bad host"), ("rank1", EXAMPLE["rank0"]), ("repo", "~/a;b"),
                ("state", "~/../up"), ("port", True), ("port", 70000), ("serve", []), ("serve", "tensorfold serve"),
                ("serve", ["~/tensorfold", "serve", "--rank", "0"]), ("serve", ["~/tensorfold", "serve", "--port=1"]),
                ("serve_only", ["--host", "0.0.0.0"]), ("env", env[:1]), ("env", [{"A": 1}, {}]),
                ("env", [{"TF_ERNIE55_MEMORY": "x"}, {}]), ("env", [{"A B": "x"}, {}]), ("peer_ssh", "-v"),
                ("tokenizer", "missing.json"), ("ready", {"alpha": -1})):
            with self.subTest(field=field, bad=bad), self.assertRaisesRegex(ValueError, field):
                self.read(**{field: bad})
        for field in ("rank0", "serve", "env", "tokenizer"):
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, field):
                self.read(**{field: None})

    def test_release_frame_fits_every_short_memory(self):
        frame, paddings, digest = FRAME
        self.assertRegex(digest, "^[0-9a-f]{64}$")
        self.assertNotEqual(*paddings)
        for length in (1, 200, 256 - len(frame) - 1):
            heads = {tuple(dump_ids(frame, [5] * length, pad)[0][:len(frame) + length + 1]) for pad in paddings}
            self.assertEqual(len(heads), 1)

    def test_code_digest_names_the_files_the_hosts_run(self):
        self.assertRegex(code_sha(), re.compile("^[0-9a-f]{64}$"))
        self.assertEqual(code_sha(), code_sha(ROOT))


if __name__ == "__main__":
    unittest.main()
