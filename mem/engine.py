"""Local tokenization and the v0 engine gateway."""
from hashlib import sha256

from .dump import MAX_ROWS
from .site import Site
from .usecase import Host, reload


def load_tokenizer(site: Site):
    raw = site.tokenizer.read_bytes()
    if sha256(raw).hexdigest() != site.tokenizer_sha256:
        raise ValueError("tokenizer_sha256 mismatch")
    import json
    from tokenizers import Tokenizer

    config = json.loads(raw)
    reserved = {entry["id"] for entry in config.get("added_tokens", [])}
    config.update(added_tokens=[], padding=None, truncation=None)
    tokenizer = Tokenizer.from_str(json.dumps(config))

    def encode(text):
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        if reserved.intersection(tokens):
            raise ValueError("memory produced a reserved token")
        return tokens

    return encode


class EngineV0:
    max_rows = MAX_ROWS

    def __init__(self, site: Site, host: Host, encode=None):
        self.site = site
        self.host = host
        self.encode = load_tokenizer(site) if encode is None else encode

    def count_rows(self, text: str) -> int:
        return len(self.site.frame) + len(self.encode(text + "\n"))

    def load(self, text: str, version: str) -> None:
        reload(self.host, version, self.site.frame, self.encode(text + "\n"),
               self.site.paddings, self.site.ready)
