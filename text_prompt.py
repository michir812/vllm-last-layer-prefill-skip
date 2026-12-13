"""
Builds prompts with a given number of tokens from text files (shared by bench_vllm.py / profile_vllm.py)

- Encoding: with auto, tries UTF-8 (BOM allowed), then Shift_JIS (cp932) (most Aozora Bunko files are Shift_JIS)
- Preprocessing (--prompt-clean):
    aozora    ... removes Aozora Bunko's symbol legend at the top, everything from "底本：" (source info) at the end,
                  ruby 《》, ｜ and annotations ［＃…］
    gutenberg ... removes everything before "*** START OF ..." and from "*** END OF ..." on (Project Gutenberg)
    auto      ... detects one of the above from the content (does nothing if neither matches)
    none      ... does nothing
- Multiple files are joined with a blank line in between
- The whole text is tokenized once and prompts are cut out of it. If it is too short, "text + blank line" is repeated
  (such prompts are marked repeated=True; note that the repeated part is easier to predict)
- Leading BOS token (--prompt-bos): with auto, BOS is added only for models whose tokenizer normally adds one
  (Gemma etc.). Qwen does not use BOS, so nothing changes. The length n includes the BOS token
"""

import hashlib
import os
import re

_DASH_LINE = re.compile(r"^-{20,}\s*$", re.M)
_GUT_START = re.compile(r"^\*{3}\s*START OF.*?PROJECT GUTENBERG.*$", re.M | re.I)
_GUT_END = re.compile(r"^\*{3}\s*END OF.*?PROJECT GUTENBERG.*$", re.M | re.I)


def read_text(path, encoding="auto"):
    raw = open(path, "rb").read()
    if encoding != "auto":
        return raw.decode(encoding), encoding
    for enc in ("utf-8-sig", "cp932"):
        try:
            return raw.decode(enc), ("utf-8" if enc == "utf-8-sig" else enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace"), "utf-8 (some characters replaced)"


def detect_kind(text):
    if _GUT_START.search(text):
        return "gutenberg"
    if "底本：" in text or "［＃" in text or "《" in text:
        return "aozora"
    return "none"


def clean_aozora(t):
    # Remove the symbol legend at the top (the part between dashed lines). Keep the title and author
    m = list(_DASH_LINE.finditer(t))
    if len(m) >= 2 and m[0].start() < 3000:
        t = t[:m[0].start()] + t[m[1].end():]
    # Source information at the end
    i = t.find("\n底本：")
    if i >= 0:
        t = t[:i]
    t = re.sub(r"※?［＃[^］]*］", "", t)   # annotations (for gaiji annotations, the ※ mark is removed too)
    t = re.sub(r"《[^》]*》", "", t)       # ruby
    return t.replace("｜", "")


def clean_gutenberg(t):
    s, e = _GUT_START.search(t), _GUT_END.search(t)
    start = s.end() if s else 0
    end = e.start() if e and e.start() > start else len(t)
    return t[start:end]


def normalize(t):
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t　]+\n", "\n", t)   # trailing whitespace
    t = re.sub(r"\n{3,}", "\n\n", t)        # collapse 3+ newlines into one blank line
    return t.strip()


def _encode(tokenizer, text):
    """Encode without special tokens. Suppresses the "longer than the maximum length" warning for long texts."""
    try:
        from transformers.utils import logging as hf_logging
        prev = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
    except Exception:  # pragma: no cover
        hf_logging = None
    try:
        try:
            return list(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return list(tokenizer(text, add_special_tokens=False)["input_ids"])
    finally:
        if hf_logging is not None:
            hf_logging.set_verbosity(prev)


def detect_bos(tokenizer, mode="auto"):
    """Return the BOS token id to put at the start of prompts (None if no BOS is added)."""
    if mode == "no":
        return None
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is None:
        if mode == "yes":
            raise ValueError("This tokenizer has no BOS token (use --prompt-bos no)")
        return None
    if mode == "yes":
        return bos
    try:   # auto: whether BOS is added at the start when encoding with special tokens
        ids = list(tokenizer.encode("a", add_special_tokens=True))
    except TypeError:
        ids = list(tokenizer("a")["input_ids"])
    return bos if ids and ids[0] == bos else None


def with_bos(ids, bos, n):
    """Put BOS at the start and make the total length n tokens."""
    return ([bos] + list(ids[:n - 1])) if bos is not None else list(ids[:n])


def fingerprint(ids):
    """Short hash of a token sequence (to check that base and patched runs used the same input)."""
    return hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()[:12]


class TextPrompts:
    def __init__(self, paths, tokenizer, encoding="auto", clean="auto", sep="\n\n", bos="auto"):
        self.tokenizer = tokenizer
        self.bos = detect_bos(tokenizer, bos)
        self.files = []
        texts = []
        for p in paths:
            raw, enc = read_text(p, encoding)
            if not raw.strip():
                raise ValueError(f"{p}: the file is empty (check that the download did not fail)")
            kind = detect_kind(raw) if clean == "auto" else clean
            t = raw
            if kind == "aozora":
                t = clean_aozora(t)
            elif kind == "gutenberg":
                t = clean_gutenberg(t)
            t = normalize(t)
            if not t:
                raise ValueError(f"{p}: no text left after preprocessing (try --prompt-clean none)")
            texts.append(t)
            self.files.append(dict(file=os.path.basename(p), encoding=enc, clean=kind, chars=len(t)))
        self.text = sep.join(texts)
        self.ids = _encode(tokenizer, self.text)
        self.sep_ids = _encode(tokenizer, sep)
        if not self.ids:
            raise ValueError("Tokenizing the text produced no tokens")

    @property
    def total(self):
        return len(self.ids)

    def take(self, n, offset=0):
        """Cut n tokens starting at token offset (with BOS: BOS + n-1 tokens).
        If the text is too short, "text + separator" is repeated. Returns (ids, repeated)"""
        if self.bos is not None:
            body, rep = self._take(n - 1, offset)
            return [self.bos] + body, rep
        return self._take(n, offset)

    def _take(self, n, offset):
        offset %= self.total
        if offset + n <= self.total:
            return self.ids[offset:offset + n], False
        stream = self.ids + self.sep_ids
        out, pos = [], offset
        while len(out) < n:
            chunk = stream[pos:pos + n - len(out)]
            out += chunk
            pos += len(chunk)
            if pos >= len(stream):
                pos = 0
        return out, True

    def preview(self, ids, head=True, chars=40):
        """Return the head or tail of a prompt as a string (for display)."""
        part = ids[:chars] if head else ids[-chars:]
        s = self.tokenizer.decode(part)
        s = s[:chars] if head else s[-chars:]
        return s.replace("\n", "⏎")

    def info(self):
        return dict(kind="text", files=self.files, total_tokens=self.total, bos=self.bos)

    def print_summary(self):
        print("Input: text file")
        for f in self.files:
            print(f"  {f['file']} (encoding {f['encoding']}, cleanup {f['clean']}, {f['chars']:,} chars)")
        print(f"  Tokens (total): {self.total:,}")
        print(f"  Leading BOS: {'yes (ID ' + str(self.bos) + ')' if self.bos is not None else 'no'}")
        print(f"  Head: {self.preview(self.ids)}…")


def build_source(args, llm):
    """Return a TextPrompts if --prompt-file is given, otherwise None."""
    if not getattr(args, "prompt_file", None):
        return None
    src = TextPrompts(args.prompt_file, llm.get_tokenizer(),
                      encoding=args.prompt_encoding, clean=args.prompt_clean,
                      bos=getattr(args, "prompt_bos", "auto"))
    src.print_summary()
    return src


def add_args(ap):
    g = ap.add_argument_group("Text input (random token ids if not given)")
    g.add_argument("--prompt-file", nargs="+", metavar="PATH",
                   help="text file(s) to build prompts from (several files are joined with a blank line)")
    g.add_argument("--prompt-encoding", default="auto", help="text encoding (auto: try UTF-8, then Shift_JIS)")
    g.add_argument("--prompt-clean", choices=["auto", "none", "aozora", "gutenberg"], default="auto",
                   help="preprocessing (auto: detect Aozora Bunko / Project Gutenberg format)")
    g.add_argument("--prompt-offset", type=int, default=0,
                   help="token position to start cutting from (e.g. to skip the title and table of contents)")
    g.add_argument("--prompt-bos", choices=["auto", "yes", "no"], default="auto",
                   help="whether to put a BOS token at the start (auto: only for models that normally add one, "
                        "such as Gemma. Also applies to random input)")
