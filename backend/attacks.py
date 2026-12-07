"""URL mutation operators and the template-neutral view.

Shared by the research experiments (experiments/) and the Flask /attack
endpoint, so the web demo applies exactly the same mutations that produced the
paper's results. Ported from the research notebook (cells 14-15), following the
base paper's Section 3.6.1.

Every operator takes an explicit ``random.Random`` instance. Creating it with
``random.Random(1337)`` and calling the operators in the notebook's order
reproduces the notebook's mutations exactly.
"""
import random
from urllib.parse import urlsplit, urlunsplit

SUB = ["secure", "login", "verify", "update", "auth", "account", "billing", "support"]
TLD = {
    1: ["com", "net", "org", "co"],
    2: ["io", "info", "biz", "site"],
    3: ["shop", "click", "top", "xyz"],
}
GLYPH = {"a": "а", "c": "с", "e": "е", "i": "і", "o": "о", "p": "р",
         "x": "х", "y": "у", "s": "ѕ", "l": "ӏ"}  # Cyrillic look-alikes

FAMILIES = ("subdomain", "typo", "tldswap", "homoglyph")
# Not in the base paper: rewrites a URL into PhiUSIIL's benign template
# (https://www.<host>, no path). It keeps the domain, so the label is unchanged;
# a model that learned the template should accept phishing rewritten this way.
EXTRA_FAMILIES = ("template",)
# The base paper's two path-based families. PhiUSIIL cannot test them fairly
# (no benign URL has a path); experiment 05 runs them on external URLs.
PATH_FAMILIES = ("padding", "path")
PAD = ["secure", "official", "verified", "safe", "trusted", "support"]
PATH = ["login", "signin", "account", "verify", "update", "webscr"]
DEPTHS = (1, 2, 3)

# Identity-preserving attacks keep the registered domain, so a benign label on
# the result stays valid. Identity-altering attacks produce a different domain,
# so "benign" on the result means "a lookalike domain was accepted as safe".
IDENTITY = {"subdomain": "preserving", "typo": "altering",
            "tldswap": "altering", "homoglyph": "altering", "template": "preserving",
            "padding": "preserving", "path": "preserving"}

TEMPLATE_REGEX = r"^https://www\.[^/?#]+/?$"


def host_only(url):
    """Template-neutral view: the host with every 'www' label removed."""
    host = urlsplit(url).hostname or ""
    return ".".join(label for label in host.split(".") if label != "www")


def with_host(url, host):
    p = urlsplit(url)
    return urlunsplit((p.scheme, host, p.path, p.query, p.fragment))


def subdomain(host, depth, rng):
    return ".".join(rng.sample(SUB, depth)) + "." + host


def tldswap(host, depth, rng):
    labels = host.split(".")
    labels[-1] = rng.choice([t for t in TLD[depth] if t != labels[-1]])
    return ".".join(labels)


def typo(host, depth, rng):
    labels = host.split(".")
    cand = [k for k in range(len(labels) - 1) if labels[k] != "www"] or [0]
    i = max(cand, key=lambda k: len(labels[k]))
    s = list(labels[i])
    for _ in range(depth):
        if len(s) < 3:
            break
        j = rng.randrange(len(s) - 1)
        op = rng.choice(["swap", "drop", "dup"])
        if op == "swap":
            s[j], s[j + 1] = s[j + 1], s[j]
        elif op == "drop":
            del s[j]
        else:
            s.insert(j, s[j])
    labels[i] = "".join(s)
    return ".".join(labels)


def homoglyph(host, depth, rng):
    labels, out = host.split("."), []
    for k, lab in enumerate(labels):
        if k == len(labels) - 1 or lab == "www":
            out.append(lab)
            continue
        idx = [j for j, c in enumerate(lab) if c in GLYPH]
        n = max(1, int(len(idx) * 0.2 * depth)) if idx else 0
        pick = set(rng.sample(idx, n))
        new = "".join(GLYPH[c] if j in pick else c for j, c in enumerate(lab))
        try:
            out.append(new.encode("idna").decode("ascii"))
        except Exception:
            out.append(lab)
    return ".".join(out)


OPERATORS = {"subdomain": subdomain, "typo": typo,
             "tldswap": tldswap, "homoglyph": homoglyph}


def template_mimic(url):
    """Rewrite a URL into the benign template: https://www.<host>, no path."""
    host = urlsplit(url).hostname or ""
    if not host.startswith("www."):
        host = "www." + host
    return "https://" + host


def _append_path(url, segments):
    p = urlsplit(url)
    path = p.path.rstrip("/") + "/" + "/".join(segments)
    return urlunsplit((p.scheme, p.netloc, path, p.query, p.fragment))


def padding(url, depth, rng):
    """Append `depth` trust tokens to the path (identity-preserving)."""
    return _append_path(url, ["-".join(rng.sample(PAD, depth))])


def path_manip(url, depth, rng):
    """Append `depth` sensitive path segments (identity-preserving)."""
    return _append_path(url, rng.sample(PATH, depth))


def mutate_url(url, family, depth, rng):
    """Apply one attack family at a depth to the host of a URL."""
    if family == "template":
        return template_mimic(url)  # depth does not apply
    if family in ("padding", "path"):
        if depth not in DEPTHS:
            raise ValueError(f"Depth must be one of {DEPTHS}")
        return (padding if family == "padding" else path_manip)(url, depth, rng)
    if family not in OPERATORS:
        raise ValueError(f"Unknown attack family: {family}")
    if depth not in DEPTHS:
        raise ValueError(f"Depth must be one of {DEPTHS}")
    host = urlsplit(url).hostname or ""
    return with_host(url, OPERATORS[family](host, depth, rng))
