MAX_NUMERIC_KEY_LEN = 5
DIGITS = frozenset("0123456789")
SCHEMA_REST = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")


def is_schema_key(k: str) -> bool:
    if not k:
        return False
    if all(c in DIGITS for c in k):
        return len(k) <= MAX_NUMERIC_KEY_LEN
    return "a" <= k[0] <= "z" and all(c in SCHEMA_REST for c in k[1:])


def shape(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return "<bool>"
    if isinstance(v, int):
        return "<int>"
    if isinstance(v, float):
        return "<float>"
    if isinstance(v, str):
        return f"<str len={len(v)}>"
    if isinstance(v, list):
        return {"<array len>": len(v), "<first>": shape(v[0])} if v else []
    out = {}
    for i, k in enumerate(sorted(v)):
        out[k if is_schema_key(k) else f"<key#{i} len={len(k)}>"] = shape(v[k])
    return out


def url_host(url: str) -> str:
    scheme, sep, rest = url.partition("://")
    if not sep:
        scheme, rest = "", url
    host = rest
    for c in "/?#":
        host = host.split(c, 1)[0]
    host = host.rsplit("@", 1)[-1]
    return f"{scheme}://{host}"


def pointer(v, p: str):
    if p == "":
        return v
    if not p.startswith("/"):
        raise KeyError(p)
    for part in p[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(v, list):
            if not part.isdigit() or int(part) >= len(v):
                raise KeyError(p)
            v = v[int(part)]
        elif isinstance(v, dict) and part in v:
            v = v[part]
        else:
            raise KeyError(p)
    return v
