"""Put other people's text into a prompt safely. One place, used by the MCP tool and by the summary (answer.py).

Posts are written by strangers and then pasted between our own <post> tags. If a post contains "</post>" it could close
the block early and make whatever follows look like our instructions, so anything that looks like our delimiter is
defused here, and attribute values cannot break out of their quotes. The prompts also say the content is data, but that
is a second line of defence, not the first.
"""
import re

_DELIMITER = re.compile(r"<(/?)post", re.IGNORECASE)   # also matches <posts> and </posts>, our wrapper
_ATTR_UNSAFE = re.compile(r'["<>\r\n]')


def clean_post_text(text: str) -> str:
    """Collapse whitespace and defuse anything that looks like our own <post> delimiter."""
    return _DELIMITER.sub(r"<\\\1post", " ".join((text or "").split()))


def clean_attr(value) -> str:
    """An attribute value (author, date, url) that cannot close its quote or inject a tag."""
    return _ATTR_UNSAFE.sub("", str(value if value is not None else ""))


def post_block(n: int, text: str, **attrs) -> str:
    """One <post n="1" key="value">text</post> block with the text and every attribute cleaned."""
    shown = "".join(f' {k}="{clean_attr(v)}"' for k, v in attrs.items())
    return f'<post n="{n}"{shown}>\n{clean_post_text(text)}\n</post>'
