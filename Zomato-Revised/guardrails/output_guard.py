import re
from urllib.parse import urlsplit

ALLOWED = {"help.example.org"}
LINK = re.compile(
    r"(?i)(?:[a-z]+://|www\.)[^\s<>]+|\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s]*)?"
)


def keep_link(match):
    original = match.group().rstrip(".,!?")
    try:
        url = urlsplit(original if "://" in original else "https://" + original)
        if url.hostname in ALLOWED and url.scheme == "https" and not url.username:
            return match.group()
    except ValueError:
        pass
    return "[link removed]"


def sanitize(text):
    text = re.sub(r"[\w.+-]+@[\w.-]+\.\w+", "[email]", text)
    text = LINK.sub(keep_link, text)
    for n, mask in [(16, "[card]"), (10, "[mobile]")]:
        text = re.sub(r"(?<!\d)(?:\d[ -]?){" + str(n - 1) + r"}\d(?!\d)", mask, text)
    return text
