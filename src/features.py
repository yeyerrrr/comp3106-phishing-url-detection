"""Turns a URL string into the 12 features used by all three models."""

import ipaddress
from urllib.parse import urlsplit

FEATURE_NAMES = [
    "url_length",
    "host_length",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "num_subdomains",
    "num_special",
    "num_suspicious_words",
    "is_https",
    "has_ip",
    "has_at",
    "has_double_slash",
]

# yes/no features (0 or 1). Everything else is a count.
BINARY_FEATURES = {"is_https", "has_ip", "has_at", "has_double_slash"}

SUSPICIOUS_WORDS = (
    "login", "signin", "verify", "account", "update", "secure", "banking",
    "confirm", "password", "wallet", "webscr", "free", "bonus", "support",
)

SPECIAL_CHARS = "?=&%_~"


def get_host(url):
    if "://" not in url:
        url = "http://" + url
    try:
        host = urlsplit(url).hostname
    except ValueError:
        host = None
    return host or ""


def is_ip_address(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def base_domain(host):
    # e.g. "login.mail.example.com" -> "example.com"
    # (we just take the last two parts, so "bbc.co.uk" becomes "co.uk")
    if is_ip_address(host):
        return host
    parts = host.split(".")
    return ".".join(parts[-2:])


def count_subdomains(host):
    if is_ip_address(host):
        return 0
    parts = host.split(".")
    if parts[0] == "www":
        parts = parts[1:]
    return max(len(parts) - 2, 0)


def extract_features(url):
    url = url.strip()
    lower = url.lower()
    host = get_host(url)
    after_scheme = lower.split("://", 1)[-1]

    features = {
        "url_length": len(url),
        "host_length": len(host),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_digits": sum(ch.isdigit() for ch in url),
        "num_subdomains": count_subdomains(host),
        "num_special": sum(url.count(ch) for ch in SPECIAL_CHARS),
        "num_suspicious_words": sum(word in lower for word in SUSPICIOUS_WORDS),
        "is_https": int(lower.startswith("https://")),
        "has_ip": int(is_ip_address(host)),
        "has_at": int("@" in url),
        "has_double_slash": int("//" in after_scheme),
    }
    return [features[name] for name in FEATURE_NAMES]
