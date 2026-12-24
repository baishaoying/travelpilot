"""Live web search via public Bing result pages (no API key required).

Returns short snippets and original links for citation in chat replies.
Web results are only used transiently at query time and never written into datasets.
"""

from __future__ import annotations

import base64
import html
import re
import urllib.parse

import httpx

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_BLOCK_RE = re.compile(r'<li class="b_algo".*?</li>', flags=re.S)
_LINK_RE = re.compile(r'<h2[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', flags=re.S)
_P_RE = re.compile(r"<p[^>]*>(.*?)</p>", flags=re.S)
_CAPTION_RE = re.compile(r'<div class="b_caption"[^>]*>(.*?)</div>', flags=re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _clean(raw: str) -> str:
    txt = _TAG_RE.sub("", raw)
    return _WS_RE.sub(" ", html.unescape(txt)).strip()


def _unwrap_bing_url(href: str) -> str:
    """Unwrap Bing ck/a redirect URLs when a base64 `u` parameter is present."""
    try:
        parsed = urllib.parse.urlparse(href)
        if "bing.com" in parsed.netloc and parsed.path.startswith("/ck/"):
            qs = urllib.parse.parse_qs(parsed.query)
            u_vals = qs.get("u") or []
            if u_vals:
                u = u_vals[0]
                if u.startswith("a1"):
                    b64 = u[2:]
                    b64 += "=" * (-len(b64) % 4)
                    return base64.urlsafe_b64decode(b64.encode()).decode("utf-8", errors="ignore")
                return urllib.parse.unquote(u)
    except Exception:
        pass
    return href


def parse_bing_html(body: str, limit: int = 5) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for block in _BLOCK_RE.findall(body):
        m_link = _LINK_RE.search(block)
        if not m_link:
            continue
        url = html.unescape(m_link.group(1))
        url = _unwrap_bing_url(url)
        if not url.startswith("http") or "aclick" in url:
            continue
        title = _clean(m_link.group(2))
        m_p = _P_RE.search(block)
        snippet = _clean(m_p.group(1)) if m_p else ""
        if not snippet:
            m_cap = _CAPTION_RE.search(block)
            snippet = _clean(m_cap.group(1)) if m_cap else ""
        if len(snippet) > 150:
            snippet = snippet[:148] + "…"
        if title:
            results.append(
                {"title": title, "url": url, "snippet": snippet, "source": "Bing 网页搜索"}
            )
        if len(results) >= limit:
            break
    return results


def search_web(query: str, limit: int = 4, timeout: float = 10.0) -> list[dict[str, str]]:
    q = query.strip()
    if not q:
        return []
    encoded = urllib.parse.quote(q)
    last_exc: Exception | None = None
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for base in ("https://cn.bing.com/search?q=", "https://www.bing.com/search?q="):
            try:
                resp = client.get(
                    base + encoded,
                    headers={"User-Agent": _UA, "Accept-Language": "zh-CN,zh;q=0.9"},
                )
                resp.raise_for_status()
                results = parse_bing_html(resp.text, limit=limit)
                if results:
                    return results
            except Exception as exc:  # network timeout or parser change -> try fallback host
                last_exc = exc
    if last_exc is not None:
        raise last_exc
    return []
