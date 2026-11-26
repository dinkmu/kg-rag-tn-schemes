import re
import time
from urllib.parse import parse_qs, urljoin, urlparse

import requests
import urllib3
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def sanitize_url(url: str) -> str:
    cleaned = url.strip().strip('"').strip("'")
    md_match = re.match(r"^\[([^\]]+)\]\([^)]+\)$", cleaned)
    if md_match:
        cleaned = md_match.group(1).strip()
    return cleaned


def create_http_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


_HTTP = create_http_session()


def fetch_soup(url: str) -> BeautifulSoup:
    clean_url = sanitize_url(url)
    try:
        resp = _HTTP.get(clean_url, timeout=25)
    except requests.exceptions.SSLError:
        resp = _HTTP.get(clean_url, timeout=25, verify=False)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def parse_detail_table(soup: BeautifulSoup) -> dict[str, str]:
    fields: dict[str, str] = {}
    for row in soup.find_all("tr"):
        cells = row.find_all(["th", "td"])
        if len(cells) >= 2:
            key = re.sub(r"\s+", " ", cells[0].get_text(" ", strip=True)).strip(" :")
            val = re.sub(r"\s+", " ", cells[1].get_text(" ", strip=True)).strip()
            if key and val and len(key) < 100:
                fields[key] = val
    return fields


def scrape_tn_schemes(start_url: str, delay_seconds: float = 0.2) -> list[dict]:
    """Crawls scheme_list.php (including pagination) and every linked scheme_details.php page."""
    root_url = sanitize_url(start_url)
    visited_list_pages: set[str] = set()
    to_visit_list_pages: list[str] = [root_url]
    schemes_by_id: dict[str, dict] = {}

    while to_visit_list_pages:
        list_url = to_visit_list_pages.pop(0)
        if list_url in visited_list_pages:
            continue
        visited_list_pages.add(list_url)

        soup = fetch_soup(list_url)
        current_department = "Agriculture - Farmers Welfare Department"

        for tag in soup.find_all(["h1", "h2", "h3", "h4", "th", "strong", "a"]):
            if tag.name != "a":
                heading_txt = tag.get_text(" ", strip=True)
                if "Department" in heading_txt and len(heading_txt) < 120:
                    current_department = heading_txt
                continue

            href = tag.get("href", "").strip()
            if not href:
                continue

            full_url = urljoin(list_url, href)
            parsed = urlparse(full_url)

            if "scheme_list.php" in parsed.path and "dep_id=Mg==" in parsed.query:
                if full_url not in visited_list_pages:
                    to_visit_list_pages.append(full_url)

            if "tn.gov.in" in parsed.netloc and "scheme_details" in parsed.path:
                qs = parse_qs(parsed.query)
                scheme_id = qs.get("id", [full_url])[0]
                title = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
                if title and scheme_id not in schemes_by_id:
                    schemes_by_id[scheme_id] = {
                        "scheme_id": scheme_id,
                        "title": title,
                        "url": full_url,
                        "department": current_department,
                    }

    print(
        f"Discovered {len(schemes_by_id)} unique schemes across "
        f"{len(visited_list_pages)} listing page(s). Crawling detail pages..."
    )

    results: list[dict] = []
    total = len(schemes_by_id)
    for idx, (scheme_id, item) in enumerate(schemes_by_id.items(), start=1):
        table_fields: dict[str, str] = {}
        clean_text = ""
        try:
            detail_soup = fetch_soup(item["url"])
            for noise in detail_soup(["script", "style", "nav", "footer", "header"]):
                noise.decompose()

            table_fields = parse_detail_table(detail_soup)
            clean_text = detail_soup.get_text("\n", strip=True)[:6000]
            print(f"[{idx}/{total}] Scraped ({scheme_id}): {item['title'][:60]}")
            time.sleep(delay_seconds)
        except Exception as exc:
            print(f"[{idx}/{total}] [WARN] Detail page failed ({item['title'][:50]}): {exc}")

        item["table_fields"] = table_fields
        item["text"] = clean_text
        results.append(item)

    return results