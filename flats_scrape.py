import requests
from bs4 import BeautifulSoup
import time
import csv
import json
import re
import random
import os
from datetime import date, timedelta
from urllib.parse import quote

BASE_URL = "https://www.reas.cz"

SUBDIVISION_THRESHOLD = 900
MAX_PAGES = 999

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "cs-CZ,cs;q=0.9,en;q=0.8",
}


# ── Network ───────────────────────────────────────────────────────────────────

def fetch_page(url: str, session: requests.Session, retries: int = 4) -> BeautifulSoup | None:
    for attempt in range(retries):
        try:
            resp = session.get(url, headers=HEADERS, timeout=25)
            if resp.status_code == 200:
                return BeautifulSoup(resp.text, "lxml")
            elif resp.status_code == 429:
                wait = 90 * (attempt + 1)
                print(f"    Rate limited (429). Waiting {wait}s...")
                time.sleep(wait)
            elif resp.status_code in (403, 503):
                wait = 30 * (attempt + 1)
                print(f"    HTTP {resp.status_code}. Waiting {wait}s before retry...")
                time.sleep(wait)
            else:
                print(f"    HTTP {resp.status_code} on attempt {attempt + 1}.")
                time.sleep(10)
        except requests.RequestException as exc:
            print(f"    Request error (attempt {attempt + 1}): {exc}")
            time.sleep(15 * (attempt + 1))
    return None


# ── Parsing ───────────────────────────────────────────────────────────────────

def get_total_pages(soup: BeautifulSoup) -> int | None:
    for sel in ["[class*='pagination'] a", "[class*='Pagination'] a", "nav a"]:
        nums = []
        for a in soup.select(sel):
            try:
                nums.append(int(a.get_text(strip=True)))
            except ValueError:
                pass
        if nums:
            return max(nums)
    m = re.search(r"str[aá]nk[ay]\s+\d+\s+z\s+(\d+)", soup.get_text(), re.IGNORECASE)
    return int(m.group(1)) if m else None


def extract_listings(soup: BeautifulSoup) -> list[dict]:
    listings = soup.select("a.info-section_link__3XAT0.link_link__PhQer")
    if not listings:
        listings = soup.select("a[class*='info-section_link']")

    results = []
    for listing in listings:
        title_tag   = listing.find("p", class_=lambda c: c and c.startswith("upperInfoTitle"))
        address_tag = listing.find("p", class_=lambda c: c and c.startswith("info-section_upperInfoAddress__"))
        price_div   = listing.find("div", class_=lambda c: c and c.startswith("info-section_activePrices__"))
        price_tags  = price_div.find_all("p") if price_div else []
        href = listing.get("href", "")
        results.append({
            "title":        title_tag.get_text(strip=True) if title_tag else None,
            "address":      address_tag.get_text(strip=True) if address_tag else None,
            "price":        price_tags[0].get_text(strip=True) if price_tags else None,
            "price_per_m2": price_tags[1].get_text(strip=True) if len(price_tags) > 1 else None,
            "url":          BASE_URL + href if href.startswith("/") else href,
        })
    return results


def extract_details(soup: BeautifulSoup) -> dict:
    """Parse the key-value info table on a listing detail page."""
    rows = soup.select("div.info-table_row__FzKyS")
    if not rows:
        rows = soup.select("div[class*='info-table_row']")

    details = {}
    for row in rows:
        left  = row.find("div", class_=lambda c: c and c.startswith("info-table_leftCol"))
        right = row.find("div", class_=lambda c: c and c.startswith("info-table_rightCol"))
        if left and right and left.find("p") and right.find("p"):
            key = left.find("p").get_text(strip=True).lower().replace(" ", "_")
            val = right.find("p").get_text(strip=True).replace("\xa0", " ")
            details[key] = val
    return details


# ── Persistence ───────────────────────────────────────────────────────────────

def load_checkpoint(checkpoint_file: str) -> set[tuple[str, str]]:
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, encoding="utf-8") as f:
            return {tuple(x) for x in json.load(f)}
    return set()


def save_checkpoint(completed: set[tuple[str, str]], checkpoint_file: str) -> None:
    with open(checkpoint_file, "w", encoding="utf-8") as f:
        json.dump([list(x) for x in completed], f)


def append_jsonl(records: list[dict], jsonl_file: str) -> None:
    with open(jsonl_file, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def compile_csv(jsonl_file: str, output_file: str) -> None:
    """Read JSONL and write a single CSV with all columns."""
    records = []
    with open(jsonl_file, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    all_keys: list[str] = []
    seen: set[str] = set()
    for rec in records:
        for k in rec:
            if k not in seen:
                all_keys.append(k)
                seen.add(k)

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    print(f"CSV written: {output_file} ({len(records)} rows, {len(all_keys)} columns)")


# ── Listing scraping ──────────────────────────────────────────────────────────

def make_url(start: date, end: date, page: int = 1) -> str:
    filters = json.dumps({
        "soldDateRange": [
            f"{start.isoformat()}T23:00:00.000Z",
            f"{end.isoformat()}T23:00:00.000Z",
        ],
        "linkedToTransfer": True,
        "estateType": "flat",
    }, separators=(",", ":"))
    base = f"{BASE_URL}/prodane/byty?filters={quote(filters)}"
    return f"{base}&listPage={page}" if page > 1 else base


def scrape_range(start: date, end: date, session: requests.Session) -> list[dict] | None:
    """
    Scrape all listing pages for [start, end].
    Returns None if the range needs subdividing (too many pages).
    """
    all_listings = []
    for page in range(1, MAX_PAGES + 1):
        soup = fetch_page(make_url(start, end, page), session)
        if soup is None:
            print("    Could not fetch page — aborting range.")
            break

        if page == 1:
            total = get_total_pages(soup)
            if total is not None:
                print(f"    Total pages: {total}")
                if total >= SUBDIVISION_THRESHOLD:
                    print(f"    Too wide — subdividing.")
                    return None

        listings = extract_listings(soup)
        if not listings:
            break

        all_listings.extend(listings)
        print(f"    [{start} – {end}] page {page}: +{len(listings)} listings")
        time.sleep(random.uniform(1.5, 3.0))

    return all_listings


def enrich_with_details(listings: list[dict], session: requests.Session) -> list[dict]:
    """Fetch each listing's detail page and merge the info-table fields."""
    enriched = []
    for i, listing in enumerate(listings):
        soup = fetch_page(listing["url"], session)
        if soup:
            listing.update(extract_details(soup))
            print(f"    Detail {i+1}/{len(listings)}: {listing.get('address', listing['url'])}")
        else:
            print(f"    Detail {i+1}/{len(listings)}: FAILED — keeping listing data only")
        enriched.append(listing)
        time.sleep(random.uniform(0.3, 0.5))
    return enriched


def scrape_adaptive(
    start: date,
    end: date,
    session: requests.Session,
    completed: set[tuple[str, str]],
    jsonl_file: str,
    checkpoint_file: str,
) -> int:
    key = (start.isoformat(), end.isoformat())
    if key in completed:
        print(f"  Skipping [{start} – {end}] (checkpointed)")
        return 0

    days = (end - start).days
    listings = scrape_range(start, end, session)

    if listings is None:
        if days == 0:
            listings = scrape_range(start, end, session) or []
        else:
            mid = start + timedelta(days=days // 2)
            count  = scrape_adaptive(start, mid, session, completed, jsonl_file, checkpoint_file)
            count += scrape_adaptive(mid + timedelta(days=1), end, session, completed, jsonl_file, checkpoint_file)
            return count

    if listings:
        print(f"  Fetching details for {len(listings)} listings...")
        enriched = enrich_with_details(listings, session)
        append_jsonl(enriched, jsonl_file)

    completed.add(key)
    save_checkpoint(completed, checkpoint_file)
    print(f"  [{start} – {end}] done — {len(listings)} records saved.")
    return len(listings)


# ── Entry point ───────────────────────────────────────────────────────────────

def monthly_ranges(years: list[int]) -> list[tuple[date, date]]:
    ranges = []
    for year in years:
        for month in range(1, 13):
            start = date(year, month, 1)
            end = date(year, 12, 31) if month == 12 else date(year, month + 1, 1) - timedelta(days=1)
            ranges.append((start, end))
    return ranges


def parse_years(args: list[str]) -> list[int]:
    """
    Accept any mix of individual years and ranges:
      2025            → [2025]
      2024 2025       → [2024, 2025]
      2024-2025       → [2024, 2025]
    """
    years: list[int] = []
    for arg in args:
        if "-" in arg:
            a, b = arg.split("-", 1)
            years.extend(range(int(a), int(b) + 1))
        else:
            years.append(int(arg))
    return sorted(set(years))


def main() -> None:
    import argparse, sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Scrape sold flats from reas.cz")
    parser.add_argument(
        "years", nargs="+",
        help="Years to scrape. Can be individual (2025), multiple (2024 2025), or a range (2024-2025)."
    )
    parsed = parser.parse_args()
    years = parse_years(parsed.years)

    tag = "_".join(str(y) for y in years)
    jsonl_file = f"Data/flats_{tag}.jsonl"
    output_file = f"Data/flats_{tag}.csv"
    checkpoint_file = f"Data/checkpoint_{tag}.json"

    print(f"Scraping years: {years}")
    print(f"Output: {output_file}\n")

    os.makedirs("Data", exist_ok=True)
    session = requests.Session()
    completed = load_checkpoint(checkpoint_file)

    total = 0
    for start, end in monthly_ranges(years):
        print(f"\nMonth [{start} – {end}]")
        total += scrape_adaptive(start, end, session, completed, jsonl_file, checkpoint_file)
        print(f"  Running total: {total}")

    print(f"\nCompiling CSV...")
    compile_csv(jsonl_file, output_file)


if __name__ == "__main__":
    main()
