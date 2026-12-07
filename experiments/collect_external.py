"""Collect the external evaluation set for experiment 05.

Benign: top sites from the Tranco list, plus internal links found on each
homepage, so benign URLs have realistic paths, subdomains and schemes.
Phishing: the current OpenPhish community feed (collected after PhiUSIIL).
Phishing URLs are only listed, never visited.

    python collect_external.py --sites 1500 --links-per-site 5

Writes data/external/benign.csv and data/external/phishing.csv (gitignored).
Record the collection date in the paper: both lists change daily.
"""
import argparse
import csv
import io
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import requests

from common import ROOT

OUT = ROOT / "data" / "external"
TRANCO = "https://tranco-list.eu/top-1m.csv.zip"
# Backup top-sites list if Tranco is slow or down (Cisco Umbrella top 1M hostnames)
UMBRELLA = "https://s3-us-west-1.amazonaws.com/umbrella-static/top-1m.csv.zip"
OPENPHISH = "https://openphish.com/feed.txt"
UA = {"User-Agent": "Mozilla/5.0 (research crawler; Robustness-or-Artifact)"}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.hrefs.append(v)


def internal_links(base_url, html, k, rng):
    """Up to k distinct links on the same site (same host or a subdomain)."""
    parser = Links()
    parser.feed(html)
    site = (urlsplit(base_url).hostname or "").removeprefix("www.")
    found = set()
    for href in parser.hrefs:
        u = urljoin(base_url, href.strip())
        p = urlsplit(u)
        host = p.hostname or ""
        if p.scheme in ("http", "https") and (host == site or host.endswith("." + site)):
            found.add(u.split("#")[0])
    found.discard(base_url)
    found = sorted(found)
    return rng.sample(found, min(k, len(found)))


def crawl(domain, k, seed):
    rng = random.Random(f"{seed}-{domain}")
    for url in (f"https://{domain}/", f"https://www.{domain}/"):
        try:
            r = requests.get(url, headers=UA, timeout=8, allow_redirects=True)
            if r.ok and "html" in r.headers.get("content-type", ""):
                return [r.url] + internal_links(r.url, r.text[:2_000_000], k, rng)
        except requests.RequestException:
            continue
    return []


def download(url, tries=3):
    """Download with a long read timeout and retries (the Tranco server can be slow)."""
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, headers=UA, timeout=(15, 300))
            r.raise_for_status()
            return r.content
        except requests.RequestException as exc:
            print(f"  attempt {attempt}/{tries} failed: {exc.__class__.__name__}")
            time.sleep(5 * attempt)
    return None


def top_sites(n, local_file=None):
    """First n domains of a top-sites list: a local file, Tranco, or Umbrella."""
    if local_file:
        data, source = open(local_file, "rb").read(), f"local file {local_file}"
    else:
        data, source = download(TRANCO), "Tranco"
        if data is None:
            print("Tranco unavailable, using the Cisco Umbrella list instead...")
            data, source = download(UMBRELLA), "Cisco Umbrella"
        if data is None:
            raise SystemExit("Could not download a top-sites list. Download top-1m.csv.zip from "
                             "https://tranco-list.eu in your browser and pass --tranco-file <path>.")
    if data[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(data))
        text = io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8")
    else:
        text = io.StringIO(data.decode("utf-8"))
    rows = csv.reader(text)
    return [row[1].strip() for row, _ in zip(rows, range(n))], source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", type=int, default=1500, help="Tranco domains to visit")
    ap.add_argument("--links-per-site", type=int, default=5)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tranco-file", help="use a downloaded top-1m.csv(.zip) instead of downloading")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print("Downloading top-sites list...")
    domains, source = top_sites(args.sites, args.tranco_file)
    print(f"  {len(domains)} domains from {source}")

    print(f"Crawling {len(domains)} homepages for internal links...")
    benign = []
    with ThreadPoolExecutor(args.workers) as ex:
        for urls in ex.map(lambda d: crawl(d, args.links_per_site, args.seed), domains):
            benign.extend(urls)
    benign = sorted(set(benign))

    print("Downloading OpenPhish feed...")
    feed_bytes = download(OPENPHISH)
    if feed_bytes is None:
        raise SystemExit("Could not download the OpenPhish feed; try again later.")
    feed = feed_bytes.decode("utf-8", "replace").splitlines()
    phishing = sorted({u.strip() for u in feed if u.strip().startswith("http")})

    for name, urls in (("benign.csv", benign), ("phishing.csv", phishing)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["URL"])
            w.writerows([u] for u in urls)
    (OUT / "COLLECTED.txt").write_text(
        f"Collected {time.strftime('%Y-%m-%d %H:%M %Z')}\n"
        f"{source} top {args.sites}, {args.links_per_site} links/site -> {len(benign)} benign URLs\n"
        f"OpenPhish community feed -> {len(phishing)} phishing URLs\n", encoding="utf-8")
    print(f"Benign: {len(benign)}  Phishing: {len(phishing)}  -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
