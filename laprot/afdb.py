"""Fetch AlphaFold DB structures.

AFDB bumps its release version (v4 -> v6 ...) and 403s older ones, so download
URLs are resolved through the prediction API rather than hardcoded. A sizeable
minority of accessions in La-Proteina's ID list 404 because the UniProt entry
has since been retired; failures are reported rather than silently dropped.
"""
from __future__ import annotations

import json
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API = "https://alphafold.ebi.ac.uk/api/prediction/{acc}"
META_KEYS = ("uniprotAccession", "uniprotId", "gene", "organismScientificName",
             "globalMetricValue", "sequence", "latestVersion")


def make_session(pool: int = 16) -> requests.Session:
    """Session that backs off on throttling and transient server errors."""
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1.0,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=pool,
                                    pool_maxsize=pool))
    return s


def fetch(acc: str, out_dir: Path, session: requests.Session | None = None):
    """Download one AFDB prediction.

    Returns (pdb_path, metadata) on success, or (None, reason) on failure.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path, meta_path = out_dir / f"{acc}.pdb", out_dir / f"{acc}.json"
    if path.exists() and path.stat().st_size and meta_path.exists():
        return path, json.loads(meta_path.read_text())

    s = session or make_session()
    try:
        r = s.get(API.format(acc=acc), timeout=60)
    except requests.RequestException as e:
        return None, f"api-error:{type(e).__name__}"
    if r.status_code == 404:
        return None, "retired-accession"
    if r.status_code != 200:
        return None, f"api-http-{r.status_code}"
    try:
        entry = r.json()[0]
    except (ValueError, IndexError):
        return None, "api-empty"

    try:
        pdb = s.get(entry["pdbUrl"], timeout=120)
    except requests.RequestException as e:
        return None, f"pdb-error:{type(e).__name__}"
    if pdb.status_code != 200:
        return None, f"pdb-http-{pdb.status_code}"

    meta = {k: entry.get(k) for k in META_KEYS}
    meta["n_res"] = len(entry.get("sequence", ""))
    path.write_bytes(pdb.content)
    meta_path.write_text(json.dumps(meta))
    return path, meta
