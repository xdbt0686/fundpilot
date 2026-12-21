"""Single source of truth for ETF index families, region labels, and overlap priors."""

from __future__ import annotations

INDEX_FAMILY: dict[str, str] = {
    "S&P 500": "us_large",
    "S&P 500 ESG": "us_large",
    "MSCI USA": "us_large",
    "NASDAQ-100": "us_tech",
    "Nasdaq 100": "us_tech",
    "MSCI World": "global_developed",
    "MSCI World ESG": "global_developed",
    "FTSE Developed World": "global_developed",
    "FTSE Developed": "global_developed",
    "MSCI ACWI": "global_all",
    "FTSE All-World": "global_all",
    "MSCI ACWI ESG": "global_all",
    "MSCI Emerging Markets IMI": "em_only",
    "MSCI Emerging Markets": "em_only",
    "FTSE Emerging": "em_only",
    "MSCI EM": "em_only",
    "MSCI Europe": "europe",
    "STOXX Europe 600": "europe",
    "MSCI Japan": "single_country",
    "Nikkei 225": "single_country",
    "MSCI China": "single_country",
}

FAMILY_LABELS_ZH: dict[str, str] = {
    "us_large": "美国大盘",
    "us_tech": "美国科技（纳指100）",
    "global_developed": "全球发达市场",
    "global_all": "全球全市场（含新兴）",
    "em_only": "纯新兴市场",
    "europe": "欧洲",
    "single_country": "单一国家",
    "unknown": "未知地域",
}

FAMILY_LABELS_EN: dict[str, str] = {
    "us_large": "US Large-Cap",
    "us_tech": "US Tech (NASDAQ-100)",
    "global_developed": "Global Developed",
    "global_all": "Global All-World",
    "em_only": "Emerging Markets",
    "europe": "Europe",
    "single_country": "Single Country",
    "unknown": "Unknown Region",
}

# Symmetric theoretical holdings overlap between index families
FAMILY_OVERLAP: dict[tuple[str, str], float] = {
    ("us_large", "us_large"): 0.97,
    ("us_large", "us_tech"): 0.50,
    ("us_large", "global_developed"): 0.65,
    ("us_large", "global_all"): 0.58,
    ("us_large", "em_only"): 0.00,
    ("us_large", "europe"): 0.00,
    ("us_large", "single_country"): 0.02,
    ("us_tech", "us_tech"): 0.97,
    ("us_tech", "global_developed"): 0.35,
    ("us_tech", "global_all"): 0.30,
    ("us_tech", "em_only"): 0.00,
    ("us_tech", "europe"): 0.00,
    ("us_tech", "single_country"): 0.00,
    ("global_developed", "global_developed"): 0.97,
    ("global_developed", "global_all"): 0.83,
    ("global_developed", "em_only"): 0.00,
    ("global_developed", "europe"): 0.22,
    ("global_developed", "single_country"): 0.05,
    ("global_all", "global_all"): 0.97,
    ("global_all", "em_only"): 0.15,
    ("global_all", "europe"): 0.18,
    ("global_all", "single_country"): 0.04,
    ("em_only", "em_only"): 0.80,
    ("em_only", "europe"): 0.00,
    ("em_only", "single_country"): 0.10,
    ("europe", "europe"): 0.90,
    ("europe", "single_country"): 0.05,
    ("single_country", "single_country"): 0.15,
}


def get_index_family(index_name: str) -> str | None:
    """Map an index name to its canonical family key via exact or substring match."""
    if not index_name:
        return None
    normalized = index_name.strip()
    if normalized in INDEX_FAMILY:
        return INDEX_FAMILY[normalized]
    lower = normalized.lower()
    for key, family in INDEX_FAMILY.items():
        if key.lower() in lower:
            return family
    return None


def get_family_label(family: str | None, lang: str = "zh") -> str:
    table = FAMILY_LABELS_EN if lang == "en" else FAMILY_LABELS_ZH
    return table.get(family or "unknown", table["unknown"])


def lookup_family_overlap(
    family_a: str | None,
    family_b: str | None,
) -> float | None:
    """Look up the symmetric theoretical overlap ratio between two index families."""
    if not family_a or not family_b:
        return None
    if (family_a, family_b) in FAMILY_OVERLAP:
        return FAMILY_OVERLAP[(family_a, family_b)]
    return FAMILY_OVERLAP.get((family_b, family_a))
