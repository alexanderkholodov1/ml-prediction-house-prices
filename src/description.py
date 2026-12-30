"""
Processing of the listing description.

The description is the advertiser's free text, written in Spanish; the model only takes numbers. This module turns it into
columns. The patterns are in Spanish because that is the language they have to read:

- Layer 1, cleaning: `normalize_text` (lowercase, no accents or HTML entities) and `remove_price` (money figures are
  replaced with a mark: if the price stayed in the text, the model would read it and the error would look falsely low).
- Layer 2, structured data: `extract` gets areas (built, land, garden), parking spaces, floors, age and HOA fee with
  rules, and `keywords` flags amenities, finishes and condition (0/1).

No rule uses the price. A number is taken as an area only if it has a unit (m², metros…) and an attached label
(construcción, terreno…); a number without a label (200 m from the park) is ignored.

Usage: `from description import process; columns = process(text)` (a dict); with pandas,
`pd.DataFrame([process(t) for t in series])`.
"""

import html
import re
import unicodedata

PRICE_MARK = "<price>"

# ---------------------------------------------------------------- layer 1


def normalize_text(text) -> str:
    """Lowercase, no accents, no HTML entities, m² written as m2 and single spaces. NaN or None -> ''."""
    if text is None or text != text:          # None or NaN
        return ""
    s = html.unescape(str(text)).replace("²", "2").replace("³", "3")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s).strip()


_NUM = r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?"
_MONEY = re.compile(
    rf"(?:us\s?)?\$\s*(?:{_NUM})(?:\s*(?:k|mil)\b)?"                       # $350.000, us$ 350k
    rf"|\busd\s*(?:{_NUM})(?:\s*(?:k|mil)\b)?"                                # usd 590.000
    rf"|(?:{_NUM})\s*(?:k\s*)?(?:usd|dolares|dls)\b"                       # 350000 usd, 350k dolares
    rf"|\b(?:precio|valor|venta en|negociable en|cuesta|vendo en)\b[^.\d]{{0,25}}(?:{_NUM})(?:\s*(?:k|mil)\b)?",
)


def remove_price(normalized_text: str) -> str:
    """Replaces every mention of money with <price>. The HOA fee is extracted earlier, by `extract`."""
    return _MONEY.sub(f" {PRICE_MARK} ", normalized_text)


# Money figures that are not the sale price: what comes right before (or right after) gives them away.
_NOT_PRICE_BEFORE = re.compile(
    r"\b(?:hipoteca|desde|alicuota|reserva|reservas|entrada|cuota|cuotas|credito|financ\w*|arriendo|renta|abono"
    r"|separa\w*|avaluo|avaluada|biess|deuda|saldo|mensual\w*|comision|impuesto|predio|ahorr\w*|bono)\b[^$\d]{0,40}$")
_NOT_PRICE_AFTER = re.compile(r"^[^.\d]{0,20}\b(?:mensual\w*|al mes|de alicuota|de entrada|de reserva)\b")


def prices(t: str) -> list:
    """Clear sale prices in a normalized text (>= 15 000 USD), without mortgages, "from" prices, fees, deposits,
    instalments or appraisals. Sorted list of distinct values."""
    seen = []
    for m in _MONEY.finditer(t):
        n = re.search(_NUM, m.group(0))
        if not n:
            continue
        # What comes before the number includes the start of the mention itself ("precio desde 220.000").
        before = (t[max(0, m.start() - 45):m.start()] + m.group(0)[:n.start()]).replace("$", " ")
        after = t[m.end():m.end() + 25]
        if _NOT_PRICE_BEFORE.search(before) or _NOT_PRICE_AFTER.search(after):
            continue
        v = to_number(n.group(0)) * (1000 if re.search(r"\d\s*(?:k|mil)\b", m.group(0)) else 1)
        if 15_000 <= v <= 20_000_000:
            seen.append(v)
    return sorted(set(seen))


def single_price(text) -> float:
    """The sale price in the text if there is only one (or several within ±1 %, the same figure written twice); else NaN."""
    p = prices(normalize_text(text))
    return p[0] if p and p[-1] <= p[0] * 1.01 else float("nan")


def to_number(s: str) -> float:
    """'1.200' -> 1200, '1,200' -> 1200, '120,5' -> 120.5, '120.50' -> 120.5, '1.200,50' -> 1200.5."""
    s = s.strip()
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+([.,]\d{1,2})?", s):     # thousands separator (and maybe decimals)
        parts = re.split(r"[.,]", s)
        if len(parts[-1]) <= 2 and len(parts) > 2:
            return float("".join(parts[:-1]) + "." + parts[-1])
        return float("".join(parts))
    return float(s.replace(",", "."))


# ---------------------------------------------------------------- layer 2: areas

_UNIT = r"(?:m2s?|mts2|mt2|mts|metros cuadrados|metros|m)\b"
_AREA = re.compile(rf"({_NUM})\s*{_UNIT}")
# Labels. "garden" and "exterior" are kept apart: they are not built area.
LABELS = {
    "built": r"construccion|construc|construid[oa]s?|cubiert[oa]s?|intern[oa]s?|interior|habitables?|utile?s?"
                  r"|vivienda",
    "land": r"terrenos?|lotes?|solar",
    "garden": r"jardin(?:es)?|patios?|areas? verdes?",
    "exterior": r"terrazas?|balcon(?:es)?|porche|exterior|construccion abierta|abiert[oa]s?|descubiert[oa]s?|parqueos?",
    "total": r"total|vendible",
}
_LABEL_RX = {k: re.compile(rf"\b(?:{v})\b") for k, v in LABELS.items()}
LIMITS = {"built": (20, 3000), "land": (40, 100_000), "garden": (5, 50_000)}
_PREFIX = re.compile(r"\s*(?:(?:de|del|el|la|en|area|superficie)\s+)*")


def _leading_label(s: str):
    """(label, end) if the text starts with a label (the longest wins: 'construccion abierta' is exterior)."""
    best = (None, 0)
    for name, rx in _LABEL_RX.items():
        m = rx.match(s)
        if m and m.end() > best[1]:
            best = (name, m.end())
    return best


def _last_label(s: str):
    """The label closest to the end of the text (for 'area de construccion: 360 m2')."""
    best, pos = None, None
    for name, rx in _LABEL_RX.items():
        for m in rx.finditer(s):
            p = (len(s) - m.end(), -(m.end() - m.start()))          # closest to the end; on a tie, the longest
            if pos is None or p < pos:
                best, pos = name, p
    return best


def _label_after(t: str, unit_end: int, look_ahead: bool = True):
    """Label attached after the number ('360 m2 de construccion', '153 m2 cubiertos'), or None.

    The word is left to the next number if it is followed by ':' ('area de construccion: 249 m2') or if another area
    without its own label comes next ('terreno 800 m2 construccion 300 m2')."""
    rest = t[unit_end:unit_end + 60]
    p = _PREFIX.match(rest).end()
    name, end = _leading_label(rest[p:])
    if name is None:
        return None
    tail = rest[p + end:]
    if re.match(r"[a-z ]{0,25}?\s*[:=]", tail):               # 'area de construccion cubierta: 249 m2' 
        return None
    nxt = re.match(rf"[a-z .,]{{0,15}}?\s*({_NUM})\s*{_UNIT}", tail)
    if nxt and look_ahead and _label_after(t, unit_end + p + end + nxt.end(), False) is None:
        return None
    return name


def areas(t: str) -> dict:
    """Areas mentioned: {'built': m2, 'land': m2, 'garden': m2} (NaN if there are none).

    For each number with a unit, the label is the one attached after it ("360 m2 de construccion"); if there is none,
    the closest one before it with no other number in between ("area de construccion: 360 m2"). A number without a label
    is ignored (200 m from the park), and so are project ranges ("desde 80 m2 hasta 120 m2") and values outside LIMITS.
    With several mentions of the same kind the largest is taken (the total is usually the sum of the parts)."""
    found = {k: [] for k in LIMITS}
    for m in _AREA.finditer(t):
        before = t[max(0, m.start() - 45):m.start()]
        if re.search(r"\b(?:desde|hasta)\s*$", before) or re.match(r"\s*(?:a|hasta)\s+\d", t[m.end():m.end() + 15]):
            continue                                                   # range of a project
        label = _label_after(t, m.end()) or _last_label(re.split(r"\d", before)[-1])
        if label in LIMITS:
            value = to_number(m.group(1))
            lo, hi = LIMITS[label]
            if lo <= value <= hi:
                found[label].append(value)
    return {k: (max(v) if v else float("nan")) for k, v in found.items()}


# ---------------------------------------------------------------- layer 2: other fields

_NUMBER_WORDS = {"un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6}
_COUNT = rf"(\d{{1,2}}|{'|'.join(_NUMBER_WORDS)})"


def _to_int(s: str) -> int:
    return _NUMBER_WORDS.get(s) or int(s)


def other_fields(t: str) -> dict:
    """Parking spaces, floors, age, condition and HOA fee (NaN if the text does not say)."""
    nan = float("nan")
    r = {"parking": nan, "floors": nan, "years": nan, "hoa_fee": nan}
    p = [_to_int(m.group(1)) for m in re.finditer(
        rf"\b{_COUNT}\s+(?:parqueaderos?|estacionamientos?|garajes?|parqueos?|puestos de parqueo)\b", t)]
    p += [int(m.group(1)) for m in re.finditer(r"\b(?:parqueaderos?|estacionamientos?)\s*:\s*(\d{1,2})\b", t)]
    if p:
        r["parking"] = max(x for x in p if x <= 10) if any(x <= 10 for x in p) else nan
    pl = [_to_int(m.group(1)) for m in re.finditer(rf"\b{_COUNT}\s+(?:plantas|niveles|pisos)\b", t)
          if not re.search(r"\b(?:edificio|torre|bloque)s?\b[a-z ]{0,18}$", t[max(0, m.start() - 30):m.start()])]
    if pl and max(pl) <= 5:
        r["floors"] = max(pl)
    if re.search(r"\b(?:a|para|por) estrenar\b|\bobra nueva\b|\bnueva construccion\b", t):
        r["years"] = 0
    a = (re.search(r"\b(\d{1,2})\s+anos\s+(?:de\s+)?(?:construida|construccion|antiguedad|de uso)\b", t)
         or re.search(r"\bantiguedad\s*(?:de\s*)?[:=]?\s*(\d{1,2})\s*anos\b", t))
    if a:
        r["years"] = int(a.group(1))
    y = re.search(r"\bconstruida en (?:el )?(?:ano )?((?:19|20)\d\d)\b", t)
    if y:
        r["years"] = max(0, 2026 - int(y.group(1)))
    for al in re.finditer(rf"\balicuota\b[^\d]{{0,30}}({_NUM})", t):   # the first mention with a valid value
        v = to_number(al.group(1))
        if 10 <= v <= 2000:
            r["hoa_fee"] = v
            break
    return r


# 0/1 keywords: amenities, finishes and condition. Each with its synonyms.
KEYWORDS = {
    "pool": r"piscina",
    "garden": r"jardin",
    "bbq": r"bbq|parrilla|asadero|barbacoa",
    "view": r"vista (?:panoramica|espectacular|privilegiada|a los|al|hacia|unica|increible|hermosa)|vistas",
    "gated": r"conjunto|urbanizacion|condominio",
    "security": r"guardiania|seguridad (?:24|privada)|vigilancia|garita",
    "gym": r"gimnasio|gym",
    "terrace": r"terraza",
    "study": r"estudio|oficina en casa",
    "fireplace": r"chimenea",
    "spa": r"jacuzzi|sauna|turco|hidromasaje",
    "service_room": r"cuarto de servicio|cuarto de empleada|habitacion de servicio|dormitorio de servicio",
    "stone_finish": r"porcelanato|marmol|granito|cuarzo",
    "wood_floor": r"piso(?:s)? de madera|madera solida|duela|teca|chanul",
    "luxury": r"lujo|alta gama|exclusiv|primera calidad|acabados de primera",
    "brand_new": r"(?:a|para|por) estrenar|obra nueva",
    "renovated": r"remodelad[ao]|renovad[ao]",
    "needs_renovation": r"para remodelar|necesita (?:arreglos|remodel)|para restaurar",
}
_KEYWORD_RX = {k: re.compile(rf"\b(?:{v})") for k, v in KEYWORDS.items()}


def keywords(t: str) -> dict:
    return {f"desc_{k}": int(bool(rx.search(t))) for k, rx in _KEYWORD_RX.items()}


def process(text) -> dict:
    """All the columns of a raw description. Numeric columns are NaN if the text does not say them."""
    t = normalize_text(text)
    a = areas(t)
    row = {"desc_length": len(t),
           "desc_area_built": a["built"], "desc_area_land": a["land"],
           "desc_area_garden": a["garden"]}
    row.update({f"desc_{k}": v for k, v in other_fields(t).items()})
    row.update(keywords(t))
    row["clean_description"] = remove_price(t)
    return row
