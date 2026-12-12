"""Slide 5, "You are in a bit of a pickle": the two constraints and the larger cases.

Two schematic drawings with no data behind them. The first is the spec the
engineer is held to: no time to collect new training data, and the fine-tuned
LLM must stay. The second is a person thinking of two much larger datasets
with the same kind of problem. They are drawn with the helpers and colours of
figures.py, so they look like the strip on slide 2.

`drawings` returns the site figures (960 wide), the slide panels with the
1060 by 450 strip that holds them, and a record of the labels shown.
"""

from __future__ import annotations

import math
import textwrap

from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, SURFACE, TINT, rect, svg, text

CONSTRAINTS = (
    {"label": "No time to collect new training data", "detail": None, "icon": "clock"},
    {"label": "Must use the LLM", "detail": "fine-tuned", "icon": "llm"},
)
LARGER_CASES = (
    {"label": "All the code on GitHub that has security bugs", "glyph": "code"},
    {"label": "All the forum posts on the internet with racist or misogynistic tendencies", "glyph": "speech"},
)

SPEC_W, CASES_W, STRIP_H, GAP = 400, 640, 450, 20

STROKE = f'stroke="{MUTED}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"'


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """These drawings need no data, so they can always be drawn."""
    return True


# --- Small line-art pieces ------------------------------------------------


def _clock(cx: float, cy: float, r: float = 20) -> list[str]:
    return [
        f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{SURFACE}" {STROKE}/>',
        f'<path d="M{cx:g} {cy - r * 0.55:g}V{cy:g}L{cx + r * 0.42:g} {cy + r * 0.28:g}" fill="none" {STROKE}/>',
        f'<circle cx="{cx:g}" cy="{cy:g}" r="1.6" fill="{MUTED}"/>',
    ]


def _llm_tile(cx: float, cy: float, w: float = 60, h: float = 44, size: int = 17) -> list[str]:
    return [
        rect(cx - w / 2, cy - h / 2, w, h, fill=TINT, stroke=SERIES, rx=8, width=1.5),
        text(cx, cy + size * 0.36, "LLM", size, 650, INK, "middle"),
    ]


def _code_glyph(cx: float, cy: float, s: float = 1) -> str:
    """A bracket pair with a slash: </>."""
    w, h = 9 * s, 8 * s
    return (
        f'<path d="M{cx - 6 * s - w:g} {cy - h:g}L{cx - 6 * s - 2 * w:g} {cy:g}L{cx - 6 * s - w:g} {cy + h:g}'
        f'M{cx + 6 * s + w:g} {cy - h:g}L{cx + 6 * s + 2 * w:g} {cy:g}L{cx + 6 * s + w:g} {cy + h:g}'
        f'M{cx + 4 * s:g} {cy - h - 1 * s:g}L{cx - 4 * s:g} {cy + h + 1 * s:g}" fill="none" {STROKE}/>'
    )


def _speech_glyph(cx: float, cy: float, s: float = 1) -> str:
    """A speech bubble with a tail at the lower left and two lines of text in it."""
    w, h, r = 30 * s, 20 * s, 5 * s
    x, y = cx - w / 2, cy - h / 2 - 2 * s
    return (
        f'<path d="M{x + r:g} {y:g}H{x + w - r:g}A{r:g} {r:g} 0 0 1 {x + w:g} {y + r:g}V{y + h - r:g}'
        f'A{r:g} {r:g} 0 0 1 {x + w - r:g} {y + h:g}H{x + 12 * s:g}L{x + 5 * s:g} {y + h + 6 * s:g}V{y + h:g}H{x + r:g}'
        f'A{r:g} {r:g} 0 0 1 {x:g} {y + h - r:g}V{y + r:g}A{r:g} {r:g} 0 0 1 {x + r:g} {y:g}Z" fill="{SURFACE}" {STROKE}/>'
        f'<path d="M{x + 8 * s:g} {y + 8 * s:g}H{x + w - 8 * s:g}M{x + 8 * s:g} {y + 13 * s:g}H{x + w - 13 * s:g}" fill="none" {STROKE}/>'
    )


def _person(cx: float, top: float, s: float = 1) -> list[str]:
    """Head and shoulders, plain: a circle and a rounded bust. `top` is the top of the head."""
    r = 23 * s
    head = f'<circle cx="{cx:g}" cy="{top + r:g}" r="{r:g}" fill="{SURFACE}" {STROKE}/>'
    y0 = top + 2 * r + 8 * s  # top of the shoulders
    half, base = 56 * s, y0 + 56 * s
    bust = (
        f'<path d="M{cx - half:g} {base:g}V{y0 + 30 * s:g}C{cx - half:g} {y0 + 10 * s:g} {cx - 30 * s:g} {y0:g} {cx:g} {y0:g}'
        f'C{cx + 30 * s:g} {y0:g} {cx + half:g} {y0 + 10 * s:g} {cx + half:g} {y0 + 30 * s:g}V{base:g}" fill="{SURFACE}" {STROKE}/>'
    )
    return [head, bust]


def _bubble(cx: float, cy: float, r: float) -> str:
    return f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{TINT}" stroke="{SERIES}" stroke-width="1.5"/>'


def _cloud(cx: float, cy: float, w: float, h: float, bumps: int) -> str:
    """A thought cloud: scallops bulging outward around a rounded box (a superellipse), evenly spaced."""
    a, b, n = w / 2 - 8, h / 2 - 8, 3.2
    samples = []
    for i in range(720):
        t = 2 * math.pi * i / 720
        c, s = math.cos(t), math.sin(t)
        samples.append((cx + a * math.copysign(abs(c) ** (2 / n), c), cy + b * math.copysign(abs(s) ** (2 / n), s)))
    lengths = [0.0]
    for (x1, y1), (x2, y2) in zip(samples, samples[1:] + samples[:1]):
        lengths.append(lengths[-1] + math.hypot(x2 - x1, y2 - y1))
    total, points, j = lengths[-1], [], 0
    for k in range(bumps):
        want = total * (k + 0.5) / bumps
        while lengths[j + 1] < want:
            j += 1
        points.append(samples[j % len(samples)])
    d = f"M{points[0][0]:.1f} {points[0][1]:.1f}"
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        r = math.hypot(x2 - x1, y2 - y1) * 0.62
        d += f"A{r:.1f} {r:.1f} 0 0 1 {x2:.1f} {y2:.1f}"
    return f'<path d="{d}Z" fill="{TINT}" stroke="{SERIES}" stroke-width="1.5" stroke-linejoin="round"/>'


def _cloud_with_words(cx: float, cy: float, w: float, h: float, case: dict, chars: int, size: int, bumps: int) -> list[str]:
    lines = textwrap.wrap(case["label"], chars)
    pitch = round(size * 1.38)
    glyph_h = 34
    block = glyph_h + pitch * len(lines)
    y = cy - block / 2
    glyph = _code_glyph if case["glyph"] == "code" else _speech_glyph
    out = [_cloud(cx, cy, w, h, bumps), glyph(cx, y + 12)]
    out += [text(cx, y + glyph_h + size * 0.8 + pitch * i, line, size, 400, INK, "middle") for i, line in enumerate(lines)]
    return out


# --- Panel 1: the spec ----------------------------------------------------


def panel_spec() -> list[str]:
    out = [
        rect(8, 24, 384, 418, stroke=LINE, rx=12),
        rect(150, 10, 100, 30, fill=PANEL, stroke=LINE, rx=8, width=1.5),  # the clipboard's clip
        text(36, 92, "Spec", 28, 650, INK),
        f'<line x1="36" y1="114" x2="364" y2="114" stroke="{RULE}" stroke-width="1"/>',
    ]
    # Row 1: no time to collect new training data.
    out += _clock(66, 198, 22)
    out += [text(112, 192, "No time to collect", 19), text(112, 218, "new training data", 19)]
    out.append(f'<line x1="36" y1="280" x2="364" y2="280" stroke="{RULE}" stroke-width="1"/>')
    # Row 2: must use the LLM, fine-tuned.
    out += _llm_tile(66, 360, 60, 44, 17)
    out += [text(112, 354, "Must use the LLM", 19), text(112, 380, "fine-tuned", 16, 400, MUTED)]
    return out


# --- Panel 2: the larger cases --------------------------------------------


def panel_cases() -> list[str]:
    out = [text(20, 30, "LARGER CASES", 13, 650, MUTED, spacing=0.8)]
    out += _cloud_with_words(162, 156, 300, 196, LARGER_CASES[0], 19, 17, 16)
    out += _cloud_with_words(478, 156, 300, 196, LARGER_CASES[1], 24, 17, 16)
    for (x, y, r) in ((304, 334, 2.5), (293, 315, 4), (280, 293, 5.5), (264, 268, 7.5)):
        out.append(_bubble(x, y, r))
        out.append(_bubble(640 - x, y, r))
    out += _person(320, 338)
    return out


# --- Site figures, 960 wide -----------------------------------------------


def site_spec() -> str:
    body = [
        rect(20, 30, 920, 190, stroke=LINE, rx=12),
        rect(430, 16, 100, 28, fill=PANEL, stroke=LINE, rx=8, width=1.5),
        text(48, 92, "Spec", 26, 650, INK),
        f'<line x1="48" y1="112" x2="912" y2="112" stroke="{RULE}" stroke-width="1"/>',
        f'<line x1="480" y1="132" x2="480" y2="200" stroke="{RULE}" stroke-width="1"/>',
    ]
    body += _clock(76, 166, 20)
    body += [text(116, 160, "No time to collect", 18), text(116, 184, "new training data", 18)]
    body += _llm_tile(540, 166, 58, 42, 16)
    body += [text(588, 160, "Must use the LLM", 18), text(588, 184, "fine-tuned", 15, 400, MUTED)]
    return svg(
        960,
        240,
        "The spec",
        "The two constraints you are stuck with: there is no time to collect new training data, and you must use the LLM, fine-tuned.",
        body,
    )


def site_cases() -> str:
    body = [text(20, 30, "LARGER CASES", 12, 650, MUTED, spacing=0.8)]
    body += _cloud_with_words(250, 140, 380, 170, LARGER_CASES[0], 26, 17, 18)
    body += _cloud_with_words(710, 140, 380, 170, LARGER_CASES[1], 30, 17, 18)
    for (x, y, r) in ((463, 293, 2.5), (452, 275, 4), (439, 255, 5.5), (424, 233, 7)):
        body.append(_bubble(x, y, r))
        body.append(_bubble(960 - x, y, r))
    body += _person(480, 300, 0.9)
    return svg(
        960,
        410,
        "Larger cases",
        "A person thinking of two larger cases of the same problem: all the code on GitHub that has security bugs, "
        "and all the forum posts on the internet with racist or misogynistic tendencies.",
        body,
    )


# --- Together --------------------------------------------------------------

SPEC_DESC = "The spec: no time to collect new training data, and you must use the LLM, fine-tuned."
CASES_DESC = (
    "A person thinks of larger cases of the same problem: all the code on GitHub that has security bugs, "
    "and all the forum posts on the internet with racist or misogynistic tendencies."
)


def drawings(cfg: dict, root, model: str = "tuned") -> dict:
    spec, cases = panel_spec(), panel_cases()
    strip = [
        '<g transform="translate(0 0)">' + "".join(spec) + "</g>",
        f'<g transform="translate({SPEC_W + GAP} 0)">' + "".join(cases) + "</g>",
    ]
    slides = {
        "slide-pickle-spec.svg": svg(SPEC_W, STRIP_H, "The spec", SPEC_DESC, spec),
        "slide-pickle-larger-cases.svg": svg(CASES_W, STRIP_H, "Larger cases", CASES_DESC, cases),
        "slide-you-are-in-a-bit-of-a-pickle.svg": svg(SPEC_W + GAP + CASES_W, STRIP_H, "You are in a bit of a pickle", f"{SPEC_DESC} {CASES_DESC}", strip),
    }
    site = {"pickle-spec.svg": site_spec(), "pickle-larger-cases.svg": site_cases()}
    record = {
        "constraints": [c["label"] + (f" ({c['detail']})" if c["detail"] else "") for c in CONSTRAINTS],
        "larger_cases": [c["label"] for c in LARGER_CASES],
        "site": sorted(site),
        "slides": sorted(slides),
    }
    return {"site": site, "slides": slides, "record": record}
