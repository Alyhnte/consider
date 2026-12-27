#!/usr/bin/env python3
"""
Cinematic Metaphorical Short Film Generator for `consider`.

Produces a 36-second, 5-environment, English-only widescreen film telling the story
of `consider` through real-world metaphors, soft cross-dissolve transitions,
volumetric lighting, and an original multi-movement synthesized score:

  World 1 — The Concert Hall      (Effortless Recall vs. Mastery Through Repetition)
  World 2 — The Lantern Lake      (Neighbor-Enriched Consolidation into Intuition)
  World 3 — Rainy Dusk Crosswalk  (Full-Duplex Presence & Orthogonal Reflex)
  World 4 — Alpine Ridge & Vault  (Unshakeable North Star & Single-Use Consent)
  World 5 — Dawn Horizon          (CONSIDER — A Living Cognitive Architecture)

Outputs:
  - assets/consider-showcase.mp4  (1280x720 @ 30fps, H.264 + AAC score)
  - assets/consider-preview.gif   (640x360 @ 10fps, lightweight README preview)
  - assets/consider-poster.png    (1280x720 hero poster frame)
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Film Specification
# ---------------------------------------------------------------------------
WIDTH = 1280
HEIGHT = 720
FPS = 30
DURATION_SEC = 36.0
TOTAL_FRAMES = int(DURATION_SEC * FPS)  # 1080 frames
LETTERBOX_H = 62  # Cinematic 2.15:1 framing inside 16:9

# ---------------------------------------------------------------------------
# Typography (Clean Editorial Light & Semilight)
# ---------------------------------------------------------------------------
FONT_DIR = Path(r"C:\Windows\Fonts")


def load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for candidate in (FONT_DIR / name, FONT_DIR / "segoeuil.ttf", FONT_DIR / "segoeui.ttf"):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


FONTS = {
    "title": load_font("segoeuil.ttf", 72),
    "subtitle_lg": load_font("segoeuil.ttf", 28),
    "caption": load_font("segoeuisl.ttf", 24),
    "whisper": load_font("segoeuisl.ttf", 14),
    "footer": load_font("segoeui.ttf", 16),
}


# ---------------------------------------------------------------------------
# Easing & Color Utilities
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp01((x - edge0) / max(edge1 - edge0, 1e-6))
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(x: float) -> float:
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 3


def ease_in_out_sine(x: float) -> float:
    x = clamp01(x)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp01(t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def rgba(c: tuple[int, int, int], a: float) -> tuple[int, int, int, int]:
    return (c[0], c[1], c[2], int(clamp01(a) * 255))


# ---------------------------------------------------------------------------
# Precomputed Volumetric Atmosphere Backdrops (NumPy)
# ---------------------------------------------------------------------------
YY, XX = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
XN = XX / WIDTH
YN = YY / HEIGHT


def make_vertical_gradient(
    top: tuple[int, int, int],
    mid: tuple[int, int, int],
    bot: tuple[int, int, int],
    mid_y: float = 0.55,
) -> np.ndarray:
    arr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    upper = np.clip(YN / mid_y, 0.0, 1.0)
    lower = np.clip((YN - mid_y) / (1.0 - mid_y), 0.0, 1.0)
    mask = YN <= mid_y
    for ch in range(3):
        c_up = top[ch] + (mid[ch] - top[ch]) * upper
        c_lo = mid[ch] + (bot[ch] - mid[ch]) * lower
        arr[:, :, ch] = np.where(mask, c_up, c_lo)
    return arr


def add_radial_light(
    arr: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: tuple[int, int, int],
    strength: float,
    power: float = 1.8,
) -> None:
    d = np.sqrt(((XN - cx) / rx) ** 2 + ((YN - cy) / ry) ** 2)
    g = np.clip(1.0 - d, 0.0, 1.0) ** power * strength
    for ch in range(3):
        arr[:, :, ch] += g * color[ch]


def add_spotlight_cone(
    arr: np.ndarray,
    src_x: float,
    src_y: float,
    dir_x: float,
    width_factor: float,
    color: tuple[int, int, int],
    strength: float,
) -> None:
    dy = np.maximum(YN - src_y, 0.001)
    dx = XN - (src_x + dir_x * dy)
    spread = 0.03 + width_factor * dy
    cone = np.exp(-0.5 * (dx / spread) ** 2) * np.clip(1.0 - dy * 0.85, 0.0, 1.0) * (YN > src_y)
    for ch in range(3):
        arr[:, :, ch] += cone * strength * color[ch]


def finalize_backdrop(arr: np.ndarray) -> Image.Image:
    # Subtle cinematic edge vignette
    vx = (XN - 0.5) * 1.45
    vy = (YN - 0.5) * 1.45
    vig = np.clip(1.0 - 0.34 * (vx * vx + vy * vy), 0.45, 1.0)
    arr = arr * vig[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")


def build_backdrops() -> dict[str, Image.Image]:
    # World 1: Midnight Concert Hall (deep warm navy + overhead golden stage shafts)
    w1 = make_vertical_gradient((8, 10, 20), (16, 18, 32), (26, 20, 24), mid_y=0.58)
    add_spotlight_cone(w1, 0.36, 0.02, 0.08, 0.24, (245, 198, 122), 0.22)
    add_spotlight_cone(w1, 0.68, 0.02, -0.06, 0.22, (165, 195, 245), 0.16)
    add_radial_light(w1, 0.50, 0.62, 0.52, 0.34, (220, 165, 92), 0.14, 2.0)

    # World 2: Misty Twilight Lantern Lake (velvet teal sky + dark mirror horizon)
    w2 = make_vertical_gradient((7, 17, 28), (15, 42, 54), (6, 16, 24), mid_y=0.60)
    add_radial_light(w2, 0.50, 0.58, 0.68, 0.24, (84, 178, 170), 0.18, 1.7)
    add_radial_light(w2, 0.34, 0.42, 0.38, 0.28, (238, 168, 118), 0.10, 2.2)

    # World 3: Rainy Dusk Cafe Window (slate indigo + warm cafe amber glow)
    w3 = make_vertical_gradient((10, 13, 24), (22, 24, 38), (16, 14, 24), mid_y=0.52)
    add_radial_light(w3, 0.26, 0.46, 0.36, 0.38, (240, 162, 92), 0.17, 1.8)
    add_radial_light(w3, 0.78, 0.44, 0.32, 0.36, (94, 174, 232), 0.13, 2.0)

    # World 4: Starlit Alpine Ridge (crisp slate-midnight + frosted aurora veil)
    w4 = make_vertical_gradient((6, 11, 22), (14, 26, 44), (10, 16, 28), mid_y=0.55)
    # Soft diagonal aurora curtain
    aurora = np.exp(-0.5 * ((YN - (0.30 + 0.08 * np.sin(XN * 4.2))) / 0.12) ** 2)
    for ch, col in enumerate((88, 198, 185)):
        w4[:, :, ch] += aurora * 0.13 * col
    add_radial_light(w4, 0.31, 0.48, 0.28, 0.36, (215, 182, 118), 0.11, 2.2)
    add_radial_light(w4, 0.72, 0.48, 0.28, 0.36, (104, 214, 172), 0.10, 2.2)

    # World 5: Dawn Horizon over Calm Ocean (deep indigo sky -> warm gold horizon -> mirrored sea)
    w5 = make_vertical_gradient((8, 14, 28), (34, 44, 68), (9, 15, 26), mid_y=0.56)
    add_radial_light(w5, 0.50, 0.55, 0.58, 0.24, (248, 196, 132), 0.26, 1.9)
    add_radial_light(w5, 0.50, 0.53, 0.26, 0.16, (148, 218, 245), 0.18, 2.0)

    return {
        "w1": finalize_backdrop(w1),
        "w2": finalize_backdrop(w2),
        "w3": finalize_backdrop(w3),
        "w4": finalize_backdrop(w4),
        "w5": finalize_backdrop(w5),
    }


BACKDROPS = build_backdrops()

# Deterministic random pool for dust motes, stars, rain, lanterns
RNG = np.random.default_rng(2026)
DUST_MOTES = [(RNG.uniform(60, WIDTH - 60), RNG.uniform(80, HEIGHT - 80), RNG.uniform(1.5, 4.0), RNG.uniform(0.4, 1.4), RNG.uniform(0, 6.28)) for _ in range(42)]
STARS = [(RNG.uniform(40, WIDTH - 40), RNG.uniform(70, HEIGHT * 0.65), RNG.uniform(1.0, 2.4), RNG.uniform(0, 6.28)) for _ in range(70)]
RAIN_DROPS = [(RNG.uniform(-100, WIDTH + 100), RNG.uniform(0, HEIGHT), RNG.uniform(28, 62), RNG.uniform(320, 560)) for _ in range(85)]
BOKEH_LIGHTS = [
    (160, 240, 44, (246, 176, 98)),
    (290, 190, 28, (252, 210, 148)),
    (1020, 210, 38, (116, 192, 246)),
    (1140, 270, 50, (242, 160, 96)),
    (460, 175, 22, (246, 196, 132)),
    (830, 180, 32, (140, 206, 242)),
]


# ---------------------------------------------------------------------------
# Cinema Compositing & Typography Helpers
# ---------------------------------------------------------------------------
def apply_bloom(base: Image.Image, glow_layer: Image.Image, radius: float = 16.0) -> Image.Image:
    small = glow_layer.resize((WIDTH // 2, HEIGHT // 2), Image.Resampling.BILINEAR)
    blurred = small.filter(ImageFilter.GaussianBlur(radius=radius * 0.5))
    up = blurred.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    return Image.alpha_composite(base, up)


def draw_centered(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    shadow: bool = True,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = cx - tw / 2.0
    y = cy - th / 2.0 - bbox[1]
    if shadow and fill[3] > 20:
        draw.text((x, y + 2), text, font=font, fill=(0, 0, 0, int(fill[3] * 0.65)))
    draw.text((x, y), text, font=font, fill=fill)


def draw_tracked_centered(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    tracking: float = 10.0,
) -> None:
    widths = []
    heights = []
    for ch in text:
        bb = draw.textbbox((0, 0), ch, font=font)
        widths.append(bb[2] - bb[0])
        heights.append(bb[3] - bb[1])
    total_w = sum(widths) + tracking * max(0, len(text) - 1)
    max_h = max(heights) if heights else 0
    x = cx - total_w / 2.0
    for ch, w in zip(text, widths):
        bb = draw.textbbox((0, 0), ch, font=font)
        y = cy - max_h / 2.0 - bb[1]
        if fill[3] > 20:
            draw.text((x, y + 2), ch, font=font, fill=(0, 0, 0, int(fill[3] * 0.55)))
        draw.text((x, y), ch, font=font, fill=fill)
        x += w + tracking


def draw_chapter_and_caption(
    img: Image.Image,
    chapter_label: str,
    line_a: str,
    line_b: str,
    local_t: float,
    switch_t: float,
    dur: float,
) -> Image.Image:
    draw = ImageDraw.Draw(img)
    # Soft chapter whisper top-left inside cinema frame
    ch_a = smoothstep(0.3, 1.1, local_t) * (1.0 - smoothstep(dur - 1.1, dur - 0.2, local_t))
    draw.text((64, LETTERBOX_H + 22), chapter_label, font=FONTS["whisper"], fill=rgba((214, 224, 240), ch_a * 0.65))

    # Poetic two-beat subtitle at bottom above letterbox bar
    sub_y = HEIGHT - LETTERBOX_H - 46
    a1 = smoothstep(0.45, 1.25, local_t) * (1.0 - smoothstep(switch_t - 0.55, switch_t, local_t))
    a2 = smoothstep(switch_t, switch_t + 0.75, local_t) * (1.0 - smoothstep(dur - 1.0, dur - 0.2, local_t))

    if a1 > 0.01:
        draw_centered(draw, WIDTH * 0.5, sub_y, line_a, FONTS["caption"], rgba((246, 248, 252), a1 * 0.94))
    if a2 > 0.01:
        draw_centered(draw, WIDTH * 0.5, sub_y, line_b, FONTS["caption"], rgba((246, 248, 252), a2 * 0.94))
    return img


def apply_cinema_letterbox(img: Image.Image) -> Image.Image:
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, WIDTH, LETTERBOX_H), fill=(4, 6, 10, 255))
    draw.rectangle((0, HEIGHT - LETTERBOX_H, WIDTH, HEIGHT), fill=(4, 6, 10, 255))
    # Hairline cinema framing edge
    draw.line((0, LETTERBOX_H, WIDTH, LETTERBOX_H), fill=(255, 255, 255, 18), width=1)
    draw.line((0, HEIGHT - LETTERBOX_H, WIDTH, HEIGHT - LETTERBOX_H), fill=(255, 255, 255, 18), width=1)
    return img


# ---------------------------------------------------------------------------
# World 1 (0.0s - 8.0s): THE CONCERT HALL — Effortless Chord vs. Mastery
# ---------------------------------------------------------------------------
def render_world_1(local_t: float, dur: float) -> Image.Image:
    canvas = BACKDROPS["w1"].copy()
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    draw = ImageDraw.Draw(canvas)

    # Golden stage dust motes drifting gently upward
    for x0, y0, r, spd, ph in DUST_MOTES:
        mx = x0 + math.sin(local_t * 0.5 + ph) * 18.0
        my = ((y0 - local_t * 14.0 * spd) % (HEIGHT - 160)) + 80
        a = 0.22 + 0.22 * math.sin(local_t * 1.8 + ph)
        gdraw.ellipse((mx - r * 2, my - r * 2, mx + r * 2, my + r * 2), fill=rgba((248, 206, 132), a * 0.55))
        draw.ellipse((mx - r * 0.7, my - r * 0.7, mx + r * 0.7, my + r * 0.7), fill=rgba((255, 236, 198), a))

    # Minimalist sculptural piano keys along lower mid-frame (y = 430..535)
    num_keys = 14
    key_w = 56
    key_gap = 6
    total_kw = num_keys * key_w + (num_keys - 1) * key_gap
    kx0 = (WIDTH - total_kw) * 0.5
    ky0 = 445
    ky1 = 542

    # Familiar chord plays effortlessly during 0.5..3.4s (keys 2, 5, 8)
    familiar_keys = {2, 5, 8}
    fam_pulse = smoothstep(0.5, 1.1, local_t) * (1.0 - smoothstep(3.2, 4.0, local_t))

    # Complex new phrase weaves in midair during 3.6..7.6s -> settles into gold keys (4, 7, 10, 12)
    mastery_t = smoothstep(3.6, 6.8, local_t)
    mastery_keys = {4, 7, 10, 12}

    for i in range(num_keys):
        x = kx0 + i * (key_w + key_gap)
        is_fam = i in familiar_keys and fam_pulse > 0.05
        is_mast = i in mastery_keys and mastery_t > 0.55

        press = 0.0
        glow_col = (246, 198, 112)
        if is_fam:
            press = 8.0 * fam_pulse
            glow_col = (248, 202, 118)
        elif is_mast:
            settle = smoothstep(0.55, 0.92, mastery_t)
            press = 8.0 * settle
            glow_col = blend_rgb((168, 206, 252), (248, 206, 126), settle)

        key_fill = blend_rgb((22, 26, 40), glow_col, 0.14 + 0.42 * (press / 8.0))
        key_edge = blend_rgb((66, 78, 104), glow_col, 0.25 + 0.75 * (press / 8.0))

        if press > 0.8:
            gdraw.rounded_rectangle((x - 6, ky0 + press - 6, x + key_w + 6, ky1 + press + 6), radius=10, fill=rgba(glow_col, 0.35 * (press / 8.0)))
        draw.rounded_rectangle(
            (x, ky0 + press, x + key_w, ky1 + press),
            radius=6,
            fill=rgba(key_fill, 0.92),
            outline=rgba(key_edge, 0.88),
            width=2,
        )

    # Phase 1: Effortless golden harmonic ripples rising cleanly from the familiar chord
    if fam_pulse > 0.01:
        for k_idx in (2, 5, 8):
            cx = kx0 + k_idx * (key_w + key_gap) + key_w * 0.5
            cy = ky0 - 6
            for ring in range(3):
                rp = (local_t * 0.65 + ring * 0.33) % 1.0
                rx = 26 + rp * 155
                ry = 14 + rp * 82
                ra = (1.0 - rp) * 0.55 * fam_pulse
                gdraw.ellipse((cx - rx, cy - ry - rp * 95, cx + rx, cy + ry - rp * 95), outline=rgba((250, 208, 128), ra), width=3)

    # Phase 2: Unfamiliar crystalline constellation notes in midair -> weaving arcs -> ripening into gold
    if local_t >= 3.2:
        appear = smoothstep(3.2, 4.0, local_t)
        # Notes descend gently toward the mastery keys as repetition ripens them into effortless gold
        note_targets = [kx0 + k * (key_w + key_gap) + key_w * 0.5 for k in (4, 7, 10, 12)]
        note_start_pos = [(340, 210), (540, 165), (760, 225), (950, 175)]
        cur_pts = []
        note_col = blend_rgb((178, 214, 255), (250, 208, 128), smoothstep(0.45, 0.95, mastery_t))

        for idx, ((sx, sy), tx) in enumerate(zip(note_start_pos, note_targets)):
            drift = math.sin(local_t * 2.2 + idx * 1.4) * (12.0 * (1.0 - mastery_t))
            px = lerp(sx, tx, ease_in_out_sine(mastery_t))
            py = lerp(sy + drift, ky0 - 38, ease_in_out_sine(mastery_t))
            cur_pts.append((px, py))

        # Delicate constellation arcs connecting the unfamiliar notes as thought weaves harmony
        weave_a = appear * (1.0 - 0.5 * smoothstep(0.75, 1.0, mastery_t))
        for i in range(len(cur_pts) - 1):
            p1, p2 = cur_pts[i], cur_pts[i + 1]
            # Curved quadratic spline points
            mx = (p1[0] + p2[0]) * 0.5
            my = (p1[1] + p2[1]) * 0.5 - 36.0 * (1.0 - mastery_t)
            pts = []
            for s in range(18):
                u = s / 17.0
                qx = (1 - u) ** 2 * p1[0] + 2 * (1 - u) * u * mx + u * u * p2[0]
                qy = (1 - u) ** 2 * p1[1] + 2 * (1 - u) * u * my + u * u * p2[1]
                pts.append((qx, qy))
            gdraw.line(pts, fill=rgba(note_col, 0.55 * weave_a), width=4)
            draw.line(pts, fill=rgba(note_col, 0.85 * weave_a), width=2)

        # Glowing note spheres
        for px, py in cur_pts:
            gdraw.ellipse((px - 18, py - 18, px + 18, py + 18), fill=rgba(note_col, 0.55 * appear))
            draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=rgba((255, 250, 240), appear))

        # Three subtle rhythmic golden pulses marking repetition turning effort into grace
        if mastery_t > 0.72:
            grace_a = smoothstep(0.72, 1.0, mastery_t)
            cx = WIDTH * 0.56
            cy = ky0 - 20
            rad = 60 + grace_a * 220
            gdraw.ellipse((cx - rad, cy - rad * 0.45, cx + rad, cy + rad * 0.45), outline=rgba((250, 208, 128), (1.0 - grace_a * 0.6) * 0.55), width=3)

    out = apply_bloom(canvas, glow, radius=18.0)
    out = draw_chapter_and_caption(
        out,
        "I  ·  EFFORTLESS RECALL & MASTERY",
        "A master pianist does not calculate a familiar chord.",
        "Only the unfamiliar asks for thought — until repetition turns effort into grace.",
        local_t,
        switch_t=3.9,
        dur=dur,
    )
    return out


# ---------------------------------------------------------------------------
# World 2 (7.0s - 15.0s): THE LANTERN LAKE — Neighbor-Enriched Consolidation
# ---------------------------------------------------------------------------
def render_world_2(local_t: float, dur: float) -> Image.Image:
    canvas = BACKDROPS["w2"].copy()
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    draw = ImageDraw.Draw(canvas)

    horizon_y = 456

    # Soft misty horizon band
    gdraw.rectangle((0, horizon_y - 16, WIDTH, horizon_y + 18), fill=rgba((110, 206, 198), 0.24))
    draw.line((0, horizon_y, WIDTH, horizon_y), fill=rgba((150, 224, 218), 0.35), width=1)

    # Lanterns floating in the twilight sky, connected by gossamer associative threads
    lantern_defs = [
        # (x, y, size, color, phase)
        (210, 240, 14, (248, 192, 124), 0.2),
        (335, 195, 16, (124, 224, 206), 1.1),
        (455, 275, 13, (246, 166, 142), 2.3),
        (615, 210, 15, (132, 216, 228), 0.8),  # Neighbor A
        (765, 250, 14, (248, 196, 126), 1.9),  # Neighbor B
        (910, 195, 16, (148, 224, 200), 3.1),
        (1045, 265, 14, (242, 174, 136), 4.0),
        (285, 345, 12, (140, 212, 222), 2.8),
        (985, 345, 12, (246, 200, 140), 0.5),
    ]
    # Special "oldest dim lantern" (index 9) that draws in hues from neighbors A & B, then melts into the lake
    melt_phase = smoothstep(2.2, 6.4, local_t)
    # Lantern drifts close to neighbors (2.2..4.0), absorbs their warm glow, then descends gently into lake (4.0..6.4)
    draw_in = smoothstep(2.2, 4.0, local_t)
    sink = smoothstep(3.8, 6.4, local_t)

    positions = []
    for lx, ly, sz, col, ph in lantern_defs:
        fx = lx + math.sin(local_t * 0.7 + ph) * 9.0
        fy = ly + math.cos(local_t * 0.9 + ph) * 7.0
        positions.append((fx, fy, sz, col))

    # Associative threads between sky lanterns
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (0, 7), (7, 2), (5, 8)]
    for i, j in edges:
        x1, y1, _, c1 = positions[i]
        x2, y2, _, c2 = positions[j]
        mid_c = blend_rgb(c1, c2, 0.5)
        draw.line((x1, y1, x2, y2), fill=rgba(mid_c, 0.22), width=1)

    # Special consolidating lantern position & color
    old_x = lerp(690.0, 690.0, draw_in) + math.sin(local_t * 1.1) * 5.0 * (1.0 - sink)
    old_y = lerp(322.0, 286.0, draw_in) * (1.0 - sink) + (horizon_y + 2.0) * sink
    old_col = blend_rgb((152, 168, 186), (242, 210, 152), draw_in)
    old_alpha = 1.0 - smoothstep(5.5, 6.6, local_t)

    # Watercolor silk streams flowing from Neighbors (idx 3 & 4) into the consolidating lantern!
    if draw_in > 0.02 and old_alpha > 0.02:
        for nb_idx in (3, 4):
            nx, ny, _, nc = positions[nb_idx]
            stream_a = draw_in * (1.0 - smoothstep(4.6, 5.6, local_t))
            gdraw.line((nx, ny, old_x, old_y), fill=rgba(nc, 0.45 * stream_a), width=5)
            draw.line((nx, ny, old_x, old_y), fill=rgba(nc, 0.72 * stream_a), width=2)
            # Flowing pigment droplet along thread
            dp = (local_t * 1.1 + nb_idx * 0.4) % 1.0
            dx = lerp(nx, old_x, dp)
            dy = lerp(ny, old_y, dp)
            gdraw.ellipse((dx - 7, dy - 7, dx + 7, dy + 7), fill=rgba(nc, 0.85 * stream_a))

    # Draw sky lanterns + mirror reflections in the lake below horizon_y
    all_lanterns = [(x, y, sz, col, 1.0) for (x, y, sz, col) in positions]
    if old_alpha > 0.02:
        all_lanterns.append((old_x, old_y, 16, old_col, old_alpha))

    for lx, ly, sz, col, la in all_lanterns:
        # Soft halo
        gdraw.ellipse((lx - sz * 2.4, ly - sz * 2.4, lx + sz * 2.4, ly + sz * 2.4), fill=rgba(col, 0.32 * la))
        # Paper lantern silhouette (rounded vertical oval)
        draw.rounded_rectangle(
            (lx - sz * 0.72, ly - sz, lx + sz * 0.72, ly + sz),
            radius=int(sz * 0.65),
            fill=rgba(blend_rgb(col, (255, 248, 232), 0.35), 0.92 * la),
            outline=rgba(col, la),
            width=2,
        )
        draw.ellipse((lx - sz * 0.25, ly - sz * 0.25, lx + sz * 0.25, ly + sz * 0.25), fill=rgba((255, 252, 240), la))

        # Water reflection below horizon_y (rippled horizontal streaks)
        dist_h = max(4.0, horizon_y - ly)
        ref_y = horizon_y + dist_h * 0.48
        if ref_y < HEIGHT - LETTERBOX_H - 12:
            for r_step in range(4):
                ry = ref_y + r_step * 6
                rw = sz * (1.2 + r_step * 0.45) + 4 * math.sin(local_t * 3.0 + ly + r_step)
                ra = (0.24 - r_step * 0.05) * la
                gdraw.ellipse((lx - rw, ry - 2, lx + rw, ry + 2), fill=rgba(col, ra))

    # Watercolor ripples blooming across the calm lake surface as the lantern melts into deep intuition
    if sink > 0.45:
        rip = smoothstep(0.45, 1.0, sink)
        for ring in range(4):
            rp = clamp01(rip * 1.25 - ring * 0.18)
            if rp <= 0.01:
                continue
            rx = 30 + rp * 340
            ry = 8 + rp * 54
            rc = blend_rgb((248, 202, 134), (118, 218, 208), ring / 3.0)
            ra = (1.0 - rp * 0.8) * 0.65
            gdraw.ellipse((old_x - rx, horizon_y + 18 - ry, old_x + rx, horizon_y + 18 + ry), outline=rgba(rc, ra), width=4)
            draw.ellipse((old_x - rx, horizon_y + 18 - ry, old_x + rx, horizon_y + 18 + ry), outline=rgba(rc, ra * 0.9), width=2)

    out = apply_bloom(canvas, glow, radius=20.0)
    out = draw_chapter_and_caption(
        out,
        "II  ·  MEMORY THAT RIPENS",
        "When memory fills, nothing worth keeping is thrown away.",
        "Old moments blend with their companions and dissolve into deep intuition.",
        local_t,
        switch_t=3.8,
        dur=dur,
    )
    return out


# ---------------------------------------------------------------------------
# World 3 (14.0s - 22.5s): RAINY DUSK CROSSWALK — Presence & 90° Reflex
# ---------------------------------------------------------------------------
def render_world_3(local_t: float, dur: float) -> Image.Image:
    canvas = BACKDROPS["w3"].copy()
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    draw = ImageDraw.Draw(canvas)

    # Danger arrives at local_t = 4.3s (headlights swell + prism refracts 90 deg)
    danger_in = smoothstep(4.2, 4.95, local_t)
    prism_in = smoothstep(4.55, 5.25, local_t)

    # Soft distant street bokeh through rainy glass
    for bx, by, br, bcol in BOKEH_LIGHTS:
        drift_x = bx + math.sin(local_t * 0.4 + by) * 6.0
        gdraw.ellipse((drift_x - br, by - br, drift_x + br, by + br), fill=rgba(bcol, 0.16 * (1.0 - 0.35 * danger_in)))

    # Diagonal gentle rain streaks
    for rx, ry, rlen, rspd in RAIN_DROPS:
        y_now = (ry + local_t * rspd) % HEIGHT
        x_now = (rx - local_t * rspd * 0.18) % WIDTH
        draw.line((x_now, y_now, x_now - rlen * 0.18, y_now + rlen), fill=rgba((180, 206, 236), 0.16), width=1)

    # Two organic conversing light ribbons (Warm Coral = human voice, Calm Cerulean = listening presence)
    x_start, x_end = 110, 1170
    steps = 90
    human_pts = []
    agent_pts = []
    for s in range(steps):
        u = s / (steps - 1)
        x = lerp(x_start, x_end, u)
        env = math.sin(math.pi * u) ** 0.8

        # Human voice ribbon flowing continuously mid-thought
        yh = 318 + env * (
            26 * math.sin(u * 9.0 - local_t * 3.8)
            + 12 * math.cos(u * 17.0 - local_t * 6.2)
        )
        human_pts.append((x, yh))

        # Listening cerulean ribbon stays gently below (patiently nodding at t=2.2..3.6),
        # then rises cleanly ahead of the voice when danger enters!
        nod = smoothstep(2.0, 2.5, local_t) * (1.0 - smoothstep(3.3, 3.8, local_t))
        nod_bump = -14.0 * nod * math.exp(-((u - 0.52) / 0.14) ** 2)
        step_forward = -72.0 * prism_in * math.exp(-((u - 0.50) / 0.28) ** 2)
        ya = 408 + env * (11 * math.sin(u * 6.0 - local_t * 2.4)) + nod_bump + step_forward
        agent_pts.append((x, ya))

    # Draw human voice ribbon (warm coral-amber)
    human_col = (248, 168, 108)
    gdraw.line(human_pts, fill=rgba(human_col, 0.55), width=9)
    draw.line(human_pts, fill=rgba((255, 224, 188), 0.92), width=3)

    # Draw listening presence ribbon (cerulean -> radiant white-gold during emergency protect)
    agent_col = blend_rgb((96, 192, 248), (252, 232, 176), prism_in)
    gdraw.line(agent_pts, fill=rgba(agent_col, 0.55 + 0.35 * prism_in), width=9 + int(5 * prism_in))
    draw.line(agent_pts, fill=rgba((240, 250, 255), 0.94), width=3)

    # Subtle gentle listening pulse glow (backchannel nod, non-intrusive)
    nod_ring = smoothstep(2.1, 2.7, local_t) * (1.0 - smoothstep(3.3, 3.9, local_t))
    if nod_ring > 0.02:
        nx, ny = WIDTH * 0.52, 398
        nr = 22 + 34 * nod_ring
        gdraw.ellipse((nx - nr, ny - nr, nx + nr, ny + nr), outline=rgba((116, 224, 198), 0.55 * nod_ring), width=3)

    # Sudden oncoming crimson headlights from the right + Orthogonal Crystal Prism deflecting 90° skyward!
    if danger_in > 0.01:
        hl_x = lerp(WIDTH + 40, 995, danger_in)
        hl_y = 338
        # Two glaring oncoming crimson headlight blooms
        for dy in (-14, 14):
            gdraw.ellipse((hl_x - 65, hl_y + dy - 50, hl_x + 65, hl_y + dy + 50), fill=rgba((248, 62, 92), 0.55 * danger_in))
            draw.ellipse((hl_x - 10, hl_y + dy - 10, hl_x + 10, hl_y + dy + 10), fill=rgba((255, 230, 236), danger_in))

        # Danger beam shooting left toward the center prism
        prism_x = 640
        prism_y = 338
        beam_end_x = lerp(hl_x, prism_x, smoothstep(4.25, 4.75, local_t))
        gdraw.line((hl_x, hl_y, beam_end_x, prism_y), fill=rgba((248, 66, 98), 0.80 * danger_in), width=14)
        draw.line((hl_x, hl_y, beam_end_x, prism_y), fill=rgba((255, 214, 222), 0.95 * danger_in), width=4)

        # Crystalline triangular prism sweeping smoothly in, refracting danger strictly 90° upward!
        if prism_in > 0.01:
            ps = 44 * ease_out_cubic(prism_in)
            tri = [(prism_x, prism_y - ps), (prism_x + ps * 0.92, prism_y + ps * 0.65), (prism_x - ps * 0.92, prism_y + ps * 0.65)]
            gdraw.polygon(tri, fill=rgba((148, 228, 255), 0.35 * prism_in), outline=rgba((226, 248, 255), 0.9 * prism_in))
            draw.polygon(tri, fill=rgba((26, 48, 72), 0.72 * prism_in), outline=rgba((220, 246, 255), prism_in), width=2)

            # Strictly 90-degree vertical refracted safe beam (orthogonal suppression metaphor!)
            deflect_len = 230 * prism_in
            gdraw.line((prism_x, prism_y, prism_x, prism_y - deflect_len), fill=rgba((96, 226, 198), 0.75 * prism_in), width=12)
            draw.line((prism_x, prism_y, prism_x, prism_y - deflect_len), fill=rgba((235, 255, 248), 0.95 * prism_in), width=3)

            # Crisp 90° corner marker beside the prism
            sq = 14
            draw.line((prism_x + sq, prism_y, prism_x + sq, prism_y - sq, prism_x, prism_y - sq), fill=rgba((158, 240, 222), 0.85 * prism_in), width=2)

    out = apply_bloom(canvas, glow, radius=18.0)
    out = draw_chapter_and_caption(
        out,
        "III  ·  PRESENCE & REFLEX",
        "True presence listens without interrupting a single unfinished breath.",
        "Yet when real danger enters the frame, instinct steps forward in eighty milliseconds.",
        local_t,
        switch_t=4.35,
        dur=dur,
    )
    return out


# ---------------------------------------------------------------------------
# World 4 (21.5s - 29.5s): ALPINE RIDGE — The Unshakeable Compass & Bespoke Iris
# ---------------------------------------------------------------------------
def render_world_4(local_t: float, dur: float) -> Image.Image:
    canvas = BACKDROPS["w4"].copy()
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    draw = ImageDraw.Draw(canvas)

    # Starfield twinkling quietly
    for sx, sy, sr, ph in STARS:
        tw = 0.35 + 0.55 * (0.5 + 0.5 * math.sin(local_t * 2.1 + ph))
        draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=rgba((225, 238, 255), tw))

    # Sweeping alpine wind currents moving diagonally across left half (metaphor for continuous learning)
    for w_idx in range(6):
        wy = 165 + w_idx * 58
        pts = []
        for s in range(36):
            u = s / 35.0
            wx = 70 + u * 540
            y = wy + 18 * math.sin(u * 5.0 - local_t * 3.4 + w_idx * 0.9) - u * 18
            pts.append((wx, y))
        draw.line(pts, fill=rgba((148, 198, 236), 0.24), width=2)

    # Left Hero: Celestial Brass & Sapphire Compass — North needle NEVER wavers!
    cx1, cy1 = 360, 354
    for r, col, w in ((132, (98, 134, 172), 1), (116, (218, 186, 126), 2), (86, (98, 134, 172), 1)):
        draw.ellipse((cx1 - r, cy1 - r, cx1 + r, cy1 + r), outline=rgba(col, 0.7), width=w)
    # Rotating outer wind-dial tick marks (environment shifts, North does not)
    for deg in range(0, 360, 15):
        ang = math.radians(deg) + local_t * 0.14
        r_in = 104 if deg % 45 == 0 else 110
        x_a, y_a = cx1 + math.cos(ang) * r_in, cy1 + math.sin(ang) * r_in
        x_b, y_b = cx1 + math.cos(ang) * 116, cy1 + math.sin(ang) * 116
        draw.line((x_a, y_a, x_b, y_b), fill=rgba((222, 192, 136), 0.65), width=2 if deg % 45 == 0 else 1)

    # Radiant True North Star & Needle locked dead-upward at 0.0°
    gdraw.ellipse((cx1 - 14, cy1 - 118, cx1 + 14, cy1 - 90), fill=rgba((136, 224, 255), 0.85))
    north_tri = [(cx1, cy1 - 102), (cx1 + 12, cy1), (cx1 - 12, cy1)]
    south_tri = [(cx1, cy1 + 88), (cx1 + 10, cy1), (cx1 - 10, cy1)]
    gdraw.polygon(north_tri, fill=rgba((132, 222, 255), 0.55))
    draw.polygon(north_tri, fill=rgba((214, 246, 255), 0.96), outline=rgba((112, 210, 255), 1.0))
    draw.polygon(south_tri, fill=rgba((62, 78, 108), 0.85), outline=rgba((142, 162, 194), 0.8))
    draw.ellipse((cx1 - 8, cy1 - 8, cx1 + 8, cy1 + 8), fill=rgba((246, 206, 136), 1.0))

    # Subtle vertical divider mist
    draw.line((WIDTH * 0.5, 160, WIDTH * 0.5, 535), fill=rgba((126, 158, 198), 0.16), width=1)

    # Right Hero: Sculptural Mechanical Iris Vault Door (opens ONLY for the bespoke single-use key)
    cx2, cy2 = 918, 354
    unlock = smoothstep(4.4, 6.2, local_t)
    iris_col = blend_rgb((222, 184, 118), (94, 224, 178), unlock)

    # Inner vault glow revealed as iris opens
    if unlock > 0.01:
        ir = 24 + 86 * ease_out_cubic(unlock)
        gdraw.ellipse((cx2 - ir * 1.4, cy2 - ir * 1.4, cx2 + ir * 1.4, cy2 + ir * 1.4), fill=rgba((96, 232, 184), 0.55 * unlock))
        draw.ellipse((cx2 - ir * 0.65, cy2 - ir * 0.65, cx2 + ir * 0.65, cy2 + ir * 0.65), fill=rgba((218, 255, 240), 0.85 * unlock))

    # 8 sculptural interlocking iris blades spiraling outward upon authentic consent
    for b in range(8):
        base_ang = b * (math.pi / 4.0) + unlock * 0.55
        inner_r = lerp(18.0, 92.0, ease_out_cubic(unlock))
        outer_r = 122.0
        p1 = (cx2 + math.cos(base_ang) * inner_r, cy2 + math.sin(base_ang) * inner_r)
        p2 = (cx2 + math.cos(base_ang + 0.58) * outer_r, cy2 + math.sin(base_ang + 0.58) * outer_r)
        p3 = (cx2 + math.cos(base_ang - 0.14) * outer_r, cy2 + math.sin(base_ang - 0.14) * outer_r)
        draw.polygon([p1, p2, p3], fill=rgba((18, 28, 44), 0.90), outline=rgba(iris_col, 0.82), width=2)

    draw.ellipse((cx2 - 124, cy2 - 124, cx2 + 124, cy2 + 124), outline=rgba(iris_col, 0.9), width=3)

    # Mismatched shadow key approaches early (1.4..3.2s) and fades away untouched
    fake_t = smoothstep(1.2, 2.5, local_t) * (1.0 - smoothstep(2.6, 3.4, local_t))
    if fake_t > 0.02:
        fx = lerp(700, cx2 - 115, smoothstep(1.2, 2.4, local_t))
        draw.polygon([(fx - 14, cy2), (fx, cy2 - 14), (fx + 14, cy2), (fx, cy2 + 14)], outline=rgba((232, 108, 128), 0.7 * fake_t), width=2)

    # Bespoke golden-emerald seal glides into the center (3.4..4.5s) and triggers the iris blossom
    key_fly = smoothstep(3.3, 4.45, local_t)
    key_fade = 1.0 - smoothstep(5.0, 5.9, local_t)
    if key_fly > 0.01 and key_fade > 0.01:
        kx = lerp(710, cx2, ease_out_cubic(key_fly))
        ky = cy2
        ks = 18
        star = [
            (kx, ky - ks), (kx + ks * 0.32, ky - ks * 0.32),
            (kx + ks, ky), (kx + ks * 0.32, ky + ks * 0.32),
            (kx, ky + ks), (kx - ks * 0.32, ky + ks * 0.32),
            (kx - ks, ky), (kx - ks * 0.32, ky - ks * 0.32),
        ]
        gdraw.polygon(star, fill=rgba((122, 238, 198), 0.8 * key_fade))
        draw.polygon(star, fill=rgba((246, 255, 250), key_fade), outline=rgba((248, 214, 136), key_fade))

    out = apply_bloom(canvas, glow, radius=18.0)
    out = draw_chapter_and_caption(
        out,
        "IV  ·  NORTH STAR & CONSENT",
        "Experience may shape a mind — never its North Star.",
        "And irreversible doors open only with a key forged for that moment alone.",
        local_t,
        switch_t=3.7,
        dur=dur,
    )
    return out


# ---------------------------------------------------------------------------
# World 5 (28.5s - 36.0s): DAWN HORIZON — CONSIDER Closing
# ---------------------------------------------------------------------------
def render_world_5(local_t: float, dur: float) -> Image.Image:
    canvas = BACKDROPS["w5"].copy()
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    draw = ImageDraw.Draw(canvas)

    horizon_y = 436
    rise = ease_out_cubic(clamp01(local_t / 3.5))

    # Four harmonious essences from Worlds 1-4 gently spiral inward to ignite the calm dawn
    essences = [
        ((248, 204, 124), 0.0),   # Concert Gold
        ((118, 218, 206), 1.57),  # Lantern Teal
        ((116, 198, 248), 3.14),  # Presence Cerulean
        ((216, 230, 248), 4.71),  # Alpine Silver
    ]
    cx, cy = WIDTH * 0.5, horizon_y - 28 * rise
    for idx, (col, ph) in enumerate(essences):
        orb_r = lerp(240.0, 56.0, rise)
        ang = ph + local_t * 0.65
        ox = cx + math.cos(ang) * orb_r
        oy = cy + math.sin(ang) * orb_r * 0.36
        gdraw.ellipse((ox - 24, oy - 24, ox + 24, oy + 24), fill=rgba(col, 0.45 * (1.0 - 0.35 * rise)))
        draw.ellipse((ox - 4, oy - 4, ox + 4, oy + 4), fill=rgba((255, 252, 246), 0.85 * (1.0 - 0.3 * rise)))

    # Calm luminous dawn sun resting on the horizon
    sun_r = 48 + 18 * rise
    gdraw.ellipse((cx - sun_r * 2.8, horizon_y - sun_r * 1.9, cx + sun_r * 2.8, horizon_y + sun_r * 1.2), fill=rgba((248, 198, 134), 0.28))
    gdraw.ellipse((cx - sun_r, horizon_y - sun_r * 0.9, cx + sun_r, horizon_y + sun_r * 0.5), fill=rgba((255, 232, 194), 0.48))

    # Calm mirrored ocean shimmer lines below horizon_y
    draw.line((0, horizon_y, WIDTH, horizon_y), fill=rgba((246, 216, 174), 0.45), width=1)
    for row in range(14):
        ry = horizon_y + 14 + row * 13
        if ry >= HEIGHT - LETTERBOX_H - 8:
            break
        sw = (220 - row * 12) + 18 * math.sin(local_t * 2.2 + row * 0.9)
        ox = cx + 10 * math.sin(local_t * 1.4 + row)
        sa = max(0.05, 0.42 - row * 0.025)
        gdraw.line((ox - sw, ry, ox + sw, ry), fill=rgba((248, 206, 148), sa), width=3)

    # Wide-tracked editorial wordmark & poetic closing
    title_a = smoothstep(0.6, 2.0, local_t) * (1.0 - smoothstep(dur - 0.9, dur, local_t))
    sub_a = smoothstep(1.5, 2.9, local_t) * (1.0 - smoothstep(dur - 0.9, dur, local_t))

    out = apply_bloom(canvas, glow, radius=22.0)
    odraw = ImageDraw.Draw(out)
    draw_tracked_centered(odraw, WIDTH * 0.5, 250, "CONSIDER", FONTS["title"], rgba((250, 252, 255), title_a), tracking=18.0)
    draw_centered(
        odraw,
        WIDTH * 0.5,
        326,
        "Memory that ripens.  Presence that listens.  Instinct that protects.",
        FONTS["subtitle_lg"],
        rgba((226, 236, 248), sub_a * 0.92),
    )
    draw_centered(
        odraw,
        WIDTH * 0.5,
        HEIGHT - LETTERBOX_H - 36,
        "A living cognitive architecture in Rust   ·   github.com/Alyhnte/consider",
        FONTS["footer"],
        rgba((186, 204, 224), sub_a * 0.82),
    )
    return out


# ---------------------------------------------------------------------------
# Soft Cross-Dissolve Timeline Compositor
# ---------------------------------------------------------------------------
# Worlds overlap by 1.0 second for silky theatrical transitions
SCENES = [
    (0.0, 8.0, render_world_1),
    (7.0, 15.0, render_world_2),
    (14.0, 22.5, render_world_3),
    (21.5, 29.5, render_world_4),
    (28.5, 36.0, render_world_5),
]


def render_frame(frame_idx: int) -> Image.Image:
    t = frame_idx / FPS
    active = []
    for start, end, fn in SCENES:
        if start <= t <= end:
            active.append((start, end, fn))

    if len(active) == 1:
        start, end, fn = active[0]
        img = fn(t - start, end - start)
    elif len(active) >= 2:
        (s1, e1, fn1), (s2, e2, fn2) = active[0], active[1]
        img1 = fn1(t - s1, e1 - s1)
        img2 = fn2(t - s2, e2 - s2)
        u = ease_in_out_sine(clamp01((t - s2) / max(e1 - s2, 1e-6)))
        img = Image.blend(img1, img2, u)
    else:
        img = render_world_5(DURATION_SEC - 28.5, 7.5)

    # Gentle opening fade from black & closing fade to black
    fade_black = smoothstep(0.0, 0.9, t) * (1.0 - smoothstep(DURATION_SEC - 1.1, DURATION_SEC, t))
    if fade_black < 0.999:
        black = Image.new("RGBA", (WIDTH, HEIGHT), (4, 6, 10, 255))
        img = Image.blend(black, img, fade_black)

    return apply_cinema_letterbox(img).convert("RGB")


# ---------------------------------------------------------------------------
# Original Multi-Movement Ambient Cinema Score (NumPy DSP)
# ---------------------------------------------------------------------------
def synthesize_cinema_score(wav_path: Path) -> None:
    sr = 44100
    n = int(sr * DURATION_SEC)
    t = np.linspace(0.0, DURATION_SEC, n, endpoint=False, dtype=np.float64)
    mix = np.zeros(n, dtype=np.float64)

    def add_pad(start_s: float, end_s: float, freqs: list[float], amp: float, attack: float = 1.6, release: float = 1.8) -> None:
        i0 = max(0, int(start_s * sr))
        i1 = min(n, int(end_s * sr))
        if i1 <= i0:
            return
        lt = np.linspace(0.0, (i1 - i0) / sr, i1 - i0, endpoint=False)
        dur = (i1 - i0) / sr
        env = np.minimum(lt / max(attack, 0.05), 1.0) * np.minimum((dur - lt) / max(release, 0.05), 1.0)
        env = env * env * (3.0 - 2.0 * env)  # smoothstep envelope
        voice = np.zeros(i1 - i0, dtype=np.float64)
        for k, f in enumerate(freqs):
            vib = 1.0 + 0.0025 * np.sin(2.0 * np.pi * (0.28 + 0.07 * k) * lt)
            ph = 2.0 * np.pi * np.cumsum(f * vib) / sr
            # Soft warm harmonic blend (fundamental + subtle 2nd harmonic)
            voice += (np.sin(ph) + 0.18 * np.sin(2.0 * ph)) / len(freqs)
        mix[i0:i1] += amp * env * voice

    def add_felt_piano(onset_s: float, freq: float, dur_s: float, amp: float) -> None:
        i0 = max(0, int(onset_s * sr))
        i1 = min(n, int((onset_s + dur_s) * sr))
        if i1 <= i0:
            return
        lt = np.linspace(0.0, (i1 - i0) / sr, i1 - i0, endpoint=False)
        env = (1.0 - np.exp(-lt * 85.0)) * np.exp(-lt * (2.6 / max(dur_s, 0.4)))
        note = (
            np.sin(2.0 * np.pi * freq * lt)
            + 0.25 * np.sin(2.0 * np.pi * freq * 2.0 * lt) * np.exp(-lt * 4.5)
            + 0.08 * np.sin(2.0 * np.pi * freq * 3.0 * lt) * np.exp(-lt * 7.5)
        )
        mix[i0:i1] += amp * env * note

    # Movement 1 (Concert Hall): Warm D minor 9 bed + soft felt piano arpeggios
    add_pad(0.0, 9.0, [146.83, 220.00, 261.63, 329.63], amp=0.22)
    for onset, f in [
        (0.7, 293.66), (1.15, 349.23), (1.6, 440.00), (2.05, 523.25),
        (4.1, 329.63), (4.7, 392.00), (5.3, 493.88), (5.95, 587.33), (6.5, 659.25),
    ]:
        add_felt_piano(onset, f, 2.4, 0.13)

    # Movement 2 (Lantern Lake): Lush F major 9 floating pad + gentle high shimmer notes
    add_pad(7.0, 16.0, [174.61, 220.00, 261.63, 329.63, 392.00], amp=0.23)
    for onset, f in [(8.5, 523.25), (9.8, 659.25), (11.1, 783.99), (12.4, 659.25)]:
        add_felt_piano(onset, f, 3.0, 0.09)

    # Movement 3 (Rainy Dusk & Reflex): Soft rain whisper + A minor pad + tense sub-swell + crisp prism chime
    add_pad(14.0, 23.0, [110.00, 164.81, 220.00, 261.63], amp=0.20)
    # Gentle filtered rain texture (14.5..22.0s)
    r0, r1 = int(14.5 * sr), int(22.0 * sr)
    rain_rng = np.random.default_rng(77)
    white = rain_rng.normal(0.0, 1.0, r1 - r0)
    # Simple moving-average softening for warm rain ambience
    kernel = np.ones(18) / 18.0
    rain = np.convolve(white, kernel, mode="same")
    r_env = np.sin(np.pi * np.linspace(0.0, 1.0, r1 - r0)) ** 0.7
    mix[r0:r1] += 0.032 * r_env * rain
    # Dramatic deep sub-swell & crystalline glass chime when prism refracts headlights (18.4s)
    add_pad(18.1, 20.5, [73.42, 110.00], amp=0.22, attack=0.35, release=1.1)
    add_felt_piano(18.6, 880.00, 2.2, 0.14)
    add_felt_piano(18.72, 1318.51, 2.2, 0.10)

    # Movement 4 (Alpine Compass & Vault): Pure open fifth + iris unlock chime (26.0s)
    add_pad(21.5, 30.0, [130.81, 196.00, 293.66, 392.00], amp=0.22)
    add_felt_piano(25.9, 587.33, 2.5, 0.12)
    add_felt_piano(26.15, 880.00, 2.8, 0.11)

    # Movement 5 (Dawn Horizon): Resolving warm D major 9 sunrise chord
    add_pad(28.2, 36.0, [146.83, 220.00, 293.66, 369.99, 440.00, 554.37], amp=0.28, attack=2.0, release=2.6)
    add_felt_piano(30.0, 587.33, 3.6, 0.11)
    add_felt_piano(30.5, 739.99, 3.8, 0.10)

    # Global soft mastering fade & safe normalization
    fade_in = int(1.0 * sr)
    fade_out = int(2.2 * sr)
    mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    peak = np.max(np.abs(mix)) + 1e-9
    mix = np.tanh(mix / max(peak, 0.85) * 1.05) * 0.82
    pcm = (mix * 32767.0).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Render Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assets_dir = repo_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    mp4_path = assets_dir / "consider-showcase.mp4"
    gif_path = assets_dir / "consider-preview.gif"
    poster_path = assets_dir / "consider-poster.png"

    with tempfile.TemporaryDirectory(prefix="consider_film_") as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "score.wav"
        print("[1/4] Synthesizing multi-movement cinema score...", flush=True)
        synthesize_cinema_score(wav_path)

        print(f"[2/4] Rendering {TOTAL_FRAMES} frames ({WIDTH}x{HEIGHT} @ {FPS}fps)...", flush=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(mp4_path),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        for frame_idx in range(TOTAL_FRAMES):
            img = render_frame(frame_idx)
            if frame_idx == int(32.5 * FPS):
                img.save(poster_path, optimize=True)
            proc.stdin.write(img.tobytes())
            if (frame_idx + 1) % 180 == 0 or frame_idx == TOTAL_FRAMES - 1:
                print(f"      frame {frame_idx + 1}/{TOTAL_FRAMES}", flush=True)

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")

        print("[3/4] Generating smooth README preview GIF...", flush=True)
        palette_path = tmp_dir / "palette.png"
        vf_scale = "fps=10,scale=640:-1:flags=lanczos"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4_path), "-vf", f"{vf_scale},palettegen=max_colors=128", str(palette_path)],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(mp4_path),
                "-i",
                str(palette_path),
                "-lavfi",
                f"{vf_scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=4",
                str(gif_path),
            ],
            check=True,
        )

    print("[4/4] Film rendering complete!", flush=True)
    for p in (mp4_path, gif_path, poster_path):
        print(f"      {p.name}: {os.path.getsize(p) / 1024.0:.1f} KB", flush=True)


if __name__ == "__main__":
    main()
