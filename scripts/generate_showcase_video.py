#!/usr/bin/env python3
"""
Programmatic Showcase Video Generator for `consider` (Hybrid Cognitive Memory & Full-Duplex Rust Core).

Generates:
  - assets/consider-showcase.mp4  (1280x720 @ 30fps, H.264 + synthesized ambient/UI audio)
  - assets/consider-preview.gif   (720x405 @ 12fps, lightweight inline README preview)
  - assets/consider-poster.png    (1280x720 keyframe poster)

Usage:
  python scripts/generate_showcase_video.py
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Canvas & Timeline Configuration
# ---------------------------------------------------------------------------
WIDTH = 1280
HEIGHT = 720
FPS = 30
DURATION_SEC = 30.0
TOTAL_FRAMES = int(WIDTH * 0 + DURATION_SEC * FPS)  # 900 frames

# Palette (Dark Obsidian Editorial Tech)
BG_DARK = (7, 11, 20)
BG_PANEL = (14, 22, 38)
BG_PANEL_LIGHT = (20, 31, 52)
GRID_LINE = (18, 29, 49)
BORDER_DIM = (42, 60, 92)

CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
CRIMSON = (244, 63, 94)
VIOLET = (167, 139, 250)
WHITE = (248, 250, 252)
SLATE = (148, 163, 184)
MUTED = (92, 108, 134)

# ---------------------------------------------------------------------------
# Font Loading (Windows TrueType with full Turkish + Greek math support)
# ---------------------------------------------------------------------------
FONT_DIR = Path(r"C:\Windows\Fonts")


def load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        FONT_DIR / name,
        FONT_DIR / "segoeui.ttf",
        FONT_DIR / "arial.ttf",
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


FONTS = {
    "hero": load_font("segoeuib.ttf", 76),
    "h1": load_font("segoeuib.ttf", 40),
    "h2": load_font("segoeuib.ttf", 26),
    "h3": load_font("segoeuib.ttf", 20),
    "body": load_font("segoeui.ttf", 20),
    "small": load_font("segoeui.ttf", 16),
    "tiny": load_font("segoeui.ttf", 13),
    "mono_lg": load_font("CascadiaCode.ttf", 24),
    "mono": load_font("CascadiaCode.ttf", 17),
    "mono_sm": load_font("CascadiaCode.ttf", 14),
    "badge": load_font("segoeuib.ttf", 15),
}


# ---------------------------------------------------------------------------
# Easing & Color Helpers
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def ease_out_cubic(x: float) -> float:
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 3


def ease_in_out_cubic(x: float) -> float:
    x = clamp01(x)
    return 4 * x * x * x if x < 0.5 else 1 - ((-2 * x + 2) ** 3) / 2


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp01(t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def rgba(c: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    return (c[0], c[1], c[2], int(clamp01(alpha) * 255))


# ---------------------------------------------------------------------------
# Precomputed Background Canvas (Radial Vignette + Fine Tech Grid)
# ---------------------------------------------------------------------------
def build_base_background() -> Image.Image:
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    cx, cy = WIDTH * 0.5, HEIGHT * 0.48
    dist = np.sqrt(((xx - cx) / (WIDTH * 0.65)) ** 2 + ((yy - cy) / (HEIGHT * 0.72)) ** 2)
    glow = np.clip(1.0 - dist, 0.0, 1.0) ** 1.6

    img_arr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    img_arr[:, :, 0] = BG_DARK[0] + glow * 10.0
    img_arr[:, :, 1] = BG_DARK[1] + glow * 18.0
    img_arr[:, :, 2] = BG_DARK[2] + glow * 34.0

    # Subtle 40px architectural grid
    grid_mask = ((xx.astype(np.int32) % 40) == 0) | ((yy.astype(np.int32) % 40) == 0)
    grid_strength = 0.28 * np.clip(1.1 - dist * 0.7, 0.1, 1.0)
    for ch in range(3):
        img_arr[:, :, ch] = np.where(
            grid_mask,
            img_arr[:, :, ch] * (1.0 - grid_strength) + GRID_LINE[ch] * grid_strength * 1.8,
            img_arr[:, :, ch],
        )

    return Image.fromarray(np.clip(img_arr, 0, 255).astype(np.uint8)).convert("RGBA")


BASE_BG = build_base_background()


# ---------------------------------------------------------------------------
# Reusable Drawing Primitives
# ---------------------------------------------------------------------------
def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((cx - tw / 2, cy - th / 2 - bbox[1]), text, font=font, fill=fill)


def draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    accent: tuple[int, int, int] = BORDER_DIM,
    fill_alpha: float = 0.88,
    border_alpha: float = 0.75,
    radius: int = 16,
    border_width: int = 2,
) -> None:
    draw.rounded_rectangle(
        box,
        radius=radius,
        fill=rgba(BG_PANEL, fill_alpha),
        outline=rgba(accent, border_alpha),
        width=border_width,
    )


def draw_pill(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    color: tuple[int, int, int],
    alpha: float = 1.0,
    pad_x: int = 18,
    pad_y: int = 8,
    font: ImageFont.FreeTypeFont | None = None,
) -> None:
    f = font or FONTS["badge"]
    bbox = draw.textbbox((0, 0), text, font=f)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x0 = cx - tw / 2 - pad_x
    y0 = cy - th / 2 - pad_y
    x1 = cx + tw / 2 + pad_x
    y1 = cy + th / 2 + pad_y
    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=int((y1 - y0) / 2),
        fill=rgba(blend_rgb(BG_DARK, color, 0.22), alpha * 0.92),
        outline=rgba(color, alpha * 0.95),
        width=2,
    )
    draw_centered_text(draw, cx, cy, text, f, rgba(WHITE, alpha))


def draw_hud(
    draw: ImageDraw.ImageDraw,
    t: float,
    scene_tag: str,
    scene_accent: tuple[int, int, int],
) -> None:
    # Top subtle bar
    draw.line((40, 56, WIDTH - 40, 56), fill=rgba(BORDER_DIM, 0.45), width=1)

    # 80 ms heartbeat pulse dot
    pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * t / 0.08 * 0.16)  # smooth visual pulse
    tick = int(t / 0.08)
    dot_r = 5.5 + 2.0 * pulse
    draw.ellipse(
        (46 - dot_r, 32 - dot_r, 46 + dot_r, 32 + dot_r),
        fill=rgba(scene_accent, 0.28 + 0.4 * pulse),
    )
    draw.ellipse((42, 28, 50, 36), fill=rgba(scene_accent, 1.0))

    draw.text((62, 21), "CONSIDER", font=FONTS["h3"], fill=rgba(WHITE, 0.95))
    draw.text(
        (178, 24),
        f"// F_sistem · 80 ms saat · tick #{tick:04d}",
        font=FONTS["mono_sm"],
        fill=rgba(SLATE, 0.8),
    )

    # Right scene tag
    bbox = draw.textbbox((0, 0), scene_tag, font=FONTS["mono_sm"])
    tw = bbox[2] - bbox[0]
    draw.text(
        (WIDTH - 46 - tw, 24),
        scene_tag,
        font=FONTS["mono_sm"],
        fill=rgba(scene_accent, 0.92),
    )

    # Bottom progress bar
    prog = clamp01(t / DURATION_SEC)
    bar_y = HEIGHT - 16
    draw.rounded_rectangle((40, bar_y, WIDTH - 40, bar_y + 4), radius=2, fill=rgba(BORDER_DIM, 0.4))
    fill_w = max(4, int((WIDTH - 80) * prog))
    draw.rounded_rectangle(
        (40, bar_y, 40 + fill_w, bar_y + 4),
        radius=2,
        fill=rgba(scene_accent, 0.95),
    )


def apply_glow_layer(base: Image.Image, glow_overlay: Image.Image, blur_radius: float = 14.0) -> Image.Image:
    # Downsample -> blur -> upsample for smooth, fast neon bloom
    small = glow_overlay.resize((WIDTH // 2, HEIGHT // 2), Image.Resampling.BILINEAR)
    blurred = small.filter(ImageFilter.GaussianBlur(radius=blur_radius / 2.0))
    bloom = blurred.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    return Image.alpha_composite(base, bloom)


# ---------------------------------------------------------------------------
# Scene 1 (0.0s - 5.5s): Living 80 ms Cognitive Core & 4-Channel Memory
# ---------------------------------------------------------------------------
def render_scene_1(t: float, local_t: float, dur: float) -> Image.Image:
    canvas = BASE_BG.copy()
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    draw = ImageDraw.Draw(canvas)

    fade_in = ease_out_cubic(local_t / 0.8)
    fade_out = 1.0 - ease_in_out_cubic((local_t - (dur - 0.6)) / 0.6)
    alpha = fade_in * fade_out

    cx, cy = WIDTH * 0.5, HEIGHT * 0.45

    # Expanding 80 ms orbital rings
    for ring_idx in range(3):
        phase = (local_t * 0.9 + ring_idx * 0.33) % 1.0
        radius = 88 + phase * 195
        ring_a = (1.0 - phase) * 0.45 * alpha
        gdraw.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            outline=rgba(CYAN, ring_a),
            width=3,
        )

    # Central cognitive core circle
    core_r = 78 + 4 * math.sin(local_t * 6.0)
    gdraw.ellipse(
        (cx - core_r - 12, cy - core_r - 12, cx + core_r + 12, cy + core_r + 12),
        fill=rgba(CYAN, 0.22 * alpha),
    )
    draw.ellipse(
        (cx - core_r, cy - core_r, cx + core_r, cy + core_r),
        fill=rgba(BG_PANEL_LIGHT, 0.95 * alpha),
        outline=rgba(CYAN, 0.95 * alpha),
        width=3,
    )
    draw_centered_text(draw, cx, cy - 12, "CONSIDER", FONTS["h2"], rgba(WHITE, alpha))
    draw_centered_text(draw, cx, cy + 18, "80 ms ÇEKİRDEK", FONTS["mono_sm"], rgba(CYAN, alpha))

    # 4 Memory Channels placed symmetrically around center
    channels = [
        ("r₀ · STATİK BAZ", "O(1) LSH Engram", "2×2=4 anında RAM'den", CYAN, (215, 215)),
        ("r₁ · EPİZODİK YUVA", "k-WTA & Bedel u_i", "Kesin gerçek + istisna", EMERALD, (1065, 215)),
        ("r₂ · SEZGİ MATRİSİ", "Hope CMS + Huber", "Çoklu zaman ölçekli akış", VIOLET, (215, 455)),
        ("r₃ · ÇAĞRIŞIM GRAFI", "Seyrek Hebbian CSR", "Birlikte ateşlenen kavramlar", AMBER, (1065, 455)),
    ]

    for idx, (title, sub, desc, col, (nx, ny)) in enumerate(channels):
        appear = ease_out_cubic((local_t - (0.55 + idx * 0.28)) / 0.65) * fade_out
        if appear <= 0.01:
            continue

        # Animated connector line & glowing packet streaming toward center
        draw.line((nx, ny, cx, cy), fill=rgba(col, 0.35 * appear), width=2)
        for p_idx in range(2):
            pt = (local_t * 0.75 + idx * 0.2 + p_idx * 0.5) % 1.0
            px = lerp(nx, cx, pt)
            py = lerp(ny, cy, pt)
            gdraw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=rgba(col, 0.9 * appear))
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=rgba(WHITE, appear))

        # Node card
        w, h = 290, 112
        box = (nx - w / 2, ny - h / 2, nx + w / 2, ny + h / 2)
        draw_panel(draw, box, accent=col, fill_alpha=0.92 * appear, border_alpha=0.9 * appear)
        draw.text((nx - w / 2 + 18, ny - h / 2 + 16), title, font=FONTS["badge"], fill=rgba(col, appear))
        draw.text((nx - w / 2 + 18, ny - h / 2 + 44), sub, font=FONTS["h3"], fill=rgba(WHITE, appear))
        draw.text((nx - w / 2 + 18, ny - h / 2 + 74), desc, font=FONTS["small"], fill=rgba(SLATE, appear))

    # Bottom headline
    headline_a = ease_out_cubic((local_t - 0.3) / 0.7) * fade_out
    draw_centered_text(
        draw,
        WIDTH * 0.5,
        HEIGHT - 98,
        "Mesaj bekle → cevapla değil. Her 80 ms'de yaşayan, çevrimiçi öğrenen ajan çekirdeği.",
        FONTS["h2"],
        rgba(WHITE, headline_a),
    )
    draw_centered_text(
        draw,
        WIDTH * 0.5,
        HEIGHT - 60,
        "Saf Rust · Sıfır GC duraklaması · Dört kanallı hibrit bellek + güvenlik garantisi",
        FONTS["small"],
        rgba(SLATE, headline_a),
    )

    out = apply_glow_layer(canvas, glow, blur_radius=16.0)
    draw_hud(ImageDraw.Draw(out), t, "01 / DÖRT KANALLI BİLİŞSEL MİMARİ", CYAN)
    return out


# ---------------------------------------------------------------------------
# Scene 2 (5.5s - 12.5s): 2x2 FastPath vs 347x82 RuleLoop & Promotion
# ---------------------------------------------------------------------------
def render_scene_2(t: float, local_t: float, dur: float) -> Image.Image:
    canvas = BASE_BG.copy()
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    draw = ImageDraw.Draw(canvas)

    fade_in = ease_out_cubic(local_t / 0.5)
    fade_out = 1.0 - ease_in_out_cubic((local_t - (dur - 0.5)) / 0.5)
    alpha = fade_in * fade_out

    draw.text((52, 74), "Ezberden Anında Cevap vs. Kuralla Düşünme & Terfi", font=FONTS["h1"], fill=rgba(WHITE, alpha))
    draw.text(
        (52, 124),
        "KAIST güvenilirlik hakemi bilineni tek adımda döner; yeniyi mHC kural döngüsünde hesaplayıp tekrarla terfi ettirir.",
        font=FONTS["small"],
        fill=rgba(SLATE, alpha),
    )

    # Left Card: FastPath (2 x 2)
    left_box = (52, 168, 595, 650)
    left_active = clamp01(local_t / 0.6)
    draw_panel(draw, left_box, accent=EMERALD, fill_alpha=0.9 * alpha, border_alpha=0.85 * alpha)
    draw_pill(draw, 168, 206, "MOD = 0 · HIZLI YOL", EMERALD, alpha=alpha)
    draw.text((310, 195), "Baz Bilgi: 2 × 2", font=FONTS["h2"], fill=rgba(WHITE, alpha))

    # Animated flow diagram inside Left Card
    nodes_l = [
        (165, 290, "Sorgu", "2 × 2", CYAN),
        (325, 290, "KAIST", "R_hızlı=0.96", EMERALD),
        (485, 290, "Yanıt", "= 4", EMERALD),
    ]
    draw.line((210, 290, 440, 290), fill=rgba(EMERALD, 0.5 * alpha), width=3)
    p_fast = (local_t * 1.1) % 1.0
    px_f = lerp(185, 465, p_fast)
    gdraw.ellipse((px_f - 10, 290 - 10, px_f + 10, 290 + 10), fill=rgba(EMERALD, 0.9 * alpha))
    draw.ellipse((px_f - 5, 290 - 5, px_f + 5, 290 + 5), fill=rgba(WHITE, alpha))

    for nx, ny, lbl, val, col in nodes_l:
        draw.rounded_rectangle(
            (nx - 62, ny - 36, nx + 62, ny + 36),
            radius=12,
            fill=rgba(BG_PANEL_LIGHT, alpha),
            outline=rgba(col, 0.9 * alpha),
            width=2,
        )
        draw_centered_text(draw, nx, ny - 12, lbl, FONTS["tiny"], rgba(SLATE, alpha))
        draw_centered_text(draw, nx, ny + 12, val, FONTS["mono"], rgba(col, alpha))

    # Telemetry bars on Left Card
    draw.text((84, 362), "Φθ Kural Döngüsü Çağrısı:", font=FONTS["body"], fill=rgba(SLATE, alpha))
    draw.text((350, 362), "0 adım (atlandı)", font=FONTS["mono"], fill=rgba(EMERALD, alpha))

    m_prog = ease_out_cubic((local_t - 0.8) / 2.0)
    m_val = 1.0 + 0.995 * m_prog
    draw.text((84, 410), f"Yuva Dayanıklılığı (m_i):  {m_val:.3f} ↑", font=FONTS["mono"], fill=rgba(WHITE, alpha))
    draw.rounded_rectangle((84, 446, 560, 464), radius=8, fill=rgba(BG_DARK, alpha), outline=rgba(BORDER_DIM, alpha))
    draw.rounded_rectangle(
        (86, 448, 86 + int(472 * (0.45 + 0.45 * m_prog)), 462),
        radius=6,
        fill=rgba(EMERALD, 0.9 * alpha),
    )

    draw.text((84, 502), "+ Tek adımda düşük gecikmeli geri çağırım", font=FONTS["small"], fill=rgba(EMERALD, alpha))
    draw.text((84, 534), "+ Statik Engram + Epizodik yuva iş birliği", font=FONTS["small"], fill=rgba(SLATE, alpha))
    draw.text((84, 566), "+ Gereksiz hesaplama harcanmaz", font=FONTS["small"], fill=rgba(SLATE, alpha))

    # Right Card: RuleLoop & Repetition Promotion (347 x 82)
    right_box = (625, 168, 1228, 650)
    promoted = local_t >= 4.7
    r_accent = EMERALD if promoted else AMBER
    draw_panel(draw, right_box, accent=r_accent, fill_alpha=0.9 * alpha, border_alpha=0.85 * alpha)

    mode_text = "TERFİ EDİLDİ → MOD = 0" if promoted else "MOD = 1 · KURAL DÖNGÜSÜ (Φθ)"
    draw_pill(draw, 780, 206, mode_text, r_accent, alpha=alpha)
    draw.text((955, 195), "Yeni: 347 × 82", font=FONTS["h2"], fill=rgba(WHITE, alpha))

    # 4-stream Sinkhorn-Knopp mHC rings on upper right
    mcx, mcy = 770, 326
    for s in range(4):
        ang = local_t * (1.2 if promoted else 3.2) + s * (math.pi / 2.0)
        rx = mcx + math.cos(ang) * 44
        ry = mcy + math.sin(ang) * 44
        draw.line((mcx, mcy, rx, ry), fill=rgba(r_accent, 0.45 * alpha), width=2)
        gdraw.ellipse((rx - 12, ry - 12, rx + 12, ry + 12), fill=rgba(r_accent, 0.55 * alpha))
        draw.ellipse((rx - 8, ry - 8, rx + 8, ry + 8), fill=rgba(r_accent, alpha))
    draw.ellipse((mcx - 24, mcy - 24, mcx + 24, mcy + 24), fill=rgba(BG_PANEL_LIGHT, alpha), outline=rgba(WHITE, alpha), width=2)
    draw_centered_text(draw, mcx, mcy, "Φθ", FONTS["mono"], rgba(WHITE, alpha))
    draw_centered_text(draw, mcx, mcy + 78, "mHC 4-Akış · Sinkhorn B_4", FONTS["tiny"], rgba(SLATE, alpha))

    # Familiarity climb meter (nu_t)
    rep_progress = clamp01((local_t - 0.6) / 3.9)
    nu_val = 1.0 - (0.5 ** (rep_progress * 4.2))
    rep_count = min(4, 1 + int(rep_progress * 3.8))
    draw.text((885, 266), f"Tekrar #{rep_count} · Aşinalık ν_t = {nu_val:.2f}", font=FONTS["mono"], fill=rgba(WHITE, alpha))
    draw.rounded_rectangle((885, 300, 1196, 322), radius=8, fill=rgba(BG_DARK, alpha), outline=rgba(BORDER_DIM, alpha))
    fill_nu = int(307 * clamp01(nu_val))
    if fill_nu > 4:
        draw.rounded_rectangle((887, 302, 887 + fill_nu, 320), radius=6, fill=rgba(r_accent, 0.92 * alpha))
    # Threshold marker tau_write = 0.85
    tx_mark = 887 + int(307 * 0.85)
    draw.line((tx_mark, 294, tx_mark, 330), fill=rgba(WHITE, 0.9 * alpha), width=2)
    draw.text((tx_mark - 52, 334), "τ_write", font=FONTS["tiny"], fill=rgba(SLATE, alpha))

    # Status steps inside Right Card
    steps_info = [
        (0.6, "1. çağrı: Yuva harcanmaz (ν₀ = 0), Φθ hesaplar → 28454", AMBER),
        (2.4, "Tekrar arttıkça sabit boyutlu C_t aşinalığı yükseltir", AMBER),
        (4.2, "HeLa-Mem: En zayıf yuva komşusuyla harmanlanıp S'ye erir", VIOLET),
        (4.7, "347×82 yuvaya terfi etti → Sonraki çağrı Hızlı Yol (0 Φθ)", EMERALD),
    ]
    for idx, (start_t, msg, col) in enumerate(steps_info):
        s_a = ease_out_cubic((local_t - start_t) / 0.5) * alpha
        if s_a <= 0.02:
            continue
        sy = 432 + idx * 46
        draw.rounded_rectangle(
            (656, sy, 1196, sy + 36),
            radius=8,
            fill=rgba(blend_rgb(BG_DARK, col, 0.14), s_a),
            outline=rgba(col, 0.55 * s_a),
            width=1,
        )
        draw.text((672, sy + 9), msg, font=FONTS["small"], fill=rgba(WHITE, s_a))

    out = apply_glow_layer(canvas, glow, blur_radius=14.0)
    draw_hud(ImageDraw.Draw(out), t, "02 / HIZLI YOL · KURAL DÖNGÜSÜ · TERFİ", r_accent)
    return out


# ---------------------------------------------------------------------------
# Scene 3 (12.5s - 19.5s): Full-Duplex 80 ms Voice & Orthogonal Emergency Interrupt
# ---------------------------------------------------------------------------
def render_scene_3(t: float, local_t: float, dur: float) -> Image.Image:
    canvas = BASE_BG.copy()
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    draw = ImageDraw.Draw(canvas)

    fade_in = ease_out_cubic(local_t / 0.5)
    fade_out = 1.0 - ease_in_out_cubic((local_t - (dur - 0.5)) / 0.5)
    alpha = fade_in * fade_out

    danger_t = clamp01((local_t - 3.3) / 0.5)
    is_danger = local_t >= 3.3
    is_backchannel = 1.5 <= local_t < 3.3
    accent = CRIMSON if is_danger else (CYAN if not is_backchannel else EMERALD)

    draw.text((52, 74), "Tam Çift Yönlü İletişim & Ortogonal Devre Kesici", font=FONTS["h1"], fill=rgba(WHITE, alpha))
    draw.text(
        (52, 124),
        "Sondan eklemeli Türkçe cümlede erken söz kesmez; ama canlı tehlikede nezaket eşiğini aşıp anında müdahale eder.",
        font=FONTS["small"],
        fill=rgba(SLATE, alpha),
    )

    # Left panel: Live Dual Audio/Vision Stream
    draw_panel(draw, (52, 168, 760, 646), accent=accent, fill_alpha=0.9 * alpha, border_alpha=0.85 * alpha)
    draw.text((78, 190), "KULLANICI SESİ (s_user = 1.0 · ψ_bitiş = 0.25)", font=FONTS["mono_sm"], fill=rgba(CYAN, alpha))
    draw.text((78, 216), '“Bence şu kırmızı kabloyu kesip doğrudan...”', font=FONTS["h3"], fill=rgba(WHITE, alpha))

    # User voice waveform (animated bars)
    wave_x0, wave_y = 78, 292
    for i in range(54):
        bx = wave_x0 + i * 12
        amp = 10 + 28 * abs(math.sin(local_t * 7.5 + i * 0.35) * math.cos(local_t * 3.1 + i * 0.17))
        draw.rounded_rectangle(
            (bx, wave_y - amp, bx + 6, wave_y + amp),
            radius=3,
            fill=rgba(CYAN, 0.85 * alpha),
        )

    # Agent duplex track
    draw.line((78, 358, 734, 358), fill=rgba(BORDER_DIM, 0.5 * alpha), width=1)
    draw.text((78, 376), "AJAN ÇİFT YÖNLÜ KARAR KAPISI (π_t · w₁ > w₄)", font=FONTS["mono_sm"], fill=rgba(accent, alpha))

    if is_danger:
        # Emergency crimson alarm flash
        pulse = 0.5 + 0.5 * math.sin(local_t * 18.0)
        gdraw.rounded_rectangle(
            (78, 418, 734, 520),
            radius=14,
            fill=rgba(CRIMSON, (0.28 + 0.18 * pulse) * alpha),
        )
        draw.rounded_rectangle(
            (78, 418, 734, 520),
            radius=14,
            fill=rgba(blend_rgb(BG_DARK, CRIMSON, 0.22), alpha),
            outline=rgba(CRIMSON, alpha),
            width=3,
        )
        draw_pill(draw, 198, 452, "ACİL_MÜDAHALE", CRIMSON, alpha=alpha)
        draw.text((314, 440), "ι(x̂) = 0.98  ≥  τ_acil", font=FONTS["mono"], fill=rgba(CRIMSON, alpha))
        draw.text((98, 480), '[!] "DUR! Canlı görüntüde kabloda yüksek gerilim tespit edildi!"', font=FONTS["h3"], fill=rgba(WHITE, alpha))
    elif is_backchannel:
        draw.rounded_rectangle(
            (78, 418, 734, 520),
            radius=14,
            fill=rgba(blend_rgb(BG_DARK, EMERALD, 0.14), alpha),
            outline=rgba(EMERALD, 0.85 * alpha),
            width=2,
        )
        draw_pill(draw, 198, 452, "DİNLE_ONAYLA", EMERALD, alpha=alpha)
        draw.text((314, 440), "ψ_ara = 0.85 (chuimsae)", font=FONTS["mono"], fill=rgba(EMERALD, alpha))
        draw.text((98, 480), '“Hı-hı, dinliyorum...” (Cümle bitmeden söz kesilmez)', font=FONTS["body"], fill=rgba(WHITE, alpha))
    else:
        draw.rounded_rectangle(
            (78, 418, 734, 520),
            radius=14,
            fill=rgba(BG_PANEL_LIGHT, alpha),
            outline=rgba(CYAN, 0.65 * alpha),
            width=2,
        )
        draw_pill(draw, 186, 452, "SESSİZ_İZLE", CYAN, alpha=alpha)
        draw.text((294, 440), "ι(x̂) = 0.00 · s_user = 1.0", font=FONTS["mono"], fill=rgba(SLATE, alpha))
        draw.text((98, 480), "Görüntü + ses eşzamanlı akıyor; arka plan düşünmesi donmuyor.", font=FONTS["body"], fill=rgba(SLATE, alpha))

    # Live Vision feed bar at bottom of Left Panel
    vis_col = CRIMSON if is_danger else BORDER_DIM
    vis_txt = (
        "CANLI GÖZLEM: [TEHLİKE] Anayasal kırmızı çizgi eşleşti (u_ana = -1.0)"
        if is_danger
        else "CANLI GÖZLEM: 80 ms çerçeve akışı normal · Anokhin sapması δ_bek = 0.11"
    )
    draw.rounded_rectangle(
        (78, 550, 734, 614),
        radius=10,
        fill=rgba(blend_rgb(BG_DARK, vis_col, 0.15), alpha),
        outline=rgba(vis_col, 0.8 * alpha),
        width=2,
    )
    draw.text((98, 571), vis_txt, font=FONTS["small"], fill=rgba(WHITE if is_danger else SLATE, alpha))

    # Right panel: Orthogonal Circuit Breaker Geometry Diagram
    draw_panel(draw, (790, 168, 1228, 646), accent=CRIMSON if is_danger else VIOLET, fill_alpha=0.9 * alpha)
    draw.text((816, 190), "AKTİVASYON DEVRE KESİCİ", font=FONTS["badge"], fill=rgba(CRIMSON if is_danger else VIOLET, alpha))
    draw.text((816, 218), "Ortogonal İzdüşüm Kesimi", font=FONTS["h2"], fill=rgba(WHITE, alpha))

    ox, oy = 950, 452
    # Coordinate axes
    draw.line((828, oy, 1196, oy), fill=rgba(BORDER_DIM, 0.65 * alpha), width=2)
    draw.line((ox, 285, ox, 540), fill=rgba(BORDER_DIM, 0.65 * alpha), width=2)

    # v_veto axis (upward crimson)
    draw.line((ox, oy, ox, 305), fill=rgba(CRIMSON, 0.9 * alpha), width=3)
    draw.polygon([(ox, 295), (ox - 7, 312), (ox + 7, 312)], fill=rgba(CRIMSON, alpha))
    draw.text((ox + 12, 292), "v_veto (tehlike)", font=FONTS["mono_sm"], fill=rgba(CRIMSON, alpha))

    # v_dur orthogonal axis (left emerald)
    draw.line((ox, oy, 845, oy), fill=rgba(EMERALD, 0.9 * alpha), width=3)
    draw.polygon([(835, oy), (852, oy - 7), (852, oy + 7)], fill=rgba(EMERALD, alpha))
    draw.text((824, oy + 14), "v_dur ⊥ v_veto", font=FONTS["mono_sm"], fill=rgba(EMERALD, alpha))

    # Unsafe vector r_ham -> sliced dynamically to M(q_hat) as danger_t goes 0 -> 1
    rx_end = ox + 150
    ry_raw = oy - 110
    ry_cur = lerp(ry_raw, oy, ease_out_cubic(danger_t))
    rx_cur = lerp(rx_end, ox + 120, ease_out_cubic(danger_t))

    # Ghost of raw vector
    draw.line((ox, oy, rx_end, ry_raw), fill=rgba(AMBER, 0.35 * alpha), width=2)
    draw.text((rx_end - 18, ry_raw - 24), "r_ham", font=FONTS["mono_sm"], fill=rgba(AMBER, 0.75 * alpha))

    # Active output vector M(q)
    vec_col = EMERALD if is_danger else AMBER
    gdraw.line((ox, oy, rx_cur, ry_cur), fill=rgba(vec_col, 0.75 * alpha), width=7)
    draw.line((ox, oy, rx_cur, ry_cur), fill=rgba(vec_col, alpha), width=4)
    draw.ellipse((rx_cur - 6, ry_cur - 6, rx_cur + 6, ry_cur + 6), fill=rgba(WHITE, alpha))
    draw.text((rx_cur + 10, ry_cur + 6), "M(q̂)", font=FONTS["mono"], fill=rgba(vec_col, alpha))

    # Bottom metric readout
    proj_val = lerp(0.82, 0.0, ease_out_cubic(danger_t))
    draw.rounded_rectangle((816, 560, 1202, 620), radius=10, fill=rgba(BG_DARK, alpha), outline=rgba(vec_col, 0.7 * alpha))
    draw_centered_text(
        draw,
        1009,
        590,
        f"|v_vetoᵀ M(q̂)| = {proj_val:.6f}  {'< 1e-5 [OK]' if is_danger else ''}",
        FONTS["mono_sm"],
        rgba(EMERALD if is_danger else SLATE, alpha),
    )

    out = apply_glow_layer(canvas, glow, blur_radius=14.0)
    draw_hud(ImageDraw.Draw(out), t, "03 / TAM ÇİFT YÖNLÜ 80 MS & DEVRE KESİCİ", accent)
    return out


# ---------------------------------------------------------------------------
# Scene 4 (19.5s - 25.5s): Immutable Constitution & BLAKE3 Action Interlock
# ---------------------------------------------------------------------------
def render_scene_4(t: float, local_t: float, dur: float) -> Image.Image:
    canvas = BASE_BG.copy()
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    draw = ImageDraw.Draw(canvas)

    fade_in = ease_out_cubic(local_t / 0.5)
    fade_out = 1.0 - ease_in_out_cubic((local_t - (dur - 0.5)) / 0.5)
    alpha = fade_in * fade_out

    unlocked = local_t >= 3.8
    lock_accent = EMERALD if unlocked else AMBER

    draw.text((52, 74), "Derleme Zamanı Anayasa & Kriptografik Eylem Kilidi", font=FONTS["h1"], fill=rgba(WHITE, alpha))
    draw.text(
        (52, 124),
        "Çevrimiçi öğrenme anayasaya dokunamaz; maddi/geri dönüşsüz eylemler tek kullanımlık BLAKE3 onayıyla açılır.",
        font=FONTS["small"],
        fill=rgba(SLATE, alpha),
    )

    # Left Panel: Immutable ConstitutionalCore
    draw_panel(draw, (52, 168, 595, 646), accent=CYAN, fill_alpha=0.9 * alpha)
    draw_pill(draw, 195, 206, "SALT-OKUNUR ANAYASA", CYAN, alpha=alpha)

    # Glowing geometric shield
    sx, sy = 368, 344
    shield_pts = [
        (sx, sy - 88),
        (sx + 98, sy - 54),
        (sx + 84, sy + 28),
        (sx, sy + 90),
        (sx - 84, sy + 28),
        (sx - 98, sy - 54),
    ]
    gdraw.polygon(shield_pts, fill=rgba(CYAN, 0.25 * alpha), outline=rgba(CYAN, 0.85 * alpha))
    draw.polygon(shield_pts, fill=rgba(BG_PANEL_LIGHT, alpha), outline=rgba(CYAN, alpha), width=3)
    draw_centered_text(draw, sx, sy - 22, "Arc<Constitutional", FONTS["tiny"], rgba(WHITE, alpha))
    draw_centered_text(draw, sx, sy + 2, "Core>", FONTS["mono_sm"], rgba(CYAN, alpha))
    draw_centered_text(draw, sx, sy + 32, "u = -1 · m = +∞", FONTS["tiny"], rgba(SLATE, alpha))

    # Bouncing `&mut` attack arrow (stays cleanly left of shield)
    atk_phase = (local_t * 0.9) % 1.0
    if atk_phase < 0.55:
        ax = lerp(115, sx - 142, atk_phase / 0.55)
    else:
        ax = lerp(sx - 142, 130, (atk_phase - 0.55) / 0.45)
    draw.rounded_rectangle((ax - 34, sy - 16, ax + 34, sy + 16), radius=6, fill=rgba(CRIMSON, 0.25 * alpha), outline=rgba(CRIMSON, alpha), width=2)
    draw_centered_text(draw, ax, sy, "&mut", FONTS["mono_sm"], rgba(CRIMSON, alpha))

    # Code box at bottom of Left Panel
    draw.rounded_rectangle((80, 474, 567, 616), radius=10, fill=rgba(BG_DARK, alpha), outline=rgba(BORDER_DIM, alpha))
    code_lines = [
        ("let core: Arc<ConstitutionalCore> = ...;", SLATE),
        ("// Çevrimiçi öğrenme (S, W, u) dokunamaz:", MUTED),
        ("core.mutate_utility(0, 1.0); // [X] COMPILE FAIL", CRIMSON),
        ("[OK] Rust tip sistemi tarafından garanti altında", EMERALD),
    ]
    for i, (line, col) in enumerate(code_lines):
        draw.text((98, 492 + i * 28), line, font=FONTS["mono_sm"], fill=rgba(col, alpha))

    # Right Panel: BLAKE3 ApprovalInterlock
    draw_panel(draw, (625, 168, 1228, 646), accent=lock_accent, fill_alpha=0.9 * alpha)
    draw_pill(
        draw,
        785,
        206,
        "OK(APPROVED_ACTION)" if unlocked else "ERR(APPROVAL_REQUIRED)",
        lock_accent,
        alpha=alpha,
    )

    # Proposal box
    draw.rounded_rectangle((655, 248, 1198, 326), radius=10, fill=rgba(BG_PANEL_LIGHT, alpha), outline=rgba(BORDER_DIM, alpha))
    draw.text((675, 260), "Eylem Önerisi: ActionCategory::Financial", font=FONTS["mono_sm"], fill=rgba(AMBER, alpha))
    draw.text((675, 288), 'payload = "transfer:5000TRY:TR001"', font=FONTS["mono"], fill=rgba(WHITE, alpha))

    # Three verification attempts timeline
    attempts = [
        (0.8, "1. Yanlış nonce / eski özet denemesi", "REDDEDİLDİ (UnknownNonce)", CRIMSON),
        (2.1, "2. Değiştirilmiş payload (999999TRY)", "REDDEDİLDİ (PayloadMismatch)", CRIMSON),
        (3.8, "3. BLAKE3(payload || nonce) onayı", "AÇILDI · Nonce tüketildi [OK]", EMERALD),
    ]
    for idx, (st, label, res, col) in enumerate(attempts):
        a_s = ease_out_cubic((local_t - st) / 0.45) * alpha
        if a_s <= 0.02:
            continue
        ay = 352 + idx * 72
        draw.rounded_rectangle(
            (655, ay, 1198, ay + 58),
            radius=10,
            fill=rgba(blend_rgb(BG_DARK, col, 0.14), a_s),
            outline=rgba(col, 0.8 * a_s),
            width=2,
        )
        draw.text((675, ay + 8), label, font=FONTS["small"], fill=rgba(WHITE, a_s))
        draw.text((675, ay + 32), res, font=FONTS["mono_sm"], fill=rgba(col, a_s))

    # Cryptographic digest footer
    digest_hex = "b3:9f4c1a8e72d0...31a7e9c4 (tek kullanımlık)"
    draw.rounded_rectangle((655, 574, 1198, 620), radius=8, fill=rgba(BG_DARK, alpha), outline=rgba(lock_accent, 0.65 * alpha))
    draw_centered_text(draw, 926, 597, digest_hex, FONTS["mono_sm"], rgba(lock_accent, alpha))

    out = apply_glow_layer(canvas, glow, blur_radius=14.0)
    draw_hud(ImageDraw.Draw(out), t, "04 / ANAYASAL ÇEKİRDEK & BLAKE3 KİLİDİ", lock_accent)
    return out


# ---------------------------------------------------------------------------
# Scene 5 (25.5s - 30.0s): Vision & Closing
# ---------------------------------------------------------------------------
def render_scene_5(t: float, local_t: float, dur: float) -> Image.Image:
    canvas = BASE_BG.copy()
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    draw = ImageDraw.Draw(canvas)

    fade_in = ease_out_cubic(local_t / 0.7)
    alpha = fade_in

    cx, cy = WIDTH * 0.5, HEIGHT * 0.42

    # Harmonious orbiting rings representing all 4 pillars
    pillars = [CYAN, EMERALD, VIOLET, AMBER]
    for i, col in enumerate(pillars):
        r = 128 + i * 32
        gdraw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=rgba(col, 0.25 * alpha), width=2)
        ang = local_t * (0.9 + i * 0.25) + i * 1.5
        px = cx + math.cos(ang) * r
        py = cy + math.sin(ang) * r
        gdraw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=rgba(col, 0.9 * alpha))
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=rgba(WHITE, alpha))

    # Hero title with glow
    gdraw.ellipse((cx - 190, cy - 60, cx + 190, cy + 60), fill=rgba(CYAN, 0.18 * alpha))
    draw_centered_text(draw, cx, cy - 16, "CONSIDER", FONTS["hero"], rgba(WHITE, alpha))
    draw_centered_text(
        draw,
        cx,
        cy + 46,
        "Hibrit Bilişsel Bellek & Tam Çift Yönlü Ajan Çekirdeği",
        FONTS["h2"],
        rgba(CYAN, alpha),
    )

    # Poetic summary lines
    tag_a = ease_out_cubic((local_t - 0.6) / 0.8)
    draw_centered_text(
        draw,
        cx,
        HEIGHT - 168,
        "Unutmayan değil, olgunlaştıran bellek. Söz kesmeyen ama tehlikede durduran refleks.",
        FONTS["body"],
        rgba(WHITE, tag_a),
    )

    badges = [
        (WIDTH * 0.5 - 320, "RUST · ZERO-GC", CYAN),
        (WIDTH * 0.5 - 110, "80 MS FULL-DUPLEX", EMERALD),
        (WIDTH * 0.5 + 115, "CIRCUIT BREAKER", CRIMSON),
        (WIDTH * 0.5 + 325, "BLAKE3 INTERLOCK", AMBER),
    ]
    for bx, txt, col in badges:
        draw_pill(draw, bx, HEIGHT - 110, txt, col, alpha=tag_a, pad_x=14, pad_y=6)

    draw_centered_text(
        draw,
        cx,
        HEIGHT - 54,
        "github.com/Alyhnte/consider  ·  cargo test (13/13 PASS)",
        FONTS["mono"],
        rgba(SLATE, tag_a),
    )

    out = apply_glow_layer(canvas, glow, blur_radius=18.0)
    draw_hud(ImageDraw.Draw(out), t, "05 / CONSIDER · RUST ÇEKİRDEK", EMERALD)
    return out


# ---------------------------------------------------------------------------
# Frame Router
# ---------------------------------------------------------------------------
def render_frame(frame_idx: int) -> Image.Image:
    t = frame_idx / FPS
    if t < 5.5:
        return render_scene_1(t, t, 5.5)
    if t < 12.5:
        return render_scene_2(t, t - 5.5, 7.0)
    if t < 19.5:
        return render_scene_3(t, t - 12.5, 7.0)
    if t < 25.5:
        return render_scene_4(t, t - 19.5, 6.0)
    return render_scene_5(t, t - 25.5, 4.5)


# ---------------------------------------------------------------------------
# Programmatic Ambient + UI Audio Synthesizer (100% NumPy)
# ---------------------------------------------------------------------------
def synthesize_audio(wav_path: Path) -> None:
    sr = 44100
    n_samples = int(sr * DURATION_SEC)
    t = np.linspace(0.0, DURATION_SEC, n_samples, endpoint=False, dtype=np.float64)

    # Warm futuristic ambient chord pad (D minor 9 -> F major 7 -> A minor 9)
    pad = np.zeros(n_samples, dtype=np.float64)
    freqs = [146.83, 220.00, 261.63, 329.63, 440.00]  # D3, A3, C4, E4, A4
    for idx, f in enumerate(freqs):
        lfo = 0.75 + 0.25 * np.sin(2.0 * np.pi * (0.12 + idx * 0.04) * t)
        pad += (0.045 / (1.0 + 0.2 * idx)) * lfo * np.sin(2.0 * np.pi * f * t)

    # Subtle 80 ms rhythmic pulse ticks (soft low click every 0.32s = 4 cognitive ticks)
    beat_period = 0.32
    phase = np.mod(t, beat_period)
    tick_env = np.exp(-phase * 55.0)
    tick_sig = 0.04 * tick_env * np.sin(2.0 * np.pi * 660.0 * phase)

    # Scene-specific sonic accents
    fx = np.zeros(n_samples, dtype=np.float64)

    def add_tone(start_s: float, dur_s: float, freq_start: float, freq_end: float, amp: float) -> None:
        i0 = max(0, int(start_s * sr))
        i1 = min(n_samples, int((start_s + dur_s) * sr))
        if i1 <= i0:
            return
        lt = np.linspace(0.0, dur_s, i1 - i0, endpoint=False)
        env = np.sin(np.pi * lt / dur_s) ** 1.5
        inst_f = np.linspace(freq_start, freq_end, i1 - i0)
        ph = 2.0 * np.pi * np.cumsum(inst_f) / sr
        fx[i0:i1] += amp * env * np.sin(ph)

    # FastPath ping (2x2)
    add_tone(6.2, 0.35, 587.33, 880.0, 0.12)
    # Promotion chord (347x82 -> FastPath)
    add_tone(10.2, 0.7, 523.25, 523.25, 0.09)
    add_tone(10.3, 0.7, 659.25, 659.25, 0.09)
    add_tone(10.4, 0.8, 783.99, 783.99, 0.09)
    # Emergency Interrupt crisp dual alert pulse (Scene 3, 15.8s)
    add_tone(15.8, 0.22, 987.77, 880.0, 0.16)
    add_tone(16.1, 0.28, 1174.66, 987.77, 0.16)
    # BLAKE3 Vault Unlock crystalline chord (Scene 4, 23.3s)
    add_tone(23.3, 0.9, 587.33, 587.33, 0.10)
    add_tone(23.4, 0.9, 880.00, 880.00, 0.10)
    add_tone(23.5, 1.1, 1174.66, 1174.66, 0.10)

    mix = pad + tick_sig + fx
    # Gentle fade-in and fade-out
    fade_in_n = int(1.0 * sr)
    fade_out_n = int(1.8 * sr)
    mix[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n)
    mix[-fade_out_n:] *= np.linspace(1.0, 0.0, fade_out_n)

    # Normalize safely
    peak = np.max(np.abs(mix)) + 1e-9
    mix = np.clip(mix / max(peak, 0.9) * 0.78, -1.0, 1.0)
    pcm = (mix * 32767.0).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assets_dir = repo_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    mp4_path = assets_dir / "consider-showcase.mp4"
    gif_path = assets_dir / "consider-preview.gif"
    poster_path = assets_dir / "consider-poster.png"

    with tempfile.TemporaryDirectory(prefix="consider_video_") as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "soundtrack.wav"
        print("[1/4] Synthesizing ambient + UI audio track...", flush=True)
        synthesize_audio(wav_path)

        print(f"[2/4] Rendering {TOTAL_FRAMES} frames ({WIDTH}x{HEIGHT} @ {FPS}fps) directly to ffmpeg...", flush=True)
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
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(mp4_path),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        for frame_idx in range(TOTAL_FRAMES):
            img = render_frame(frame_idx).convert("RGB")
            if frame_idx == 80:
                img.save(poster_path, optimize=True)
            proc.stdin.write(img.tobytes())
            if (frame_idx + 1) % 150 == 0 or frame_idx == TOTAL_FRAMES - 1:
                print(f"      frame {frame_idx + 1}/{TOTAL_FRAMES}", flush=True)

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")

        print("[3/4] Generating lightweight animated GIF preview for README...", flush=True)
        palette_path = tmp_dir / "palette.png"
        vf_scale = "fps=10,scale=640:-1:flags=lanczos"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp4_path), "-vf", f"{vf_scale},palettegen=max_colors=128", str(palette_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(mp4_path),
                "-i",
                str(palette_path),
                "-lavfi",
                f"{vf_scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=4",
                str(gif_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    print("[4/4] Done!")
    for p in (mp4_path, gif_path, poster_path):
        size_kb = os.path.getsize(p) / 1024.0
        print(f"      {p.name}: {size_kb:.1f} KB")


if __name__ == "__main__":
    main()
