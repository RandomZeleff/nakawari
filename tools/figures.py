# Figures of the README and docs (assets/*.svg), in English and French, from one source so both stay in sync.
#   python tools/figures.py
# Numbers come from the lab notebook (docs/lab-notebook.fr.md): RTX 4060, f16, WebGPU in Chrome unless stated.
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets')
BG, CARD, LINE = '#0e1024', '#171a36', '#2a2e55'
TEXT, MUTED = '#f5f3fa', '#a9a6c4'
SAKURA, SKY, LILAC = '#ff8fb8', '#7dd3fc', '#b9a2ff'
SANS = "Segoe UI, Helvetica Neue, Helvetica, Arial, sans-serif"
JP = "Yu Gothic, Hiragino Sans, Noto Sans JP, Meiryo, sans-serif"


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{esc(title)}" font-family="{SANS}">\n<title>{esc(title)}</title>\n'
            f'<rect width="{w}" height="{h}" rx="18" fill="{BG}"/>\n{body}</svg>\n')


def text(x, y, s, size=15, fill=TEXT, weight=400, anchor='start', family=None, opacity=None):
    fam = f' font-family="{family}"' if family else ''
    op = f' opacity="{opacity}"' if opacity else ''
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}"{fam}{op}>{esc(s)}</text>\n')


def box(x, y, w, h, stroke=LINE, fill=CARD, rx=8, dash=None, sw=1.5):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>\n'


def arrow(x1, y1, x2, y2, color=MUTED):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2" '
            f'marker-end="url(#head)"/>\n')


DEFS = (f'<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker></defs>\n')


# ------------------------------------------------------------------ logo: the animator's spacing chart
def mark(x=0, y=0, s=1.0, bg=True):
    """Two key drawings (white rings) on an arc, the in-betweens between them; the middle one is the nakawari."""
    g = f'<g transform="translate({x} {y}) scale({s})">\n'
    if bg:
        g += f'<rect width="128" height="128" rx="30" fill="{BG}"/>\n'
    g += f'<path d="M26 94 Q64 6 102 94" fill="none" stroke="{SKY}" stroke-width="2.5" stroke-dasharray="3 6" stroke-linecap="round" opacity="0.6"/>\n'
    g += f'<line x1="22" y1="114" x2="106" y2="114" stroke="{MUTED}" stroke-width="2.5" stroke-linecap="round" opacity="0.7"/>\n'
    for tx, th in ((26, 10), (45, 6), (64, 8), (83, 6), (102, 10)):
        g += f'<line x1="{tx}" y1="{114 - th / 2}" x2="{tx}" y2="{114 + th / 2}" stroke="{MUTED if th < 8 else TEXT}" stroke-width="2.5" stroke-linecap="round"/>\n'
    g += f'<circle cx="45" cy="61" r="7.5" fill="{SKY}" opacity="0.85"/>\n<circle cx="83" cy="61" r="7.5" fill="{SKY}" opacity="0.85"/>\n'
    g += f'<circle cx="64" cy="50" r="11" fill="{SAKURA}"/>\n'
    g += f'<circle cx="26" cy="94" r="11" fill="{BG}" stroke="{TEXT}" stroke-width="4"/>\n'
    g += f'<circle cx="102" cy="94" r="11" fill="{BG}" stroke="{TEXT}" stroke-width="4"/>\n'
    return g + '</g>\n'


def logo():
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128" role="img" '
            f'aria-label="Nakawari"><title>Nakawari</title>\n{mark()}</svg>\n')


def banner():
    body = mark(56, 46, 1.25, bg=False)
    body += text(250, 150, 'Nakawari', 84, TEXT, 700)
    body += text(640, 150, '中割り', 52, SAKURA, 700, family=JP)
    body += text(254, 196, 'anime frame interpolation · WebGPU', 22, MUTED)
    return svg(900, 260, body, 'Nakawari')


# ------------------------------------------------------------------ pipeline
L = {
    'en': {
        'p_title': 'How Nakawari draws an in-between frame',
        'a': 'Frame A', 'b': 'Frame B', 'key': 'key drawing',
        'pair': 'Once per pair of drawings', 'each': 'For every in-between time t',
        'feat': 'FeatureNet', 'feat2': 'multi-scale features of A and B',
        'flow': 'NeuFlow v2 motion', 'flow2': 'A→B and B→A · replaces GMFlow, 12× faster',
        'metric': 'MetricNet', 'metric2': 'who is in front (occlusion weights)',
        'splat': 'Forward splatting to t', 'splat2': 'both frames pushed along the motion',
        'rife': 'RIFE 4.25 lite guide', 'rife2': 'a cheap half-resolution in-between',
        'fuse': 'Light fusion (GridNet 20/40/64)', 'fuse2': '7.8× less compute · only on hard tiles',
        'out': 'In-between at t', 'cost_pair': '≈ 75 ms per pair', 'cost_each': '≈ 41 ms per in-between',
        'foot': '1920×1152, f16, RTX 4060, WebGPU in Chrome. Anime is drawn on 2s and 3s: ≈ 8 pairs feed ≈ 56 in-betweens per second at 60 fps.',
    },
    'fr': {
        'p_title': 'Comment Nakawari dessine une image intermédiaire',
        'a': 'Image A', 'b': 'Image B', 'key': 'dessin clé',
        'pair': 'Une fois par paire de dessins', 'each': 'Pour chaque instant intermédiaire t',
        'feat': 'FeatureNet', 'feat2': 'caractéristiques de A et B à plusieurs échelles',
        'flow': 'Mouvement NeuFlow v2', 'flow2': 'A→B et B→A · remplace GMFlow, 12× plus rapide',
        'metric': 'MetricNet', 'metric2': 'qui passe devant (poids d’occlusion)',
        'splat': 'Splatting vers t', 'splat2': 'les deux images poussées le long du mouvement',
        'rife': 'Guide RIFE 4.25 lite', 'rife2': 'une image intermédiaire bon marché, demi-taille',
        'fuse': 'Fusion allégée (GridNet 20/40/64)', 'fuse2': '7,8× moins de calcul · tuiles difficiles seulement',
        'out': 'Image au temps t', 'cost_pair': '≈ 75 ms par paire', 'cost_each': '≈ 41 ms par image ajoutée',
        'foot': '1920×1152, f16, RTX 4060, WebGPU dans Chrome. L’anime est dessiné en 2 et en 3 : ≈ 8 paires donnent ≈ 56 images ajoutées par seconde à 60 i/s.',
    },
}


def pipeline(t):
    b = DEFS + text(30, 44, t['p_title'], 22, TEXT, 700)
    for (y, lab) in ((110, t['a']), (300, t['b'])):
        b += box(30, y, 120, 76, TEXT, CARD, 8, sw=2)
        b += text(90, y + 34, lab, 17, TEXT, 700, 'middle') + text(90, y + 56, t['key'], 13, MUTED, 400, 'middle')
    # once per pair
    b += box(190, 76, 370, 330, LILAC, 'none', 12, '6 6')
    b += text(206, 100, t['pair'], 14, LILAC, 700)
    rows = ((t['feat'], t['feat2'], LINE), (t['flow'], t['flow2'], SKY), (t['metric'], t['metric2'], LINE))
    for i, (h, s, c) in enumerate(rows):
        y = 116 + i * 88
        b += box(210, y, 330, 66, c, CARD, 8, sw=2 if c != LINE else 1.5)
        b += text(226, y + 28, h, 16, SKY if c == SKY else TEXT, 700) + text(226, y + 50, s, 13, MUTED)
    b += text(375, 396, t['cost_pair'], 13, LILAC, 600, 'middle')
    b += arrow(150, 148, 206, 180) + arrow(150, 338, 206, 300)
    # per in-between
    b += box(600, 76, 370, 330, SAKURA, 'none', 12, '6 6')
    b += text(616, 100, t['each'], 14, SAKURA, 700)
    rows = ((t['splat'], t['splat2'], LINE), (t['rife'], t['rife2'], LINE), (t['fuse'], t['fuse2'], SAKURA))
    for i, (h, s, c) in enumerate(rows):
        y = 116 + i * 88
        b += box(620, y, 330, 66, c, CARD, 8, sw=2 if c != LINE else 1.5)
        b += text(636, y + 28, h, 16, SAKURA if c == SAKURA else TEXT, 700) + text(636, y + 50, s, 13, MUTED)
        if i < 2:
            b += arrow(785, y + 66, 785, y + 86)
    b += text(785, 396, t['cost_each'], 13, SAKURA, 600, 'middle')
    b += arrow(560, 240, 598, 240)
    # output
    b += box(680, 432, 210, 56, SAKURA, CARD, 8, sw=2)
    b += text(785, 466, t['out'], 16, TEXT, 700, 'middle')
    b += arrow(785, 406, 785, 430)
    b += text(30, 526, t['foot'], 12.5, MUTED)
    return svg(1000, 550, b, t['p_title'])


# ------------------------------------------------------------------ selective fusion
S = {
    'en': {
        'title': 'Selective fusion: heavy work only where it is needed',
        'frame': 'One in-between, cut into tiles',
        'l1': 'Easy tile: the two splatted frames agree.', 'l1b': 'A cheap blend weighted by MetricNet is enough.',
        'l2': 'Hard tile: they disagree (score > 0.12).', 'l2b': 'Only these go through the fusion network.',
        's1': '≈ 55 % of tiles fused on the benchmark, ≈ 90 % in fight scenes',
        's2': 'Same image to the eye, full renders 18 to 27 % faster',
        'easy': 'easy', 'hard': 'hard',
    },
    'fr': {
        'title': 'Fusion sélective : le travail lourd seulement là où il sert',
        'frame': 'Une image intermédiaire, découpée en tuiles',
        'l1': 'Tuile facile : les deux images poussées sont d’accord.', 'l1b': 'Un mélange pondéré par MetricNet suffit.',
        'l2': 'Tuile difficile : elles divergent (score > 0,12).', 'l2b': 'Seules celles-là passent par la fusion.',
        's1': '≈ 55 % des tuiles fusionnées sur le banc, ≈ 90 % dans les combats',
        's2': 'Même image à l’œil, rendus complets 18 à 27 % plus courts',
        'easy': 'facile', 'hard': 'difficile',
    },
}
HARD = {(3, 1), (4, 1), (3, 2), (4, 2), (5, 2), (2, 3), (3, 3), (4, 3), (5, 3), (3, 4), (4, 4), (6, 0), (7, 0)}


def selective(t):
    b = text(30, 44, t['title'], 22, TEXT, 700) + text(30, 80, t['frame'], 14, MUTED)
    cols, rows, tw, th, x0, y0 = 8, 5, 48, 40, 30, 96
    for r in range(rows):
        for c in range(cols):
            hard = (c, r) in HARD
            b += (f'<rect x="{x0 + c * tw + 2}" y="{y0 + r * th + 2}" width="{tw - 4}" height="{th - 4}" rx="4" '
                  f'fill="{SAKURA if hard else SKY}" opacity="{0.85 if hard else 0.16}"/>\n')
    # a character silhouette moving across the hard tiles (a simple bust shape)
    b += f'<g fill="none" stroke="{TEXT}" stroke-width="2.5" opacity="0.9"><circle cx="{x0 + 4 * tw}" cy="{y0 + 78}" r="28"/>'
    b += f'<path d="M{x0 + 2.6 * tw} {y0 + 5 * th - 2} Q{x0 + 4 * tw} {y0 + 112} {x0 + 5.4 * tw} {y0 + 5 * th - 2}"/></g>\n'
    b += f'<path d="M{x0 + 6.2 * tw} {y0 + 22} l40 -8" stroke="{TEXT}" stroke-width="2.5" opacity="0.9"/>\n'
    x = 450
    b += f'<rect x="{x}" y="104" width="18" height="18" rx="4" fill="{SKY}" opacity="0.3"/>' + text(x + 30, 118, t['l1'], 15, TEXT, 600) + text(x + 30, 140, t['l1b'], 14, MUTED)
    b += f'<rect x="{x}" y="170" width="18" height="18" rx="4" fill="{SAKURA}"/>' + text(x + 30, 184, t['l2'], 15, TEXT, 600) + text(x + 30, 206, t['l2b'], 14, MUTED)
    b += f'<line x1="{x}" y1="236" x2="960" y2="236" stroke="{LINE}"/>\n'
    b += text(x, 266, t['s1'], 14.5, TEXT) + text(x, 292, t['s2'], 14.5, SAKURA, 600)
    return svg(1000, 330, b, t['title'])


# ------------------------------------------------------------------ benchmarks
B = {
    'en': {
        'title': 'Better and cheaper than the model it comes from',
        'q': 'Quality: PSNR on 63 anime triplets (dB, higher is better)', 'c': 'Cost per in-between frame (ms, lower is better)',
        'axis': 'axis starts at 18 dB',
        'rife': 'RIFE 4.25 lite', 'gmfss': 'GMFSS (original)', 'slim': 'First light fusion', 'nk': 'Nakawari',
        'foot': 'Same 63 ground-truth triplets cut from anime episodes (the middle frame is hidden and predicted). 1920×1152, f16, RTX 4060, WebGPU.',
    },
    'fr': {
        'title': 'Meilleur et moins cher que le modèle dont il vient',
        'q': 'Qualité : PSNR sur 63 triplets d’anime (dB, plus haut = mieux)', 'c': 'Coût par image ajoutée (ms, plus bas = mieux)',
        'axis': 'l’axe commence à 18 dB',
        'rife': 'RIFE 4.25 lite', 'gmfss': 'GMFSS (d’origine)', 'slim': 'Première fusion allégée', 'nk': 'Nakawari',
        'foot': 'Mêmes 63 triplets de référence tirés d’épisodes d’anime (l’image du milieu est cachée puis prédite). 1920×1152, f16, RTX 4060, WebGPU.',
    },
}


def fmt(v, lang, d=2):
    s = f'{v:.{d}f}'
    return s.replace('.', ',') if lang == 'fr' else s


def benchmarks(t, lang):
    b = text(30, 44, t['title'], 22, TEXT, 700)
    # quality
    b += text(30, 84, t['q'], 14, MUTED)
    q = ((t['rife'], 19.15, LINE), (t['gmfss'], 20.66, LILAC), (t['slim'], 20.68, LILAC), (t['nk'], 21.22, SAKURA))
    for i, (n, v, c) in enumerate(q):
        y = 104 + i * 46
        w = (v - 18) / (21.5 - 18) * 250
        b += text(30, y + 22, n, 14, TEXT, 700 if c == SAKURA else 400)
        b += f'<rect x="200" y="{y + 6}" width="{w:.1f}" height="24" rx="4" fill="{c if c != LINE else MUTED}" opacity="{1 if c == SAKURA else 0.75}"/>\n'
        b += text(200 + w + 8, y + 23, fmt(v, lang), 14, SAKURA if c == SAKURA else TEXT, 700)
    b += text(200, 300, t['axis'], 12, MUTED)
    # cost
    b += text(530, 84, t['c'], 14, MUTED)
    cst = ((t['gmfss'], 267, LILAC), (t['slim'], 81, LILAC), (t['nk'], 41, SAKURA))
    for i, (n, v, c) in enumerate(cst):
        y = 104 + i * 46
        w = v / 267 * 220
        b += text(530, y + 22, n, 14, TEXT, 700 if c == SAKURA else 400)
        b += f'<rect x="710" y="{y + 6}" width="{w:.1f}" height="24" rx="4" fill="{c}" opacity="{1 if c == SAKURA else 0.75}"/>\n'
        b += text(710 + w + 8, y + 23, f'{v} ms', 14, SAKURA if c == SAKURA else TEXT, 700)
    b += text(30, 336, t['foot'], 12.5, MUTED)
    return svg(1000, 360, b, t['title'])


# ------------------------------------------------------------------ speed journey
V = {
    'en': {
        'title': '10 seconds of anime to 60 fps: from 3 minutes to 25 seconds',
        'sub': 'Kira Studio in Chrome: 1080p source to 4K 60 fps, RTX 4060 (measured on different days, December 2026)',
        'r': [('GMFSS, straight WebGPU port', 174), ('First light fusion (slim3)', 81.5),
              ('Nakawari: NeuFlow v2 + selective fusion', 41.8), ('… working at 720p, then Anime4K to 4K', 25.4)],
        'nat': 'Native lab app (Rust + TensorRT for RTX + CUDA), interpolation only, same render:',
        'nat2': 'Chrome ≈ 21 s → native 13.0 s (pair 83 → 22.5 ms)', 'unit': 's',
    },
    'fr': {
        'title': '10 secondes d’anime en 60 i/s : de 3 minutes à 25 secondes',
        'sub': 'Kira Studio dans Chrome : source 1080p vers 4K 60 i/s, RTX 4060 (mesures de différents jours, décembre 2026)',
        'r': [('GMFSS, port WebGPU direct', 174), ('Première fusion allégée (slim3)', 81.5),
              ('Nakawari : NeuFlow v2 + fusion sélective', 41.8), ('… en travaillant en 720p, puis Anime4K en 4K', 25.4)],
        'nat': 'Application native du labo (Rust + TensorRT for RTX + CUDA), interpolation seule, même rendu :',
        'nat2': 'Chrome ≈ 21 s → natif 13,0 s (paire 83 → 22,5 ms)', 'unit': 's',
    },
}


def speed(t, lang):
    b = text(30, 44, t['title'], 22, TEXT, 700) + text(30, 70, t['sub'], 13, MUTED)
    cols = (MUTED, LILAC, SAKURA, SAKURA)
    for i, ((n, v), c) in enumerate(zip(t['r'], cols)):
        y = 92 + i * 46
        w = v / 174 * 520
        b += text(30, y + 22, n, 14, TEXT, 700 if i >= 2 else 400)
        b += f'<rect x="360" y="{y + 6}" width="{w:.1f}" height="24" rx="4" fill="{c}" opacity="{1 if i >= 2 else 0.7}"/>\n'
        b += text(360 + w + 8, y + 23, f'{fmt(v, lang, 1 if v % 1 else 0)} {t["unit"]}', 14, SAKURA if i >= 2 else TEXT, 700)
    b += f'<line x1="30" y1="290" x2="970" y2="290" stroke="{LINE}"/>\n'
    b += text(30, 318, t['nat'], 14, MUTED) + text(30, 344, t['nat2'], 15, SKY, 700)
    return svg(1000, 370, b, t['title'])


def write(name, content):
    with open(os.path.join(OUT, name), 'w', encoding='utf-8', newline='\n') as f:
        f.write(content)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    write('logo.svg', logo())
    write('banner.svg', banner())
    for lang in ('en', 'fr'):
        sfx = '' if lang == 'en' else '.fr'
        write(f'pipeline{sfx}.svg', pipeline(L[lang]))
        write(f'selective-fusion{sfx}.svg', selective(S[lang]))
        write(f'benchmarks{sfx}.svg', benchmarks(B[lang], lang))
        write(f'speed{sfx}.svg', speed(V[lang], lang))
    print('assets/: ' + ', '.join(sorted(os.listdir(OUT))))
