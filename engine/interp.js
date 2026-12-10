// Interpolation d'images (fluidité), 2e version : images intermédiaires calculées sur GPU entre deux images réelles.
//
// Par paire d'images A → B (push) :
//   1. pyramide de luminance (≤ 540 lignes, puis moitiés) ;
//   2. mouvement par blocs 8×8 (fenêtre 12×12), du plus grossier au plus fin, dans les deux sens, au quart de pixel ;
//   3. champ lissé (médiane 3×3) + cohérence aller-retour (occlusions) ;
//   4. « garde-fou » de l'image entière : si trop de zones en mouvement sont incertaines (changement de plan,
//      mouvement chaotique), on montre l'image réelle la plus proche au lieu d'une image ratée.
// Par image intermédiaire au temps t (render) :
//   5. pour chaque pixel, on teste les vecteurs des blocs voisins (aller et retour) et on garde celui pour lequel
//      A et B, déplacés jusqu'au temps t, se ressemblent le plus (pas de bord de bloc qui déchire les contours) ;
//   6. mélange A/B pondéré par la fiabilité de chaque côté : une zone cachée d'un côté vient de l'autre.
//
// Occlusions (halo « d'eau » autour d'un personnage qui bouge) : un champ de mouvement par pixel, dans les deux sens
// (pix), dit pour chaque vecteur candidat si le point d'origine dans A et le point d'arrivée dans B bougent vraiment
// avec lui. Un décor découvert n'est visible que dans B, un décor recouvert que dans A : la couleur vient alors du
// seul côté qui le voit, au lieu d'un fondu de deux positions. Pour choisir le bon mouvement d'un décor découvert
// (absent de A, donc non mesurable sur la paire), on regarde plus loin : l'image suivante C (B → C) et la précédente
// Z (Z → A), disponibles grâce au retard d'affichage. Les champs de chaque paire sont gardés (4 paires) et réutilisés
// par les paires voisines. Un dessin qui change sur place (clignement, nouveau dessin) n'a pas de mouvement : ces
// zones (points perdus des deux côtés) passent en fondu simple, au lieu de se déchirer.
//
// Contre les déchirures (même principe que les interpolateurs des téléviseurs et SVP) :
//   - le champ par pixel est lissé par une médiane vectorielle (vmed) : un pixel isolé prend le vecteur de ses voisins,
//     un vrai contour est gardé ;
//   - compose mélange les images compensées par les 4 vecteurs voisins (blocs chevauchants) au lieu d'en choisir un :
//     un vecteur douteux floute un peu au lieu de couper net ;
//   - masque d'artefacts : là où le mouvement n'est pas compris (A et B déplacés restent différents même à un pixel
//     près, ou vecteurs voisins éclatés : bouche qui parle, mèches qui se déforment, effets), la zone entière passe en
//     fondu simple. Un léger dédoublement se remarque beaucoup moins que des éclats qui scintillent.
//
// Différence avec la 1re version (retirée en 0.5, effet « Twixtor ») : choix du vecteur pixel par pixel à l'instant t,
// fiabilité par côté, garde-fou global.
//
// Images tenues (anime dessiné « en 2 » ou « en 3 » : le même dessin sur 2 ou 3 images de suite) : chaque image poussée
// est comparée à la précédente sur GPU ; une doublure n'est pas gardée, on interpole entre deux dessins différents,
// sur la durée réelle qui les sépare (au plus « span » ; au-delà, l'image reste fixe puis la transition commence).
// Mesuré sur des bandes-annonces 1080p (JJK, Frieren, Demon Slayer) : ~20 % des plans en mouvement sont tenus sur
// toute l'image ; ~25 % sont mixtes (personnage en 2 sur un décor qui bouge à chaque image), non traités ici : aucune
// image n'y est une doublure, ils restent interpolés image par image comme avant.
// Retard : pour lisser un dessin tenu n images, il faut l'image n images plus tard ; le lecteur affiche donc avec
// jusqu'à 3 images de retard et retarde le son d'autant (décision produit : synchro image/son conservée).
//
// Sans DOM ni API chrome.* : utilisé par l'extension et le banc de mesure (test/interp.html).
(() => {
  'use strict';
  const UPS = (globalThis.UPS = globalThis.UPS || {});

  const VS = /* wgsl */ `
struct VSOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VSOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VSOut;
  o.pos = vec4f(p[vi], 0.0, 1.0);
  o.uv = vec2f((p[vi].x + 1.0) * 0.5, (1.0 - p[vi].y) * 0.5);
  return o;
}
`;

  // Luminance de l'image d'entrée, réduite à la taille du niveau 0 (4 échantillons : moyenne d'une zone ≈ 2×2 texels).
  const luma = /* wgsl */ `${VS}
struct LU { size: vec2f, pad: vec2f };
@group(0) @binding(0) var<uniform> lu: LU;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
fn y(uv: vec2f) -> f32 { return dot(textureSampleLevel(src, smp, uv, 0.0).rgb, vec3f(0.299, 0.587, 0.114)); }
@fragment fn fs(v: VSOut) -> @location(0) vec4f {
  let q = 0.25 / lu.size;
  let s = y(v.uv + vec2f(-q.x, -q.y)) + y(v.uv + vec2f(q.x, -q.y)) + y(v.uv + vec2f(-q.x, q.y)) + y(v.uv + vec2f(q.x, q.y));
  return vec4f(s * 0.25, 0.0, 0.0, 1.0);
}
`;

  const half = /* wgsl */ `${VS}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@fragment fn fs(v: VSOut) -> @location(0) vec4f {
  return vec4f(textureSampleLevel(src, smp, v.uv, 0.0).r, 0.0, 0.0, 1.0);
}
`;

  // Recherche de mouvement : bloc 8×8 comparé sur une fenêtre 12×12 (2 px de marge, champ plus stable).
  // Sortie : (vx, vy, coût, 1), en pixels du niveau.
  const me = /* wgsl */ `${VS}
struct MU { size: vec2f, prevGrid: vec2f, radius: f32, finest: f32, hasPrev: f32, lambda: f32, gscale: f32, hasGlob: f32, pad: vec2f };
@group(0) @binding(0) var<uniform> mu: MU;
@group(0) @binding(1) var la: texture_2d<f32>;
@group(0) @binding(2) var lb: texture_2d<f32>;
@group(0) @binding(3) var prev: texture_2d<f32>;
@group(0) @binding(4) var smp: sampler;
@group(0) @binding(5) var glob: texture_2d<f32>;

var<private> blk: array<f32, 144>;
var<private> base: vec2f;
var<private> pred: vec2f;
var<private> gv: vec2f;
var<private> best: vec2f;
var<private> bestCost: f32;

fn sad(v: vec2f) -> f32 {
  var s = 0.0;
  for (var j = 0; j < 12; j++) {
    for (var i = 0; i < 12; i++) {
      let p = base + vec2f(f32(i) + 0.5, f32(j) + 0.5) + v;
      s += abs(blk[j * 12 + i] - textureSampleLevel(lb, smp, p / mu.size, 0.0).r);
    }
  }
  return s / 144.0;
}

fn tryVec(c: vec2f) {
  // Légère pénalité d'écart à la prédiction : dans les aplats, le bloc suit son voisinage.
  // Sans texture, tous les vecteurs se valent : le bloc suit alors la caméra (pénalité d'écart, plus faible).
  var cost = sad(c) + mu.lambda * length(c - pred);
  if (mu.hasGlob > 0.5) { cost += mu.lambda * 0.5 * length(c - gv); }
  if (cost < bestCost) { bestCost = cost; best = c; }
}

@fragment fn fs(v: VSOut) -> @location(0) vec4f {
  let b = vec2i(v.pos.xy);
  base = vec2f(b * 8) - vec2f(2.0);
  let mx = vec2i(mu.size) - vec2i(1);
  for (var j = 0; j < 12; j++) {
    for (var i = 0; i < 12; i++) {
      blk[j * 12 + i] = textureLoad(la, clamp(vec2i(base) + vec2i(i, j), vec2i(0), mx), 0).r;
    }
  }
  pred = vec2f(0.0);
  gv = textureLoad(glob, vec2i(0), 0).xy * mu.gscale;
  best = vec2f(0.0);
  bestCost = 1e9;
  if (mu.hasPrev > 0.5) {
    let pb = b / 2;
    let pm = vec2i(mu.prevGrid) - vec2i(1);
    pred = textureLoad(prev, clamp(pb, vec2i(0), pm), 0).xy * 2.0;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        tryVec(textureLoad(prev, clamp(pb + vec2i(dx, dy), vec2i(0), pm), 0).xy * 2.0);
      }
    }
  }
  tryVec(vec2f(0.0));
  // Mouvement de caméra (dominant) : candidat partout, cohérence des décors pendant un panoramique.
  if (mu.hasGlob > 0.5) { tryVec(gv); }
  let c0 = best;
  let r = i32(mu.radius);
  for (var dy = -r; dy <= r; dy++) {
    for (var dx = -r; dx <= r; dx++) {
      if (dx != 0 || dy != 0) { tryVec(c0 + vec2f(f32(dx), f32(dy))); }
    }
  }
  if (mu.finest > 0.5) {
    for (var k = 0; k < 2; k++) {
      let st = select(0.25, 0.5, k == 0);
      let c1 = best;
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
          if (dx != 0 || dy != 0) { tryVec(c1 + vec2f(f32(dx), f32(dy)) * st); }
        }
      }
    }
  }
  return vec4f(best, sad(best), 1.0);
}
`;

  // Médiane 3×3 du champ + cohérence aller-retour. Sortie : (mouvement en px du niveau 0, coût, incohérence en px).
  const post = /* wgsl */ `${VS}
struct PU { grid: vec2f, pad: vec2f };
@group(0) @binding(0) var<uniform> pu: PU;
@group(0) @binding(1) var fwd: texture_2d<f32>;
@group(0) @binding(2) var bwd: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;

fn med9(vals: array<f32, 9>) -> f32 {
  var a = vals;
  for (var i = 1; i < 9; i++) {
    var j = i;
    loop {
      if (j == 0 || a[j - 1] <= a[j]) { break; }
      let t = a[j]; a[j] = a[j - 1]; a[j - 1] = t;
      j--;
    }
  }
  return a[4];
}

@fragment fn fs(v: VSOut) -> @location(0) vec4f {
  let b = vec2i(v.pos.xy);
  let gm = vec2i(pu.grid) - vec2i(1);
  var xs: array<f32, 9>;
  var ys: array<f32, 9>;
  var n = 0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let f = textureLoad(fwd, clamp(b + vec2i(dx, dy), vec2i(0), gm), 0).xy;
      xs[n] = f.x; ys[n] = f.y; n++;
    }
  }
  let m = vec2f(med9(xs), med9(ys));
  let c = (vec2f(b) + 0.5) * 8.0;
  let back = textureSampleLevel(bwd, smp, (c + m) / (pu.grid * 8.0), 0.0).xy;
  let cost = textureLoad(fwd, b, 0).z;
  return vec4f(m, cost, length(m + back));
}
`;

  // Mouvement de caméra : le vecteur partagé par le plus de blocs (à ±0,75 px du niveau), puis moyenne de ces blocs.
  // Calculé sur un niveau grossier (≈ 135 lignes) : peu de blocs, une seule invocation suffit.
  // Sortie : (vx, vy en px du niveau 0, part des blocs qui suivent la caméra, 1).
  const glob = /* wgsl */ `${VS}
struct GL { grid: vec2f, scale: f32, step: f32 };
@group(0) @binding(0) var<uniform> gl: GL;
@group(0) @binding(1) var fld: texture_2d<f32>;
@fragment fn fs(v: VSOut) -> @location(0) vec4f {
  let g = vec2i(gl.grid);
  let st = max(1, i32(gl.step));
  var best = vec2f(0.0);
  var bestN = -1.0;
  for (var cy = st / 2; cy < g.y; cy += st) {
    for (var cx = st / 2; cx < g.x; cx += st) {
      let c = textureLoad(fld, vec2i(cx, cy), 0).xy;
      var n = 0.0;
      for (var y = 0; y < g.y; y++) {
        for (var x = 0; x < g.x; x++) {
          let d = abs(textureLoad(fld, vec2i(x, y), 0).xy - c);
          if (d.x <= 0.75 && d.y <= 0.75) { n += 1.0; }
        }
      }
      if (n > bestN) { bestN = n; best = c; }
    }
  }
  var s = vec2f(0.0);
  var k = 0.0;
  for (var y = 0; y < g.y; y++) {
    for (var x = 0; x < g.x; x++) {
      let f = textureLoad(fld, vec2i(x, y), 0).xy;
      let d = abs(f - best);
      if (d.x <= 0.75 && d.y <= 0.75) { s += f; k += 1.0; }
    }
  }
  return vec4f(s / max(k, 1.0) * gl.scale, bestN / (gl.grid.x * gl.grid.y), 1.0);
}
`;

  // Garde-fou de l'image entière (une seule valeur) : part des blocs en mouvement dont le vecteur est douteux.
  // Sortie : (confiance 0..1, part douteuse, part en mouvement, coût moyen).
  const gate = /* wgsl */ `${VS}
struct GU { grid: vec2f, lo: f32, hi: f32, costThr: f32, inconsThr: f32, moveThr: f32, pad: f32 };
@group(0) @binding(0) var<uniform> gu: GU;
@group(0) @binding(1) var ff: texture_2d<f32>;
@fragment fn fs(v: VSOut) -> @location(0) vec4f {
  let g = vec2i(gu.grid);
  var nMov = 0.0;
  var nBad = 0.0;
  var cost = 0.0;
  for (var y = 0; y < g.y; y++) {
    for (var x = 0; x < g.x; x++) {
      let f = textureLoad(ff, vec2i(x, y), 0);
      cost += f.z;
      let moving = length(f.xy) > gu.moveThr || f.z > gu.costThr;
      if (moving) {
        nMov += 1.0;
        if (f.z > gu.costThr || f.w > gu.inconsThr) { nBad += 1.0; }
      }
    }
  }
  let total = gu.grid.x * gu.grid.y;
  let frac = nBad / total;
  return vec4f(1.0 - smoothstep(gu.lo, gu.hi, frac), frac, nMov / total, cost / total);
}
`;

  // Test de doublure, 1/2 : écart moyen de luminance par bloc de 16×16 entre l'image poussée et la précédente
  // (niveau ≈ 270 lignes : le grain de compression s'y moyenne, un clignement d'œil reste visible).
  const diff = /* wgsl */ `${VS}
@group(0) @binding(0) var la: texture_2d<f32>;
@group(0) @binding(1) var lb: texture_2d<f32>;
@fragment fn fs(v: VSOut) -> @location(0) vec4f {
  let o = vec2i(v.pos.xy) * 16;
  let mx = vec2i(textureDimensions(la)) - vec2i(1);
  var s = 0.0;
  var n = 0.0;
  for (var j = 0; j < 16; j++) {
    for (var i = 0; i < 16; i++) {
      let p = o + vec2i(i, j);
      if (p.x <= mx.x && p.y <= mx.y) {
        s += abs(textureLoad(la, p, 0).r - textureLoad(lb, p, 0).r);
        n += 1.0;
      }
    }
  }
  return vec4f(s / max(n, 1.0), 0.0, 0.0, 1.0);
}
`;

  // Test de doublure, 2/2 : part des blocs qui ont changé. Sortie : (part changée, écart moyen, 0, 1).
  const dupc = /* wgsl */ `${VS}
struct DU { thr: f32, pad: f32, pad2: vec2f };
@group(0) @binding(0) var<uniform> du: DU;
@group(0) @binding(1) var d: texture_2d<f32>;
@fragment fn fs(v: VSOut) -> @location(0) vec4f {
  let g = vec2i(textureDimensions(d));
  var nc = 0.0;
  var s = 0.0;
  for (var y = 0; y < g.y; y++) {
    for (var x = 0; x < g.x; x++) {
      let e = textureLoad(d, vec2i(x, y), 0).r;
      s += e;
      if (e > du.thr) { nc += 1.0; }
    }
  }
  let total = f32(g.x * g.y);
  return vec4f(nc / total, s / total, 0.0, 1.0);
}
`;

  // Mouvement de chaque pixel d'une image clé (niveau 0) vers l'autre : parmi les vecteurs des blocs voisins, celui
  // qui fait le mieux correspondre le voisinage 3×3 du pixel. Les blocs (8×8) mélangent personnage et décor près des
  // contours ; ce champ-ci sépare les deux, et sert à savoir qui est visible où (occlusions, voir mid).
  // gsign : +1 pour A → B, -1 pour B → A (le mouvement de caméra est mesuré de A vers B).
  // Sortie : (vx, vy, écart du meilleur vecteur, relief = écart max - min de la luminance 3×3 ; un aplat n'a pas de
  // mouvement mesurable, il ne dira jamais qu'il est caché).
  const pix = /* wgsl */ `${VS}
struct PX { l0: vec2f, grid: vec2f, gsign: f32, pad: f32, pad2: vec2f };
@group(0) @binding(0) var<uniform> px: PX;
@group(0) @binding(1) var la: texture_2d<f32>;
@group(0) @binding(2) var lb: texture_2d<f32>;
@group(0) @binding(3) var fld: texture_2d<f32>;
@group(0) @binding(4) var smp: sampler;
@group(0) @binding(5) var glob: texture_2d<f32>;

var<private> ctr: array<f32, 9>;
var<private> p: vec2f;
var<private> best: vec2f;
var<private> bestE: f32;

fn tryVec(v: vec2f, bias: f32) {
  var s = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      s += abs(ctr[(j + 1) * 3 + i + 1] - textureSampleLevel(lb, smp, (p + v + vec2f(f32(i), f32(j))) / px.l0, 0.0).r);
    }
  }
  let e = s / 9.0 + bias;
  if (e < bestE) { bestE = e; best = v; }
}

fn blockVec(q: vec2i, bias: f32) {
  let m = textureLoad(fld, q, 0);
  tryVec(m.xy, bias + 0.02 * smoothstep(1.0, 3.0, m.w));
}

@fragment fn fs(vo: VSOut) -> @location(0) vec4f {
  p = vo.pos.xy;
  let pi = vec2i(p);
  let lm = vec2i(px.l0) - vec2i(1);
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      ctr[(j + 1) * 3 + i + 1] = textureLoad(la, clamp(pi + vec2i(i, j), vec2i(0), lm), 0).r;
    }
  }
  let b = vec2i(p / 8.0);
  let gm = vec2i(px.grid) - vec2i(1);
  bestE = 1e9;
  best = vec2f(0.0);
  // Dans un aplat, tous les vecteurs se valent : le départage se fait sur la fiabilité du bloc (cohérence aller-retour),
  // sinon un aplat voisin d'une zone découverte hériterait du vecteur faux de son bloc.
  blockVec(clamp(b, vec2i(0), gm), 0.0);
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx != 0 || dy != 0) { blockVec(clamp(b + vec2i(dx, dy), vec2i(0), gm), 0.002); }
    }
  }
  tryVec(vec2f(0.0), 0.002);
  tryVec(textureLoad(glob, vec2i(0), 0).xy * px.gsign, 0.001);
  var lo = ctr[0];
  var hi = ctr[0];
  for (var i = 1; i < 9; i++) { lo = min(lo, ctr[i]); hi = max(hi, ctr[i]); }
  return vec4f(best, bestE, hi - lo);
}
`;

  // Vecteur de chaque pixel du niveau 0 à l'instant t, avec ses occlusions. Pour chaque vecteur candidat v (blocs
  // voisins, aller et retour inversé, champs par pixel), on regarde les deux côtés :
  //   - le point de A d'où il vient (p - t·v) bouge-t-il vraiment avec v (champ par pixel A → B) ? sinon, ce point de
  //     A appartient à autre chose (un personnage passé devant) : le côté A est caché ;
  //   - même chose pour B (p + (1 - t)·v, champ B → A).
  // Visible des deux côtés : on compare A et B (3×3). Visible d'un seul côté (décor découvert ou recouvert) : rien à
  // comparer, coût fixe « occ », et la couleur ne viendra que de ce côté ; c'est ce qui évite le fondu de deux
  // positions (halo « d'eau » autour d'un personnage qui bouge). Sortie : (vx, vy, visibilités A et B sur 4 bits
  // chacune, écart restant).
  // Images voisines (Z avant A, C après B, quand elles sont connues) : un décor découvert entre A et B n'existe pas
  // dans A, son mouvement ne se mesure pas sur la paire ; mais il est visible dans B et C, et son mouvement B → C
  // (vitesse à peu près constante) dit lequel des vecteurs possibles est le bon. Même chose pour un décor recouvert,
  // avec Z → A.
  // Uniformes partagés par mid, vmed et compose (80 octets ; voir render et setOcc).
  const IU_STRUCT = `struct IU { t: f32, hold: f32, l0: vec2f, grid: vec2f, occ: f32, tol: f32, hasZ: f32, hasC: f32,
  chg: vec2f, soft: f32, m0: f32, m1: f32, sig: f32, med: f32, fmax: f32, q2: f32, q3: f32 };`;
  const mid = /* wgsl */ `${VS}
${IU_STRUCT}
@group(0) @binding(0) var<uniform> iu: IU;
@group(0) @binding(1) var la: texture_2d<f32>;
@group(0) @binding(2) var lb: texture_2d<f32>;
@group(0) @binding(3) var ff: texture_2d<f32>;
@group(0) @binding(4) var fb: texture_2d<f32>;
@group(0) @binding(5) var smp: sampler;
@group(0) @binding(6) var glob: texture_2d<f32>;
@group(0) @binding(7) var pa_: texture_2d<f32>;
@group(0) @binding(8) var pb_: texture_2d<f32>;
@group(0) @binding(9) var pz_: texture_2d<f32>; // A → Z (par pixel), si hasZ
@group(0) @binding(10) var pc_: texture_2d<f32>; // B → C (par pixel), si hasC

var<private> p: vec2f;
var<private> best: vec4f;
var<private> bestE: f32;
var<private> bestR: f32; // écart restant entre A et B (3×3) pour le meilleur vecteur, part « vu des deux côtés »
var<private> bestBoth: f32;
// Vecteurs déjà essayés (les blocs voisins partagent souvent le même mouvement) : un doublon n'est pas réévalué.
var<private> seen: array<vec2f, 12>;
var<private> nSeen: u32;

fn err(pa: vec2f, pb: vec2f) -> f32 {
  var s = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let o = vec2f(f32(i), f32(j));
      s += abs(textureSampleLevel(la, smp, (pa + o) / iu.l0, 0.0).r - textureSampleLevel(lb, smp, (pb + o) / iu.l0, 0.0).r);
    }
  }
  return s / 9.0;
}

// Le point q d'une image bouge-t-il avec w ? 1 = oui, 0 = non (autre objet). Hors image : on ne sait pas, oui.
// Rend (strict, indulgent). Indulgent : dans un aplat (relief faible), le mouvement d'un pixel ne se mesure pas, on
// ne sait pas, oui ; sert à l'histoire « vu des deux côtés », où la comparaison des couleurs tranche (fiable dans un
// aplat). Strict : sert aux histoires d'occlusion, où l'objet qui cache est souvent un aplat (personnage en couleur
// unie) dont le vecteur, celui de son bloc, reste fiable.
fn follows2(f: texture_2d<f32>, q: vec2f, w: vec2f) -> vec2f {
  let lm = vec2f(iu.l0) - vec2f(1.0);
  if (q.x < 0.0 || q.y < 0.0 || q.x > lm.x + 1.0 || q.y > lm.y + 1.0) { return vec2f(1.0); }
  let m = textureLoad(f, vec2i(clamp(q, vec2f(0.0), lm)), 0);
  let k = iu.tol * (1.0 + 0.1 * length(w));
  let agree = 1.0 - smoothstep(k, 2.5 * k, length(m.xy - w));
  return vec2f(agree, max(agree, 1.0 - smoothstep(0.03, 0.08, m.w)));
}

fn follows(f: texture_2d<f32>, q: vec2f, w: vec2f) -> f32 { return follows2(f, q, w).x; }

// Le point q d'une image n'a-t-il pas de correspondant dans l'autre (caché par autre chose) ? Aller puis retour par
// les champs par pixel : un point visible des deux côtés revient à son départ, et son meilleur vecteur le fait
// correspondre (un point sans correspondant ne ressemble à rien de l'autre côté). 1 = sans correspondant.
fn lost(f: texture_2d<f32>, g: texture_2d<f32>, q: vec2f) -> f32 {
  let lm = vec2f(iu.l0) - vec2f(1.0);
  let mq = textureLoad(f, vec2i(clamp(q, vec2f(0.0), lm)), 0);
  let w = mq.xy;
  let bad = smoothstep(0.012, 0.035, mq.z);
  if (bad <= 0.0) { return 0.0; }
  let r = q + w;
  if (r.x < 0.0 || r.y < 0.0 || r.x > lm.x + 1.0 || r.y > lm.y + 1.0) { return 0.0; }
  let back = textureLoad(g, vec2i(clamp(r, vec2f(0.0), lm)), 0).xy;
  let k = iu.tol * (1.0 + 0.1 * length(w));
  return bad * smoothstep(k, 2.5 * k, length(w + back));
}

// Trois histoires possibles pour le pixel p à l'instant t, avec le vecteur v :
//   - vu des deux côtés : les points de A et de B bougent avec v ; on compare A et B ;
//   - découvert (vu dans B seulement) : le point de B n'a pas de correspondant dans A (son propre mouvement n'a donc
//     pas de sens, on ne peut pas le vérifier), et le point de A est un autre objet, bien suivi, qui bouge autrement ;
//   - recouvert (vu dans A seulement) : l'inverse.
// Les deux dernières ne se vérifient pas par la couleur : coût fixe occ, et le choix entre vecteurs se fait sur la
// fiabilité de leur source (rel, 0..1) : un vecteur pris sur un point lui-même sans correspondant ne vaut rien, le
// mouvement du décor voisin bien suivi (blocs cohérents, caméra) l'emporte.
fn tryRel(v: vec2f, bias: f32, rel: f32) {
  for (var i = 0u; i < nSeen; i++) {
    let d = abs(seen[i] - v);
    if (max(d.x, d.y) < 0.1) { return; }
  }
  if (nSeen < 12u) { seen[nSeen] = v; nSeen++; }
  let pa = p - iu.t * v;
  let pb = p + (1.0 - iu.t) * v;
  let fa2 = follows2(pa_, pa, v);
  let fb2 = follows2(pb_, pb, -v);
  let la_ = lost(pa_, pb_, pa);
  let lb_ = lost(pb_, pa_, pb);
  let both = fa2.y * fb2.y;
  // Vu des deux côtés mais vérifié seulement par la couleur (aplats, mouvement non mesurable) : coûte autant qu'une
  // occlusion, sinon deux aplats de même couleur suffiraient à faire passer n'importe quel vecteur.
  let unsure = both - fa2.x * fb2.x;
  var onlyB = lb_ * (1.0 - fa2.x) * (1.0 - la_);
  var onlyA = la_ * (1.0 - fb2.x) * (1.0 - lb_);
  // Décor découvert : son mouvement dans la paire suivante (B → C) doit ressembler à v. Recouvert : Z ← A, à -v.
  if (iu.hasC > 0.5 && onlyB > 0.001) { onlyB *= follows(pc_, pb, v); }
  if (iu.hasZ > 0.5 && onlyA > 0.001) { onlyA *= follows(pz_, pa, -v); }
  // Sans image voisine pour confirmer, une histoire « vu d'un seul côté » reste une hypothèse : l'autre côté garde
  // un peu de poids (soft) dans la couleur, une erreur se voit moins.
  let hedgeA = select(iu.soft, 0.0, iu.hasC > 0.5) * onlyB;
  let hedgeB = select(iu.soft, 0.0, iu.hasZ > 0.5) * onlyA;
  let none = max(0.0, 1.0 - both - onlyA - onlyB);
  let occl = min(onlyA + onlyB, 1.0 - both);
  var e = occl * iu.occ * (2.0 - rel) + none * 4.0 * iu.occ + bias;
  // La comparaison 3×3 (18 lectures) n'est faite que si ce vecteur peut encore l'emporter.
  var r = 0.0;
  if (both > 0.001) {
    e += unsure * iu.occ;
    if (e >= bestE) { return; }
    r = both * err(pa, pb);
    e += r;
  }
  if (e < bestE) { bestE = e; bestR = r; bestBoth = both; best = vec4f(v, both + onlyA + hedgeA, both + onlyB + hedgeB); }
}

fn tryVec(v: vec2f, bias: f32) { tryRel(v, bias, 1.0); }

// Vecteur d'un bloc, avec une pénalité s'il n'est pas cohérent aller-retour (bloc à cheval sur une occlusion).
fn blockVec(f: texture_2d<f32>, q: vec2i, sgn: f32, bias: f32) {
  let m = textureLoad(f, q, 0);
  let bad = smoothstep(1.0, 3.0, m.w);
  tryRel(m.xy * sgn, bias + 0.02 * bad, 1.0 - bad);
}

@fragment fn fs(vo: VSOut) -> @location(0) vec4f {
  p = vo.pos.xy;
  let b = vec2i(p / 8.0);
  let gm = vec2i(iu.grid) - vec2i(1);
  let lm = vec2i(iu.l0) - vec2i(1);
  bestE = 1e9;
  best = vec4f(0.0, 0.0, 1.0, 1.0);
  bestR = 0.0;
  bestBoth = 0.0;
  nSeen = 0u;
  // Le bloc du pixel d'abord ; un voisin doit faire nettement mieux pour l'emporter (stabilité dans les aplats).
  blockVec(ff, clamp(b, vec2i(0), gm), 1.0, 0.0);
  blockVec(fb, clamp(b, vec2i(0), gm), -1.0, 0.001);
  tryRel(textureLoad(pa_, clamp(vec2i(p), vec2i(0), lm), 0).xy, 0.001, 1.0 - lost(pa_, pb_, p));
  tryRel(-textureLoad(pb_, clamp(vec2i(p), vec2i(0), lm), 0).xy, 0.001, 1.0 - lost(pb_, pa_, p));
  // Mouvements des paires voisines au même endroit : le décor qui se découvre ou se recouvre y est visible.
  if (iu.hasC > 0.5) { tryVec(textureLoad(pc_, clamp(vec2i(p), vec2i(0), lm), 0).xy, 0.001); }
  if (iu.hasZ > 0.5) { tryVec(-textureLoad(pz_, clamp(vec2i(p), vec2i(0), lm), 0).xy, 0.001); }
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx != 0 || dy != 0) {
        let q = clamp(b + vec2i(dx, dy), vec2i(0), gm);
        blockVec(ff, q, 1.0, 0.002);
        blockVec(fb, q, -1.0, 0.002);
        // Plus loin (4 blocs) : une large zone découverte n'a pas de décor fiable dans son voisinage immédiat.
        blockVec(ff, clamp(b + vec2i(dx, dy) * 4, vec2i(0), gm), 1.0, 0.003);
      }
    }
  }
  tryVec(vec2f(0.0), 0.002);
  tryVec(textureLoad(glob, vec2i(0), 0).xy, 0.001);
  // Dessin qui change sur place (clignement, mèches redessinées) : autour de p, les points n'ont de correspondant ni
  // dans A ni dans B. Une vraie occlusion ne fait pas ça (le décor perdu d'un côté est à côté de l'objet qui le cache,
  // pas au même endroit des deux côtés). Moyenne sur 5 points, pour une zone et pas un pixel isolé.
  var chaos = 0.0;
  for (var k = 0; k < 5; k++) {
    let o = select(vec2f(0.0), vec2f(f32(k % 2) * 2.0 - 1.0, f32(k / 3) * 2.0 - 1.0) * 4.0, k > 0);
    chaos += lost(pa_, pb_, p + o) * lost(pb_, pa_, p + o);
  }
  // Visibilités sur 4 bits chacune (valeurs entières exactes en demi-flottant) ; dernier canal : part de « dessin qui
  // change ».
  let pk = floor(clamp(best.z, 0.0, 1.0) * 15.0 + 0.5) * 16.0 + floor(clamp(best.w, 0.0, 1.0) * 15.0 + 0.5);
  // Masque d'artefacts (dernier canal, 0..1 : part de fondu simple à la place de l'image compensée) :
  //   - dessin qui change sur place (chaos) ;
  //   - même le meilleur vecteur laisse A et B différents là où ils sont censés se voir tous les deux : mouvement
  //     non compris (bouche qui parle, trait redessiné, déformation). Déplacer l'image y déchirerait le dessin ; un
  //     fondu se remarque beaucoup moins (masquage d'artefacts des interpolateurs de téléviseurs et de SVP).
  var fade = 0.0;
  if (iu.chg.y > 0.0) { fade = smoothstep(iu.chg.x, iu.chg.y, chaos / 5.0); }
  // Écart tolérant : un trait décalé d'un pixel entre A et B (aliasing, mouvement sous le pixel, léger tremblé du
  // dessin) donne un gros écart 3×3 sans être une erreur ; on garde le plus petit écart sur 5 décalages relatifs
  // (0, ±1 px). Un dessin vraiment changé (bouche qui s'ouvre, œil qui se ferme) reste différent sous tous.
  if (iu.m1 > 0.0) {
    var rob = bestR;
    if (rob > iu.m0) {
      let pa = p - iu.t * best.xy;
      let pb = p + (1.0 - iu.t) * best.xy;
      for (var k = 0; k < 4; k++) {
        let d = select(vec2f(0.0, f32(k % 2) * 2.0 - 1.0), vec2f(f32(k % 2) * 2.0 - 1.0, 0.0), k < 2) * 0.5;
        rob = min(rob, bestBoth * err(pa - d, pb + d));
      }
    }
    fade = max(fade, smoothstep(iu.m0, iu.m1, rob));
  }
  return vec4f(best.xy, pk, fade);
}
`;

  // Lissage du champ de mid : médiane vectorielle 3×3 (écart iu.med, en pixels du niveau 0 ; 0 = sans). Un pixel
  // isolé qui a choisi un autre vecteur que ses voisins (déchirure dans un décor) prend celui du voisinage ; un vrai
  // contour (personnage / décor) est conservé, la médiane ne mélange pas deux mouvements. Visibilités : celles du
  // vecteur retenu. Masque d'artefacts : moyenne 3×3 (une zone, pas un pixel isolé).
  const vmed = /* wgsl */ `${VS}
${IU_STRUCT}
@group(0) @binding(0) var<uniform> iu: IU;
@group(0) @binding(1) var mv: texture_2d<f32>;

@fragment fn fs(vo: VSOut) -> @location(0) vec4f {
  let p = vec2i(vo.pos.xy);
  let lm = vec2i(iu.l0) - vec2i(1);
  let s = i32(iu.med + 0.5);
  // Masque d'artefacts par zone (7×7 points, ±3 px, tous lus : un échantillonnage un point sur deux donnerait un
  // quadrillage) : si une bonne part du voisinage n'est pas expliquée, toute la zone passe en fondu, y compris les
  // pixels qui ont trouvé un vecteur par hasard (sinon des éclats restent au milieu du fondu) ; un pixel isolé
  // (bruit de compression) ne déclenche presque rien.
  var fade = 0.0;
  for (var k = 0; k < 49; k++) {
    fade += textureLoad(mv, clamp(p + vec2i(k % 7 - 3, k / 7 - 3), vec2i(0), lm), 0).w;
  }
  fade = min(1.0, fade / 49.0 * iu.q2);
  // Champ éclaté : dans un voisinage 5×5, part des vecteurs qui ne ressemblent à aucun autre (moins de 2 voisins à
  // moins de ~0,75 px). Un contour personnage / décor a deux mouvements nets ; une zone de vecteurs isolés (bouche
  // qui parle, dents découvertes, mèches qui se déforment) est un mouvement non compris, qui donnerait des éclats.
  // Dans un aplat, les vecteurs sont arbitraires mais le fondu n'y change rien de visible.
  if (iu.q3 > 0.0) {
    var vs: array<vec2f, 25>;
    for (var k = 0; k < 25; k++) {
      vs[k] = textureLoad(mv, clamp(p + vec2i(k % 5 - 2, k / 5 - 2), vec2i(0), lm), 0).xy;
    }
    var lone = 0.0;
    for (var i = 0; i < 25; i++) {
      let tol = 0.75 + 0.1 * length(vs[i]);
      var n = 0;
      for (var j = 0; j < 25; j++) {
        let d = abs(vs[i] - vs[j]);
        if (j != i && d.x + d.y < tol) {
          n++;
          if (n >= 2) { break; }
        }
      }
      if (n < 2) { lone += 1.0; }
    }
    fade = max(fade, smoothstep(iu.q3, 2.0 * iu.q3, lone / 25.0));
  }
  var m: array<vec4f, 9>;
  for (var k = 0; k < 9; k++) {
    m[k] = textureLoad(mv, clamp(p + vec2i(k % 3 - 1, k / 3 - 1) * s, vec2i(0), lm), 0);
  }
  if (s <= 0) { return vec4f(m[4].xyz, fade); }
  // Le centre d'abord : à égalité, il reste.
  var bi = 4;
  var bd = 1e9;
  for (var n = 0; n < 9; n++) {
    let i = (n + 4) % 9;
    var d = 0.0;
    for (var j = 0; j < 9; j++) {
      let e = abs(m[i].xy - m[j].xy);
      d += e.x + e.y;
    }
    if (d < bd - 1e-4) { bd = d; bi = i; }
  }
  return vec4f(m[bi].xyz, fade);
}
`;

  // Image finale à l'instant t, à la taille de sortie (A et B peuvent être les images déjà améliorées).
  const compose = /* wgsl */ `${VS}
${IU_STRUCT}
@group(0) @binding(0) var<uniform> iu: IU;
@group(0) @binding(1) var ca: texture_2d<f32>;
@group(0) @binding(2) var cb: texture_2d<f32>;
@group(0) @binding(3) var mv: texture_2d<f32>;
@group(0) @binding(4) var gt: texture_2d<f32>;
@group(0) @binding(5) var smp: sampler;

@fragment fn fs(vo: VSOut) -> @location(0) vec4f {
  let uv = vo.uv;
  let t = iu.t;
  let a0 = textureSampleLevel(ca, smp, uv, 0.0);
  // Dessin tenu, ou dessin suivant pas encore connu : l'image clé telle quelle.
  if (iu.hold > 0.5) { return vec4f(a0.rgb, 1.0); }
  let b0 = textureSampleLevel(cb, smp, uv, 0.0);
  let near = select(b0, a0, t < 0.5);
  let g = textureLoad(gt, vec2i(0), 0).r;
  if (g <= 0.001) { return vec4f(near.rgb, 1.0); }

  // Compensation à blocs chevauchants (comme les interpolateurs de téléviseurs et SVP) : les 4 vecteurs du niveau 0
  // autour du pixel donnent chacun une image compensée ; on les mélange, pondérées par la proximité (bilinéaire) et
  // par la qualité de chacune (vu des deux côtés, A et B doivent se ressembler en couleur ; vu d'un seul côté, coût
  // fixe, comme dans mid). Un vecteur nettement meilleur l'emporte (contours nets) ; entre deux vecteurs aussi
  // plausibles, la transition est douce : un vecteur faux floute un peu au lieu de déchirer.
  let pl = uv * iu.l0;
  let f = pl - 0.5;
  let q0 = vec2i(floor(f));
  let fr = f - floor(f);
  let lm = vec2i(iu.l0) - vec2i(1);
  // Chaque côté compte selon la distance en temps et sa visibilité : une zone cachée dans A (décor découvert) ne
  // vient que de B, et inversement. Caché des deux côtés (mouvement non compris) : le côté le plus proche en temps,
  // avec une courte transition au milieu, plutôt qu'un fondu de deux positions.
  let fa = 1.0 - smoothstep(0.35, 0.65, t);
  var cols: array<vec4f, 4>;
  var es: array<f32, 4>;
  var ws: array<f32, 4>;
  var eMin = 1e9;
  var fade = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k % 2, k / 2);
    let qi = clamp(q0 + o, vec2i(0), lm);
    let raw = textureLoad(mv, qi, 0);
    let hi = floor(raw.z / 16.0);
    let m = vec4f(raw.xy, hi / 15.0, (raw.z - hi * 16.0) / 15.0);
    let c = m.xy;
    let sa = textureSampleLevel(ca, smp, uv - t * c / iu.l0, 0.0);
    let sb = textureSampleLevel(cb, smp, uv + (1.0 - t) * c / iu.l0, 0.0);
    let both = m.z * m.w;
    let one = m.z + m.w - 2.0 * both;
    let none = (1.0 - m.z) * (1.0 - m.w);
    let e = both * dot(abs(sa.rgb - sb.rgb), vec3f(1.0)) + (one + 4.0 * none) * 3.0 * iu.occ;
    let wa = (1.0 - t) * m.z + 0.002 * fa;
    let wb = t * m.w + 0.002 * (1.0 - fa);
    cols[k] = (sa * wa + sb * wb) / (wa + wb);
    es[k] = e;
    let bl = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
    ws[k] = bl + 1e-4;
    fade += bl * raw.w;
    eMin = min(eMin, e);
  }
  var col = vec4f(0.0);
  var wsum = 0.0;
  let sig = max(iu.sig, 1e-3);
  for (var k = 0; k < 4; k++) {
    let w = ws[k] * exp(-(es[k] - eMin) / sig);
    col += cols[k] * w;
    wsum += w;
  }
  col /= wsum;
  // Masque d'artefacts (calculé dans mid, lissé par vmed) : fondu simple là où le mouvement n'est pas compris.
  col = mix(col, a0 * (1.0 - t) + b0 * t, fade * iu.fmax);
  return vec4f(mix(near.rgb, col.rgb, g), 1.0);
}
`;

  UPS.INTERP2_SHADERS = { luma, half, me, post, glob, gate, diff, dupc, pix, mid, vmed, compose };

  // Occlusions (mid, compose). occ : coût d'un pixel vu d'un seul côté (écart de luminance moyen 3×3, 0..1) ; en
  // dessous, deux images qui se ressemblent l'emportent, au-dessus, la zone est traitée comme découverte / recouverte.
  // tol : écart toléré (px du niveau 0, plus 10 % du mouvement) entre un vecteur et le mouvement réel du point visé.
  // chg : part de points « perdus des deux côtés » (dessin qui change sur place) à partir de laquelle une zone passe
  // en fondu sur place (de chg[0] à chg[1]) ; null : jamais.
  // soft : poids gardé par le côté caché quand aucune image voisine ne confirme l'occlusion.
  // Réglé au banc (10 clips, dont 2 séquences anime) : sur les plans d'action, les 10 % de blocs en mouvement les
  // plus ratés gagnent 1 à 2 dB ; les plans calmes perdent au plus 0,4 dB.
  // mask : écart restant entre A et B (luminance 3×3, vu des deux côtés) à partir duquel une zone passe en fondu
  // simple (de mask[0] à mask[1]) ; null : jamais. fmax : part maximale de ce fondu. gain : une zone (±3 px) passe
  // entièrement en fondu quand 1 / gain de ses points le demandent. lone : part de vecteurs isolés (5×5) à partir de
  // laquelle une zone passe en fondu (pleinement au double) ; 0 : jamais.
  // sig : douceur du mélange des 4 vecteurs voisins dans compose (écart de couleur ; petit = le meilleur l'emporte).
  // med : écart de la médiane vectorielle 3×3 (px du niveau 0 ; 0 = sans).
  UPS.INTERP_OCC = { occ: 0.09, tol: 1.5, chg: [0.1, 0.4], soft: 0.25, mask: [0.05, 0.12], fmax: 1, gain: 2.5, lone: 0.3, sig: 0.15, med: 1 };

  // Réglages par défaut du garde-fou (ajustés sur le banc de mesure, test/interp.html).
  UPS.INTERP_GATE = { lo: 0.25, hi: 0.4, costThr: 0.06, inconsThr: 2.0, moveThr: 0.75 };

  // Images tenues. Un bloc de 16×16 (à ≈ 270 lignes) a changé si son écart moyen dépasse blockThr (1,5 / 255) ; une
  // image est une doublure si moins de maxFrac des blocs ont changé. Calibré sur des bandes-annonces YouTube 1080p :
  // écart global des doublures ≤ 0,53 / 255, part de blocs changés nulle ; le plus petit vrai changement (bouche,
  // cheveux dessinés en 3) touche ~1 % des blocs. span : durée maximale d'une transition entre deux dessins (en
  // secondes : 3 images à 24 i/s, l'anime dessiné « en 3 »). Au-delà (pose, plan fixe), l'image reste tenue puis la
  // transition occupe les « span » dernières secondes, comme dans l'animation d'origine.
  UPS.INTERP_HOLD = { blockThr: 1.5 / 255, maxFrac: 0.005, span: 3.01 / 24 };

  // Suite des images clés (dessins différents), sans GPU. Chaque image poussée entre « en attente » jusqu'au résultat
  // de son test de doublure (lu sur GPU, donc un peu plus tard) ; les résultats sont appliqués dans l'ordre.
  UPS.KeyTimeline = class KeyTimeline {
    constructor(span = UPS.INTERP_HOLD.span, onDrop = () => {}) {
      this.span = span;
      this.onDrop = onDrop; // appelé pour chaque entrée qui ne sert plus (doublure, clé passée)
      this.keys = []; // { t, dup: false } triées par temps
      this.pending = []; // { t, dup: null | bool }
    }

    reset() {
      for (const e of this.pending) this.onDrop(e);
      for (const e of this.keys) this.onDrop(e);
      this.keys = [];
      this.pending = [];
    }

    // Nouvelle image (temps croissants). dup connu tout de suite (true / false) ou plus tard par resolve().
    add(e, dup = null) {
      e.dup = null;
      this.pending.push(e);
      if (dup !== null) this.resolve(e, dup);
      return e;
    }

    resolve(e, dup) {
      e.dup = !!dup;
      while (this.pending.length && this.pending[0].dup !== null) {
        const p = this.pending.shift();
        // Doublure gardée quand même : rien avant elle, ou dernière clé plus vieille que span (le test compare deux
        // images voisines : un fondu très lent passerait pour une suite de doublures et l'image resterait figée).
        const last = this.keys[this.keys.length - 1];
        if (p.dup && last && p.t - last.t <= this.span) this.onDrop(p);
        else this.keys.push(p);
      }
    }

    get unresolved() {
      return this.pending.length;
    }

    // Paire d'images clés pour le temps m : { a, b, t, hold }. hold : montrer a telle quelle (dessin tenu, ou dessin
    // suivant pas encore connu).
    select(m) {
      const k = this.keys;
      if (!k.length) return null;
      if (!(m > k[0].t)) return { a: k[0], b: k[0], t: 0, hold: true };
      let i = 0;
      while (i < k.length - 1 && k[i + 1].t <= m) i++;
      if (i === k.length - 1) return { a: k[i], b: k[i], t: 0, hold: true };
      const a = k[i];
      const b = k[i + 1];
      const start = Math.max(a.t, b.t - this.span);
      const t = Math.min(1, Math.max(0, (m - start) / (b.t - start)));
      return { a, b, t, hold: t <= 0 };
    }

    // Oublie les clés qui ne serviront plus (le temps affiché ne recule pas pendant la lecture).
    prune(m) {
      while (this.keys.length > 2 && this.keys[1].t <= m) this.onDrop(this.keys.shift());
    }
  };

  function pipelines(gpu) {
    if (gpu.interp2) return gpu.interp2;
    const { device } = gpu;
    const cache = new Map();
    const make = (name, format) => {
      const key = `${name}:${format}`;
      if (cache.has(key)) return cache.get(key);
      const code = UPS.INTERP2_SHADERS[name];
      const module = device.createShaderModule({ label: `interp2:${name}`, code });
      if (module.getCompilationInfo) {
        module.getCompilationInfo().then((info) => {
          for (const m of info.messages) if (m.type === 'error') console.error(`[Kira] shader interp2:${name}:${m.lineNum} ${m.message}`);
        });
      }
      const p = device.createRenderPipeline({
        label: `interp2:${name}`,
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      });
      cache.set(key, p);
      return p;
    };
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    gpu.interp2 = { make, sampler };
    return gpu.interp2;
  }

  // Utilisation, par image réelle décodée (temps média t, en secondes) :
  //   fi.push(enc, vue, t) ; device.queue.submit(...) ; fi.poll()   (ou await fi.settle())
  // puis, pour chaque image affichée au temps m (en retard sur la vidéo, voir l'en-tête) :
  //   const sel = fi.select(m) ; fi.render(enc, sel, couleurDe(sel.a), couleurDe(sel.b), sortie) ; fi.prune(m)
  // sel.a / sel.b sont les entrées rendues par push (champ t, et « tag » libre pour retrouver la couleur).
  UPS.FrameInterp = class FrameInterp {
    // w, h : taille du niveau 0 de l'analyse du mouvement (≤ 540 lignes conseillé).
    constructor(gpu, w, h, opts = {}) {
      this.gpu = gpu;
      const { device } = gpu;
      const P = pipelines(gpu);
      this.P = P;
      this.w = w;
      this.h = h;
      const U = GPUTextureUsage;
      const RT = U.TEXTURE_BINDING | U.RENDER_ATTACHMENT;
      this._owned = [];
      const tex = (tw, th, format, label, usage = RT) => {
        const t = device.createTexture({ label, size: [Math.max(1, tw), Math.max(1, th)], format, usage });
        this._owned.push(t);
        return t;
      };
      this._tex = tex;
      const ubuf = (data) => {
        const b = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(b, 0, data);
        this._owned.push(b);
        return b;
      };

      this.levels = [{ w, h }];
      // Jusqu'à 6 niveaux (dernier ≈ 17 lignes) : rayon 4 au plus grossier ≈ 128 px de mouvement à 540 lignes.
      while (this.levels.length < 6) {
        const l = this.levels[this.levels.length - 1];
        if (l.h / 2 < 16) break;
        this.levels.push({ w: Math.floor(l.w / 2), h: Math.floor(l.h / 2) });
      }
      for (const l of this.levels) {
        l.gw = Math.ceil(l.w / 8);
        l.gh = Math.ceil(l.h / 8);
      }
      const L0 = this.levels[0];

      // Pyramides des images gardées : clés de la paire affichée, clés à venir (retard), image en cours de test.
      // 8 emplacements : 2 clés affichées + 3 images de retard + marge pour les tests en attente.
      this.dk = Math.min(1, this.levels.length - 1); // niveau du test de doublure (≈ 270 lignes)
      const D = this.levels[this.dk];
      this.diffTex = tex(Math.ceil(D.w / 16), Math.ceil(D.h / 16), 'r16float', 'dupDiff');
      this.diff = this.diffTex.createView();
      this.pool = [];
      for (let i = 0; i < (opts.slots || 8); i++) {
        const dupTex = tex(1, 1, 'rgba16float', `dup${i}`, RT | U.COPY_SRC);
        this.pool.push({ id: i, busy: false, L: this.levels.map((l, k) => tex(l.w, l.h, 'r16float', `luma${i}.${k}`).createView()), dupTex, dup: dupTex.createView() });
      }
      this.raw = this.levels.map((l, k) => ({
        fwd: tex(l.gw, l.gh, 'rgba16float', `rawF${k}`).createView(),
        bwd: tex(l.gw, l.gh, 'rgba16float', `rawB${k}`).createView(),
      }));
      // Mouvement d'une paire d'images clés, gardé tant qu'il peut servir : la paire affichée, la précédente (Z → A,
      // décor recouvert) et la suivante (B → C, décor découvert). Calculé une fois par paire.
      // (COPY_SRC : lisibles par le banc de mesure, vue de diagnostic.)
      this.temporal = opts.temporal ?? true;
      this.records = [];
      this._newRecord = () => {
        const r = { a: null, b: null, used: 0 };
        r.ff = tex(L0.gw, L0.gh, 'rgba16float', 'ff').createView();
        r.fb = tex(L0.gw, L0.gh, 'rgba16float', 'fb').createView();
        r.pxATex = tex(w, h, 'rgba16float', 'pxA', RT | U.COPY_SRC); // par pixel, A → B
        r.pxBTex = tex(w, h, 'rgba16float', 'pxB', RT | U.COPY_SRC); // par pixel, B → A
        r.pxA = r.pxATex.createView();
        r.pxB = r.pxBTex.createView();
        r.gateTex = tex(1, 1, 'rgba16float', 'gate', RT | U.COPY_SRC);
        r.gate = r.gateTex.createView();
        r.globTex = tex(1, 1, 'rgba16float', 'glob', RT | U.COPY_SRC);
        r.glob = r.globTex.createView();
        this.records.push(r);
        return r;
      };
      this.cur = null; // paire du dernier render
      this._use = 0;
      this.midTex = tex(w, h, 'rgba16float', 'mid', RT | U.COPY_SRC);
      this.mid = this.midTex.createView();
      this.mid2Tex = tex(w, h, 'rgba16float', 'mid2', RT | U.COPY_SRC); // champ lissé (vmed)
      this.mid2 = this.mid2Tex.createView();
      this.zero = tex(1, 1, 'rgba16float', 'zero', U.TEXTURE_BINDING).createView();

      this.lumaU = { buffer: ubuf(new Float32Array([w, h, 0, 0])) };
      const n = this.levels.length;
      // Niveau où l'on mesure le mouvement de caméra (≈ 135 lignes) ; les niveaux plus fins s'en servent.
      this.gk = Math.min(2, n - 1);
      const meU = (k, dir) => {
        const l = this.levels[k];
        const c = this.levels[k + 1];
        const s = dir / 2 ** k; // caméra (px du niveau 0) → px de ce niveau ; retour = sens inverse
        return { buffer: ubuf(new Float32Array([l.w, l.h, c ? c.gw : 1, c ? c.gh : 1, k === n - 1 ? 4 : 2, k === 0 ? 1 : 0, c ? 1 : 0, 0.002, s, k < this.gk ? 1 : 0, 0, 0])) };
      };
      this.meU = this.levels.map((l, k) => meU(k, 1));
      this.meUb = this.levels.map((l, k) => meU(k, -1));
      const G = this.levels[this.gk];
      this.globU = { buffer: ubuf(new Float32Array([G.gw, G.gh, 2 ** this.gk, Math.max(1, Math.ceil(Math.sqrt((G.gw * G.gh) / 150)))])) };
      this.postU = { buffer: ubuf(new Float32Array([L0.gw, L0.gh, 0, 0])) };
      this.pixU = { buffer: ubuf(new Float32Array([w, h, L0.gw, L0.gh, 1, 0, 0, 0])) };
      this.pixUb = { buffer: ubuf(new Float32Array([w, h, L0.gw, L0.gh, -1, 0, 0, 0])) };
      this.gateData = new Float32Array(8);
      this.gateU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this._owned.push(this.gateU);
      this.setGate(UPS.INTERP_GATE);
      this.hold = { ...UPS.INTERP_HOLD, ...(opts.hold || {}) };
      this.detectHolds = opts.detectHolds ?? true;
      this.dupU = { buffer: ubuf(new Float32Array([this.hold.blockThr, 0, 0, 0])) };
      this.iuData = new Float32Array([0, 0, w, h, L0.gw, L0.gh, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
      this.setOcc(UPS.INTERP_OCC);
      this.iu = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this._owned.push(this.iu);

      this.timeline = new UPS.KeyTimeline(this.hold.span, (e) => this._drop(e));
      this.last = null; // dernière image poussée (sa pyramide sert au test de la suivante)
      this._reading = null;
    }

    setGate(g) {
      const L0 = this.levels[0];
      this.gateCfg = { ...UPS.INTERP_GATE, ...g };
      const c = this.gateCfg;
      this.gateData.set([L0.gw, L0.gh, c.lo, c.hi, c.costThr, c.inconsThr, c.moveThr, 0]);
      this.gpu.device.queue.writeBuffer(this.gateU, 0, this.gateData);
    }

    setOcc(o) {
      this.occCfg = { ...UPS.INTERP_OCC, ...o };
      this.iuData[6] = this.occCfg.occ;
      this.iuData[7] = this.occCfg.tol;
      this.iuData[10] = this.occCfg.chg ? this.occCfg.chg[0] : 0;
      this.iuData[11] = this.occCfg.chg ? this.occCfg.chg[1] : 0;
      this.iuData[12] = this.occCfg.soft;
      this.iuData[13] = this.occCfg.mask ? this.occCfg.mask[0] : 0;
      this.iuData[14] = this.occCfg.mask ? this.occCfg.mask[1] : 0;
      this.iuData[15] = this.occCfg.sig;
      this.iuData[16] = this.occCfg.med;
      this.iuData[17] = this.occCfg.fmax;
      this.iuData[18] = this.occCfg.gain;
      this.iuData[19] = this.occCfg.lone;
    }

    // Durée maximale d'une transition entre deux dessins (même unité que les temps poussés).
    setSpan(span) {
      this.timeline.span = span;
    }

    _bg(p, resources) {
      return this.gpu.device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: resources.map((resource, binding) => ({ binding, resource })) });
    }

    _pass(enc, name, resources, view, format = null) {
      const p = this.P.make(name, format || (name === 'luma' || name === 'half' || name === 'diff' ? 'r16float' : 'rgba16float'));
      const rp = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
      rp.setPipeline(p);
      rp.setBindGroup(0, this._bg(p, resources));
      rp.draw(3);
      rp.end();
    }

    _alloc() {
      let s = this.pool.find((x) => !x.busy);
      if (!s) {
        // Plus de place (lecteur très en retard sur les images poussées) : on oublie la plus ancienne clé.
        const old = this.timeline.keys.shift();
        if (old) this._drop(old);
        s = this.pool.find((x) => !x.busy);
      }
      if (!s) return null;
      s.busy = true;
      return s;
    }

    // Une entrée ne sert plus : sa pyramide est libérée, sauf si c'est la dernière image poussée (la suivante s'y compare).
    _drop(e) {
      e.dropped = true;
      if (e !== this.last && e.slot) e.slot.busy = false;
    }

    reset() {
      this.timeline.reset();
      if (this.last && this.last.slot) this.last.slot.busy = false;
      this.last = null;
      for (const r of this.records) r.a = r.b = null;
      this.cur = null;
      for (const s of this.pool) s.busy = false;
    }

    // Nouvelle image réelle (vue de texture couleur, toute taille) au temps t : pyramide de luminance, et test de
    // doublure avec l'image précédente. Rend l'entrée (t, tag libre) ; null si aucune place.
    push(enc, srcView, t, tag = null) {
      const s = this.P.sampler;
      const slot = this._alloc();
      if (!slot) return null;
      const L = slot.L;
      this._pass(enc, 'luma', [this.lumaU, srcView, s], L[0]);
      for (let k = 1; k < L.length; k++) this._pass(enc, 'half', [L[k - 1], s], L[k]);
      const prev = this.last;
      const e = { t, tag, slot };
      this.last = e;
      if (prev && prev.dropped && prev.slot) prev.slot.busy = false;
      if (prev && this.detectHolds) {
        this._pass(enc, 'diff', [prev.slot.L[this.dk], L[this.dk]], this.diff);
        this._pass(enc, 'dupc', [this.dupU, this.diff], slot.dup);
        e.test = true;
        this.timeline.add(e);
      } else {
        this.timeline.add(e, false);
      }
      return e;
    }

    // Lit les tests de doublure en attente (après queue.submit de l'encodeur de push). Sans attente : appeler à
    // chaque image ; settle() attend le résultat.
    poll() {
      if (this._reading) return this._reading;
      const list = this.timeline.pending.filter((e) => e.test && e.dup === null && !e.reading);
      if (!list.length) return Promise.resolve();
      const { device } = this.gpu;
      const buf = device.createBuffer({ size: 256 * list.length, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      list.forEach((e, i) => {
        e.reading = true;
        enc.copyTextureToBuffer({ texture: e.slot.dupTex }, { buffer: buf, offset: 256 * i, bytesPerRow: 256 }, [1, 1]);
      });
      device.queue.submit([enc.finish()]);
      this._reading = buf.mapAsync(GPUMapMode.READ).then(
        () => {
          const v = new Uint16Array(buf.getMappedRange());
          list.forEach((e, i) => {
            e.changed = half2float(v[128 * i]);
            e.meanDiff = half2float(v[128 * i + 1]);
            if (!e.dropped) this.timeline.resolve(e, e.changed < this.hold.maxFrac);
          });
          buf.unmap();
          buf.destroy();
          this._reading = null;
        },
        () => {
          buf.destroy();
          this._reading = null;
        },
      );
      return this._reading;
    }

    async settle() {
      while (this.timeline.unresolved) {
        const before = this.timeline.unresolved;
        await this.poll();
        if (this.timeline.unresolved === before && !this._reading) break;
      }
    }

    select(m) {
      return this.timeline.select(m);
    }

    prune(m) {
      this.timeline.prune(m);
    }

    // Mouvement de A vers B (deux images clés) : pyramide grossière → fine, champ lissé, garde-fou, champs par pixel.
    // Rend la fiche de la paire (déjà calculée : gardée telle quelle). keep : fiches à ne pas réutiliser.
    _motion(enc, ea, eb, keep = []) {
      let r = this.records.find((x) => x.a === ea && x.b === eb);
      if (r) {
        r.used = ++this._use;
        return r;
      }
      const free = this.records.filter((x) => !keep.includes(x));
      r = this.records.length < 4 || !free.length ? this._newRecord() : free.reduce((x, y) => (x.used <= y.used ? x : y));
      r.a = ea;
      r.b = eb;
      r.used = ++this._use;
      const s = this.P.sampler;
      const A = ea.slot.L;
      const B = eb.slot.L;
      const n = this.levels.length;
      for (let k = n - 1; k >= 0; k--) {
        const raw = this.raw[k];
        const pf = k < n - 1 ? this.raw[k + 1].fwd : this.zero;
        const pb = k < n - 1 ? this.raw[k + 1].bwd : this.zero;
        this._pass(enc, 'me', [this.meU[k], A[k], B[k], pf, s, r.glob], raw.fwd);
        this._pass(enc, 'me', [this.meUb[k], B[k], A[k], pb, s, r.glob], raw.bwd);
        if (k === this.gk) this._pass(enc, 'glob', [this.globU, raw.fwd], r.glob);
      }
      const r0 = this.raw[0];
      this._pass(enc, 'post', [this.postU, r0.fwd, r0.bwd, s], r.ff);
      this._pass(enc, 'post', [this.postU, r0.bwd, r0.fwd, s], r.fb);
      this._pass(enc, 'gate', [{ buffer: this.gateU }, r.ff], r.gate);
      this._pass(enc, 'pix', [this.pixU, A[0], B[0], r.ff, s, r.glob], r.pxA);
      this._pass(enc, 'pix', [this.pixUb, B[0], A[0], r.fb, s, r.glob], r.pxB);
      return r;
    }

    // Paires voisines de la paire affichée (a, b) : précédente (Z, a) et suivante (b, C), si leurs images sont là.
    _neighbors(enc, a, b, cur) {
      if (!this.temporal) return { prev: null, next: null };
      const keys = this.timeline.keys;
      const i = keys.indexOf(a);
      let prev = this.records.find((x) => x.b === a && x.a && x !== cur) || null;
      if (!prev && i > 0) prev = this._motion(enc, keys[i - 1], a, [cur]);
      const c = i >= 0 && keys[i + 1] === b ? keys[i + 2] : null;
      const next = c ? this._motion(enc, b, c, [cur, prev]) : null;
      return { prev, next };
    }

    // Diagnostic (banc de mesure) : textures de la dernière paire rendue.
    get gateTex() {
      return this.cur && this.cur.gateTex;
    }
    get globTex() {
      return this.cur && this.cur.globTex;
    }
    get pxATex() {
      return this.cur && this.cur.pxATex;
    }
    get pxBTex() {
      return this.cur && this.cur.pxBTex;
    }

    // Image au temps choisi par select() dans outView (format de sortie : outFormat). colorA / colorB : vues des
    // images à afficher pour sel.a et sel.b (source ou déjà améliorées, même cadrage que les images poussées).
    // Le mouvement d'une paire n'est calculé qu'une fois, au premier render qui la demande (la paire suivante, dès
    // que son image d'arrivée est connue : elle sert au décor découvert, puis sera la paire affichée).
    render(enc, sel, colorA, colorB, outView, outFormat = 'rgba8unorm') {
      if (!sel) return false;
      const s = this.P.sampler;
      const hold = sel.hold || sel.a === sel.b;
      let rec = null;
      let nb = { prev: null, next: null };
      if (!hold) {
        rec = this._motion(enc, sel.a, sel.b);
        nb = this._neighbors(enc, sel.a, sel.b, rec);
        this.cur = rec;
      }
      this.iuData[0] = sel.t;
      this.iuData[1] = hold ? 1 : 0;
      this.iuData[8] = nb.prev ? 1 : 0;
      this.iuData[9] = nb.next ? 1 : 0;
      this.gpu.device.queue.writeBuffer(this.iu, 0, this.iuData);
      const iu = { buffer: this.iu };
      if (!hold) {
        const pz = nb.prev ? nb.prev.pxB : this.zero;
        const pc = nb.next ? nb.next.pxA : this.zero;
        this._pass(enc, 'mid', [iu, sel.a.slot.L[0], sel.b.slot.L[0], rec.ff, rec.fb, s, rec.glob, rec.pxA, rec.pxB, pz, pc], this.mid);
        this._pass(enc, 'vmed', [iu, this.mid], this.mid2);
      }
      this._pass(enc, 'compose', [iu, colorA, hold ? colorA : colorB, this.mid2, rec ? rec.gate : this.zero, s], outView, outFormat);
      return true;
    }

    destroy() {
      for (const o of this._owned) o.destroy();
      this._owned = [];
    }
  };

  function half2float(hv) {
    const s = hv & 0x8000 ? -1 : 1;
    const e = (hv >> 10) & 0x1f;
    const f = hv & 0x3ff;
    if (e === 0) return s * 2 ** -14 * (f / 1024);
    if (e === 31) return f ? NaN : s * Infinity;
    return s * 2 ** (e - 15) * (1 + f / 1024);
  }
})();
