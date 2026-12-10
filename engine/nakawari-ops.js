// Nakawari : noyaux WebGPU et graphe de calcul (le réseau est dans nakawari.js).
//
// Tenseurs : tampons « plans » de vec4 : indice = plan * (W*H) + y * W + x, un plan = 4 canaux (comme src/rife.js).
// Un NakawariGraph enregistre une suite de passes de calcul : chaque opération renvoie son tenseur de sortie, et
// free() rend un tampon temporaire à la réserve pour la suite (jamais avant que l'opération qui le lit soit enregistrée).
// Types : « half » = f16 sur le GPU (caractéristiques), sinon f32 (mouvements, coordonnées, métriques).
(() => {
  'use strict';
  const UPS = (globalThis.UPS = globalThis.UPS || {});
  const WG = 8;

  const vt = (half) => (half ? 'vec4h' : 'vec4f');
  const PI = Math.PI;

  // ---- convolution k x k tuilée (entrée et poids en mémoire de groupe) ----
  // Fusion sélective : « zone » = tuiles de 64 px (pleine taille) à calculer ; un groupe hors zone n'écrit que des zéros.
  // f : rapport pleine taille / taille de la couche ; x0..x1, y0..y1 : pixels de sortie couverts par le groupe.
  const zoneHead = (zone) => (zone ? `@group(0) @binding(4) var<storage, read> zone: array<u32>;
var<workgroup> zflag: u32;
fn inZone(x0: u32, x1: u32, y0: u32, y1: u32) -> u32 {
  var on = 0u;
  let ta = (x0 * ${zone.f}u) / 64u; let tb = min(((x1 + 1u) * ${zone.f}u - 1u) / 64u, ${zone.gw - 1}u);
  let ua = (y0 * ${zone.f}u) / 64u; let ub = min(((y1 + 1u) * ${zone.f}u - 1u) / 64u, ${zone.gh - 1}u);
  for (var ty = ua; ty <= ub; ty++) { for (var tx = ta; tx <= tb; tx++) { on |= zone[ty * ${zone.gw}u + tx]; } }
  return on;
}
` : '');
  const zoneTest = (zone, li, x0, x1, y0, y1) => (zone
    ? `  if (${li} == 0u) { zflag = inZone(${x0}, ${x1}, ${y0}, ${y1}); }
  let zon = workgroupUniformLoad(&zflag) != 0u;
  let zk = select(0., 1., zon);
`
    : '  let zon = true; let zk = 1.;\n');

  // rows : variante pour les grands noyaux (patchs 8×8 de NeuFlow) dont la tuile d'entrée dépasse la mémoire de groupe
  // (16 Ko par défaut dans le navigateur) : une rangée du noyau (ky) à la fois, mêmes calculs dans le même ordre.
  function convWGSL({ cin4, k, S, pad, pre, post, PX, G, CB, wh, sh, dh, zone = null, rows = false }) {
    const en = wh || sh || dh ? 'enable f16;' : '';
    const W = vt(wh), M = wh ? 'mat4x4h' : 'mat4x4f', T = wh ? 'f16' : 'f32';
    const TX = WG * PX, TXI = (TX - 1) * S + k, TYI = rows ? WG : (WG - 1) * S + k, NIN = (PX - 1) * S + k, TS = TXI * TYI;
    const WS = G * (rows ? k : k * k) * 4;
    let s = `${en}
struct P { inW: u32, inH: u32, outW: u32, outH: u32, wOff: u32, bOff: u32, pre: f32, _p: u32 };
@group(0) @binding(0) var<storage, read> src: array<${vt(sh)}>;
@group(0) @binding(1) var<storage, read_write> dst: array<${vt(dh)}>;
@group(0) @binding(2) var<storage, read> wt: array<${W}>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> tile: array<${W}, ${TS * CB}>;
var<workgroup> ws: array<${W}, ${WS * CB}>;
${zoneHead(zone)}@compute @workgroup_size(${WG}, ${WG}, 1)
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let tx0 = wid.x * ${TX}u; let ty0 = wid.y * ${WG}u; let g0 = wid.z * ${G}u;
  let ox0 = tx0 + lid.x * ${PX}u; let oy = ty0 + lid.y;
  let ix0 = i32(tx0 * ${S}u) - ${pad}; let iy0 = i32(ty0 * ${S}u) - ${pad};
  let plane = p.inW * p.inH;
  _ = p.pre;
${zoneTest(zone, 'li', 'tx0', `tx0 + ${TX - 1}u`, 'ty0', `ty0 + ${WG - 1}u`)}`;
    for (let g = 0; g < G; g++) for (let n = 0; n < PX; n++) s += `  var a${g}_${n} = wt[p.bOff + g0 + ${g}u];\n`;
    if (rows) s += `  if (zon) { for (var c0 = 0u; c0 < ${cin4}u; c0 += ${CB}u) {\n`;
    if (rows) for (let ky = 0; ky < k; ky++) {
      s += `    for (var i = li; i < ${TS * CB}u; i += ${WG * WG}u) {
      let cb = i / ${TS}u; let kk = i % ${TS}u;
      let iy = iy0 + i32((kk / ${TXI}u) * ${S}u + ${ky}u); let ix = ix0 + i32(kk % ${TXI}u);
      var v = ${W}(0.);
      if (iy >= 0 && ix >= 0 && iy < i32(p.inH) && ix < i32(p.inW)) { v = ${W}(src[(c0 + cb) * plane + u32(iy) * p.inW + u32(ix)]); }
      ${pre ? `v = max(v, ${W}(0.)) + ${T}(p.pre) * min(v, ${W}(0.));` : ''}
      tile[i] = v;
    }
    for (var i = li; i < ${WS * CB}u; i += ${WG * WG}u) {
      let cb = i / ${WS}u; let r = i % ${WS}u; let g = r / ${k * 4}u; let rr = r % ${k * 4}u;
      ws[i] = wt[p.wOff + (((g0 + g) * ${k * k}u + ${ky * k}u + rr / 4u) * ${cin4}u + c0 + cb) * 4u + (rr % 4u)];
    }
    workgroupBarrier();
    for (var cb = 0u; cb < ${CB}u; cb++) {
      let rb = cb * ${TS}u + lid.y * ${TXI}u + lid.x * ${PX * S}u; let wb = cb * ${WS}u;
`;
      for (let n = 0; n < NIN; n++) s += `      let v${n} = tile[rb + ${n}u];\n`;
      for (let kx = 0; kx < k; kx++) for (let g = 0; g < G; g++) {
        const wi = (g * k + kx) * 4;
        s += `      { let m = ${M}(ws[wb + ${wi}u], ws[wb + ${wi + 1}u], ws[wb + ${wi + 2}u], ws[wb + ${wi + 3}u]);\n`;
        for (let n = 0; n < PX; n++) s += `        a${g}_${n} += m * v${n * S + kx};\n`;
        s += `      }\n`;
      }
      s += `    }\n    workgroupBarrier();\n`;
    }
    if (rows) s += `  } }\n`;
    else s += `  if (zon) { for (var c0 = 0u; c0 < ${cin4}u; c0 += ${CB}u) {
    for (var i = li; i < ${TS * CB}u; i += ${WG * WG}u) {
      let cb = i / ${TS}u; let kk = i % ${TS}u;
      let iy = iy0 + i32(kk / ${TXI}u); let ix = ix0 + i32(kk % ${TXI}u);
      var v = ${W}(0.);
      if (iy >= 0 && ix >= 0 && iy < i32(p.inH) && ix < i32(p.inW)) { v = ${W}(src[(c0 + cb) * plane + u32(iy) * p.inW + u32(ix)]); }
      ${pre ? `v = max(v, ${W}(0.)) + ${T}(p.pre) * min(v, ${W}(0.));` : ''}
      tile[i] = v;
    }
    for (var i = li; i < ${WS * CB}u; i += ${WG * WG}u) {
      let cb = i / ${WS}u; let r = i % ${WS}u; let g = r / ${k * k * 4}u; let rr = r % ${k * k * 4}u;
      ws[i] = wt[p.wOff + (((g0 + g) * ${k * k}u + rr / 4u) * ${cin4}u + c0 + cb) * 4u + (rr % 4u)];
    }
    workgroupBarrier();
    for (var cb = 0u; cb < ${CB}u; cb++) {
      let tb = cb * ${TS}u + lid.x * ${PX * S}u; let wb = cb * ${WS}u;
`;
    if (!rows) for (let ky = 0; ky < k; ky++) {
      s += `      {\n        let rb = tb + (lid.y * ${S}u + ${ky}u) * ${TXI}u;\n`;
      for (let n = 0; n < NIN; n++) s += `        let v${n} = tile[rb + ${n}u];\n`;
      for (let kx = 0; kx < k; kx++) for (let g = 0; g < G; g++) {
        const wi = (g * k * k + ky * k + kx) * 4;
        s += `        { let m = ${M}(ws[wb + ${wi}u], ws[wb + ${wi + 1}u], ws[wb + ${wi + 2}u], ws[wb + ${wi + 3}u]);\n`;
        for (let n = 0; n < PX; n++) s += `          a${g}_${n} += m * v${n * S + kx};\n`;
        s += `        }\n`;
      }
      s += `      }\n`;
    }
    if (!rows) s += `    }\n    workgroupBarrier();\n  } }\n`;
    s += `  if (oy >= p.outH) { return; }\n  let oPlane = p.outW * p.outH;\n`;
    for (let g = 0; g < G; g++) for (let n = 0; n < PX; n++) {
      s += `  if (ox0 + ${n}u < p.outW) { var r = vec4f(a${g}_${n}) * zk;`;
      if (post === 'relu') s += ' r = max(r, vec4f(0.));';
      if (post === 'gelu') s += ' r = gelu(r);';
      if (post === 'tanh10') s += ' r = tanh(r) * 10.;';
      if (post === 'leaky') s += ' r = max(r, vec4f(0.)) + 0.1 * min(r, vec4f(0.));';
      s += ` dst[(g0 + ${g}u) * oPlane + oy * p.outW + ox0 + ${n}u] = ${vt(dh)}(r); }\n`;
    }
    s += '}\n';
    if (post === 'gelu') s += `
// x * Phi(x), Phi par l'approximation d'erf d'Abramowitz et Stegun 7.1.26
fn gelu(x: vec4f) -> vec4f {
  let z = abs(x) * 0.70710678;
  let t = 1. / (1. + 0.3275911 * z);
  let e = 1. - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return x * 0.5 * (1. + sign(x) * e);
}
`;
    return s;
  }

  // ---- convolution transposée 4 x 4, pas 2 (même noyau tuilé que RIFE, sans PixelShuffle) ----
  function convTWGSL({ cin4, G4, PX, G, CB, wh, sh, dh, zone = null }) {
    const en = wh || sh || dh ? 'enable f16;' : '';
    const W = vt(wh), M = wh ? 'mat4x4h' : 'mat4x4f';
    const TX = WG * PX, TXI = TX + 2, TYI = WG + 1, TS = TXI * TYI, WS = G * 32, NG = G4 / G;
    let s = `${en}
struct P { inW: u32, inH: u32, outW: u32, outH: u32, wOff: u32, bOff: u32, pre: f32, _p: u32 };
@group(0) @binding(0) var<storage, read> src: array<${vt(sh)}>;
@group(0) @binding(1) var<storage, read_write> dst: array<${vt(dh)}>;
@group(0) @binding(2) var<storage, read> wt: array<${W}>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> tile: array<${W}, ${TS * CB}>;
var<workgroup> ws: array<${W}, ${WS * CB}>;
${zoneHead(zone)}@compute @workgroup_size(${WG}, ${WG}, 1)
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let py = wid.z / ${NG}u; let g0 = (wid.z % ${NG}u) * ${G}u;
  let n0 = wid.x * ${TX}u; let m0 = wid.y * ${WG}u;
  let n = n0 + lid.x * ${PX}u; let m = m0 + lid.y;
  let iy0 = i32(m0 + py) - 1; let ix0 = i32(n0) - 1;
  let plane = p.inW * p.inH;
${zoneTest(zone, 'li', '2u * n0', `2u * n0 + ${2 * TX - 1}u`, '2u * m0', `2u * m0 + ${2 * WG - 1}u`)}`;
    for (let q = 0; q < PX; q++) for (let px = 0; px < 2; px++) for (let g = 0; g < G; g++) s += `  var a${q}_${px}_${g} = wt[p.bOff + g0 + ${g}u];\n`;
    s += `  if (zon) { for (var c0 = 0u; c0 < ${cin4}u; c0 += ${CB}u) {
    for (var k = li; k < ${TS * CB}u; k += ${WG * WG}u) {
      let cb = k / ${TS}u; let kk = k % ${TS}u;
      let iy = iy0 + i32(kk / ${TXI}u); let ix = ix0 + i32(kk % ${TXI}u);
      var v = ${W}(0.);
      if (iy >= 0 && ix >= 0 && iy < i32(p.inH) && ix < i32(p.inW)) { v = ${W}(src[(c0 + cb) * plane + u32(iy) * p.inW + u32(ix)]); }
      tile[k] = v;
    }
    for (var k = li; k < ${WS * CB}u; k += ${WG * WG}u) {
      let col = k % 4u; let kx = (k / 4u) % 4u; let r = (k / 16u) % 2u; let g = (k / 32u) % ${G}u; let cb = k / ${WS}u;
      let ky = select(1u - py, 3u - py, r == 0u);
      ws[k] = wt[p.wOff + (((g0 + g) * 16u + ky * 4u + kx) * ${cin4}u + c0 + cb) * 4u + col];
    }
    workgroupBarrier();
    for (var cb = 0u; cb < ${CB}u; cb++) {
      let tb = cb * ${TS}u + lid.x * ${PX}u; let wb = cb * ${WS}u;
`;
    for (let r = 0; r < 2; r++) {
      s += `      {\n        let rb = tb + (lid.y + ${r}u) * ${TXI}u;\n`;
      for (let q = 0; q <= PX + 1; q++) s += `        let v${q} = tile[rb + ${q}u];\n`;
      for (let px = 0; px < 2; px++) for (let cc = 0; cc < 2; cc++) {
        const kx = cc === 0 ? 3 - px : 1 - px;
        for (let g = 0; g < G; g++) {
          const wi = ((g * 2 + r) * 4 + kx) * 4;
          s += `        { let w = ${M}(ws[wb + ${wi}u], ws[wb + ${wi + 1}u], ws[wb + ${wi + 2}u], ws[wb + ${wi + 3}u]);\n`;
          for (let q = 0; q < PX; q++) s += `          a${q}_${px}_${g} += w * v${q + px + cc};\n`;
          s += `        }\n`;
        }
      }
      s += `      }\n`;
    }
    s += `    }\n    workgroupBarrier();\n  } }\n  _ = p.pre;\n  if (m >= p.inH) { return; }\n  let oy = 2u * m + py;\n  let oPlane = p.outW * p.outH;\n`;
    for (let g = 0; g < G; g++) {
      s += `  { let rowb = (g0 + ${g}u) * oPlane + oy * p.outW;\n`;
      for (let q = 0; q < PX; q++) {
        s += `    if (n + ${q}u < p.inW) {`;
        for (let px = 0; px < 2; px++) s += ` dst[rowb + (n + ${q}u) * 2u + ${px}u] = ${vt(dh)}(vec4f(a${q}_${px}_${g}) * zk);`;
        s += ` }\n`;
      }
      s += `  }\n`;
    }
    return s + '}\n';
  }

  // ---- petits noyaux, calculés en f32 ----
  // En-tête commun : entrées en lecture, sortie, uniforme. types = demi-précision de chaque tampon.
  const head = (inputs, outHalf, struct) => {
    const any = outHalf || inputs.some((x) => x);
    let s = any ? 'enable f16;\n' : '';
    s += `struct P { ${struct} };\n`;
    inputs.forEach((h, i) => { s += `@group(0) @binding(${i}) var<storage, read> in${i}: array<${vt(h)}>;\n`; });
    s += `@group(0) @binding(${inputs.length}) var<storage, read_write> dst: array<${vt(outHalf)}>;\n`;
    s += `@group(0) @binding(${inputs.length + 1}) var<uniform> p: P;\n`;
    return s;
  };
  const MAIN = `@compute @workgroup_size(${WG}, ${WG}, 1)\nfn main(@builtin(global_invocation_id) id: vec3u)`;
  // lecture bilinéaire, zéro en dehors (grid_sample align_corners=True, padding zeros), en pixels
  const SAMPLE = (buf) => `
fn at_${buf}(base: u32, W: i32, H: i32, x: i32, y: i32) -> vec4f {
  if (x < 0 || y < 0 || x >= W || y >= H) { return vec4f(0.); }
  return vec4f(${buf}[base + u32(y * W + x)]);
}
fn samp_${buf}(base: u32, W: i32, H: i32, pos: vec2f) -> vec4f {
  let q = clamp(pos, vec2f(-2.), vec2f(f32(W) + 1., f32(H) + 1.));
  let f = floor(q); let l = q - f; let x = i32(f.x); let y = i32(f.y);
  return mix(mix(at_${buf}(base, W, H, x, y), at_${buf}(base, W, H, x + 1, y), l.x),
             mix(at_${buf}(base, W, H, x, y + 1), at_${buf}(base, W, H, x + 1, y + 1), l.x), l.y);
}
`;

  // somme pondérée de 1 à 3 tenseurs (+ gain et biais par canal sur le premier), puis activation
  const eltWGSL = ({ ins, dh, act }) => `${head(ins, dh, 'W: u32, H: u32, dOff: u32, a: f32, gain: vec4f, bias: vec4f, k: vec4f')}
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let n = p.W * p.H; let i = id.z * n + id.y * p.W + id.x;
  _ = p.a;
  var v = vec4f(in0[i]) * p.gain + p.bias;
  ${ins.length > 1 ? 'v += vec4f(in1[i]) * p.k.y;' : ''}
  ${ins.length > 2 ? 'v += vec4f(in2[i]) * p.k.z;' : ''}
  ${act === 'relu' ? 'v = max(v, vec4f(0.));' : ''}
  ${act === 'prelu' ? 'v = max(v, vec4f(0.)) + p.a * min(v, vec4f(0.));' : ''}
  ${act === 'clamp' ? 'v = clamp(v, vec4f(0.), vec4f(1.));' : ''}
  dst[p.dOff * n + i] = ${vt(dh)}(v);
}
`;

  // InstanceNorm : sommes par ligne, puis moyenne et écart-type par canal, puis normalisation
  const inRowsWGSL = (sh) => `${sh ? 'enable f16;' : ''}
struct P { W: u32, H: u32, planes: u32, _p: u32 };
@group(0) @binding(0) var<storage, read> src: array<${vt(sh)}>;
@group(0) @binding(1) var<storage, read_write> rows: array<vec4f>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= p.H || id.y >= p.planes) { return; }
  let base = id.y * p.W * p.H + id.x * p.W;
  var s = vec4f(0.);
  for (var x = 0u; x < p.W; x++) { s += vec4f(src[base + x]); }
  let m = s / f32(p.W);
  var q = vec4f(0.);
  for (var x = 0u; x < p.W; x++) { let d = vec4f(src[base + x]) - m; q += d * d; }
  rows[(id.y * p.H + id.x) * 2u] = m;
  rows[(id.y * p.H + id.x) * 2u + 1u] = q / f32(p.W);
}
`;
  const inStatsWGSL = `
struct P { W: u32, H: u32, planes: u32, _p: u32 };
@group(0) @binding(0) var<storage, read> rows: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> stats: array<vec4f>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= p.planes) { return; }
  var m = vec4f(0.);
  for (var y = 0u; y < p.H; y++) { m += rows[(id.x * p.H + y) * 2u]; }
  m /= f32(p.H);
  var v = vec4f(0.);
  for (var y = 0u; y < p.H; y++) { let d = rows[(id.x * p.H + y) * 2u] - m; v += rows[(id.x * p.H + y) * 2u + 1u] + d * d; }
  stats[id.x * 2u] = m;
  stats[id.x * 2u + 1u] = inverseSqrt(v / f32(p.H) + 1e-5);
}
`;
  const inApplyWGSL = ({ sh, dh, relu }) => `${head([sh, false], dh, 'W: u32, H: u32, _a: u32, _b: u32')}
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let i = id.z * p.W * p.H + id.y * p.W + id.x;
  var v = (vec4f(in0[i]) - in1[id.z * 2u]) * in1[id.z * 2u + 1u];
  ${relu ? 'v = max(v, vec4f(0.));' : ''}
  dst[i] = ${vt(dh)}(v);
}
`;

  // LayerNorm sur les canaux (tous les plans d'un pixel)
  const layerNormWGSL = ({ sh, wh, dh, planes }) => `${head([sh, wh], dh, 'W: u32, H: u32, wOff: u32, bOff: u32')}
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let n = p.W * p.H; let i = id.y * p.W + id.x;
  var v: array<vec4f, ${planes}>;
  var s = 0.;
  for (var c = 0u; c < ${planes}u; c++) { v[c] = vec4f(in0[c * n + i]); s += dot(v[c], vec4f(1.)); }
  let m = s / ${planes * 4}.;
  var q = 0.;
  for (var c = 0u; c < ${planes}u; c++) { let d = v[c] - m; q += dot(d, d); }
  let r = inverseSqrt(q / ${planes * 4}. + 1e-5);
  for (var c = 0u; c < ${planes}u; c++) { dst[c * n + i] = ${vt(dh)}((v[c] - m) * r * vec4f(in1[p.wOff + c]) + vec4f(in1[p.bOff + c])); }
}
`;

  // Attention à fenêtres (Swin), aussi utilisée pour l'attention globale et la correspondance globale (fenêtre = image).
  // Un groupe traite jusqu'à 64 requêtes d'une même fenêtre et fait défiler les clés par blocs en mémoire de groupe.
  // Tout est déroulé en variables nommées : des tableaux privés indexés finissent en mémoire et coûtent bien plus.
  const attnWGSL = ({ KP, VP, KB, qh, kh, vh, dh, mh }) => {
    const T = vt(mh), seq = (n) => [...Array(n).keys()];
    return `${head([qh, kh, vh], dh, 'W: u32, H: u32, wx: u32, wy: u32, sx: u32, sy: u32, scale: f32, _p: u32')}
var<workgroup> tk: array<${T}, ${KP * KB}>;
var<workgroup> tv: array<${T}, ${VP * KB}>;
// position d'origine du i-ème jeton de la fenêtre (wo), après le décalage torch.roll
fn place(wo: vec2u, i: u32) -> vec3u {
  let r = wo * vec2u(p.wx, p.wy) + vec2u(i % p.wx, i / p.wx);
  let o = (r + vec2u(p.sx, p.sy)) % vec2u(p.W, p.H);
  var region = 0u;
  if (p.sx > 0u) { region = select(select(2u, 1u, r.x < p.W - p.sx), 0u, r.x < p.W - p.wx); }
  if (p.sy > 0u) { region += 3u * select(select(2u, 1u, r.y < p.H - p.sy), 0u, r.y < p.H - p.wy); }
  return vec3u(o, region);
}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let size = p.wx * p.wy;
  let nx = p.W / p.wx;
  let wo = vec2u(wid.y % nx, wid.y / nx);
  let qi = wid.x * 64u + li;
  let n = p.W * p.H;
  let me = place(wo, min(qi, size - 1u));
  let mo = me.y * p.W + me.x;
${seq(KP).map((c) => `  let q${c} = ${T}(in0[${c}u * n + mo]);`).join('\n')}
${seq(VP).map((c) => `  var a${c} = vec4f(0.);`).join('\n')}
  var top = -1e30; var sum = 0.;
  for (var j0 = 0u; j0 < size; j0 += ${KB}u) {
    for (var i = li; i < ${KB * (KP + VP)}u; i += 64u) {
      let j = i / ${KP + VP}u; let c = i % ${KP + VP}u;
      let at = place(wo, min(j0 + j, size - 1u));
      let o = at.y * p.W + at.x;
      if (c < ${KP}u) { tk[j * ${KP}u + c] = ${T}(in1[c * n + o]); } else { tv[j * ${VP}u + c - ${KP}u] = ${T}(in2[(c - ${KP}u) * n + o]); }
    }
    workgroupBarrier();
    let m = min(${KB}u, size - j0);
    for (var j = 0u; j < m; j++) {
      let kb = j * ${KP}u; let vb = j * ${VP}u;
      var s = 0.;
${seq(KP).map((c) => `      s += f32(dot(q${c}, tk[kb + ${c}u]));`).join('\n')}
      s *= p.scale;
      if (p.sx + p.sy > 0u) { s -= select(0., 100., place(wo, j0 + j).z != me.z); }
      if (s > top) {
        let f = exp(top - s);
${seq(VP).map((c) => `        a${c} *= f;`).join('\n')}
        sum *= f; top = s;
      }
      let e = exp(s - top);
      sum += e;
${seq(VP).map((c) => `      a${c} += e * vec4f(tv[vb + ${c}u]);`).join('\n')}
    }
    workgroupBarrier();
  }
  if (qi >= size) { return; }
${seq(VP).map((c) => `  dst[${c}u * n + mo] = ${vt(dh)}(a${c} / sum);`).join('\n')}
}
`;
  };

  // Même attention sur les cœurs tensoriels (chromium-experimental-subgroup-matrix, tuiles f16 16×16×16, cumul f32).
  // 128 threads = 4 sous-groupes de 32, 16 requêtes chacun ; clés par blocs de 32 en mémoire de groupe.
  // Deux passages sur les clés : maxima et sommes du softmax, puis somme pondérée des valeurs (pas de remise à
  // l'échelle des accumulateurs, inaccessibles élément par élément). Q·Kᵀ est recalculé au 2e passage : peu coûteux ici.
  const attnMatWGSL = ({ KP, VP, dh }) => {
    const KC = KP * 4, VC = VP * 4, VC16 = Math.ceil(VC / 16) * 16, KB = 32;
    const KOFF = 0, VOFF = KB * KC, POFF = VOFF + KB * VC16;
    const SH = Math.max(64 * KC, POFF + 4 * 16 * KB);
    const seq = (n) => [...Array(n).keys()];
    const QM = KC / 16, VM = VC16 / 16;
    const scores = (load) => `
    ${load}
    workgroupBarrier();
    for (var nb = 0u; nb < ${KB / 16}u; nb++) {
      var s = C();
${seq(QM).map((c) => `      s = subgroupMatrixMultiplyAccumulate(q${c}, subgroupMatrixLoad<R, col_major>(&sh, ${KOFF}u + nb * ${16 * KC}u + ${c * 16}u, ${KC}u), s);`).join('\n')}
      subgroupMatrixStore<row_major>(&ss, sg * ${16 * KB}u + nb * 16u, s, ${KB}u);
    }
    workgroupBarrier();`;
    const loadK = `for (var i = li; i < ${KB * KP}u; i += 128u) {
      let j = i / ${KP}u; let c = i % ${KP}u;
      let at = place(wo, min(j0 + j, size - 1u));
      let v = in1[c * n + at.y * p.W + at.x];
      let b = ${KOFF}u + j * ${KC}u + c * 4u;
      sh[b] = v.x; sh[b + 1u] = v.y; sh[b + 2u] = v.z; sh[b + 3u] = v.w;
    }`;
    const loadV = `for (var i = li; i < ${KB * (VC16 / 4)}u; i += 128u) {
      let j = i / ${VC16 / 4}u; let c = i % ${VC16 / 4}u;
      var v = vec4h(0.);
      if (c < ${VP}u) { let at = place(wo, min(j0 + j, size - 1u)); v = in2[c * n + at.y * p.W + at.x]; }
      let b = ${VOFF}u + j * ${VC16}u + c * 4u;
      sh[b] = v.x; sh[b + 1u] = v.y; sh[b + 2u] = v.z; sh[b + 3u] = v.w;
    }`;
    return `enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;
struct P { W: u32, H: u32, wx: u32, wy: u32, sx: u32, sy: u32, scale: f32, _p: u32 };
@group(0) @binding(0) var<storage, read> in0: array<vec4h>;
@group(0) @binding(1) var<storage, read> in1: array<vec4h>;
@group(0) @binding(2) var<storage, read> in2: array<vec4h>;
@group(0) @binding(3) var<storage, read_write> dst: array<${vt(dh)}>;
@group(0) @binding(4) var<uniform> p: P;
alias L = subgroup_matrix_left<f16, 16, 16>;
alias R = subgroup_matrix_right<f16, 16, 16>;
alias C = subgroup_matrix_result<f32, 16, 16>;
var<workgroup> sh: array<f16, ${SH}>;
var<workgroup> ss: array<f32, ${4 * 16 * KB}>;
fn place(wo: vec2u, i: u32) -> vec3u {
  let r = wo * vec2u(p.wx, p.wy) + vec2u(i % p.wx, i / p.wx);
  let o = (r + vec2u(p.sx, p.sy)) % vec2u(p.W, p.H);
  var region = 0u;
  if (p.sx > 0u) { region = select(select(2u, 1u, r.x < p.W - p.sx), 0u, r.x < p.W - p.wx); }
  if (p.sy > 0u) { region += 3u * select(select(2u, 1u, r.y < p.H - p.sy), 0u, r.y < p.H - p.wy); }
  return vec3u(o, region);
}
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u, @builtin(subgroup_id) sg: u32, @builtin(subgroup_invocation_id) lane: u32) {
  let size = p.wx * p.wy;
  let nx = p.W / p.wx;
  let wo = vec2u(wid.y % nx, wid.y / nx);
  let n = p.W * p.H;
  // requêtes du groupe -> mémoire de groupe [requête][canal], puis 16 lignes par sous-groupe en matrices
  for (var i = li; i < ${64 * KP}u; i += 128u) {
    let r = i / ${KP}u; let c = i % ${KP}u;
    let at = place(wo, min(wid.x * 64u + r, size - 1u));
    let v = in0[c * n + at.y * p.W + at.x];
    let b = r * ${KC}u + c * 4u;
    sh[b] = v.x; sh[b + 1u] = v.y; sh[b + 2u] = v.z; sh[b + 3u] = v.w;
  }
  workgroupBarrier();
${seq(QM).map((c) => `  let q${c} = subgroupMatrixLoad<L, row_major>(&sh, sg * ${16 * KC}u + ${c * 16}u, ${KC}u);`).join('\n')}
  workgroupBarrier();
  // chaque paire de lignes de sous-groupe : ligne = lane / 2, moitié des 32 clés du bloc = lane % 2
  let row = lane / 2u; let half = lane % 2u;
  let me = place(wo, min(wid.x * 64u + sg * 16u + row, size - 1u));
  var top = -1e30; var sum = 0.;
  for (var j0 = 0u; j0 < size; j0 += ${KB}u) {
${scores(loadK)}
    var bt = -1e30;
    for (var k = 0u; k < 16u; k++) {
      let j = half * 16u + k;
      var s = ss[sg * ${16 * KB}u + row * ${KB}u + j] * p.scale;
      if (p.sx + p.sy > 0u) { s -= select(0., 100., place(wo, j0 + j).z != me.z); }
      if (j0 + j >= size) { s = -1e30; }
      ss[sg * ${16 * KB}u + row * ${KB}u + j] = s;
      bt = max(bt, s);
    }
    bt = max(bt, subgroupShuffleXor(bt, 1u));
    let nt = max(top, bt);
    var bs = 0.;
    for (var k = 0u; k < 16u; k++) { bs += exp(ss[sg * ${16 * KB}u + row * ${KB}u + half * 16u + k] - nt); }
    bs += subgroupShuffleXor(bs, 1u);
    sum = sum * exp(top - nt) + bs; top = nt;
    workgroupBarrier();
  }
  let inv = 1. / sum;
${seq(VM).map((c) => `  var o${c} = C();`).join('\n')}
  for (var j0 = 0u; j0 < size; j0 += ${KB}u) {
${scores(loadK + '\n    ' + loadV)}
    for (var k = 0u; k < 16u; k++) {
      let j = half * 16u + k;
      var s = ss[sg * ${16 * KB}u + row * ${KB}u + j] * p.scale;
      if (p.sx + p.sy > 0u) { s -= select(0., 100., place(wo, j0 + j).z != me.z); }
      var e = exp(s - top) * inv;
      if (j0 + j >= size) { e = 0.; }
      sh[${POFF}u + sg * ${16 * KB}u + row * ${KB}u + j] = f16(e);
    }
    workgroupBarrier();
    for (var kb = 0u; kb < ${KB / 16}u; kb++) {
      let pm = subgroupMatrixLoad<L, row_major>(&sh, ${POFF}u + sg * ${16 * KB}u + kb * 16u, ${KB}u);
${seq(VM).map((c) => `      o${c} = subgroupMatrixMultiplyAccumulate(pm, subgroupMatrixLoad<R, row_major>(&sh, ${VOFF}u + kb * ${16 * VC16}u + ${c * 16}u, ${VC16}u), o${c});`).join('\n')}
    }
    workgroupBarrier();
  }
  // sortie : 16 canaux à la fois via la mémoire de groupe, chaque thread écrit 8 valeurs (2 vec4) de sa ligne
  let qi = wid.x * 64u + sg * 16u + row;
  let mo = me.y * p.W + me.x;
${seq(VM).map((c) => `  subgroupMatrixStore<row_major>(&ss, sg * ${16 * KB}u, o${c}, ${KB}u);
  workgroupBarrier();
  for (var h = 0u; h < 2u; h++) {
    let c4 = ${c * 4}u + half * 2u + h;
    let b = sg * ${16 * KB}u + row * ${KB}u + (half * 2u + h) * 4u;
    if (qi < size && c4 < ${VP}u) { dst[c4 * n + mo] = ${vt(dh)}(vec4f(ss[b], ss[b + 1u], ss[b + 2u], ss[b + 3u])); }
  }
  workgroupBarrier();`).join('\n')}
}
`;
  };

  // Correspondance locale : softmax des corrélations dans un rayon, position attendue - position
  const localCorrWGSL = ({ sh, planes, R }) => `${head([sh, sh], false, 'W: u32, H: u32, _a: u32, _b: u32')}
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let n = p.W * p.H; let i = id.y * p.W + id.x;
  var q: array<vec4f, ${planes}>;
  for (var c = 0u; c < ${planes}u; c++) { q[c] = vec4f(in0[c * n + i]); }
  var top = -1e30; var sum = 0.; var acc = vec2f(0.);
  for (var dy = -${R}; dy <= ${R}; dy++) {
    for (var dx = -${R}; dx <= ${R}; dx++) {
      let x = i32(id.x) + dx; let y = i32(id.y) + dy;
      if (x < 0 || y < 0 || x >= i32(p.W) || y >= i32(p.H)) { continue; }
      var s = 0.;
      for (var c = 0u; c < ${planes}u; c++) { s += dot(q[c], vec4f(in1[c * n + u32(y) * p.W + u32(x)])); }
      s *= ${1 / Math.sqrt(planes * 4)};
      if (s > top) { let f = exp(top - s); acc *= f; sum *= f; top = s; }
      let e = exp(s - top); sum += e; acc += e * vec2f(f32(dx), f32(dy));
    }
  }
  dst[i] = vec4f(acc / sum, 0., 0.);
}
`;

  // Propagation locale du mouvement (attention 3 x 3 ; hors image : score 0 et mouvement nul, comme F.unfold)
  const localPropWGSL = ({ sh, planes }) => `${head([sh, sh, false], false, 'W: u32, H: u32, _a: u32, _b: u32')}
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let n = p.W * p.H; let i = id.y * p.W + id.x;
  var q: array<vec4f, ${planes}>;
  for (var c = 0u; c < ${planes}u; c++) { q[c] = vec4f(in0[c * n + i]); }
  var s: array<f32, 9>; var v: array<vec2f, 9>; var top = -1e30;
  for (var k = 0; k < 9; k++) {
    let x = i32(id.x) + k % 3 - 1; let y = i32(id.y) + k / 3 - 1;
    var d = 0.; var f = vec2f(0.);
    if (x >= 0 && y >= 0 && x < i32(p.W) && y < i32(p.H)) {
      let o = u32(y) * p.W + u32(x);
      for (var c = 0u; c < ${planes}u; c++) { d += dot(q[c], vec4f(in1[c * n + o])); }
      f = in2[o].xy;
    }
    s[k] = d * ${1 / Math.sqrt(planes * 4)}; v[k] = f; top = max(top, s[k]);
  }
  var sum = 0.; var acc = vec2f(0.);
  for (var k = 0; k < 9; k++) { let e = exp(s[k] - top); sum += e; acc += e * v[k]; }
  dst[i] = vec4f(acc / sum, 0., 0.);
}
`;

  // Rééchantillonnage bilinéaire (sans antialias), align_corners au choix, valeurs multipliées par « factor » (x, y)
  const resizeWGSL = ({ sh, dh }) => `${head([sh], dh, 'inW: u32, inH: u32, outW: u32, outH: u32, rx: f32, ry: f32, off: f32, fx: f32, fy: f32')}
${MAIN} {
  if (id.x >= p.outW || id.y >= p.outH) { return; }
  let sx = max((f32(id.x) + p.off) * p.rx - p.off, 0.); let sy = max((f32(id.y) + p.off) * p.ry - p.off, 0.);
  let x0 = min(u32(sx), p.inW - 1u); let y0 = min(u32(sy), p.inH - 1u);
  let x1 = min(x0 + 1u, p.inW - 1u); let y1 = min(y0 + 1u, p.inH - 1u);
  let lx = sx - f32(x0); let ly = sy - f32(y0);
  let b = id.z * p.inW * p.inH;
  let v = mix(mix(vec4f(in0[b + y0 * p.inW + x0]), vec4f(in0[b + y0 * p.inW + x1]), lx),
              mix(vec4f(in0[b + y1 * p.inW + x0]), vec4f(in0[b + y1 * p.inW + x1]), lx), ly);
  dst[id.z * p.outW * p.outH + id.y * p.outW + id.x] = ${vt(dh)}(v * vec4f(p.fx, p.fy, p.fx, p.fy));
}
`;

  // Déplacement arrière (flow_warp)
  const warpWGSL = ({ sh, dh }) => `${head([sh, false], dh, 'W: u32, H: u32, _a: u32, _b: u32')}
${SAMPLE('in0')}
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let n = p.W * p.H; let i = id.y * p.W + id.x;
  let f = in1[i].xy;
  dst[id.z * n + i] = ${vt(dh)}(samp_in0(id.z * n, i32(p.W), i32(p.H), vec2f(id.xy) + f));
}
`;

  // Agrandissement convexe x4 du mouvement (masque 9 x 4 x 4)
  const convexWGSL = (mh) => `${head([mh, false], false, 'W: u32, H: u32, _a: u32, _b: u32')}
${MAIN} {
  let W = p.W; let H = p.H;
  if (id.x >= W * 4u || id.y >= H * 4u) { return; }
  let n = W * H; let c = id.xy / 4u; let k = id.xy % 4u;
  let i = c.y * W + c.x;
  var m: array<f32, 9>; var top = -1e30;
  for (var j = 0u; j < 9u; j++) { m[j] = vec4f(in0[(j * 4u + k.y) * n + i])[k.x]; top = max(top, m[j]); }
  var sum = 0.; var acc = vec2f(0.);
  for (var j = 0; j < 9; j++) {
    let x = i32(c.x) + j % 3 - 1; let y = i32(c.y) + j / 3 - 1;
    let e = exp(m[j] - top); sum += e;
    if (x >= 0 && y >= 0 && x < i32(W) && y < i32(H)) { acc += e * in1[u32(y) * W + u32(x)].xy; }
  }
  dst[id.y * W * 4u + id.x] = vec4f(4. * acc / sum, 0., 0.);
}
`;

  // ---- NeuFlow v2 ----
  // Agrandissement ×2 au plus proche (F.interpolate nearest), multiplié par gain ; écrit à partir du plan dOff de dst
  const up2WGSL = ({ sh, dh }) => `${head([sh], dh, 'W: u32, H: u32, dOff: u32, gain: f32')}
${MAIN} {
  if (id.x >= p.W * 2u || id.y >= p.H * 2u) { return; }
  let v = vec4f(in0[id.z * p.W * p.H + (id.y / 2u) * p.W + id.x / 2u]) * p.gain;
  dst[(p.dOff + id.z) * p.W * p.H * 4u + id.y * p.W * 2u + id.x] = ${vt(dh)}(v);
}
`;
  // Corrélation locale (CorrBlock, rayon 4) : f0(x) · f1(x + mouvement + (dx, dy)) / √128, f1 lu en bilinéaire avec des
  // zéros hors image (grid_sample, align_corners). Comme la lecture est linéaire, on calcule les 10 × 10 produits aux
  // points entiers voisins puis on les interpole. Canal k = (dx + 4) * 9 + (dy + 4) ; 81 canaux, 21 plans.
  const corrWGSL = ({ sh, dh, planes }) => `${head([sh, sh, false], dh, 'W: u32, H: u32, dOff: u32, _b: u32')}
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let n = p.W * p.H; let i = id.y * p.W + id.x;
  var q: array<vec4f, ${planes}>;
  for (var c = 0u; c < ${planes}u; c++) { q[c] = vec4f(in0[c * n + i]); }
  let pt = vec2f(id.xy) + in2[i].xy;
  let b = floor(pt); let f = pt - b;
  let x0 = i32(b.x) - 4; let y0 = i32(b.y) - 4;
  var d: array<f32, 100>;
  for (var r = 0; r < 10; r++) {
    let y = y0 + r;
    for (var c = 0; c < 10; c++) {
      let x = x0 + c;
      var s = 0.;
      if (x >= 0 && y >= 0 && x < i32(p.W) && y < i32(p.H)) {
        let j = u32(y) * p.W + u32(x);
        for (var k = 0u; k < ${planes}u; k++) { s += dot(q[k], vec4f(in1[k * n + j])); }
      }
      d[r * 10 + c] = s * ${1 / Math.sqrt(planes * 4)};
    }
  }
  for (var o = 0u; o < 21u; o++) {
    var v = vec4f(0.);
    for (var e = 0u; e < 4u; e++) {
      let k = o * 4u + e;
      if (k < 81u) {
        let dx = k / 9u; let dy = k % 9u; let a = dy * 10u + dx;
        v[e] = (1. - f.x) * (1. - f.y) * d[a] + f.x * (1. - f.y) * d[a + 1u] + (1. - f.x) * f.y * d[a + 10u] + f.x * f.y * d[a + 11u];
      }
    }
    dst[(p.dOff + o) * n + i] = ${vt(dh)}(v);
  }
}
`;
  // Sortie d'un raffinement : mouvement + Δ (canaux 0-1) ; contexte d'itération = hardtanh(canaux 2-65, ±4), écrit
  // dans l'entrée X du raffinement suivant (plans dOff…dOff+15), puis le plan (mouvement, rayon 4, 0).
  const refineOutWGSL = (xh) => `${xh ? 'enable f16;' : ''}
struct P { W: u32, H: u32, dOff: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> y: array<vec4f>;
@group(0) @binding(1) var<storage, read> fin: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> fout: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> X: array<${vt(xh)}>;
@group(0) @binding(4) var<uniform> p: P;
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let n = p.W * p.H; let i = id.y * p.W + id.x;
  var cur = y[i];
  for (var j = 0u; j < 16u; j++) {
    let nxt = y[(j + 1u) * n + i];
    X[(p.dOff + j) * n + i] = ${vt(xh)}(clamp(vec4f(cur.z, cur.w, nxt.x, nxt.y), vec4f(-4.), vec4f(4.)));
    cur = nxt;
  }
  let fl = fin[i].xy + y[i].xy;
  fout[i] = vec4f(fl, 0., 0.);
  X[(p.dOff + 16u) * n + i] = ${vt(xh)}(vec4f(fl, 4., 0.));
}
`;
  // Agrandissement convexe ×8 de NeuFlow (softmax sur 9 voisins ; masque : canal j * 64 + ky * 8 + kx), × 8
  const convex8WGSL = (mh) => `${head([mh, false], false, 'W: u32, H: u32, _a: u32, _b: u32')}
${MAIN} {
  let W = p.W; let H = p.H;
  if (id.x >= W * 8u || id.y >= H * 8u) { return; }
  let n = W * H; let c = id.xy / 8u; let k = id.xy % 8u;
  let i = c.y * W + c.x;
  var m: array<f32, 9>; var top = -1e30;
  for (var j = 0u; j < 9u; j++) { let ch = j * 64u + k.y * 8u + k.x; m[j] = vec4f(in0[(ch / 4u) * n + i])[ch % 4u]; top = max(top, m[j]); }
  var sum = 0.; var acc = vec2f(0.);
  for (var j = 0; j < 9; j++) {
    let x = i32(c.x) + j % 3 - 1; let y = i32(c.y) + j / 3 - 1;
    let e = exp(m[j] - top); sum += e;
    if (x >= 0 && y >= 0 && x < i32(W) && y < i32(H)) { acc += e * in1[u32(y) * W + u32(x)].xy; }
  }
  dst[id.y * W * 8u + id.x] = vec4f(8. * acc / sum, 0., 0.);
}
`;

  // Les 14 canaux d'entrée de MetricNet : images, erreur de déplacement, mouvements, occultations
  const metricInWGSL = (sh, dh) => `${head([sh, sh, false, false], dh, 'W: u32, H: u32, _a: u32, _b: u32')}
${SAMPLE('in0')}${SAMPLE('in1')}${SAMPLE('in2')}${SAMPLE('in3')}
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let W = i32(p.W); let H = i32(p.H); let n = p.W * p.H; let i = id.y * p.W + id.x;
  let pos = vec2f(id.xy);
  let a = vec4f(in0[i]).xyz; let b = vec4f(in1[i]).xyz;
  let f = in2[i].xy; let g = in3[i].xy;
  let e0 = dot(abs(a - samp_in1(0u, W, H, pos + f).xyz), vec3f(1. / 3.));
  let e1 = dot(abs(b - samp_in0(0u, W, H, pos + g).xyz), vec3f(1. / 3.));
  let limit = 0.01 * (length(f) + length(g)) + 0.5;
  let o0 = select(0., 1., length(f + samp_in3(0u, W, H, pos + f).xy) > limit);
  let o1 = select(0., 1., length(g + samp_in2(0u, W, H, pos + g).xy) > limit);
  let mid = vec2f(f32(p.W) - 1., f32(p.H) - 1.) * 0.5;
  dst[i] = ${vt(dh)}(vec4f(a, b.x));
  dst[n + i] = ${vt(dh)}(vec4f(b.yz, -e0, -e1));
  dst[2u * n + i] = ${vt(dh)}(vec4f(f / mid, g / mid));
  dst[3u * n + i] = ${vt(dh)}(vec4f(o0, o1, 0., 0.));
}
`;

  // Splatting « softmax » en listes chaînées : chaque pixel source s'inscrit sur ses 4 pixels d'arrivée, puis chaque
  // pixel d'arrivée parcourt sa liste (calcul exact en f32, sans les débordements d'un cumul atomique en virgule fixe).
  const SPLAT_P = 'struct P { W: u32, H: u32, side: u32, comp: u32 };\nstruct Gl { t: f32 };';
  const splatClearWGSL = `
@group(0) @binding(0) var<storage, read_write> heads: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x < arrayLength(&heads)) { heads[id.x] = 0u; } }
`;
  const splatLinkWGSL = `${SPLAT_P}
@group(0) @binding(0) var<storage, read> flow: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> links: array<u32>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<uniform> gl: Gl;
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let i = id.y * p.W + id.x;
  let t = select(gl.t, 1. - gl.t, p.side == 1u);
  let q = clamp(vec2f(id.xy) + t * flow[i].xy, vec2f(-2.), vec2f(f32(p.W) + 1., f32(p.H) + 1.));
  let f = floor(q);
  for (var k = 0u; k < 4u; k++) {
    let x = i32(f.x) + i32(k & 1u); let y = i32(f.y) + i32(k >> 1u);
    if (x < 0 || y < 0 || x >= i32(p.W) || y >= i32(p.H)) { continue; }
    let e = i * 4u + k;
    links[e] = atomicExchange(&heads[u32(y) * p.W + u32(x)], e + 1u);
  }
}
`;
  const splatGatherWGSL = ({ sh, dh, den: withDen = false }) => `${sh || dh ? 'enable f16;' : ''}
${SPLAT_P}
@group(0) @binding(0) var<storage, read> val: array<${vt(sh)}>;
@group(0) @binding(1) var<storage, read> flow: array<vec4f>;
@group(0) @binding(2) var<storage, read> metric: array<vec4f>;
@group(0) @binding(3) var<storage, read> heads: array<u32>;
@group(0) @binding(4) var<storage, read> links: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst: array<${vt(dh)}>;
@group(0) @binding(6) var<uniform> p: P;
@group(0) @binding(7) var<uniform> gl: Gl;
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let n = p.W * p.H; let o = id.y * p.W + id.x;
  let t = select(gl.t, 1. - gl.t, p.side == 1u);
  let base = id.z * n;
  var acc = vec4f(0.); var den = 0.;
  var e = heads[o];
  var seen = 0u;
  while (e != 0u && seen < 4096u) {
    let i = (e - 1u) / 4u; let k = (e - 1u) % 4u;
    let q = vec2f(f32(i % p.W), f32(i / p.W)) + t * flow[i].xy;
    let l = q - floor(q);
    let w = select(1. - l.x, l.x, (k & 1u) == 1u) * select(1. - l.y, l.y, (k >> 1u) == 1u) * exp(t * metric[i][p.comp]);
    acc += w * vec4f(val[base + i]); den += w;
    e = links[e - 1u]; seen++;
  }
  dst[base + o] = ${vt(dh)}(${withDen ? 'vec4f((acc / (den + 1e-7)).xyz, den)' : 'acc / (den + 1e-7)'});
}
`;

  // ---- fusion sélective (tools/nakawari/selective.py) ----
  // Score d'une tuile de 64 px : désaccord entre les deux images déplacées en pleine taille (moyenne des 3 canaux,
  // 1 là où l'une a un trou), moyenné par blocs de 8 px, maximum sur la tuile. Un groupe par tuile.
  const tileScoreWGSL = (h) => `${h ? 'enable f16;' : ''}
struct P { W: u32, H: u32, gw: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> w0: array<vec4f>;
@group(0) @binding(1) var<storage, read> w1: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> score: array<vec4f>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> block: array<f32, 64>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let x0 = wid.x * 64u + lid.x * 8u; let y0 = wid.y * 64u + lid.y * 8u;
  var s = 0.;
  for (var y = y0; y < y0 + 8u; y++) {
    for (var x = x0; x < x0 + 8u; x++) {
      let a = w0[y * p.W + x]; let b = w1[y * p.W + x];
      var d = (abs(a.x - b.x) + abs(a.y - b.y) + abs(a.z - b.z)) / 3.;
      if (a.w < 1e-3 || b.w < 1e-3) { d = max(d, 1.); }
      s += d;
    }
  }
  block[li] = s / 64.;
  workgroupBarrier();
  if (li == 0u) {
    var m = 0.;
    for (var k = 0u; k < 64u; k++) { m = max(m, block[k]); }
    score[wid.y * p.gw + wid.x] = vec4f(m, 0., 0., 0.);
  }
}
`;
  // tuiles choisies (score > seuil) et zone de calcul de la fusion (choisies + une tuile autour)
  const tileMaskWGSL = `
struct P { gw: u32, gh: u32, th: f32, _b: u32 };
@group(0) @binding(0) var<storage, read> score: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> sel: array<u32>;
@group(0) @binding(2) var<storage, read_write> zone: array<u32>;
@group(0) @binding(3) var<uniform> p: P;
${MAIN} {
  if (id.x >= p.gw || id.y >= p.gh) { return; }
  let i = id.y * p.gw + id.x;
  sel[i] = select(0u, 1u, score[i].x > p.th);
  var z = 0u;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let x = i32(id.x) + dx; let y = i32(id.y) + dy;
      if (x >= 0 && y >= 0 && x < i32(p.gw) && y < i32(p.gh) && score[u32(y) * p.gw + u32(x)].x > p.th) { z = 1u; }
    }
  }
  zone[i] = z;
}
`;
  // image finale : fusion sur les tuiles choisies ; ailleurs, mélange pondéré des deux images déplacées en pleine
  // taille (trous : image RIFE à demi-taille, agrandie en bilinéaire).
  const composeWGSL = (fh) => `${fh ? 'enable f16;' : ''}
struct P { W: u32, H: u32, gw: u32, _b: u32 };
struct Gl { t: f32 };
@group(0) @binding(0) var<storage, read> w0: array<vec4f>;
@group(0) @binding(1) var<storage, read> w1: array<vec4f>;
@group(0) @binding(2) var<storage, read> rife: array<vec4f>;
@group(0) @binding(3) var<storage, read> fus: array<${vt(fh)}>;
@group(0) @binding(4) var<storage, read> sel: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(6) var<uniform> p: P;
@group(0) @binding(7) var<uniform> gl: Gl;
fn rifeAt(x: i32, y: i32) -> vec3f {
  let w = i32(p.W / 2u); let h = i32(p.H / 2u);
  return rife[u32(clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1))].xyz;
}
${MAIN} {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let i = id.y * p.W + id.x;
  var v: vec3f;
  if (sel[(id.y / 64u) * p.gw + id.x / 64u] != 0u) {
    v = vec4f(fus[i]).xyz;
  } else {
    let t = gl.t; let a = w0[i]; let b = w1[i];
    let dd = (1. - t) * a.w + t * b.w;
    if (dd < 1e-4) {
      let q = (vec2f(id.xy) + 0.5) * 0.5 - 0.5;
      let f = floor(q); let l = q - f; let x = i32(f.x); let y = i32(f.y);
      v = mix(mix(rifeAt(x, y), rifeAt(x + 1, y), l.x), mix(rifeAt(x, y + 1), rifeAt(x + 1, y + 1), l.x), l.y);
    } else {
      v = ((1. - t) * a.w * a.xyz + t * b.w * b.xyz) / (dd + 1e-7);
    }
  }
  dst[i] = vec4f(clamp(v, vec3f(0.), vec3f(1.)), 0.);
}
`;

  // PixelShuffle(2) : 4C canaux -> C canaux deux fois plus grands
  const shuffleWGSL = (h) => `${head([h], h, 'W: u32, H: u32, _a: u32, _b: u32')}
${MAIN} {
  if (id.x >= p.W * 2u || id.y >= p.H * 2u) { return; }
  let n = p.W * p.H; let c = id.xy / 2u; let k = (id.y % 2u) * 2u + (id.x % 2u);
  let i = c.y * p.W + c.x;
  var v = vec4f(0.);
  for (var j = 0u; j < 4u; j++) { v[j] = vec4f(in0[(id.z * 4u + j) * n + i])[k]; }
  dst[id.z * n * 4u + id.y * p.W * 2u + id.x] = ${vt(h)}(v);
}
`;

  class NakawariGraph {
    // wbuf : poids sur le GPU (vec4h si half, sinon vec4f) ; layers : manifeste de l'export
    constructor(device, wbuf, layers, half) {
      this.device = device; this.wbuf = wbuf; this.L = layers; this.half = half;
      this.pipes = new Map(); this.pool = []; this.buffers = []; this.ops = null; this.keep = false; this.taps = {}; this.zone = null;
      this.maxWS = device.limits.maxComputeWorkgroupStorageSize; // mémoire de groupe disponible
      this.tune = globalThis.NAKAWARI_TUNE || {}; // banc : formes des groupes imposées
      this.gl = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    destroy() { this.buffers.forEach((b) => b.destroy()); this.buffers = []; this.pool = []; this.gl.destroy(); }
    // Crée les pipelines des listes enregistrées, tous en parallèle (le navigateur les compile sur plusieurs cœurs :
    // une par une, la compilation prend bien plus longtemps), puis les groupes de liaison.
    async compile(...lists) {
      const ops = lists.flatMap((l) => l.ops);
      await Promise.all([...new Set(ops.map((o) => o.code))].filter((c) => !this.pipes.has(c)).map(async (code) => {
        const module = this.device.createShaderModule({ code });
        try {
          this.pipes.set(code, await this.device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }));
        } catch (e) {
          // noyau fautif : ses lignes clés dans le message
          const key = code.split('\n').filter((l) => /var<workgroup>|workgroup_size|struct P/.test(l)).join('\n');
          throw new Error(`${e.message}\n--- noyau ---\n${key}`);
        }
      }));
      for (const o of ops) {
        o.pipe = this.pipes.get(o.code);
        o.bg = this.device.createBindGroup({ layout: o.pipe.getBindGroupLayout(0), entries: o.bufs.map((b, i) => ({ binding: i, resource: b.buffer ? b : { buffer: b } })) });
      }
    }
    buffer(bytes) {
      const b = this.device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      this.buffers.push(b);
      return b;
    }
    // c canaux, w x h ; f32 forcé pour les mouvements et métriques
    alloc(c, w, h, full = false) {
      const half = this.half && !full, planes = Math.ceil(c / 4);
      const bytes = Math.max(16, planes * w * h * (half ? 8 : 16));
      let best = -1;
      for (let i = 0; i < this.pool.length; i++) {
        const s = this.pool[i].size;
        if (s >= bytes && s <= bytes * 1.25 && (best < 0 || s < this.pool[best].size)) best = i;
      }
      const buf = best >= 0 ? this.pool.splice(best, 1)[0] : this.buffer(bytes);
      return { buf, c, w, h, planes, half };
    }
    // données fixes (positions, coordonnées) : jamais un tampon de la réserve, qu'une passe antérieure écraserait
    constant(c, w, h, data) {
      const planes = Math.ceil(c / 4), buf = this.buffer(planes * w * h * 16);
      this.device.queue.writeBuffer(buf, 0, data);
      return { buf, c, w, h, planes, half: false };
    }
    free(...tensors) { if (!this.keep) for (const t of tensors) if (!t.view) this.pool.push(t.buf); }
    uniform(vals, size = 64) {
      const b = this.device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.buffers.push(b);
      const dv = new DataView(new ArrayBuffer(size));
      vals.forEach((v, i) => (typeof v === 'object' ? dv.setFloat32(i * 4, v.f, true) : dv.setUint32(i * 4, v, true)));
      this.device.queue.writeBuffer(b, 0, dv.buffer);
      return b;
    }
    // stage : étape du réseau en cours d'enregistrement (chronométrage par étape, test/nakawari.html?profile=1)
    add(code, bufs, x, y, z = 1) { this.ops.push({ code, bufs, wg: [x, y, z], stage: this.stage }); }
    // enregistre les opérations de « build » dans une liste rejouable
    record(build) {
      const ops = (this.ops = []);
      const out = build();
      this.ops = null;
      return { ops, out };
    }
    run(pass, ops) {
      for (const o of ops) { pass.setPipeline(o.pipe); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.wg); }
    }

    // ---- opérations ----
    conv(name, x, { pre = null, post = '', full = false } = {}) {
      const l = this.L[name];
      if (!l) throw new Error('couche absente : ' + name);
      const { k, stride: S, pad } = l, cin4 = Math.ceil(l.cin / 4), cout4 = Math.ceil(l.cout / 4);
      if (x.planes !== cin4) throw new Error(`${name} : ${x.planes} plans au lieu de ${cin4}`);
      const outW = Math.floor((x.w + 2 * pad - k) / S) + 1, outH = Math.floor((x.h + 2 * pad - k) / S) + 1;
      const out = this.alloc(l.cout, outW, outH, full);
      const bpe = this.half ? 8 : 16;
      // formes mesurées sur RTX 4060 (test/nakawari.html?profile=1&tune=…) : 16 groupes de sortie en 1 x 1, 4 pixels par thread en 3 x 3
      const best = k === 1 ? { PX: 2, G: 16, CB: 4 } : { PX: 4, G: 4, CB: 2 };
      let { PX, G, CB } = { ...best, ...this.tune['k' + k] };
      if (k > 3 || outW < 16) PX = 1;
      if (k > 3) G = 1;
      while (cout4 % G) G--;
      const need = () => (((WG * PX - 1) * S + k) * ((WG - 1) * S + k) + G * k * k * 4) * CB * bpe;
      const fit = () => { while (CB > 1 && (cin4 % CB || need() > this.maxWS)) CB--; };
      fit();
      while (need() > this.maxWS && (PX > 1 || G > 1)) { if (G > 1) G >>= 1; else PX >>= 1; }
      // trop grand même réduit (ou NAKAWARI_ROWS, pour le vérifier) : une rangée du noyau à la fois
      const rows = need() > this.maxWS || (globalThis.NAKAWARI_ROWS === true && k > 3);
      if (rows) { PX = 1; G = 1; CB = 1; }
      const zone = this.zoneOf(outW);
      const code = convWGSL({ cin4, k, S, pad, pre: pre !== null, post, PX, G, CB, wh: this.half, sh: x.half, dh: out.half, zone, rows });
      const u = this.uniform([x.w, x.h, outW, outH, l.w, l.b, { f: pre ?? 0 }, 0]);
      this.add(code, [x.buf, out.buf, this.wbuf, u, ...(zone ? [this.zone.buf] : [])], Math.ceil(outW / (WG * PX)), Math.ceil(outH / WG), cout4 / G);
      return out;
    }
    convT(name, x) {
      const l = this.L[name], cin4 = Math.ceil(l.cin / 4), G4 = Math.ceil(l.cout / 4);
      const out = this.alloc(l.cout, x.w * 2, x.h * 2);
      const bpe = this.half ? 8 : 16;
      let { PX, G, CB } = { PX: 4, G: 4, CB: 2, ...this.tune.t };
      while (G4 % G) G--;
      while (CB > 1 && (cin4 % CB || ((WG * PX + 2) * (WG + 1) + G * 32) * CB * bpe > this.maxWS)) CB--;
      const zone = this.zoneOf(out.w);
      const code = convTWGSL({ cin4, G4, PX, G, CB, wh: this.half, sh: x.half, dh: out.half, zone });
      const u = this.uniform([x.w, x.h, out.w, out.h, l.w, l.b, { f: 0 }, 0]);
      this.add(code, [x.buf, out.buf, this.wbuf, u, ...(zone ? [this.zone.buf] : [])], Math.ceil(x.w / (WG * PX)), Math.ceil(x.h / WG), 2 * (G4 / G));
      return out;
    }
    // fusion sélective : this.zone = { buf, W, gw, gh } pendant l'enregistrement des convolutions concernées
    zoneOf(outW) {
      const z = this.zone;
      return z ? { f: z.W / outW, gw: z.gw, gh: z.gh } : null;
    }
    tileScore(w0, w1) {
      const gw = w0.w / 64, gh = w0.h / 64, out = this.alloc(1, gw, gh, true);
      this.add(tileScoreWGSL(false), [w0.buf, w1.buf, out.buf, this.uniform([w0.w, w0.h, gw, 0], 16)], gw, gh);
      return out;
    }
    tileMask(score, th, sel, zone) {
      this.add(tileMaskWGSL, [score.buf, sel, zone, this.uniform([score.w, score.h, { f: th }, 0], 16)], Math.ceil(score.w / WG), Math.ceil(score.h / WG));
    }
    compose(w0, w1, rife, fus, sel) {
      const out = this.alloc(3, w0.w, w0.h, true), gw = w0.w / 64;
      this.add(composeWGSL(fus.half), [w0.buf, w1.buf, rife.buf, fus.buf, sel, out.buf, this.uniform([w0.w, w0.h, gw, 0], 16), this.gl], Math.ceil(w0.w / WG), Math.ceil(w0.h / WG));
      return out;
    }
    // inputs : 1 à 3 tenseurs de même forme ; dst/dOff : écrire dans un tenseur plus grand (concaténation)
    elt(inputs, { act = '', a = 0, gain = [1, 1, 1, 1], bias = [0, 0, 0, 0], k = [1, 1, 1], dst = null, dOff = 0, full } = {}) {
      const x = inputs[0];
      const out = dst || this.alloc(x.c, x.w, x.h, full ?? !x.half);
      const code = eltWGSL({ ins: inputs.map((t) => t.half), dh: out.half, act });
      const u = this.uniform([x.w, x.h, dOff, { f: a }, ...gain.map((f) => ({ f })), ...bias.map((f) => ({ f })), ...[k[0] ?? 1, k[1] ?? 1, k[2] ?? 1, 0].map((f) => ({ f }))]);
      this.add(code, [...inputs.map((t) => t.buf), out.buf, u], Math.ceil(x.w / WG), Math.ceil(x.h / WG), x.planes);
      return out;
    }
    concat(parts) {
      const c = parts.reduce((n, t) => n + t.planes * 4, 0);
      const out = this.alloc(c, parts[0].w, parts[0].h);
      let off = 0;
      for (const t of parts) { this.elt([t], { dst: out, dOff: off }); off += t.planes; }
      return out;
    }
    instanceNorm(x, relu) {
      const out = this.alloc(x.c, x.w, x.h);
      const rows = this.alloc(8 * x.planes, x.h, 1, true), stats = this.alloc(8 * x.planes, 1, 1, true);
      const u = this.uniform([x.w, x.h, x.planes, 0], 16);
      this.add(inRowsWGSL(x.half), [x.buf, rows.buf, u], Math.ceil(x.h / 64), x.planes);
      this.add(inStatsWGSL, [rows.buf, stats.buf, u], x.planes, 1);
      this.add(inApplyWGSL({ sh: x.half, dh: out.half, relu }), [x.buf, stats.buf, out.buf, this.uniform([x.w, x.h, 0, 0], 16)], Math.ceil(x.w / WG), Math.ceil(x.h / WG), x.planes);
      this.free(rows, stats);
      return out;
    }
    layerNorm(name, x) {
      const l = this.L[name], out = this.alloc(x.c, x.w, x.h);
      const code = layerNormWGSL({ sh: x.half, wh: this.half, dh: out.half, planes: x.planes });
      this.add(code, [x.buf, this.wbuf, out.buf, this.uniform([x.w, x.h, l.w, l.b], 16)], Math.ceil(x.w / WG), Math.ceil(x.h / WG));
      return out;
    }
    // q, k : mêmes plans ; v quelconque. splits : fenêtres par côté ; shift : fenêtres décalées (Swin)
    attention(q, k, v, { splits = 1, shift = false, full } = {}) {
      const wx = q.w / splits, wy = q.h / splits;
      const out = this.alloc(v.c, q.w, q.h, full ?? !v.half);
      const mh = q.half && k.half && v.half; // clés et valeurs gardées en f16 en mémoire de groupe : blocs deux fois plus longs
      // cœurs tensoriels quand le GPU les expose (hors navigateur : dawn.node + Vulkan) ; NAKAWARI_TENSOR = false : banc
      // mémoire de groupe du noyau sur matrices (voir attnMatWGSL) : à défaut, noyau classique
      const KC = q.planes * 4, VC16 = Math.ceil((v.planes * 4) / 16) * 16;
      const matBytes = Math.max(64 * KC, 32 * KC + 32 * VC16 + 2048) * 2 + 4 * 16 * 32 * 4;
      if (mh && KC % 16 === 0 && matBytes <= this.maxWS && this.device.features.has('chromium-experimental-subgroup-matrix') && globalThis.NAKAWARI_TENSOR !== false) {
        const u = this.uniform([q.w, q.h, wx, wy, shift ? wx >> 1 : 0, shift ? wy >> 1 : 0, { f: 1 / Math.sqrt(q.planes * 4) }, 0], 32);
        this.add(attnMatWGSL({ KP: q.planes, VP: v.planes, dh: out.half }), [q.buf, k.buf, v.buf, out.buf, u], Math.ceil((wx * wy) / 64), splits * splits);
        this.ops[this.ops.length - 1].attn = `${q.w}x${q.h}/${splits}`;
        return out;
      }
      const KB = Math.max(1, Math.floor(this.maxWS / ((q.planes + v.planes) * (mh ? 8 : 16))));
      const code = attnWGSL({ KP: q.planes, VP: v.planes, KB, qh: q.half, kh: k.half, vh: v.half, dh: out.half, mh });
      const u = this.uniform([q.w, q.h, wx, wy, shift ? wx >> 1 : 0, shift ? wy >> 1 : 0, { f: 1 / Math.sqrt(q.planes * 4) }, 0], 32);
      this.add(code, [q.buf, k.buf, v.buf, out.buf, u], Math.ceil((wx * wy) / 64), splits * splits);
      this.ops[this.ops.length - 1].attn = `${q.w}x${q.h}/${splits}`;
      return out;
    }
    localCorr(a, b, R) {
      const out = this.alloc(2, a.w, a.h, true);
      this.add(localCorrWGSL({ sh: a.half, planes: a.planes, R }), [a.buf, b.buf, out.buf, this.uniform([a.w, a.h, 0, 0], 16)], Math.ceil(a.w / WG), Math.ceil(a.h / WG));
      return out;
    }
    localProp(q, k, flow) {
      const out = this.alloc(2, q.w, q.h, true);
      this.add(localPropWGSL({ sh: q.half, planes: q.planes }), [q.buf, k.buf, flow.buf, out.buf, this.uniform([q.w, q.h, 0, 0], 16)], Math.ceil(q.w / WG), Math.ceil(q.h / WG));
      return out;
    }
    resize(x, w, h, { corners = false, factor = 1 } = {}) {
      const out = this.alloc(x.c, w, h, !x.half);
      const rx = corners ? (x.w - 1) / (w - 1) : x.w / w, ry = corners ? (x.h - 1) / (h - 1) : x.h / h;
      const [fx, fy] = Array.isArray(factor) ? factor : [factor, factor];
      const u = this.uniform([x.w, x.h, w, h, { f: rx }, { f: ry }, { f: corners ? 0 : 0.5 }, { f: fx }, { f: fy }], 48);
      this.add(resizeWGSL({ sh: x.half, dh: out.half }), [x.buf, out.buf, u], Math.ceil(w / WG), Math.ceil(h / WG), x.planes);
      return out;
    }
    warp(x, flow) {
      const out = this.alloc(x.c, x.w, x.h, !x.half);
      this.add(warpWGSL({ sh: x.half, dh: out.half }), [x.buf, flow.buf, out.buf, this.uniform([x.w, x.h, 0, 0], 16)], Math.ceil(x.w / WG), Math.ceil(x.h / WG), x.planes);
      return out;
    }
    convex(flow, mask) {
      const out = this.alloc(2, flow.w * 4, flow.h * 4, true);
      this.add(convexWGSL(mask.half), [mask.buf, flow.buf, out.buf, this.uniform([flow.w, flow.h, 0, 0], 16)], Math.ceil(out.w / WG), Math.ceil(out.h / WG));
      return out;
    }
    metricInput(img0, img1, f01, f10) {
      const out = this.alloc(16, img0.w, img0.h);
      this.add(metricInWGSL(img0.half, out.half), [img0.buf, img1.buf, f01.buf, f10.buf, out.buf, this.uniform([img0.w, img0.h, 0, 0], 16)], Math.ceil(img0.w / WG), Math.ceil(img0.h / WG));
      return out;
    }
    // side 0 : temps t et métrique .x ; side 1 : temps 1 - t et métrique .y. « lists » est commun aux images de même taille.
    splatLists(w, h) {
      return { heads: this.alloc(4, w * h, 1, true), links: this.alloc(4, w * h * 4, 1, true) };
    }
    splatLink(flow, side, lists) {
      // têtes de liste : exactement w * h entrées (arrayLength dans le noyau d'effacement)
      const n = flow.w * flow.h;
      this.add(splatClearWGSL, [{ buffer: lists.heads.buf, size: Math.max(16, n * 4) }], Math.ceil(n / 64), 1);
      const u = this.uniform([flow.w, flow.h, side, side], 16);
      this.add(splatLinkWGSL, [flow.buf, lists.heads.buf, lists.links.buf, u, this.gl], Math.ceil(flow.w / WG), Math.ceil(flow.h / WG));
    }
    splatGather(val, flow, metric, side, lists, { den = false } = {}) {
      const out = this.alloc(den ? 4 : val.c, val.w, val.h, den || !val.half);
      const u = this.uniform([val.w, val.h, side, side], 16);
      this.add(splatGatherWGSL({ sh: val.half, dh: out.half, den }), [val.buf, flow.buf, metric.buf, lists.heads.buf, lists.links.buf, out.buf, u, this.gl], Math.ceil(val.w / WG), Math.ceil(val.h / WG), val.planes);
      return out;
    }
    shuffle(x) {
      const out = this.alloc(x.c / 4, x.w * 2, x.h * 2);
      this.add(shuffleWGSL(x.half), [x.buf, out.buf, this.uniform([x.w, x.h, 0, 0], 16)], Math.ceil(out.w / WG), Math.ceil(out.h / WG), out.planes);
      return out;
    }
    // vue sur les plans p0…p0+n-1 d'un tenseur (sans copie ; ne pas la libérer)
    view(t, p0, n) {
      const bpp = t.w * t.h * (t.half ? 8 : 16);
      return { buf: { buffer: t.buf.buffer || t.buf, offset: (t.buf.offset || 0) + p0 * bpp, size: n * bpp }, c: n * 4, w: t.w, h: t.h, planes: n, half: t.half, view: true };
    }
    up2(x, { gain = 1, dst = null, dOff = 0 } = {}) {
      const out = dst || this.alloc(x.c, x.w * 2, x.h * 2, !x.half);
      this.add(up2WGSL({ sh: x.half, dh: out.half }), [x.buf, out.buf, this.uniform([x.w, x.h, dOff, { f: gain }], 16)], Math.ceil((x.w * 2) / WG), Math.ceil((x.h * 2) / WG), x.planes);
      return out;
    }
    corr(f0, f1, flow, dst, dOff) {
      this.add(corrWGSL({ sh: f0.half, dh: dst.half, planes: f0.planes }), [f0.buf, f1.buf, flow.buf, dst.buf, this.uniform([f0.w, f0.h, dOff, 0], 16)], Math.ceil(f0.w / WG), Math.ceil(f0.h / WG));
    }
    refineOut(y, fin, fout, X, dOff) {
      this.add(refineOutWGSL(X.half), [y.buf, fin.buf, fout.buf, X.buf, this.uniform([y.w, y.h, dOff, 0], 16)], Math.ceil(y.w / WG), Math.ceil(y.h / WG));
    }
    convex8(flow, mask) {
      const out = this.alloc(2, flow.w * 8, flow.h * 8, true);
      this.add(convex8WGSL(mask.half), [mask.buf, flow.buf, out.buf, this.uniform([flow.w, flow.h, 0, 0], 16)], Math.ceil(out.w / WG), Math.ceil(out.h / WG));
      return out;
    }
    // PositionEmbeddingSine de GMFlow, répétée dans chaque fenêtre (calculée une fois sur le processeur)
    position(w, h, splits) {
      const wx = w / splits, wy = h / splits, data = new Float32Array(32 * w * h * 4);
      const dim = (i) => 10000 ** ((2 * Math.floor(i / 2)) / 64);
      const code = (v, i) => (i % 2 ? Math.cos(v / dim(i)) : Math.sin(v / dim(i)));
      for (let y = 0; y < h; y++) {
        const py = (((y % wy) + 1) / (wy + 1e-6)) * 2 * PI;
        for (let x = 0; x < w; x++) {
          const px = (((x % wx) + 1) / (wx + 1e-6)) * 2 * PI;
          for (let c = 0; c < 128; c++) data[((c >> 2) * w * h + y * w + x) * 4 + (c & 3)] = c < 64 ? code(py, c) : code(px, c - 64);
        }
      }
      return this.constant(128, w, h, data);
    }
    // coordonnées (x, y) de chaque pixel
    coords(w, h) {
      const data = new Float32Array(w * h * 4);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { data[(y * w + x) * 4] = x; data[(y * w + x) * 4 + 1] = y; }
      return this.constant(4, w, h, data);
    }
  }

  UPS.NakawariGraph = NakawariGraph;
})();
