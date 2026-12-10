// Fluidité, moteur RIFE : réseau d'interpolation RIFE 4.25 « lite » (Practical-RIFE, hzwer, licence MIT :
// third_party/rife/LICENSE), réécrit en shaders de calcul WebGPU (aucune bibliothèque d'inférence).
// FICHIER GÉNÉRÉ par tools/rife/build.js : modifier tools/rife/rifewg.js (noyaux) ou tools/rife/tail.js.
// Poids : models/rife425_lite.bin (f16), placés pour ces shaders par tools/rife/pack.py (voir
// models/rife425_lite.json) ; résultats identiques à PyTorch (écart ~1e-6 en f32, ~6e-5 sur l'image en f16).
//
// Tenseurs : tampons « plans » de vec4 : indice = plan * (W*H) + y * W + x, un plan = 4 canaux.
// Tampons d'image (2 plans, taille du modèle) : 0 = rgb (0..1), 1 = caractéristiques de l'encodeur (4 canaux).
// État pleine taille S (7 plans) : 0..3 = images et caractéristiques déplacées, temps, masque ; 4..5 = feat ; 6 = mouvement.
// Entre les blocs 0 à 3, seul le plan du mouvement est gardé en pleine taille : la passe « down » du bloc suivant
// reconstruit ses entrées à sa propre résolution. Le bloc 3 écrit tout S, lu directement par le bloc 4 (échelle 1).
// Par bloc (échelle s) : down -> conv0 a/b (pas 2) -> 8 ResConv -> convolution transposée + PixelShuffle -> up
// (retour en pleine taille, mouvement += correction * s).
//
// Vitesse (RTX 40, f16) : 2,6 ms par image intermédiaire à 640 × 384, 11 fois ONNX Runtime Web. Les convolutions
// sont « tuilées » (entrée et poids en mémoire de groupe) ; la forme des groupes de threads vient d'un réglage par
// couche mesuré au banc (TUNED).
//
// Sans DOM ni API chrome.* (poids lus à UPS.modelBaseURL).
(() => {
  'use strict';
  const UPS = (globalThis.UPS = globalThis.UPS || {});

  const WG = 8;
  const SCALES = [16, 8, 4, 2, 1];

  const hdr = (f16) => ({ en: f16 ? 'enable f16;' : '', V: f16 ? 'vec4h' : 'vec4f', M: f16 ? 'mat4x4h' : 'mat4x4f', T: f16 ? 'f16' : 'f32' });
  const CONV_P = `struct P { inW: u32, inH: u32, outW: u32, outH: u32, wOff: u32, bOff: u32, sOff: u32, dOff: u32 };`;

  // Tiled 3x3 conv (pad 1): per step the workgroup stages CB input groups (zero padded tile) and their weights in
  // workgroup memory; each thread then computes PX adjacent pixels x G output groups. Tile = (8*PX) x 8 output pixels.
  function convWGSL({ cin4, stride: S, act, res, PX, G, CB, f16 }) {
    const { en, V, M, T } = hdr(f16);
    const TX = WG * PX, TY = WG, TXI = (TX - 1) * S + 3, TYI = (TY - 1) * S + 3, NIN = (PX - 1) * S + 3, TS = TXI * TYI, WS = G * 36;
    let s = `${en}
  ${CONV_P}
  @group(0) @binding(0) var<storage, read> src: array<${V}>;
  @group(0) @binding(1) var<storage, read_write> dst: array<${V}>;
  @group(0) @binding(2) var<storage, read> wt: array<${V}>;
  @group(0) @binding(3) var<uniform> p: P;
  var<workgroup> tile: array<${V}, ${TS * CB}>;
  var<workgroup> ws: array<${V}, ${WS * CB}>;
  @compute @workgroup_size(${WG}, ${WG}, 1)
  fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
    let tx0 = wid.x * ${TX}u; let ty0 = wid.y * ${TY}u; let g0 = wid.z * ${G}u;
    let ox0 = tx0 + lid.x * ${PX}u; let oy = ty0 + lid.y;
    let ix0 = i32(tx0 * ${S}u) - 1; let iy0 = i32(ty0 * ${S}u) - 1;
    let plane = p.inW * p.inH;
  `;
    for (let g = 0; g < G; g++) for (let k = 0; k < PX; k++) s += `  var a${g}_${k} = wt[p.bOff + g0 + ${g}u];\n`;
    s += `  for (var c0 = 0u; c0 < ${cin4}u; c0 += ${CB}u) {
      for (var k = li; k < ${TS * CB}u; k += ${WG * WG}u) {
        let cb = k / ${TS}u; let kk = k % ${TS}u;
        let iy = iy0 + i32(kk / ${TXI}u); let ix = ix0 + i32(kk % ${TXI}u);
        var v = ${V}(0.);
        if (iy >= 0 && ix >= 0 && iy < i32(p.inH) && ix < i32(p.inW)) { v = src[p.sOff + (c0 + cb) * plane + u32(iy) * p.inW + u32(ix)]; }
        tile[k] = v;
      }
      for (var k = li; k < ${WS * CB}u; k += ${WG * WG}u) {
        let cb = k / ${WS}u; let r = k % ${WS}u; let g = r / 36u; let rr = r % 36u;
        ws[k] = wt[p.wOff + (((g0 + g) * 9u + rr / 4u) * ${cin4}u + c0 + cb) * 4u + (rr % 4u)];
      }
      workgroupBarrier();
      for (var cb = 0u; cb < ${CB}u; cb++) {
        let tb = cb * ${TS}u + lid.x * ${PX * S}u; let wb = cb * ${WS}u;
  `;
    for (let ky = 0; ky < 3; ky++) {
      s += `      {\n        let rb = tb + (lid.y * ${S}u + ${ky}u) * ${TXI}u;\n`;
      for (let n = 0; n < NIN; n++) s += `        let v${n} = tile[rb + ${n}u];\n`;
      for (let kx = 0; kx < 3; kx++) for (let g = 0; g < G; g++) {
        const wi = (g * 9 + ky * 3 + kx) * 4;
        s += `        { let m = ${M}(ws[wb + ${wi}u], ws[wb + ${wi + 1}u], ws[wb + ${wi + 2}u], ws[wb + ${wi + 3}u]);\n`;
        for (let k = 0; k < PX; k++) s += `          a${g}_${k} += m * v${k * S + kx};\n`;
        s += `        }\n`;
      }
      s += `      }\n`;
    }
    s += `    }\n    workgroupBarrier();\n  }\n  if (oy >= p.outH) { return; }\n  let oPlane = p.outW * p.outH;\n`;
    for (let g = 0; g < G; g++) for (let k = 0; k < PX; k++) {
      s += `  if (ox0 + ${k}u < p.outW) { var r = a${g}_${k};`;
      if (res) s += ` r += src[p.sOff + (g0 + ${g}u) * plane + oy * p.inW + ox0 + ${k}u];`;
      if (act) s += ` r = max(r, r * ${T}(0.2));`;
      s += ` dst[p.dOff + (g0 + ${g}u) * oPlane + oy * p.outW + ox0 + ${k}u] = r; }\n`;
    }
    return s + '}\n';
  }

  // Tiled version: the workgroup covers (8*PX) x 8 input pixels for one (py, i) and G output groups; input tile
  // (rows m0+py-1 .. m0+py+7, cols n0-1 .. n0+8*PX) and the weights of CB input groups are staged in workgroup memory.
  function convTTileWGSL({ cin4, G4, gUse, shuffle, PX, G, CB, f16 }) {
    const { en, V, M } = hdr(f16);
    const J = shuffle ? 2 : 1, NI = shuffle ? 2 : 1, TX = WG * PX, TXI = TX + 2, TYI = WG + 1, TS = TXI * TYI, WS = G * J * 8 * 4, NG = gUse / G;
    let s = `${en}
  ${CONV_P}
  @group(0) @binding(0) var<storage, read> src: array<${V}>;
  @group(0) @binding(1) var<storage, read_write> dst: array<${V}>;
  @group(0) @binding(2) var<storage, read> wt: array<${V}>;
  @group(0) @binding(3) var<uniform> p: P;
  var<workgroup> tile: array<${V}, ${TS * CB}>;
  var<workgroup> ws: array<${V}, ${WS * CB}>;
  @compute @workgroup_size(${WG}, ${WG}, 1)
  fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
    let py = wid.z / ${NI * NG}u; let i = (wid.z / ${NG}u) % ${NI}u; let g0 = (wid.z % ${NG}u) * ${G}u;
    let n0 = wid.x * ${TX}u; let m0 = wid.y * ${WG}u;
    let n = n0 + lid.x * ${PX}u; let m = m0 + lid.y;
    let iy0 = i32(m0 + py) - 1; let ix0 = i32(n0) - 1;
    let plane = p.inW * p.inH;
  `;
    for (let k = 0; k < PX; k++) for (let px = 0; px < 2; px++) for (let j = 0; j < J; j++) for (let g = 0; g < G; g++)
      s += `  var a${k}_${px}_${j}_${g} = wt[p.bOff + ${shuffle ? `(i * 2u + ${j}u) * ${G4}u + ` : ''}g0 + ${g}u];\n`;
    s += `  for (var c0 = 0u; c0 < ${cin4}u; c0 += ${CB}u) {
      for (var k = li; k < ${TS * CB}u; k += ${WG * WG}u) {
        let cb = k / ${TS}u; let kk = k % ${TS}u;
        let iy = iy0 + i32(kk / ${TXI}u); let ix = ix0 + i32(kk % ${TXI}u);
        var v = ${V}(0.);
        if (iy >= 0 && ix >= 0 && iy < i32(p.inH) && ix < i32(p.inW)) { v = src[p.sOff + (c0 + cb) * plane + u32(iy) * p.inW + u32(ix)]; }
        tile[k] = v;
      }
      for (var k = li; k < ${WS * CB}u; k += ${WG * WG}u) {
        // k -> (cb, g, j, r, kx, col)
        let col = k % 4u; let kx = (k / 4u) % 4u; let r = (k / 16u) % 2u; let j = (k / 32u) % ${J}u; let g = (k / ${32 * J}u) % ${G}u; let cb = k / ${WS}u;
        let ky = select(1u - py, 3u - py, r == 0u);
        let o = ${shuffle ? `(i * 2u + j) * ${G4}u + ` : ''}g0 + g;
        ws[k] = wt[p.wOff + ((o * 16u + ky * 4u + kx) * ${cin4}u + c0 + cb) * 4u + col];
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
        for (let j = 0; j < J; j++) for (let g = 0; g < G; g++) {
          const wi = (((g * J + j) * 2 + r) * 4 + kx) * 4;
          s += `        { let w = ${M}(ws[wb + ${wi}u], ws[wb + ${wi + 1}u], ws[wb + ${wi + 2}u], ws[wb + ${wi + 3}u]);\n`;
          for (let k = 0; k < PX; k++) s += `          a${k}_${px}_${j}_${g} += w * v${k + px + cc};\n`;
          s += `        }\n`;
        }
      }
      s += `      }\n`;
    }
    s += `    }\n    workgroupBarrier();\n  }\n  if (m >= p.inH) { return; }\n  let oy = ${shuffle ? '(2u * m + py) * 2u + i' : '2u * m + py'};\n  let oPlane = p.outW * p.outH;\n`;
    for (let g = 0; g < G; g++) {
      s += `  { let rowb = p.dOff + (g0 + ${g}u) * oPlane + oy * p.outW;\n`;
      for (let k = 0; k < PX; k++) {
        s += `    if (n + ${k}u < p.inW) {`;
        for (let px = 0; px < 2; px++) for (let j = 0; j < J; j++) {
          const ox = shuffle ? `(n + ${k}u) * 4u + ${px * 2 + j}u` : `(n + ${k}u) * 2u + ${px}u`;
          s += ` dst[rowb + ${ox}] = a${k}_${px}_${j}_${g};`;
        }
        s += ` }\n`;
      }
      s += `  }\n`;
    }
    return s + '}\n';
  }

  // ---- resampling kernels (always computed in f32) ----
  const RS_P = `struct P { inW: u32, inH: u32, outW: u32, outH: u32, s: f32, s2: f32, a: u32, b: u32 };
  struct Gl { t: f32, _0: f32, _1: f32, _2: f32 };`;
  // bilinear source coordinate, PyTorch align_corners=False with scale_factor: src = (dst + 0.5) * r - 0.5, clamped at 0
  const BIL = `
  struct Bl { i00: u32, i01: u32, i10: u32, i11: u32, lx: f32, ly: f32 };
  fn bil(x: f32, y: f32, r: f32, W: u32, H: u32) -> Bl {
    let sx = max((x + 0.5) * r - 0.5, 0.); let sy = max((y + 0.5) * r - 0.5, 0.);
    let x0 = min(u32(sx), W - 1u); let y0 = min(u32(sy), H - 1u); let x1 = min(x0 + 1u, W - 1u); let y1 = min(y0 + 1u, H - 1u);
    return Bl(y0 * W + x0, y0 * W + x1, y1 * W + x0, y1 * W + x1, sx - f32(x0), sy - f32(y0));
  }
  `;
  // frames: fr(sel, idx); warp sample with border clamp (grid_sample align_corners=True, padding border)
  const FR = (V) => `
  fn fr(sel: u32, i: u32) -> vec4f { if (sel == 0u) { return vec4f(fa[i]); } return vec4f(fb[i]); }
  fn wsamp(sel: u32, base: u32, W: u32, H: u32, x: f32, y: f32) -> vec4f {
    let cx = clamp(x, 0., f32(W - 1u)); let cy = clamp(y, 0., f32(H - 1u));
    let x0 = u32(cx); let y0 = u32(cy); let x1 = min(x0 + 1u, W - 1u); let y1 = min(y0 + 1u, H - 1u);
    let lx = cx - f32(x0); let ly = cy - f32(y0);
    return mix(mix(fr(sel, base + y0 * W + x0), fr(sel, base + y0 * W + x1), lx), mix(fr(sel, base + y1 * W + x0), fr(sel, base + y1 * W + x1), lx), ly);
  }
  `;

  // Block 0 input: 16 channels = img0, img1, f0, f1, t, 0 sampled from the frames (flow = 0).
  function down0WGSL(f16) {
    const { en, V } = hdr(f16);
    return `${en}
  ${RS_P}
  @group(0) @binding(0) var<storage, read> fa: array<${V}>;
  @group(0) @binding(1) var<storage, read> fb: array<${V}>;
  @group(0) @binding(2) var<storage, read_write> dst: array<${V}>;
  @group(0) @binding(3) var<uniform> p: P;
  @group(0) @binding(4) var<uniform> gl: Gl;
  ${BIL}
  fn tap(i: u32, n: u32) -> array<vec4f, 4> {
    let ia = vec4f(fa[i]); let ib = vec4f(fb[i]); let ea = vec4f(fa[n + i]); let eb = vec4f(fb[n + i]);
    return array<vec4f, 4>(vec4f(ia.xyz, ib.x), vec4f(ib.yz, ea.xy), vec4f(ea.zw, eb.xy), vec4f(eb.zw, gl.t, 0.));
  }
  @compute @workgroup_size(${WG}, ${WG}, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= p.outW || id.y >= p.outH) { return; }
    let n = p.inW * p.inH; let b = bil(f32(id.x), f32(id.y), p.s, p.inW, p.inH);
    let t00 = tap(b.i00, n); let t01 = tap(b.i01, n); let t10 = tap(b.i10, n); let t11 = tap(b.i11, n);
    let op = p.outW * p.outH; let o = id.y * p.outW + id.x;
    for (var k = 0u; k < 4u; k++) { dst[k * op + o] = ${V}(mix(mix(t00[k], t01[k], b.lx), mix(t10[k], t11[k], b.lx), b.ly)); }
  }
  `;
  }

  // Blocks 1..3 input (28 channels at W/s): at each of the 4 full-res bilinear taps, rebuild the state of the previous
  // block: flow (S plane 6), mask + feat = bilinear of LO (previous block output at W/s2), warped frames and features.
  function downWGSL(f16) {
    const { en, V } = hdr(f16);
    return `${en}
  ${RS_P}
  @group(0) @binding(0) var<storage, read> fa: array<${V}>;
  @group(0) @binding(1) var<storage, read> fb: array<${V}>;
  @group(0) @binding(2) var<storage, read> st: array<${V}>;
  @group(0) @binding(3) var<storage, read> lo: array<${V}>;
  @group(0) @binding(4) var<storage, read_write> dst: array<${V}>;
  @group(0) @binding(5) var<uniform> p: P;
  @group(0) @binding(6) var<uniform> gl: Gl;
  ${BIL}${FR(V)}
  fn lov(b: Bl, k: u32, ip: u32) -> vec4f {
    let o = k * ip;
    return mix(mix(vec4f(lo[o + b.i00]), vec4f(lo[o + b.i01]), b.lx), mix(vec4f(lo[o + b.i10]), vec4f(lo[o + b.i11]), b.lx), b.ly);
  }
  fn tap(i: u32) -> array<vec4f, 7> {
    let W = p.inW; let H = p.inH; let n = W * H;
    let x = f32(i % W); let y = f32(i / W);
    let flow = vec4f(st[6u * n + i]);
    let lw = W / u32(p.s2); let lh = H / u32(p.s2); let ip = lw * lh;
    let b = bil(x, y, 1. / p.s2, lw, lh);
    let t1 = lov(b, 1u, ip); let t2 = lov(b, 2u, ip); let t3 = lov(b, 3u, ip);
    let ia = wsamp(0u, 0u, W, H, x + flow.x, y + flow.y); let ea = wsamp(0u, n, W, H, x + flow.x, y + flow.y);
    let ib = wsamp(1u, 0u, W, H, x + flow.z, y + flow.w); let eb = wsamp(1u, n, W, H, x + flow.z, y + flow.w);
    return array<vec4f, 7>(vec4f(ia.xyz, ib.x), vec4f(ib.yz, ea.xy), vec4f(ea.zw, eb.xy), vec4f(eb.zw, gl.t, t1.x),
                           vec4f(t1.yzw, t2.x), vec4f(t2.yzw, t3.x), flow / p.s);
  }
  @compute @workgroup_size(${WG}, ${WG}, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= p.outW || id.y >= p.outH) { return; }
    let b = bil(f32(id.x), f32(id.y), p.s, p.inW, p.inH);
    let t00 = tap(b.i00); let t01 = tap(b.i01); let t10 = tap(b.i10); let t11 = tap(b.i11);
    let op = p.outW * p.outH; let o = id.y * p.outW + id.x;
    for (var k = 0u; k < 7u; k++) { dst[k * op + o] = ${V}(mix(mix(t00[k], t01[k], b.lx), mix(t10[k], t11[k], b.lx), b.ly)); }
  }
  `;
  }

  // Up pass. mode 0: flow only (blocks 0..2), 1: full state (block 3), 2: last (flow + blended frame).
  // p.a = first block (no previous flow).
  function upWGSL(f16, mode) {
    const { en, V } = hdr(f16);
    return `${en}
  ${RS_P}
  @group(0) @binding(0) var<storage, read> lo: array<${V}>;
  @group(0) @binding(1) var<storage, read> fa: array<${V}>;
  @group(0) @binding(2) var<storage, read> fb: array<${V}>;
  @group(0) @binding(3) var<storage, read_write> st: array<${V}>;
  @group(0) @binding(4) var<storage, read_write> outp: array<vec4f>;
  @group(0) @binding(5) var<uniform> p: P;
  @group(0) @binding(6) var<uniform> gl: Gl;
  ${BIL}${FR(V)}
  @compute @workgroup_size(${WG}, ${WG}, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    let W = p.outW; let H = p.outH;
    _ = fa[0]; _ = fb[0]; _ = outp[0]; _ = gl.t; // keep every binding in the auto layout
    if (id.x >= W || id.y >= H) { return; }
    let b = bil(f32(id.x), f32(id.y), 1. / p.s, p.inW, p.inH);
    let ip = p.inW * p.inH;
    var tp: array<vec4f, 4>;
    for (var k = 0u; k < ${[1, 4, 2][mode]}u; k++) {
      let o = k * ip;
      tp[k] = mix(mix(vec4f(lo[o + b.i00]), vec4f(lo[o + b.i01]), b.lx), mix(vec4f(lo[o + b.i10]), vec4f(lo[o + b.i11]), b.lx), b.ly);
    }
    let n = W * H; let i = id.y * W + id.x;
    var flow = tp[0] * p.s;
    if (p.a == 0u) { flow += vec4f(st[6u * n + i]); }
    st[6u * n + i] = ${V}(flow);
    ${mode === 0 ? '' : `
    let mask = tp[1].x;
    let fx = f32(id.x); let fy = f32(id.y);
    let ia = wsamp(0u, 0u, W, H, fx + flow.x, fy + flow.y);
    let ib = wsamp(1u, 0u, W, H, fx + flow.z, fy + flow.w);`}
    ${mode === 1 ? `
    let ea = wsamp(0u, n, W, H, fx + flow.x, fy + flow.y); let eb = wsamp(1u, n, W, H, fx + flow.z, fy + flow.w);
    st[4u * n + i] = ${V}(vec4f(tp[1].yzw, tp[2].x)); st[5u * n + i] = ${V}(vec4f(tp[2].yzw, tp[3].x));
    st[i] = ${V}(vec4f(ia.xyz, ib.x)); st[n + i] = ${V}(vec4f(ib.yz, ea.xy));
    st[2u * n + i] = ${V}(vec4f(ea.zw, eb.xy)); st[3u * n + i] = ${V}(vec4f(eb.zw, gl.t, mask));` : ''}
    ${mode === 2 ? `let m = 1. / (1. + exp(-mask)); outp[i] = vec4f(ia.xyz * m + ib.xyz * (1. - m), m);` : ''}
  }
  `;
  }

  // Chargement d'une image (texture, toute taille) dans un tampon d'image au format du réseau : contenu cw × ch
  // (moyenne de k × k échantillons bilinéaires par pixel, contre le crénelage), bords répétés jusqu'à W × H.
  function loadWGSL(f16) {
    const { en, V } = hdr(f16);
    return `${en}
struct P { W: u32, H: u32, cw: u32, ch: u32, k: u32, _0: u32, _1: u32, _2: u32 };
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> dst: array<${V}>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(${WG}, ${WG}, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= p.W || id.y >= p.H) { return; }
  let c = vec2f(f32(min(id.x, p.cw - 1u)), f32(min(id.y, p.ch - 1u)));
  let sz = vec2f(f32(p.cw), f32(p.ch)); let k = f32(p.k);
  var acc = vec3f(0.);
  for (var j = 0u; j < p.k; j++) {
    for (var i = 0u; i < p.k; i++) {
      acc += textureSampleLevel(src, samp, (c + (vec2f(f32(i), f32(j)) + 0.5) / k) / sz, 0.).rgb;
    }
  }
  dst[id.y * p.W + id.x] = ${V}(vec4f(acc / (k * k), 0.));
}
`;
  }

  // Image intermédiaire à la taille d'affichage : mouvement et masque du réseau (taille du modèle) agrandis, images
  // améliorées A et B déplacées jusqu'au temps t puis mélangées. p.hold = 1 : image A telle quelle.
  // Changement de plan (cut[0] = 1, décidé sur GPU par cutWGSL) : image réelle la plus proche, sans mélange.
  function composeWGSL(f16) {
    const { en, V } = hdr(f16);
    return `${en}
struct P { W: u32, H: u32, cw: u32, ch: u32, hold: u32, t: f32, _1: u32, _2: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var ca: texture_2d<f32>;
@group(0) @binding(2) var cb: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var<storage, read> st: array<${V}>;
@group(0) @binding(5) var<storage, read> res: array<vec4f>;
@group(0) @binding(6) var<storage, read> cut: array<f32>;
struct VO { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  var o: VO; let x = f32((i << 1u) & 2u); let y = f32(i & 2u);
  o.pos = vec4f(x * 2. - 1., 1. - y * 2., 0., 1.); return o;
}
@fragment fn fs(v: VO) -> @location(0) vec4f {
  let osz = vec2f(textureDimensions(ca));
  let uv = v.pos.xy / osz;
  if (p.hold == 1u) { return textureSampleLevel(ca, samp, uv, 0.); }
  if (cut[0] > 0.5) {
    if (p.t < 0.5) { return textureSampleLevel(ca, samp, uv, 0.); }
    return textureSampleLevel(cb, samp, uv, 0.);
  }
  // position dans le modèle (centres de pixels), bilinéaire sur le mouvement et le masque
  let m = clamp(uv * vec2f(f32(p.cw), f32(p.ch)) - 0.5, vec2f(0.), vec2f(f32(p.cw - 1u), f32(p.ch - 1u)));
  let x0 = u32(m.x); let y0 = u32(m.y); let x1 = min(x0 + 1u, p.cw - 1u); let y1 = min(y0 + 1u, p.ch - 1u);
  let l = m - vec2f(f32(x0), f32(y0));
  let n = p.W * p.H; let fo = 6u * n;
  let i00 = y0 * p.W + x0; let i01 = y0 * p.W + x1; let i10 = y1 * p.W + x0; let i11 = y1 * p.W + x1;
  let flow = mix(mix(vec4f(st[fo + i00]), vec4f(st[fo + i01]), l.x), mix(vec4f(st[fo + i10]), vec4f(st[fo + i11]), l.x), l.y);
  let mk = mix(mix(res[i00].w, res[i01].w, l.x), mix(res[i10].w, res[i11].w, l.x), l.y);
  let k = osz / vec2f(f32(p.cw), f32(p.ch)); // pixels du modèle -> pixels affichés
  let a = textureSampleLevel(ca, samp, (v.pos.xy + flow.xy * k) / osz, 0.);
  let b = textureSampleLevel(cb, samp, (v.pos.xy + flow.zw * k) / osz, 0.);
  return a * mk + b * (1. - mk);
}
`;
  }

  // Changements de plan. Signature de chaque image (cutFeatWGSL), sur une grille de 128 × 72 points :
  //   - histogrammes Y, Cb, Cr (16 classes chacun) : insensibles au mouvement, ils changent à une coupe ;
  //   - moyennes rgb d'une grille 8 × 8 : la mise en page de l'image, qui change aussi quand deux plans ont les
  //     mêmes couleurs.
  // Par paire (cutWGSL) : H = part de l'histogramme qui change (0 à 1), G = écart moyen de la grille (0 à 1).
  // Coupe si H et G dépassent tous deux leur seuil, ou si G seul est très grand. Un panoramique rapide change la
  // grille mais pas l'histogramme ; un fondu change peu d'une image à l'autre. Un flash blanc compte comme une
  // coupe : l'image réelle la plus proche est montrée, ce qui ne se voit pas.
  const CUT_N = 48 + 192; // valeurs par signature
  const cutFeatWGSL = `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> f: array<atomic<u32>>;
var<workgroup> h: array<atomic<u32>, 48>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < 48u) { atomicStore(&h[li], 0u); }
  workgroupBarrier();
  let c = clamp(textureSampleLevel(src, samp, (vec2f(id.xy) + 0.5) / vec2f(128., 72.), 0.).rgb, vec3f(0.), vec3f(1.));
  let y = dot(c, vec3f(0.299, 0.587, 0.114));
  let u = clamp((c.b - y) * 0.564 + 0.5, 0., 1.);
  let v = clamp((c.r - y) * 0.713 + 0.5, 0., 1.);
  atomicAdd(&h[min(u32(y * 16.), 15u)], 1u);
  atomicAdd(&h[16u + min(u32(u * 16.), 15u)], 1u);
  atomicAdd(&h[32u + min(u32(v * 16.), 15u)], 1u);
  let g = 48u + 3u * ((id.y / 9u) * 8u + id.x / 16u);
  let q = vec3u(c * 255. + 0.5);
  atomicAdd(&f[g], q.r); atomicAdd(&f[g + 1u], q.g); atomicAdd(&f[g + 2u], q.b);
  workgroupBarrier();
  if (li < 48u) { atomicAdd(&f[li], atomicLoad(&h[li])); }
}
`;
  const cutWGSL = `
struct C { thH: f32, thG: f32, thG2: f32, _0: f32 };
@group(0) @binding(0) var<storage, read> fa: array<u32>;
@group(0) @binding(1) var<storage, read> fb: array<u32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@group(0) @binding(3) var<uniform> c: C;
var<workgroup> sh: array<f32, 64>;
var<workgroup> sg: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) i: u32) {
  var dh = 0.;
  if (i < 48u) { dh = abs(f32(fa[i]) - f32(fb[i])); }
  var dg = 0.;
  for (var k = i; k < 192u; k += 64u) { dg += abs(f32(fa[48u + k]) - f32(fb[48u + k])); }
  sh[i] = dh; sg[i] = dg;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (i < s) { sh[i] += sh[i + s]; sg[i] += sg[i + s]; }
    workgroupBarrier();
  }
  if (i == 0u) {
    let H = sh[0] / (2. * 3. * 9216.);
    let G = sg[0] / (192. * 144. * 255.);
    let isCut = (H > c.thH && G > c.thG) || G > c.thG2;
    o[0] = select(0., 1., isCut); o[1] = H; o[2] = G;
  }
}
`;
  // Seuils : H et G ensemble, ou G seul. Mesuré sur hero.webm (banc d'essai, 414 paires) : les 4 coupes ont
  // H ≥ 0,27 et G ≥ 0,12 ; hors coupes, H ≤ 0,065 et G ≤ 0,10 (action rapide), médianes 0,005 et 0,002.
  UPS.RIFE_CUT = { thH: 0.15, thG: 0.06, thG2: 0.22 };

  // Mêmes calculs sur CPU (référence des shaders, pour les tests) : rgba = octets rgba d'une image w × h.
  UPS.rifeCutFeatures = (rgba, w, h) => {
    const f = new Float64Array(CUT_N);
    for (let gy = 0; gy < 72; gy++) {
      for (let gx = 0; gx < 128; gx++) {
        const o = 4 * (Math.min(h - 1, Math.floor(((gy + 0.5) / 72) * h)) * w + Math.min(w - 1, Math.floor(((gx + 0.5) / 128) * w)));
        const r = rgba[o] / 255, g = rgba[o + 1] / 255, b = rgba[o + 2] / 255;
        const y = 0.299 * r + 0.587 * g + 0.114 * b;
        const u = Math.min(1, Math.max(0, (b - y) * 0.564 + 0.5));
        const v = Math.min(1, Math.max(0, (r - y) * 0.713 + 0.5));
        f[Math.min(15, Math.floor(y * 16))]++;
        f[16 + Math.min(15, Math.floor(u * 16))]++;
        f[32 + Math.min(15, Math.floor(v * 16))]++;
        const c = 48 + 3 * (Math.floor(gy / 9) * 8 + Math.floor(gx / 16));
        f[c] += Math.round(r * 255); f[c + 1] += Math.round(g * 255); f[c + 2] += Math.round(b * 255);
      }
    }
    return f;
  };
  UPS.rifeCutDecide = (fa, fb, cfg = UPS.RIFE_CUT) => {
    let dh = 0, dg = 0;
    for (let i = 0; i < 48; i++) dh += Math.abs(fa[i] - fb[i]);
    for (let i = 48; i < CUT_N; i++) dg += Math.abs(fa[i] - fb[i]);
    const H = dh / (2 * 3 * 9216), G = dg / (192 * 144 * 255);
    return { H, G, cut: (H > cfg.thH && G > cfg.thG) || G > cfg.thG2 };
  };

  // Réglages des noyaux (forme des groupes de threads) mesurés au banc (scratchpad, test RIFE WGSL) sur RTX 40
  // pour les tailles de modèle courantes (16:9, 2,39:1, 4:3 à 360 lignes). Ailleurs : règle par défaut.
  const TUNED = {"1/4/2/640x384/true/false":{"PX":1,"G":4,"CB":1},"4/4/1/320x192/true/false":{"PX":2,"G":2,"CB":4},"T4/1/1/false/320x192":{"PX":1,"G":1,"CB":4},"4/24/2/40x24/true/false":{"PX":1,"G":1,"CB":2},"24/48/2/20x12/true/false":{"PX":1,"G":1,"CB":4},"48/48/1/10x6/true/true":{"PX":1,"G":1,"CB":4},"T48/4/4/true/10x6":{"PX":1,"G":1,"CB":2},"7/16/2/80x48/true/false":{"PX":1,"G":1,"CB":1},"16/32/2/40x24/true/false":{"PX":1,"G":2,"CB":4},"32/32/1/20x12/true/true":{"PX":1,"G":2,"CB":4},"T32/4/4/true/20x12":{"PX":1,"G":1,"CB":4},"7/12/2/160x96/true/false":{"PX":1,"G":4,"CB":1},"12/24/2/80x48/true/false":{"PX":1,"G":2,"CB":4},"24/24/1/40x24/true/true":{"PX":1,"G":4,"CB":2},"T24/4/4/true/40x24":{"PX":1,"G":1,"CB":4},"7/8/2/320x192/true/false":{"PX":2,"G":4,"CB":1},"8/16/2/160x96/true/false":{"PX":1,"G":4,"CB":1},"16/16/1/80x48/true/true":{"PX":2,"G":2,"CB":2},"T16/4/4/true/80x48":{"PX":2,"G":1,"CB":2},"7/3/2/640x384/true/false":{"PX":2,"G":1,"CB":1},"3/6/2/320x192/true/false":{"PX":2,"G":2,"CB":1},"6/6/1/160x96/true/true":{"PX":2,"G":2,"CB":2},"T6/4/2/true/160x96":{"PX":1,"G":1,"CB":4},"1/4/2/896x384/true/false":{"PX":1,"G":4,"CB":1},"4/4/1/448x192/true/false":{"PX":2,"G":2,"CB":2},"T4/1/1/false/448x192":{"PX":1,"G":1,"CB":4},"4/24/2/56x24/true/false":{"PX":1,"G":1,"CB":2},"24/48/2/28x12/true/false":{"PX":1,"G":1,"CB":2},"48/48/1/14x6/true/true":{"PX":1,"G":1,"CB":4},"T48/4/4/true/14x6":{"PX":1,"G":1,"CB":2},"7/16/2/112x48/true/false":{"PX":1,"G":4,"CB":1},"16/32/2/56x24/true/false":{"PX":1,"G":2,"CB":4},"32/32/1/28x12/true/true":{"PX":2,"G":1,"CB":1},"T32/4/4/true/28x12":{"PX":1,"G":1,"CB":2},"7/12/2/224x96/true/false":{"PX":1,"G":4,"CB":1},"12/24/2/112x48/true/false":{"PX":1,"G":4,"CB":2},"24/24/1/56x24/true/true":{"PX":2,"G":2,"CB":4},"T24/4/4/true/56x24":{"PX":1,"G":1,"CB":4},"7/8/2/448x192/true/false":{"PX":2,"G":2,"CB":1},"8/16/2/224x96/true/false":{"PX":2,"G":4,"CB":4},"16/16/1/112x48/true/true":{"PX":2,"G":2,"CB":2},"T16/4/4/true/112x48":{"PX":2,"G":1,"CB":2},"7/3/2/896x384/true/false":{"PX":2,"G":1,"CB":1},"3/6/2/448x192/true/false":{"PX":2,"G":2,"CB":1},"6/6/1/224x96/true/true":{"PX":2,"G":2,"CB":2},"T6/4/2/true/224x96":{"PX":1,"G":1,"CB":4},"1/4/2/512x384/true/false":{"PX":1,"G":4,"CB":1},"4/4/1/256x192/true/false":{"PX":2,"G":4,"CB":4},"T4/1/1/false/256x192":{"PX":1,"G":1,"CB":4},"4/24/2/32x24/true/false":{"PX":1,"G":1,"CB":4},"24/48/2/16x12/true/false":{"PX":1,"G":1,"CB":2},"48/48/1/8x6/true/true":{"PX":1,"G":1,"CB":4},"T48/4/4/true/8x6":{"PX":1,"G":1,"CB":2},"7/16/2/64x48/true/false":{"PX":1,"G":1,"CB":1},"16/32/2/32x24/true/false":{"PX":1,"G":1,"CB":4},"32/32/1/16x12/true/true":{"PX":1,"G":1,"CB":4},"T32/4/4/true/16x12":{"PX":1,"G":1,"CB":4},"7/12/2/128x96/true/false":{"PX":1,"G":4,"CB":1},"12/24/2/64x48/true/false":{"PX":1,"G":2,"CB":2},"24/24/1/32x24/true/true":{"PX":1,"G":2,"CB":4},"T24/4/4/true/32x24":{"PX":1,"G":1,"CB":4},"7/8/2/256x192/true/false":{"PX":2,"G":2,"CB":1},"8/16/2/128x96/true/false":{"PX":1,"G":4,"CB":2},"16/16/1/64x48/true/true":{"PX":2,"G":2,"CB":4},"T16/4/4/true/64x48":{"PX":2,"G":1,"CB":2},"7/3/2/512x384/true/false":{"PX":2,"G":1,"CB":1},"3/6/2/256x192/true/false":{"PX":1,"G":2,"CB":1},"6/6/1/128x96/true/true":{"PX":2,"G":2,"CB":1},"T6/4/2/true/128x96":{"PX":1,"G":1,"CB":4}};

  class RifeNet {
    // wbuf : poids sur GPU (UPS.rifeWeights), f16 : réseau en demi-précision (shader-f16)
    constructor(device, wbuf, manifest, f16) {
      this.dev = device; this.f16 = f16; this.wbuf = wbuf;
      this.L = Object.fromEntries(manifest.layers.map((l) => [l.name, l]));
      this.gl = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.pipes = new Map();
      this.tuned = { ...TUNED };
      this.maxWS = device.limits.maxComputeWorkgroupStorageSize;
      this._owned = [this.gl];
      this._heads = new Map();
    }
    pipe(key, gen) {
      let p = this.pipes.get(key);
      if (!p) {
        const module = this.dev.createShaderModule({ label: `rife:${key.slice(0, 40)}`, code: gen() });
        p = this.dev.createComputePipeline({ label: 'rife', layout: 'auto', compute: { module, entryPoint: 'main' } });
        this.pipes.set(key, p);
      }
      return p;
    }
    buf(vec4s) {
      const b = this.dev.createBuffer({ size: Math.max(16, vec4s * (this.f16 ? 8 : 16)), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      this._owned.push(b);
      return b;
    }
    uni(vals) {
      const b = this.dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const dv = new DataView(new ArrayBuffer(32));
      vals.forEach((v, k) => (typeof v === 'object' ? dv.setFloat32(k * 4, v.f, true) : dv.setUint32(k * 4, v, true)));
      this.dev.queue.writeBuffer(b, 0, dv.buffer);
      this._owned.push(b);
      return b;
    }
    bg(pipe, res) {
      return this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: res.map((r, i) => ({ binding: i, resource: r.size !== undefined && r.mapState !== undefined ? { buffer: r } : r })) });
    }
    cbFor(cin4, S, PX, G, want) {
      const TS = ((WG * PX - 1) * S + 3) * ((WG - 1) * S + 3), bpe = this.f16 ? 8 : 16;
      let cb = Math.min(want, cin4);
      while (cb > 1 && (cin4 % cb || (TS + G * 36) * cb * bpe > this.maxWS)) cb--;
      return cb;
    }
    conv(name, src, sOff, inW, inH, dst, dOff, stride, act, res) {
      const l = this.L[name];
      const outW = Math.floor((inW - 1) / stride) + 1, outH = Math.floor((inH - 1) / stride) + 1;
      const key = `${l.cin4}/${l.cout4}/${stride}/${inW}x${inH}/${act}/${res}`;
      const u = this.uni([inW, inH, outW, outH, l.w, l.b, sOff, dOff]);
      const make = (c) => {
        let G = Math.min(c.G, l.cout4);
        while (l.cout4 % G) G--;
        const CB = this.cbFor(l.cin4, stride, c.PX, G, c.CB);
        const cfg = { cin4: l.cin4, stride, act, res, PX: c.PX, G, CB, f16: this.f16 };
        const pipe = this.pipe('c' + JSON.stringify(cfg), () => convWGSL(cfg));
        return { pipe, bg: this.bg(pipe, [src, dst, this.wbuf, u]), wg: [Math.ceil(outW / (WG * c.PX)), Math.ceil(outH / WG), l.cout4 / G] };
      };
      const def = outW * outH < 4096 ? { PX: 1, G: 1, CB: 4 } : { PX: 2, G: 2, CB: 2 };
      this.ops.push({ name, key, ...make(this.tuned[key] || def) });
      return [outW, outH];
    }
    convT(name, src, sOff, inW, inH, dst, dOff, shuffle, gUse) {
      const l = this.L[name];
      gUse = gUse || l.cout4;
      const f = shuffle ? 4 : 2;
      const outW = inW * f, outH = inH * f;
      const key = `T${l.cin4}/${l.cout4}/${gUse}/${shuffle}/${inW}x${inH}`;
      const u = this.uni([inW, inH, outW, outH, l.w, l.b, sOff, dOff]);
      const J = shuffle ? 2 : 1, bpe = this.f16 ? 8 : 16;
      const c = this.tuned[key] || { PX: inW >= 64 ? 2 : 1, G: 2, CB: 2 };
      let G = Math.min(c.G ?? 1, gUse);
      while (gUse % G) G--;
      let CB = Math.min(c.CB ?? 1, l.cin4);
      while (CB > 1 && (l.cin4 % CB || ((WG * c.PX + 2) * (WG + 1) + G * J * 32) * CB * bpe > this.maxWS)) CB--;
      const cfg = { cin4: l.cin4, G4: l.cout4, gUse, shuffle, PX: c.PX, G, CB, f16: this.f16 };
      const pipe = this.pipe('tt' + JSON.stringify(cfg), () => convTTileWGSL(cfg));
      this.ops.push({ name, key, pipe, bg: this.bg(pipe, [src, dst, this.wbuf, u]), wg: [Math.ceil(inW / (WG * c.PX)), Math.ceil(inH / WG), 2 * (shuffle ? 2 : 1) * (gUse / G)] });
      return [outW, outH];
    }

    // W, H : taille du modèle (multiples de 64) ; cw, ch : partie occupée par l'image (le reste répète les bords).
    setSize(W, H, cw, ch) {
      if (W % 64 || H % 64) throw new Error('RIFE : taille du modèle non multiple de 64');
      this.W = W; this.H = H; this.cw = cw; this.ch = ch;
      const n = W * H, f16 = this.f16;
      this.FA = this.buf(2 * n);
      this.FB = this.buf(2 * n);
      this.S = this.buf(7 * n);
      this.OUT = this.dev.createBuffer({ size: n * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      this._owned.push(this.OUT);
      let tmax = n, lmax = 0, xmax = 0;
      SCALES.forEach((s, i) => {
        const lw = W / s, lh = H / s;
        tmax = Math.max(tmax, this.L[`b${i}c0`].cout4 * (lw / 2) * (lh / 2), this.L[`b${i}c1`].cout4 * (lw / 4) * (lh / 4));
        lmax = Math.max(lmax, 4 * lw * lh);
        if (s > 1) xmax = Math.max(xmax, 7 * lw * lh);
      });
      this.T1 = this.buf(tmax); this.T2 = this.buf(tmax); this.T3 = this.buf(tmax); this.LO = this.buf(lmax); this.X = this.buf(xmax);
      this.ops = [];
      const sP = (name, pipe, bufs, wg) => this.ops.push({ name, pipe, bg: this.bg(pipe, bufs), wg });
      const pD0 = this.pipe('d0' + f16, () => down0WGSL(f16));
      const pD = this.pipe('d' + f16, () => downWGSL(f16));
      const pU = [0, 1, 2].map((m) => this.pipe(`u${m}${f16}`, () => upWGSL(f16, m)));
      SCALES.forEach((s, i) => {
        const lw = W / s, lh = H / s, wg = [Math.ceil(lw / WG), Math.ceil(lh / WG), 1];
        let src = this.S;
        if (i === 0) {
          sP('b0down', pD0, [this.FA, this.FB, this.X, this.uni([W, H, lw, lh, { f: s }, { f: 0 }, 0, 0]), this.gl], wg);
          src = this.X;
        } else if (s > 1) {
          sP(`b${i}down`, pD, [this.FA, this.FB, this.S, this.LO, this.X, this.uni([W, H, lw, lh, { f: s }, { f: SCALES[i - 1] }, 0, 0]), this.gl], wg);
          src = this.X;
        }
        const [w1, h1] = this.conv(`b${i}c0`, src, 0, lw, lh, this.T1, 0, 2, true, false);
        const [w2, h2] = this.conv(`b${i}c1`, this.T1, 0, w1, h1, this.T2, 0, 2, true, false);
        let a = this.T2, b = this.T3;
        for (let k = 0; k < 8; k++) {
          this.conv(`b${i}r${k}`, a, 0, w2, h2, b, 0, 1, true, true);
          [a, b] = [b, a];
        }
        this.convT(`b${i}last`, a, 0, w2, h2, this.LO, 0, true, i === 4 ? 2 : 0);
        const mode = i === 4 ? 2 : i === 3 ? 1 : 0;
        sP(`b${i}up`, pU[mode], [this.LO, this.FA, this.FB, this.S, this.OUT, this.uni([lw, lh, W, H, { f: s }, { f: 0 }, i === 0 ? 1 : 0, 0]), this.gl], [W / WG, H / WG, 1]);
      });
      this.flowOps = this.ops;
      this._heads.clear();
    }

    // Tampon d'image (rgb + caractéristiques de l'encodeur), un par image gardée.
    frame() {
      return this.buf(2 * this.W * this.H);
    }

    // Image source -> tampon d'image, puis encodeur (une fois par image : il sert à toutes ses paires).
    encodeLoad(enc, srcView, sampler, F) {
      let h = this._heads.get(F);
      if (!h) {
        this.ops = [];
        const { W, H } = this;
        const pL = this.pipe('load' + this.f16, () => loadWGSL(this.f16));
        h = { load: pL, loadU: this.uni([W, H, this.cw, this.ch, 1, 0, 0, 0]), F };
        const [w2, h2] = this.conv('head0', F, 0, W, H, this.T1, 0, 2, true, false);
        this.conv('head1', this.T1, 0, w2, h2, this.T2, 0, 1, true, false);
        this.conv('head2', this.T2, 0, w2, h2, this.T1, 0, 1, true, false);
        this.convT('head3', this.T1, 0, w2, h2, F, W * H, false);
        h.ops = this.ops;
        this._heads.set(F, h);
      }
      // échantillons par pixel selon la réduction (source 1080 lignes -> 360 : 3 x 3)
      const k = Math.max(1, Math.min(4, Math.round((this.srcH || this.ch) / this.ch)));
      if (h.k !== k) {
        h.k = k;
        this.dev.queue.writeBuffer(h.loadU, 16, new Uint32Array([k]));
      }
      const p = enc.beginComputePass();
      p.setPipeline(h.load);
      p.setBindGroup(0, this.bg(h.load, [srcView, sampler, F, h.loadU]));
      p.dispatchWorkgroups(Math.ceil(this.W / WG), Math.ceil(this.H / WG), 1);
      for (const o of h.ops) {
        p.setPipeline(o.pipe);
        p.setBindGroup(0, o.bg);
        p.dispatchWorkgroups(...o.wg);
      }
      p.end();
    }

    // Mouvement et masque de la paire (A, B) au temps t : résultats dans S (plan 6) et OUT (.w).
    encodeFlow(enc, A, B, t) {
      const bytes = 2 * this.W * this.H * (this.f16 ? 8 : 16);
      enc.copyBufferToBuffer(A, 0, this.FA, 0, bytes);
      enc.copyBufferToBuffer(B, 0, this.FB, 0, bytes);
      this.dev.queue.writeBuffer(this.gl, 0, new Float32Array([t, 0, 0, 0]));
      const p = enc.beginComputePass();
      for (const o of this.flowOps) {
        p.setPipeline(o.pipe);
        p.setBindGroup(0, o.bg);
        p.dispatchWorkgroups(...o.wg);
      }
      p.end();
    }

    destroy() {
      for (const o of this._owned) o.destroy();
      this._owned = [];
    }
  }
  UPS.RifeNet = RifeNet;

  // Poids du réseau (models/rife425_lite.*, 11 Mo en f16), chargés une fois par GPU.
  UPS.rifeWeights = function rifeWeights(gpu) {
    if (!gpu.rife) {
      gpu.rife = (async () => {
        const base = UPS.modelBaseURL || 'models/';
        const [man, bin] = await Promise.all([
          fetch(`${base}rife425_lite.json`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`RIFE ${r.status}`)))),
          fetch(`${base}rife425_lite.bin`).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`RIFE ${r.status}`)))),
        ]);
        const f16 = gpu.device.features.has('shader-f16');
        const h = new Uint16Array(bin);
        const data = f16 ? h : Float32Array.from(h, half2float);
        const wbuf = gpu.device.createBuffer({ label: 'rifeWeights', size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        gpu.device.queue.writeBuffer(wbuf, 0, data);
        return { wbuf, man, f16 };
      })().catch((e) => {
        console.warn('[Kira] fluidité : réseau RIFE indisponible', e);
        gpu.rife = null;
        return null;
      });
    }
    return gpu.rife;
  };

  // Interpolateur RIFE : même interface que UPS.FrameInterp (dont il garde la suite des images clés et le test des
  // images tenues) ; seul le calcul de l'image intermédiaire change. Le réseau travaille sur l'image source réduite
  // à `lines` lignes (360 : mouvement assez fin, ~2,6 ms par image intermédiaire sur RTX 40) ; l'image affichée est
  // obtenue en déplaçant les images améliorées, à leur pleine taille, selon ce mouvement.
  UPS.RifeInterp = class RifeInterp extends UPS.FrameInterp {
    constructor(gpu, w, h, opts = {}) {
      super(gpu, w, h, opts);
      this.engine = 'rife';
      const lines = opts.lines || 360;
      // `lines` demandé (studio) : le réseau peut travailler plus fin que les images du test de doublure (w x h).
      this.ch = Math.min(lines, opts.lines ? Math.max(h, opts.srcH || h) : h);
      this.cw = Math.max(16, Math.round((w * this.ch) / h));
      this.mw = Math.ceil(this.cw / 64) * 64;
      this.mh = Math.ceil(this.ch / 64) * 64;
      this.maxRate = opts.maxRate || 72; // images intermédiaires calculées par seconde, au plus
      this.net = null;
      this.ready = UPS.rifeWeights(gpu).then((wt) => {
        if (!wt || !this._owned.length) return false;
        const net = new RifeNet(gpu.device, wt.wbuf, wt.man, wt.f16);
        net.setSize(this.mw, this.mh, this.cw, this.ch);
        for (const s of this.pool) s.rf = net.frame();
        const { device } = gpu;
        const pm = device.createShaderModule({ label: 'rife:compose', code: composeWGSL(wt.f16) });
        this.composePipe = device.createRenderPipeline({
          label: 'rife:compose',
          layout: 'auto',
          vertex: { module: pm, entryPoint: 'vs' },
          fragment: { module: pm, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
          primitive: { topology: 'triangle-list' },
        });
        this.composeU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(this.composeU, 0, new Uint32Array([this.mw, this.mh, this.cw, this.ch, 0, 0, 0, 0]));
        this._owned.push(this.composeU);
        const cp = (label, code) => device.createComputePipeline({ label, layout: 'auto', compute: { module: device.createShaderModule({ label, code }), entryPoint: 'main' } });
        this.featPipe = cp('rife:cutFeat', cutFeatWGSL);
        this.cutPipe = cp('rife:cut', cutWGSL);
        for (const s of this.pool) {
          s.cf = device.createBuffer({ label: 'rife:cutFeat', size: CUT_N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          this._owned.push(s.cf);
        }
        this.cutO = device.createBuffer({ label: 'rife:cut', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        this.cutU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this._owned.push(this.cutO, this.cutU);
        this.setCut(this.cutCfg);
        this.net = net;
        return true;
      });
      this._run = null; // dernier calcul : { a, b, t, at }
      this._cutPair = null; // paire dont la décision de coupe est dans cutO
      this.cutCfg = { ...UPS.RIFE_CUT, ...(opts.cut || {}) };
      this.cutLog = null; // banc : tableau à remplir de { t, H, G, cut } (lecture GPU asynchrone)
      this.srcH = opts.srcH || h; // hauteur de l'image source (à tenir à jour : nombre d'échantillons du chargement)
    }

    push(enc, srcView, t, tag = null) {
      const e = super.push(enc, srcView, t, tag);
      if (e && this.net && e.slot.rf) {
        this.net.srcH = this.srcH || this.h;
        this.net.encodeLoad(enc, srcView, this.P.sampler, e.slot.rf);
        e.rf = e.slot.rf;
        // signature de l'image (changements de plan)
        enc.clearBuffer(e.slot.cf);
        const pass = enc.beginComputePass();
        pass.setPipeline(this.featPipe);
        pass.setBindGroup(0, this.gpu.device.createBindGroup({
          layout: this.featPipe.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: srcView }, { binding: 1, resource: this.P.sampler }, { binding: 2, resource: { buffer: e.slot.cf } }],
        }));
        pass.dispatchWorkgroups(16, 9);
        pass.end();
      }
      return e;
    }

    setCut(cfg = {}) {
      this.cutCfg = { ...this.cutCfg, ...cfg };
      if (this.cutU) this.gpu.device.queue.writeBuffer(this.cutU, 0, new Float32Array([this.cutCfg.thH, this.cutCfg.thG, this.cutCfg.thG2, 0]));
    }

    // Décision de coupe pour la paire a → b, écrite dans cutO (lue par la composition).
    _encodeCut(enc, a, b) {
      const { device } = this.gpu;
      const pass = enc.beginComputePass();
      pass.setPipeline(this.cutPipe);
      pass.setBindGroup(0, device.createBindGroup({
        layout: this.cutPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: a.slot.cf } },
          { binding: 1, resource: { buffer: b.slot.cf } },
          { binding: 2, resource: { buffer: this.cutO } },
          { binding: 3, resource: { buffer: this.cutU } },
        ],
      }));
      pass.dispatchWorkgroups(1);
      pass.end();
      if (this.cutLog) {
        const rb = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        enc.copyBufferToBuffer(this.cutO, 0, rb, 0, 16);
        const log = this.cutLog;
        const t = b.t;
        queueMicrotask(() => device.queue.onSubmittedWorkDone().then(() => rb.mapAsync(GPUMapMode.READ)).then(() => {
          const v = new Float32Array(rb.getMappedRange().slice(0));
          rb.destroy();
          log.push({ t, cut: v[0] > 0.5, H: v[1], G: v[2] });
        }).catch(() => rb.destroy()));
      }
    }

    reset() {
      super.reset();
      this._run = null;
      this._cutPair = null;
    }

    render(enc, sel, colorA, colorB, outView, outFormat = 'rgba8unorm') {
      if (!sel) return false;
      const hold = sel.hold || sel.a === sel.b;
      // Réseau pas encore prêt, ou image arrivée avant lui : image réelle la plus proche.
      if (hold || !this.net || !sel.a.rf || !sel.b.rf || outFormat !== 'rgba8unorm') {
        const near = !hold && sel.t >= 0.5;
        return super.render(enc, { ...sel, hold: true }, near ? colorB : colorA, near ? colorB : colorA, outView, outFormat);
      }
      // Écran très rapide (120 Hz et plus) : au plus maxRate calculs par seconde, sinon l'image d'avant est remontrée.
      const now = performance.now();
      if (!this._cutPair || this._cutPair.a !== sel.a || this._cutPair.b !== sel.b) {
        this._encodeCut(enc, sel.a, sel.b);
        this._cutPair = { a: sel.a, b: sel.b };
      }
      const r = this._run;
      const samePair = r && r.a === sel.a && r.b === sel.b;
      if (!(samePair && (r.t === sel.t || now - r.at < 1000 / this.maxRate))) {
        this.net.encodeFlow(enc, sel.a.rf, sel.b.rf, sel.t);
        this._run = { a: sel.a, b: sel.b, t: sel.t, at: now };
      }
      const { device } = this.gpu;
      device.queue.writeBuffer(this.composeU, 20, new Float32Array([sel.t]));
      const bg = device.createBindGroup({
        layout: this.composePipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.composeU } },
          { binding: 1, resource: colorA },
          { binding: 2, resource: colorB },
          { binding: 3, resource: this.P.sampler },
          { binding: 4, resource: { buffer: this.net.S } },
          { binding: 5, resource: { buffer: this.net.OUT } },
          { binding: 6, resource: { buffer: this.cutO } },
        ],
      });
      const rp = enc.beginRenderPass({ colorAttachments: [{ view: outView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      rp.setPipeline(this.composePipe);
      rp.setBindGroup(0, bg);
      rp.draw(3);
      rp.end();
      return true;
    }

    destroy() {
      if (this.net) this.net.destroy();
      this.net = null;
      for (const s of this.pool) s.rf = null;
      super.destroy();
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
