// Nakawari : interpolation d'images d'anime en WebGPU. Dérivé de GMFSS « union » (GMFSS_Fortuna / DRBA, MIT) :
// même chaîne mouvement → MetricNet → caractéristiques → splatting → fusion, avec le mouvement de NeuFlow v2 (ou
// GMFlow pour les anciens exports), une fusion allégée apprise par distillation et la fusion sélective.
// La branche RIFE de l'original (4.26 lourd) est remplacée par le RIFE 4.25 lite que le Studio embarque déjà : à
// l'appelant de remplir le tenseur « rife » (image intermédiaire à demi-taille) avant la synthèse.
// Poids : tools/nakawari/export.py. Noyaux : nakawari-ops.js. Comparaison avec PyTorch : native/check.mjs, test/nakawari.html.
//
// Deux listes de passes : « pair » (une fois par paire d'images : caractéristiques, mouvement dans les deux sens,
// métriques) puis « synth » (une fois par image intermédiaire, au temps t).
(() => {
  'use strict';
  const UPS = (globalThis.UPS = globalThis.UPS || {});
  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
  // Au-delà du 720p, le mouvement (GMFlow, la partie la plus chère) est estimé sur une image réduite à cette surface,
  // celle d'une source 720p ; les caractéristiques et la fusion restent à la taille de la source.
  const FLOW_AREA = 640 * 384;

  class Nakawari {
    // weights : ArrayBuffer f16 de l'export ; manifest : weights.json ; half : calcul en f16 (shader-f16)
    // select : seuil de la fusion sélective (tools/nakawari/selective.py) ; absent = fusion sur toute l'image
    constructor(device, weights, manifest, { half = device.features.has('shader-f16'), keep = false, flowArea = FLOW_AREA, select = null } = {}) {
      this.device = device; this.half = half; this.keep = keep; this.flowArea = flowArea; this.select = select;
      let data = weights;
      if (!half) data = h2f(new Uint16Array(weights));
      this.wbuf = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(this.wbuf, 0, data);
      this.layers = { ...manifest.layers };
      this.neuflow = manifest.flow === 'neuflow'; // NeuFlow v2 à la place de GMFlow (tools/nakawari/export.py --neuflow)
      if (!this.neuflow) this.layers['flow.backbone.trident_conv@2'] = { ...this.layers['flow.backbone.trident_conv'], stride: 2 };
      this.g = null;
    }
    destroy() { this.g?.destroy(); this.wbuf.destroy(); }

    // taille des images (multiple de 128)
    setSize(W, H) {
      if (W % 128 || H % 128) throw new Error('Nakawari : taille multiple de 128');
      this.g?.destroy();
      const g = (this.g = new UPS.NakawariGraph(this.device, this.wbuf, this.layers, this.half));
      g.keep = this.keep;
      this.W = W; this.H = H;
      // taille d'entrée du mouvement : au plus la demi-taille, multiple de 64
      const s = Math.min(1, Math.sqrt(this.flowArea / ((W / 2) * (H / 2))));
      const fit = (n) => (s < 1 ? Math.max(64, Math.round((n * s) / 64) * 64) : n);
      this.fw = fit(W / 2); this.fh = fit(H / 2);
      const plane = (c, w, h, full) => ({ ...g.alloc(c, w, h, full) });
      this.img0 = plane(3, W, H); this.img1 = plane(3, W, H);
      this.src = plane(3, W, H);
      this.rife = plane(4, W / 2, H / 2, true);
      if (this.select != null) {   // tuiles de 64 px : choisies (fusion) et zone de calcul de la fusion
        this.gw = W / 64; this.gh = H / 64;
        this.selBuf = g.buffer(this.gw * this.gh * 4); this.zoneBuf = g.buffer(this.gw * this.gh * 4);
      }
      // Ce qui ne dépend que d'une image (encodeur de GMFlow, caractéristiques) est calculé une fois par image : la
      // liste « frame » écrit l'emplacement B depuis src ; l'emplacement A en est une copie (tampons à part, que rien
      // d'autre n'écrit). L'image B d'une paire étant l'image A de la suivante, une paire enchaînée ne recalcule que B.
      this.frame = g.record(() => this.#frame(this.src));
      const B = this.frame.out;
      const keys = this.neuflow ? ['small', 's16', 's8', 'up'] : ['small', 'f4', 'f8'];
      this.slots = [...keys.map((k) => B[k]), ...B.feat];
      const copy = (t) => ({ ...t, buf: g.buffer(t.buf.size) });
      const A = { feat: B.feat.map(copy) };
      for (const k of keys) A[k] = copy(B[k]);
      this.slotsA = [...keys.map((k) => A[k]), ...A.feat];
      this.pair = g.record(() => this.#pair(A, B));
      this.synth = g.record(() => this.#synth(this.pair.out));
      this.out = this.synth.out;
    }
    // à attendre après setSize, avant le premier encodage
    compile() { return this.g.compile(this.frame, this.pair, this.synth); }
    #runFrame(enc, img) {
      enc.copyBufferToBuffer(img.buf, 0, this.src.buf, 0, img.buf.size);
      const p = enc.beginComputePass(); this.g.run(p, this.frame.ops); p.end();
    }
    #shift(enc) { this.slots.forEach((t, i) => enc.copyBufferToBuffer(t.buf, 0, this.slotsA[i].buf, 0, t.buf.size)); }
    // paire (img0, img1) ; chain : img0 est l'img1 de la paire précédente, déjà calculée (seule img1 est relue)
    encodePair(enc, chain = false) {
      if (!chain) this.#runFrame(enc, this.img0);
      this.#shift(enc);
      this.#runFrame(enc, this.img1);
      const p = enc.beginComputePass(); this.g.run(p, this.pair.ops); p.end();
    }
    setTime(t) { this.device.queue.writeBuffer(this.g.gl, 0, new Float32Array([t, 0, 0, 0])); }
    encodeSynth(enc) { const p = enc.beginComputePass(); this.g.run(p, this.synth.ops); p.end(); }

    #tap(name, t) { if (this.keep) this.g.taps[name] = t; return t; }
    #a(name) { return this.layers[name].a; }

    // ---- GMFlow ----
    #resBlock(name, x) {
      const g = this.g;
      const c1 = g.conv(name + '.conv1', x), n1 = g.instanceNorm(c1, true);
      const c2 = g.conv(name + '.conv2', n1), n2 = g.instanceNorm(c2, true);
      g.free(c1, n1, c2);
      let skip = x;
      if (this.layers[name + '.downsample.0']) {
        const d = g.conv(name + '.downsample.0', x);
        skip = g.instanceNorm(d, false);
        g.free(d);
      }
      const out = g.elt([skip, n2], { act: 'relu' });
      g.free(n2, skip);
      if (skip !== x) g.free(x);
      return out;
    }
    #backbone(img) {
      const g = this.g;
      const c = g.conv('flow.backbone.conv1', img);
      let x = g.instanceNorm(c, true);
      g.free(c);
      for (let l = 1; l <= 3; l++) for (let j = 0; j < 2; j++) x = this.#resBlock(`flow.backbone.layer${l}.${j}`, x);
      const y = g.conv('flow.backbone.conv2', x);
      const f4 = g.conv('flow.backbone.trident_conv', y), f8 = g.conv('flow.backbone.trident_conv@2', y);
      g.free(x, y);
      return { f4, f8 };
    }
    #attnLayer(prefix, source, target, splits, shift) {
      const g = this.g;
      const q = g.conv(prefix + '.q_proj', source), k = g.conv(prefix + '.k_proj', target), v = g.conv(prefix + '.v_proj', target);
      const m = g.attention(q, k, v, { splits, shift });
      const merged = g.conv(prefix + '.merge', m);
      const msg = g.layerNorm(prefix + '.norm1', merged);
      g.free(q, k, v, m, merged);
      return msg;
    }
    #block(prefix, source, target, splits, shift) {
      const g = this.g;
      const m1 = this.#attnLayer(prefix + '.self_attn', source, source, splits, shift);
      const x = g.elt([source, m1]);
      g.free(m1);
      const p = prefix + '.cross_attn_ffn';
      const msg = this.#attnLayer(p, x, target, splits, shift);
      const cat = g.concat([x, msg]);
      const h = g.conv(p + '.mlp.0', cat, { post: 'gelu' });
      const o = g.conv(p + '.mlp.2', h);
      const n = g.layerNorm(p + '.norm2', o);
      const out = g.elt([x, n]);
      g.free(msg, cat, h, o, n, x);
      return out;
    }
    // consomme a et b
    #transformer(a, b, splits) {
      const g = this.g;
      for (let i = 0; i < 6; i++) {
        const p = `flow.transformer.layers.${i}`, shift = i % 2 === 1;
        const na = this.#block(p, a, b, splits, shift), nb = this.#block(p, b, a, splits, shift);
        g.free(a, b);
        a = na; b = nb;
      }
      return [a, b];
    }
    #flows(F0, F1) {
      const g = this.g;
      const { w: w8, h: h8 } = F0.f8, { w: w4, h: h4 } = F0.f4;
      g.stage = 'mouvement 1/8';
      const pos8 = g.position(w8, h8, 2), pos4 = g.position(w4, h4, 8), xy = g.coords(w8, h8);
      // échelle 1/8 : transformeur commun aux deux sens
      const [a, b] = this.#transformer(g.elt([F0.f8, pos8]), g.elt([F1.f8, pos8]), 2);
      this.#tap('transformer_0_0', a); this.#tap('transformer_0_1', b);
      const coarse = [[a, b], [b, a]].map(([x, y]) => {
        const m = g.attention(x, y, xy, { full: true });
        const flow = g.elt([m, xy], { k: [1, -1] });
        const q = g.conv('flow.feature_flow_attn.q_proj', x), k = g.conv('flow.feature_flow_attn.k_proj', q);
        const prop = g.attention(q, k, flow, { full: true });
        g.free(m, flow, q, k);
        return prop;
      });
      this.#tap('flowattn_0', coarse[0]);
      g.free(a, b);
      // échelle 1/4, un sens après l'autre
      g.stage = 'mouvement 1/4';
      return [[F0, F1], [F1, F0]].map(([s, d], dir) => {
        const up = g.resize(coarse[dir], w4, h4, { corners: true, factor: 2 });
        const warped = g.warp(d.f4, up);
        const p0 = g.elt([s.f4, pos4]), p1 = g.elt([warped, pos4]);
        g.free(warped, coarse[dir]);
        const [x, y] = this.#transformer(p0, p1, 8);
        if (!dir) { this.#tap('transformer_1_0', x); this.#tap('transformer_1_1', y); }
        const res = g.localCorr(x, y, 4);
        const sum = g.elt([up, res]);
        const q = g.conv('flow.feature_flow_attn.q_proj', x), k = g.conv('flow.feature_flow_attn.k_proj', x);
        const flow = g.localProp(q, k, sum);
        if (!dir) this.#tap('flowattn_1', flow);
        const cat = g.concat([x, flow]);
        const h = g.conv('flow.upsampler.0', cat, { post: 'relu' });
        const mask = g.conv('flow.upsampler.2', h);
        if (!dir) this.#tap('upmask_0', mask);
        const full = g.convex(flow, mask);
        g.free(up, res, sum, q, k, flow, cat, h, mask, x, y);
        return full;
      });
    }

    // ---- métrique et caractéristiques ----
    #metric(i0, i1, f01, f10) {
      const g = this.g;
      const x = g.metricInput(i0, i1, f01, f10);
      let y = g.conv('metric.metric_in', x);
      g.free(x);
      for (let n = 1; n <= 3; n++) {
        const z = g.conv(`metric.metric_net${n}.1`, y, { pre: this.#a(`metric.metric_net${n}.0`) });
        const s = g.elt([y, z]);
        g.free(y, z);
        y = s;
      }
      const m = g.conv('metric.metric_out.1', y, { pre: this.#a('metric.metric_out.0'), post: 'tanh10', full: true });
      g.free(y);
      return m;
    }
    #features(img) {
      const g = this.g;
      const out = [];
      let x = img;
      for (let b = 1; b <= 3; b++) {
        const c = g.conv(`feat.block${b}.1`, x, { pre: this.#a(`feat.block${b}.0`) });
        x = g.conv(`feat.block${b}.3`, c, { pre: this.#a(`feat.block${b}.2`) });
        g.free(c);
        out.push(x);
      }
      return out;
    }

    // ---- NeuFlow v2 (github.com/neufieldrobotics/NeuFlow_v2) ----
    #nfBlock(name, x) { // ConvBlock de backbone_v7 (BatchNorm fondues) : deux convolutions, LeakyReLU 0,1
      const c = this.g.conv(name + '.conv1', x, { post: 'leaky' });
      const out = this.g.conv(name + '.conv2', c, { post: 'leaky' });
      this.g.free(c);
      return out;
    }
    // encodeur d'une image (images 0..1) : caractéristiques 1/16 (+ position) et 1/8, et celles de l'agrandissement
    #nfFrame(input) {
      const g = this.g, { fw, fh } = this, P = 'flow.backbone.';
      const p2 = g.resize(input, fw / 2, fh / 2), p4 = g.resize(p2, fw / 4, fh / 4), p8 = g.resize(p4, fw / 8, fh / 8);
      const a = this.#nfBlock(P + 'block_8_1', p2), b = this.#nfBlock(P + 'block_8_2', p4);
      const cat8 = g.concat([a, b]);
      const s8 = this.#nfBlock(P + 'block_cat_8', cat8);
      const c = this.#nfBlock(P + 'block_16_1', p8), d = this.#nfBlock(P + 'block_8_16', s8);
      const cat16 = g.concat([c, d]);
      const x16 = this.#nfBlock(P + 'block_cat_16', cat16);
      const w16 = fw / 16, h16 = fh / 16;
      if (!this.pos16) { // canaux 190-191 : (y - h/2, x - w/2) ; block_cat_16 en sort 190, les 2 derniers à zéro
        const data = new Float32Array(48 * w16 * h16 * 4);
        for (let y = 0; y < h16; y++) for (let x = 0; x < w16; x++) { const o = (47 * w16 * h16 + y * w16 + x) * 4; data[o + 2] = y - h16 / 2; data[o + 3] = x - w16 / 2; }
        this.pos16 = g.constant(192, w16, h16, data);
      }
      const s16 = g.elt([x16, this.pos16]);
      const up = this.#nfBlock('flow.conv_s8', input);
      g.free(p2, p4, p8, a, b, cat8, c, d, cat16, x16);
      return { s16, s8, up };
    }
    #nfLayer(i, source, target) {
      const g = this.g, P = `flow.cross_attn_s16.layers.${i}`;
      const q = g.conv(P + '.q_proj', source), k = g.conv(P + '.k_proj', target), v = g.conv(P + '.v_proj', target);
      const m = g.attention(q, k, v);
      const merged = g.conv(P + '.merge', m);
      const msg = g.layerNorm(P + '.norm1', merged);
      const cat = g.concat([source, msg]);
      const h = g.conv(P + '.mlp.0', cat, { post: 'gelu' });
      const o = g.conv(P + '.mlp.2', h);
      const n = g.layerNorm(P + '.norm2', o);
      const out = g.elt([source, n]);
      g.free(q, k, v, m, merged, msg, cat, h, o, n);
      return out;
    }
    // raffinement (Refine) : X = [corrélation 21 plans | contexte 16 | contexte d'itération 16 | (mouvement, 4)]
    #refine(name, X, f0, f1, flow, iters) {
      const g = this.g;
      for (let it = 0; it < iters; it++) {
        const stage = g.stage;
        g.stage = 'corrélation'; g.corr(f0, f1, flow, X, 0); g.stage = stage;
        let x = this.#cblock(name + '.conv1.conv', X);
        let y = this.#cblock(name + '.conv2.conv', x); g.free(x); x = y;
        for (let l = 0; l < 5; l++) { y = this.#cblock(`${name}.conv_layers.${l}.conv`, x); g.free(x); x = y; }
        const out = g.conv(name + '.conv3', x, { full: true });
        const next = g.alloc(2, flow.w, flow.h, true);
        g.refineOut(out, flow, next, X, 37);
        g.free(x, out, flow);
        flow = next;
      }
      return flow;
    }
    #cblock(name, x) { return this.g.conv(name, x, { post: 'leaky' }); }
    #refineInput(ctx, flow) {
      const g = this.g, X = g.alloc(216, flow.w, flow.h);
      g.elt([ctx], { dst: X, dOff: 21 });
      const key = `${flow.w}x${flow.h}`;
      this.zeros = this.zeros || {};
      this.zeros[key] = this.zeros[key] || g.constant(64, flow.w, flow.h, new Float32Array(16 * flow.w * flow.h * 4));
      g.elt([this.zeros[key]], { dst: X, dOff: 37 });
      g.elt([flow], { dst: X, dOff: 53, gain: [1, 1, 0, 0], bias: [0, 0, 4, 0] });
      return X;
    }
    #neuflows(F0, F1) {
      const g = this.g;
      g.stage = 'mouvement 1/16';
      let a = F0.s16, b = F1.s16;
      for (let i = 0; i < 2; i++) {
        const na = this.#nfLayer(i, a, b), nb = this.#nfLayer(i, b, a);
        if (i) g.free(a, b);
        a = na; b = nb;
      }
      const n0 = g.conv('flow.cross_attn_s16.norm', a), n1 = g.conv('flow.cross_attn_s16.norm', b);
      g.free(a, b);
      this.#tap('nf_attn_0', n0);
      const w16 = n0.w, h16 = n0.h, xy = this.xy16 || (this.xy16 = g.coords(w16, h16));
      // par image : contexte (ReLU), caractéristiques 1/8 fusionnées, contexte 1/8 (ne dépendent pas du sens)
      const per = [[n0, F0], [n1, F1]].map(([n, F]) => {
        const ctx16 = g.elt([g.view(n, 0, 16)], { act: 'relu' }), feat16 = g.view(n, 16, 32);
        const cat = g.alloc(256, F.s8.w, F.s8.h);
        g.elt([g.view(F.s8, 16, 32)], { dst: cat, dOff: 0 });
        g.up2(feat16, { dst: cat, dOff: 32 });
        const m = g.conv('flow.merge_s8.0', cat, { post: 'gelu' }), feat8 = g.conv('flow.merge_s8.2', m);
        const ccat = g.alloc(128, F.s8.w, F.s8.h);
        g.elt([g.view(F.s8, 0, 16)], { act: 'relu', dst: ccat, dOff: 0 });
        g.up2(ctx16, { dst: ccat, dOff: 16 });
        const cm = g.conv('flow.context_merge_s8.0', ccat, { post: 'gelu' }), ctx8 = g.conv('flow.context_merge_s8.2', cm);
        g.free(cat, m, ccat, cm);
        return { ctx16, feat16, feat8, ctx8, F };
      });
      const flows = [[0, 1], [1, 0]].map(([s, d]) => {
        const S = per[s], D = per[d];
        g.stage = 'mouvement 1/16';
        const m = g.attention(S.feat16, D.feat16, xy, { full: true });
        let flow = g.elt([m, xy], { k: [1, -1] });
        g.free(m);
        const X16 = this.#refineInput(S.ctx16, flow);
        flow = this.#refine('flow.refine_s16', X16, S.feat16, D.feat16, flow, 1);
        g.stage = 'mouvement 1/8';
        const f8 = g.up2(flow, { gain: 2 });
        g.free(flow, X16);
        const X8 = this.#refineInput(S.ctx8, f8);
        const fl = this.#refine('flow.refine_s8', X8, S.feat8, D.feat8, f8, 8);
        g.stage = 'agrandissement';
        const cat = g.concat([S.F.up, fl]);
        const h1 = g.conv('flow.upsample_s8.conv1', cat, { post: 'relu' }), h2 = g.conv('flow.upsample_s8.conv2', h1, { post: 'relu' });
        const mask = g.conv('flow.upsample_s8.conv3', h2);
        const full = g.convex8(fl, mask);
        g.free(X8, fl, cat, h1, h2, mask);
        return full;
      });
      for (const p of per) g.free(p.ctx16, p.feat8, p.ctx8);
      g.free(n0, n1);
      return flows;
    }

    // une image : demi-taille, encodeur de GMFlow, caractéristiques (rien ne dépend de l'autre image)
    #frame(img) {
      const g = this.g, w = this.W / 2, h = this.H / 2, { fw, fh } = this, reduced = fw !== w || fh !== h;
      if (this.neuflow) {
        g.stage = 'encodeur NeuFlow';
        const small = g.resize(img, w, h);
        const input = reduced ? g.resize(small, fw, fh) : small;
        const net = this.#nfFrame(input);
        if (reduced) g.free(input);
        this.#tap('nf_s16', net.s16); this.#tap('nf_s8', net.s8);
        g.stage = 'caractéristiques';
        return { small, ...net, feat: this.#features(img) };
      }
      g.stage = 'encodeur GMFlow';
      const small = g.resize(img, w, h);
      const input = reduced ? g.resize(small, fw, fh) : small;
      const norm = g.elt([input], { gain: [...STD.map((s) => 1 / s), 1], bias: [...MEAN.map((m, i) => -m / STD[i]), 0] });
      const net = this.#backbone(norm);
      g.free(norm);
      if (reduced) g.free(input);
      g.stage = 'caractéristiques';
      return { small, ...net, feat: this.#features(img) };
    }
    #pair(...frames) {
      const g = this.g, w = this.W / 2, h = this.H / 2, { fw, fh } = this, reduced = fw !== w || fh !== h;
      if (!this.neuflow) { this.#tap('backbone_0_0', frames[0].f4); this.#tap('backbone_0_1', frames[0].f8); }
      frames.forEach((f, i) => f.feat.forEach((t, l) => this.#tap(`feat_${i}_${l}`, t)));
      let flow = this.neuflow ? this.#neuflows(frames[0], frames[1]) : this.#flows(frames[0], frames[1]);
      g.stage = 'métrique';
      if (reduced) flow = flow.map((f) => { const up = g.resize(f, w, h, { factor: [w / fw, h / fh] }); g.free(f); return up; });
      this.#tap('flow01', flow[0]); this.#tap('flow10', flow[1]);
      const metric = this.#metric(frames[0].small, frames[1].small, flow[0], flow[1]);
      this.#tap('metric', metric);
      // mouvements et métriques aux trois tailles des caractéristiques (le temps t s'applique au splatting)
      const levels = [1, 2, 4].map((s) => (s === 1 ? { flow, metric } : {
        flow: flow.map((f) => g.resize(f, w / s, h / s, { factor: 1 / s })), metric: g.resize(metric, w / s, h / s),
      }));
      // fusion sélective : mouvements et métriques en pleine taille, pour déplacer les images source elles-mêmes
      const full = this.select == null ? null : {
        flow: flow.map((f) => g.resize(f, this.W, this.H, { factor: 2 })), metric: g.resize(metric, this.W, this.H),
      };
      return { frames, levels, full };
    }

    // ---- synthèse ----
    #synth({ frames, levels, full }) {
      const g = this.g;
      g.stage = 'splatting';
      const warped = [[], []];
      let splat = 0;
      levels.forEach((lv, l) => {
        const lists = g.splatLists(lv.flow[0].w, lv.flow[0].h);
        for (let side = 0; side < 2; side++) {
          g.splatLink(lv.flow[side], side, lists);
          const vals = l === 0 ? [frames[side].small, frames[side].feat[0]] : [frames[side].feat[l]];
          for (const v of vals) warped[side].push(g.splatGather(v, lv.flow[side], lv.metric, side, lists));
        }
        g.free(lists.heads, lists.links);
      });
      // warped[side] = [image, feat1, feat2, feat3]
      for (let k = 0; k < 4; k++) for (let side = 0; side < 2; side++) this.#tap(`splat_${splat++}`, warped[side][k]);
      const x = g.concat([warped[0][0], this.rife, warped[1][0]]);
      const inputs = [x, ...[1, 2, 3].map((k) => g.concat([warped[0][k], warped[1][k]]))];
      g.free(...warped[0], ...warped[1]);
      if (!full) {
        g.stage = 'fusion';
        return this.#grid(inputs);
      }
      // fusion sélective : images source déplacées en pleine taille, score par tuile, fusion limitée à la zone,
      // puis fusion sur les tuiles choisies et mélange ailleurs
      g.stage = 'sélection';
      const lists = g.splatLists(this.W, this.H), ws = [];
      [this.img0, this.img1].forEach((img, side) => {
        g.splatLink(full.flow[side], side, lists);
        ws.push(g.splatGather(img, full.flow[side], full.metric, side, lists, { den: true }));
      });
      g.free(lists.heads, lists.links);
      const score = g.tileScore(ws[0], ws[1]);
      g.tileMask(score, this.select, this.selBuf, this.zoneBuf);
      this.#tap('sel_score', score);
      g.stage = 'fusion';
      g.zone = { buf: this.zoneBuf, W: this.W, gw: this.gw, gh: this.gh };
      const fused = this.#grid(inputs);
      g.zone = null;
      g.stage = 'sélection';
      const out = g.compose(ws[0], ws[1], this.rife, fused, this.selBuf);
      g.free(fused, score, ...ws);
      this.#tap('out', out);
      return out;
    }
    #res(name, x) {
      const g = this.g;
      const c = g.conv(name + '.1', x, { pre: this.#a(name + '.0') });
      const out = g.conv(name + '.3', c, { pre: this.#a(name + '.2') });
      g.free(c);
      return out;
    }
    #up(name, x) {
      const g = this.g;
      const a = g.elt([x], { act: 'prelu', a: this.#a(name + '.0') });
      const t = g.convT(name + '.1', a);
      const out = g.conv(name + '.3', t, { pre: this.#a(name + '.2') });
      g.free(a, t);
      return out;
    }
    // somme de 2 ou 3 tenseurs ; libère ceux listés dans « drop »
    #sum(list, drop) {
      const out = this.g.elt(list);
      this.g.free(...drop);
      return out;
    }
    #grid([x0, x1, x2, x3]) {
      const g = this.g, M = 'fusion.residual_model_';
      const R = (n, x) => this.#res(M + n, x), D = (n, x) => this.#res('fusion.downsample_model_' + n, x), U = (n, x) => this.#up('fusion.upsample_model_' + n, x);
      let a = R('head0', x0), b = R('head1', x1);
      const X00 = this.#sum([a, b], [a, b, x0, x1]);
      a = R('01', X00);
      const X01 = this.#sum([a, X00], [a]);
      a = D('10', X00); b = R('head2', x2);
      const X10 = this.#sum([a, b], [a, b, x2, X00]);
      a = D('20', X10); b = R('head3', x3);
      const X20 = this.#sum([a, b], [a, b, x3]);
      a = R('11', X10); b = D('11', X01);
      const X11 = this.#sum([a, X10, b], [a, b, X10]);
      a = R('21', X20); b = D('21', X11);
      const X21 = this.#sum([a, X20, b], [a, b, X20]);
      a = R('24', X21);
      const X24 = this.#sum([a, X21], [a, X21]);
      a = R('25', X24);
      const X25 = this.#sum([a, X24], [a]);
      a = U('14', X24); b = R('14', X11);
      const X14 = this.#sum([a, b, X11], [a, b, X24, X11]);
      a = U('04', X14); b = R('04', X01);
      const X04 = this.#sum([a, b, X01], [a, b, X01]);
      a = U('15', X25); b = R('15', X14);
      const X15 = this.#sum([a, b, X14], [a, b, X25, X14]);
      a = U('05', X15); b = R('05', X04);
      const X05 = this.#sum([a, b, X04], [a, b, X15, X04]);
      const T = M + 'tail.';
      const y = g.conv(T + 'conv_before_upsample.0', X05);
      const z = g.conv(T + 'upsample.0', y, { pre: this.#a(T + 'conv_before_upsample.1') });
      g.free(X05, y);
      const s = g.shuffle(z);
      g.free(z);
      const last = g.conv(T + 'conv_last', s, { full: true });
      g.free(s);
      const out = g.elt([last], { act: 'clamp' });
      this.#tap(this.select == null ? 'out' : 'fused', out);
      return out;
    }
  }

  function h2f(u16) {
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) {
      const h = u16[i], e = (h >> 10) & 31, m = h & 1023, s = h & 0x8000 ? -1 : 1;
      out[i] = s * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1024 + m) * 2 ** (e - 25));
    }
    return out;
  }

  // ---- enveloppe « textures » : deux images source -> image intermédiaire au temps t ----
  // Chaque image est d'abord recopiée avec ses bords répétés jusqu'à un multiple de 128 (comme le fait GMFSS), puis
  // lue par Nakawari (pleine taille) et par le RIFE lite (demi-taille, src/rife.js).
  const padWGSL = `
@group(0) @binding(0) var src: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2. - 1., 1. - f32(i & 2u) * 2., 0., 1.);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return textureLoad(src, min(vec2i(pos.xy), vec2i(textureDimensions(src)) - 1), 0);
}
`;
  const loadWGSL = (half) => `${half ? 'enable f16;' : ''}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<${half ? 'vec4h' : 'vec4f'}>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(src);
  if (id.x >= size.x || id.y >= size.y) { return; }
  dst[id.y * size.x + id.x] = ${half ? 'vec4h' : 'vec4f'}(vec4f(textureLoad(src, id.xy, 0).rgb, 0.));
}
`;
  const drawWGSL = `
@group(0) @binding(0) var<storage, read> img: array<vec4f>;
@group(0) @binding(1) var<uniform> width: vec4u;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2. - 1., 1. - f32(i & 2u) * 2., 0., 1.);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return vec4f(img[u32(pos.y) * width.x + u32(pos.x)].rgb, 1.);
}
`;

  // poids chargés une fois par GPU (tools/.cache/nakawari-neuflow/, voir export.py)
  UPS.nakawariWeights = async function nakawariWeights(base) {
    const get = (f) => fetch(base + f).then((r) => (r.ok ? r : Promise.reject(new Error(`Nakawari : ${f} introuvable (${r.status})`))));
    const [manifest, weights] = await Promise.all([get('weights.json').then((r) => r.json()), get('weights.bin').then((r) => r.arrayBuffer())]);
    return { manifest, weights };
  };

  class NakawariSynth {
    // gpu : UPS.getGPU() ; inW x inH : taille des images source ; format : celui des vues écrites par encodeMid
    static async create(gpu, inW, inH, { base = '../tools/.cache/nakawari-neuflow/', format = 'rgba8unorm', flowArea, select = null } = {}) {
      const [wt, rife] = await Promise.all([UPS.nakawariWeights(base), UPS.rifeWeights(gpu)]);
      if (!rife) throw new Error('réseau RIFE indisponible');
      const synth = new NakawariSynth(gpu, inW, inH, wt, rife, format, flowArea, select);
      await synth.net.compile();
      return synth;
    }
    constructor(gpu, inW, inH, { manifest, weights }, rife, format, flowArea, select = null) {
      const { device } = gpu;
      const W = Math.ceil(inW / 128) * 128, H = Math.ceil(inH / 128) * 128;
      Object.assign(this, { gpu, device, inW, inH, W, H });
      this.net = new Nakawari(device, weights, manifest, { half: device.features.has('shader-f16'), flowArea, select });
      this.net.setSize(W, H);
      this.rife = new UPS.RifeNet(device, rife.wbuf, rife.man, rife.f16);
      this.rife.setSize(W / 2, H / 2, W / 2, H / 2);
      this.rife.srcH = H;
      const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
      this.padded = [0, 1].map(() => device.createTexture({ label: 'nakawari:pad', size: [W, H], format: 'rgba8unorm', usage }));
      this.padViews = this.padded.map((t) => t.createView());
      this.frames = [this.rife.frame(), this.rife.frame()];
      const render = (code, fmt) => {
        const module = device.createShaderModule({ code });
        return device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format: fmt }] } });
      };
      this.padPipe = render(padWGSL, 'rgba8unorm');
      this.drawPipe = render(drawWGSL, format);
      this.loadPipe = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: loadWGSL(this.net.half) }), entryPoint: 'main' } });
      this.loadGroups = [this.net.img0, this.net.img1].map((t, i) => device.createBindGroup({
        layout: this.loadPipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: this.padViews[i] }, { binding: 1, resource: { buffer: t.buf } }],
      }));
      const u = (this.widthU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
      device.queue.writeBuffer(u, 0, new Uint32Array([W, 0, 0, 0]));
      this.drawGroup = device.createBindGroup({
        layout: this.drawPipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.net.out.buf } }, { binding: 1, resource: { buffer: u } }],
      });
    }
    #draw(enc, pipe, group, view) {
      const p = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }] });
      p.setPipeline(pipe); p.setBindGroup(0, group); p.draw(3); p.end();
    }
    // paire (A, B) : à soumettre avant les images intermédiaires. chain : A est le B de la paire précédente (même
    // image, rien d'autre encodé entre les deux) ; ce qui ne dépend que de A est alors repris, pas recalculé.
    encodePair(enc, viewA, viewB, chain = false) {
      if (chain) this.frames.reverse();
      // la fusion sélective relit les deux images en pleine taille : A est l'ancienne B
      if (chain && this.net.select != null) enc.copyBufferToBuffer(this.net.img1.buf, 0, this.net.img0.buf, 0, this.net.img1.buf.size);
      [viewA, viewB].forEach((view, i) => {
        if (chain && i === 0) return;
        this.#draw(enc, this.padPipe, this.device.createBindGroup({ layout: this.padPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: view }] }), this.padViews[i]);
        const p = enc.beginComputePass();
        p.setPipeline(this.loadPipe); p.setBindGroup(0, this.loadGroups[i]); p.dispatchWorkgroups(Math.ceil(this.W / 8), Math.ceil(this.H / 8)); p.end();
        this.rife.encodeLoad(enc, this.padViews[i], this.gpu.sampler, this.frames[i]);
      });
      this.net.encodePair(enc, chain);
    }
    // image au temps t (0..1) dans « view » (inW x inH). Un submit par image : t passe par un tampon uniforme.
    encodeMid(enc, t, view) {
      this.net.setTime(t);
      this.rife.encodeFlow(enc, this.frames[0], this.frames[1], t);
      enc.copyBufferToBuffer(this.rife.OUT, 0, this.net.rife.buf, 0, (this.W / 2) * (this.H / 2) * 16);
      this.net.encodeSynth(enc);
      this.#draw(enc, this.drawPipe, this.drawGroup, view);
    }
    destroy() {
      this.net.destroy(); this.rife.destroy(); this.widthU.destroy();
      for (const t of this.padded) t.destroy();
    }
  }

  Nakawari.h2f = h2f;
  UPS.Nakawari = Nakawari;
  UPS.NakawariSynth = NakawariSynth;
})();
