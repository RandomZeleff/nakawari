// Le moteur Nakawari (engine/nakawari*.js) hors navigateur, avec dawn.node.
//   node native/check.mjs <dossier de webgpu> [--backend vulkan|d3d12] [--dir nakawari-essai5] [--size 1920x1152]
//                              [--tensor 0|1|both] [--profile]
// Sans --size : exactitude à 512×384 contre les tenseurs PyTorch de tools/.cache/<dir>/ref (et, avec --tensor both,
// attention classique contre attention sur matrices de sous-groupe). Avec --size : chrono paire / image ajoutée.
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf('--' + name); return i < 0 ? def : args[i + 1]; };
const deps = args[0];
const backend = opt('backend', 'vulkan');
const dir = path.join(ROOT, 'tools', '.cache', opt('dir', 'nakawari-essai5'));
const size = opt('size', null);
const tensorMode = opt('tensor', 'both');
const profile = args.includes('--profile');

const { create, globals } = await import(pathToFileURL(path.join(deps, 'node_modules', 'webgpu', 'index.js')).href);
Object.assign(globalThis, globals);
for (const f of ['engine/nakawari-ops.js', 'engine/nakawari.js']) vm.runInThisContext(fs.readFileSync(path.join(ROOT, f), 'utf8'), { filename: f });
const UPS = globalThis.UPS;

const gpu = create([`backend=${backend}`, 'enable-dawn-features=allow_unsafe_apis']);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
const want = ['shader-f16', 'subgroups', 'timestamp-query', 'chromium-experimental-subgroup-matrix'].filter((f) => adapter.features.has(f));
const L = adapter.limits;
const device = await adapter.requestDevice({
  requiredFeatures: want,
  requiredLimits: { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize, maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize },
});
let gpuErrors = 0;
device.addEventListener?.('uncapturederror', (e) => { if (gpuErrors++ < 4) console.log('ERREUR GPU', e.error.message.slice(0, 1500)); });
console.log(`${backend}, fonctions : ${want.join(', ')}`);

const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'weights.json'), 'utf8'));
const wfile = fs.readFileSync(path.join(dir, 'weights.bin'));
const weights = wfile.buffer.slice(wfile.byteOffset, wfile.byteOffset + wfile.byteLength);
const REF = fs.existsSync(path.join(dir, 'ref.json')) ? dir : path.join(ROOT, 'tools', '.cache', 'gmfss-origine');
const ref = JSON.parse(fs.readFileSync(path.join(REF, 'ref.json'), 'utf8'));
const f32 = (name) => { const b = fs.readFileSync(path.join(REF, 'ref', name + '.bin')); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };

function f16(v) {
  const out = new Uint16Array(v.length), f = new Float32Array(1), u = new Uint32Array(f.buffer);
  for (let i = 0; i < v.length; i++) {
    f[0] = v[i]; const x = u[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112; const m = x & 0x7fffff;
    if (e <= 0) { out[i] = e < -10 ? s : s | ((((m | 0x800000) >> (1 - e)) + 0x1000) >> 13); continue; }
    out[i] = e >= 31 ? s | 0x7c00 : (s | (e << 10) | (m >> 13)) + ((m >> 12) & 1);
  }
  return out;
}
const upload = (t, data, c) => {
  const n = t.w * t.h, v = new Float32Array(t.planes * n * 4);
  for (let ch = 0; ch < c; ch++) for (let i = 0; i < n; i++) v[((ch >> 2) * n + i) * 4 + (ch & 3)] = data[ch * n + i];
  const d = t.half ? f16(v) : v;
  device.queue.writeBuffer(t.buf, 0, d.buffer, d.byteOffset, d.byteLength);
};
const read = async (t) => {
  const bytes = t.planes * t.w * t.h * (t.half ? 8 : 16);
  const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(t.buf, 0, rb, 0, bytes); device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const raw = rb.getMappedRange().slice(0);
  rb.unmap(); rb.destroy();
  return t.half ? UPS.Nakawari.h2f(new Uint16Array(raw)) : new Float32Array(raw);
};
const timed = async (encode) => {
  const t0 = performance.now();
  const enc = device.createCommandEncoder(); encode(enc); device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
  return performance.now() - t0;
};

async function build(tensor, W, H, keep) {
  globalThis.NAKAWARI_TENSOR = tensor;
  if (opt('rows', null)) globalThis.NAKAWARI_ROWS = true; // --rows 1 : grands noyaux une rangée à la fois (comme le navigateur)
  const flowArea = opt('flow-area', null) ? Number(opt('flow-area')) : undefined; // surface du mouvement (défaut 640×384)
  const select = opt('select', null) != null ? Number(opt('select')) : null; // fusion sélective (seuil)
  const net = new UPS.Nakawari(device, weights, manifest, { half: true, keep, select, ...(flowArea ? { flowArea } : {}) });
  net.setSize(W, H);
  await net.compile();
  return net;
}

// chronométrage par étape (requêtes d'horodatage, une passe par opération)
async function stages(net, label, ops) {
  const qs = device.createQuerySet({ type: 'timestamp', count: ops.length * 2 });
  const res = device.createBuffer({ size: ops.length * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: ops.length * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  ops.forEach((o, i) => {
    const p = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
    net.g.run(p, [o]); p.end();
  });
  enc.resolveQuerySet(qs, 0, ops.length * 2, res, 0);
  enc.copyBufferToBuffer(res, 0, rb, 0, ops.length * 16);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const t = new BigUint64Array(rb.getMappedRange().slice(0));
  const sum = {}, attn = {};
  let total = 0;
  ops.forEach((o, i) => {
    const ms = Number(t[2 * i + 1] - t[2 * i]) / 1e6;
    sum[o.stage] = (sum[o.stage] || 0) + ms; total += ms;
    if (o.attn) attn[o.attn] = (attn[o.attn] || 0) + ms;
  });
  console.log(`  ${label} : ${total.toFixed(1)} ms  ` + Object.entries(sum).map(([k, v]) => `[${k}] ${v.toFixed(1)}`).join('  '));
  if (Object.keys(attn).length) console.log('    attention : ' + Object.entries(attn).map(([k, v]) => `${k} ${v.toFixed(1)} ms`).join(', '));
}

const modes = tensorMode === 'both' ? [false, true] : [tensorMode === '1'];
if (size) {
  const [W, H] = size.split('x').map(Number);
  for (const tensor of modes) {
    const net = await build(tensor, W, H, false);
    net.setTime(0.5);
    await timed((e) => net.encodePair(e)); await timed((e) => net.encodeSynth(e));
    const pair = [], chained = [], synth = [];
    for (let i = 0; i < 4; i++) {
      pair.push(await timed((e) => net.encodePair(e)));
      chained.push(await timed((e) => net.encodePair(e, true)));
      synth.push(await timed((e) => net.encodeSynth(e)));
    }
    const best = (a) => Math.min(...a).toFixed(0);
    console.log(`${W}x${H} ${tensor ? 'matrices' : 'classique'} : paire ${best(pair)} ms, enchaînée ${best(chained)} ms, image ajoutée ${best(synth)} ms`);
    if (profile) { await stages(net, 'paire', net.pair.ops); await stages(net, 'image ajoutée', net.synth.ops); }
  }
} else {
  const outs = {};
  for (const tensor of modes) {
    const net = await build(tensor, ref.width, ref.height, true);
    upload(net.img0, f32('img0'), 3); upload(net.img1, f32('img1'), 3); upload(net.rife, f32('rife'), 3);
    net.setTime(ref.t);
    await timed((e) => net.encodePair(e)); await timed((e) => net.encodeSynth(e));
    const T = net.g.taps;
    const label = tensor ? 'matrices' : 'classique';
    const report = [];
    const sel = opt('select', null) != null ? Number(opt('select')) : null;
    // --select : seuil < 0 → toutes les tuiles (= fusion complète), ≥ 10 → aucune (= mélange seul), sinon composition
    const selChecks = sel == null ? [] : [['sel_score', 'sel_score', 1], ['out', sel < 0 ? 'out' : sel >= 10 ? 'sel_blend' : 'sel_out', 3]];
    const checks = sel != null ? selChecks : manifest.flow === 'neuflow'
      ? [['nf_s16', 'nf_backbone_0_0', 192, 1], ['nf_s8', 'nf_backbone_0_1', 192, 1], ['nf_attn_0', 'nf_attn_0', 192, 0], ['flow01', 'flow01', 2], ['flow10', 'flow10', 2], ['out', 'out', 3]]
      : [['transformer_0_0', 'transformer_0_0'], ['flowattn_0', 'flowattn_0', 2], ['transformer_1_0', 'transformer_1_0'], ['flow01', 'flow01', 2], ['out', 'out', 3]];
    for (const [name, refName, channels, batch = 0] of checks) {
      const r = f32(refName), shape = ref.tensors[refName], C = channels ?? shape[1], n = shape[2] * shape[3];
      const o = await read(T[name]);
      let sum = 0, amp = 0;
      const base = batch * shape[1] * n;
      for (let ch = 0; ch < C; ch++) for (let i = 0; i < n; i++) { sum += Math.abs(o[((ch >> 2) * n + i) * 4 + (ch & 3)] - r[base + ch * n + i]); amp += Math.abs(r[base + ch * n + i]); }
      report.push(`${name} ${(sum / amp).toExponential(2)}`);
      outs[label + name] = o;
      if (name === 'out' && opt('save', null)) fs.writeFileSync(opt('save'), Buffer.from(o.buffer));
    }
    console.log(`${label} : écart relatif à PyTorch  ${report.join('  ')}`);
    if (sel != null) {
      const tiles = new Uint32Array(net.gw * net.gh), rb = device.createBuffer({ size: tiles.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(net.selBuf, 0, rb, 0, tiles.byteLength); device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ); tiles.set(new Uint32Array(rb.getMappedRange()));
      const r = f32('sel_score');
      const pyN = r.filter((v) => v > sel).length;
      console.log(`  tuiles choisies : moteur ${tiles.reduce((a, b) => a + b, 0)} / ${tiles.length}, PyTorch ${pyN}`);
    }
    // pas de destroy() ici : dawn.node quitte sans message si on recrée un réseau juste après
  }
  if (modes.length === 2) {
    const o0 = outs.classiqueout, o1 = outs.matricesout;
    let m = 0; for (let i = 0; i < o0.length; i++) m = Math.max(m, Math.abs(o0[i] - o1[i]));
    console.log(`sortie, matrices contre classique : écart max ${m.toFixed(4)}`);
  }
}
console.log(gpuErrors ? `${gpuErrors} erreur(s) GPU` : 'aucune erreur GPU');
process.exit(0);
