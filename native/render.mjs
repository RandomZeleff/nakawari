// Moteur de rendu labo : une vidéo → la même vidéo à 60 i/s, images ajoutées par Nakawari,
// hors navigateur avec dawn.node (Vulkan, cœurs tensoriels). Pas d'agrandissement : taille de sortie = taille source.
//   node native/render.mjs <dossier de webgpu> <vidéo> <sortie.mp4> [--from 12:00] [--to 12:10] [--fps 60]
//        [--dir nakawari-neuflow] [--select 0.12] [--backend vulkan|d3d12] [--tensor 0|1] [--codec hevc_nvenc] [--cq 18]
//
// Même pilotage que le Studio (test/studio.js, StudioSmooth.ingest) : suivi des images clés, des dessins tenus et des
// changements de plan par RifeInterp (engine/rife.js + engine/interp.js, copiés de l'extension), image ajoutée par
// NakawariSynth, paires enchaînées (le dessin B d'une paire sert de A à la suivante). ffmpeg décode et encode.
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf('--' + name); return i < 0 ? def : args[i + 1]; };
const [deps, input, output] = args;
if (!output) { console.log('usage : node native/render.mjs <dossier de webgpu> <vidéo> <sortie.mp4> [options]'); process.exit(1); }
const secs = (s) => (s == null ? null : s.split(':').reduce((a, v) => a * 60 + Number(v), 0));
const from = secs(opt('from', null)) ?? 0;
const to = secs(opt('to', null));
const fps = Number(opt('fps', 60));
const backend = opt('backend', 'vulkan');
const codec = opt('codec', 'hevc_nvenc');
const cq = opt('cq', '18');
if (opt('tensor', '1') === '0') globalThis.NAKAWARI_TENSOR = false;

// ---------------------------------------------------------------- source
const probe = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-show_entries',
  'stream=width,height,r_frame_rate,color_space,color_range:format=duration', '-of', 'json', input], { encoding: 'utf8' }));
const st = probe.streams[0];
const W = st.width, H = st.height;
const [rn, rd] = st.r_frame_rate.split('/').map(Number);
const srcFps = rn / (rd || 1);
const fd = 1 / srcFps;
const end = Math.min(to ?? Infinity, Number(probe.format.duration)) - from;
// matrice de couleur : celle du fichier, sinon BT.709 dès 720 lignes (comme les navigateurs)
const matrix = st.color_space && st.color_space !== 'unknown' ? st.color_space.replace('bt470bg', 'bt601').replace('smpte170m', 'bt601') : (H >= 720 ? 'bt709' : 'bt601');
const range = st.color_range === 'pc' ? 'pc' : 'tv';
console.log(`${path.basename(input)} : ${W}x${H} à ${srcFps.toFixed(3)} i/s, ${end.toFixed(2)} s → ${fps} i/s (${matrix}, ${range})`);

// ---------------------------------------------------------------- GPU
const { create, globals } = await import(pathToFileURL(path.join(deps, 'node_modules', 'webgpu', 'index.js')).href);
Object.assign(globalThis, globals);
// fetch des poids : chemins locaux
const netFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (/^https?:/.test(u)) return netFetch(u, init);
  try { return new Response(fs.readFileSync(u)); } catch { return new Response(null, { status: 404 }); }
};
for (const f of ['engine/interp.js', 'engine/rife.js', 'engine/nakawari-ops.js', 'engine/nakawari.js']) {
  vm.runInThisContext(fs.readFileSync(path.join(ROOT, f), 'utf8'), { filename: f });
}
const UPS = globalThis.UPS;
UPS.modelBaseURL = path.join(ROOT, 'tools', '.cache', 'rife') + '/';

const navGpu = create([`backend=${backend}`, 'enable-dawn-features=allow_unsafe_apis']);
const adapter = await navGpu.requestAdapter({ powerPreference: 'high-performance' });
const want = ['shader-f16', 'subgroups', 'timestamp-query', 'chromium-experimental-subgroup-matrix'].filter((f) => adapter.features.has(f));
const L = adapter.limits;
const device = await adapter.requestDevice({
  requiredFeatures: want,
  requiredLimits: { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize, maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize },
});
let gpuErrors = 0;
device.addEventListener?.('uncapturederror', (e) => { if (gpuErrors++ < 4) console.log('ERREUR GPU', e.error.message.slice(0, 800)); });
const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
const gpu = { device, sampler, format: 'rgba8unorm' };
const tensor = device.features.has('chromium-experimental-subgroup-matrix') && globalThis.NAKAWARI_TENSOR !== false;
console.log(`${backend}${tensor ? ', cœurs tensoriels' : ''}`);

const RING = 8;
const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT;
const raw = Array.from({ length: RING }, (_, i) => device.createTexture({ label: `raw${i}`, size: [W, H], format: 'rgba8unorm', usage }));
const rawViews = raw.map((t) => t.createView());
const outTex = device.createTexture({ label: 'mid', size: [W, H], format: 'rgba8unorm', usage });
const outView = outTex.createView();

const h0 = Math.min(540, H);
const w0 = Math.max(16, Math.round((W * h0) / H));
const fi = new UPS.RifeInterp(gpu, w0, h0, { detectHolds: true, srcH: H, maxRate: Infinity });
fi.setSpan(3.01 * fd);
const DBG = process.env.DBG ? [] : null;
if (DBG) { const r = fi.timeline.resolve.bind(fi.timeline); fi.timeline.resolve = (e, dup) => { DBG.push([e.t.toFixed(3), e.changed?.toFixed(4), dup]); return r(e, dup); }; }
if (!(await fi.ready)) throw new Error('RIFE : poids introuvables (tools/.cache/rife)');
const flowArea = opt('flow-area', null) ? Number(opt('flow-area')) : undefined; // surface du mouvement (défaut 640×384)
const nakawari = await UPS.NakawariSynth.create(gpu, W, H, { format: 'rgba8unorm', base: path.join(ROOT, 'tools', '.cache', opt('dir', 'nakawari-neuflow')) + '/', flowArea,
  select: opt('select', null) != null ? Number(opt('select')) : null }); // --select 0.12 : fusion sélective

// ---------------------------------------------------------------- ffmpeg
const pre = (H >= 720 ? 'bt709' : 'bt601');
const dec = spawn('ffmpeg', ['-v', 'error', '-ss', String(from), ...(to != null ? ['-t', String(end)] : []), '-i', input,
  '-vf', `scale=in_color_matrix=${matrix}:in_range=${range === 'pc' ? 'full' : 'limited'}:out_range=full,format=rgba`,
  '-f', 'rawvideo', '-pix_fmt', 'rgba', 'pipe:1'], { stdio: ['ignore', 'pipe', 'inherit'] });
const encArgs = ['-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${W}x${H}`, '-r', String(fps), '-i', 'pipe:0',
  '-ss', String(from), ...(to != null ? ['-t', String(end)] : []), '-i', input, '-map', '0:v', '-map', '1:a?', '-c:a', 'copy',
  '-vf', `scale=in_range=full:out_color_matrix=${pre}:out_range=tv,format=yuv420p`,
  '-colorspace', pre, '-color_primaries', pre, '-color_trc', pre === 'bt709' ? 'bt709' : 'smpte170m',
  '-c:v', codec, ...(codec.includes('nvenc') ? ['-preset', 'p5', '-rc', 'vbr', '-cq', cq, '-b:v', '0'] : ['-crf', cq]),
  '-shortest', output];
const encp = spawn('ffmpeg', encArgs, { stdio: ['pipe', 'inherit', 'inherit'] });
const encDone = new Promise((r) => encp.on('close', r));

// lecture des images décodées, une à la fois
const FRAME = W * H * 4;
let chunks = [], have = 0, decEnded = false, wake = null;
dec.stdout.on('data', (b) => { chunks.push(b); have += b.length; if (have > FRAME * 6) dec.stdout.pause(); wake?.(); });
dec.stdout.on('end', () => { decEnded = true; wake?.(); });
async function nextFrame() {
  while (have < FRAME && !decEnded) await new Promise((r) => { wake = r; });
  if (have < FRAME) return null;
  const buf = Buffer.allocUnsafe(FRAME);
  let at = 0;
  while (at < FRAME) {
    const c = chunks[0], n = Math.min(c.length, FRAME - at);
    c.copy(buf, at, 0, n); at += n;
    if (n === c.length) chunks.shift(); else chunks[0] = c.subarray(n);
  }
  have -= FRAME;
  if (have < FRAME * 3) dec.stdout.resume();
  return buf;
}

// relecture des images de sortie : plusieurs tampons en vol, écrits dans l'ordre
const ROW = Math.ceil((W * 4) / 256) * 256;
const staging = Array.from({ length: 6 }, () => device.createBuffer({ size: ROW * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
const inflight = [];
let free = [...staging], written = 0;
const packed = Buffer.allocUnsafe(FRAME);
async function flushOne() {
  const { buf, done } = inflight.shift();
  await done;
  const src = new Uint8Array(buf.getMappedRange());
  if (ROW === W * 4) packed.set(src.subarray(0, FRAME));
  else for (let y = 0; y < H; y++) packed.set(src.subarray(y * ROW, y * ROW + W * 4), y * W * 4);
  buf.unmap();
  free.push(buf);
  if (!encp.stdin.write(packed)) await new Promise((r) => encp.stdin.once('drain', r));
  written++;
}
async function emit(tex) {
  if (!free.length) await flushOne();
  const buf = free.pop();
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: ROW }, [W, H]);
  device.queue.submit([enc.finish()]);
  inflight.push({ buf, done: buf.mapAsync(GPUMapMode.READ) });
}

// ---------------------------------------------------------------- coupes, décidées sur le GPU
// Attendre la décision de coupe sur le processeur arrêtait la file à chaque paire (dawn.node rend les lectures tard).
// La paire est donc toujours calculée ; après chaque image ajoutée, une passe recopie l'image source la plus proche
// par-dessus si la paire est une coupe. Le décompte des coupes est relu sans attendre.
const cutBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
const cutT = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
const cutPipe = device.createRenderPipeline({
  layout: 'auto',
  vertex: { module: device.createShaderModule({ code: `@vertex fn main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return vec4f(p * 2.0 - 1.0, 0.0, 1.0); }` }), entryPoint: 'main' },
  fragment: { module: device.createShaderModule({ code: `
    @group(0) @binding(0) var a: texture_2d<f32>;
    @group(0) @binding(1) var b: texture_2d<f32>;
    @group(0) @binding(2) var<storage, read> cut: array<f32>;
    @group(0) @binding(3) var<uniform> t: vec4f;
    @fragment fn main(@builtin(position) q: vec4f) -> @location(0) vec4f {
      if (cut[0] <= 0.5) { discard; }
      let p = vec2i(q.xy);
      return select(textureLoad(b, p, 0), textureLoad(a, p, 0), t.x < 0.5);
    }` }), entryPoint: 'main', targets: [{ format: 'rgba8unorm' }] },
  primitive: { topology: 'triangle-list' },
});
const cutGroups = new Map();
function cutGroup(a, b) {
  const key = a * RING + b;
  if (!cutGroups.has(key)) cutGroups.set(key, device.createBindGroup({ layout: cutPipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: rawViews[a] }, { binding: 1, resource: rawViews[b] },
    { binding: 2, resource: { buffer: cutBuf } }, { binding: 3, resource: { buffer: cutT } }] }));
  return cutGroups.get(key);
}
const cutReads = [], allPairs = [];
function encodeCut(enc, a, b) {
  fi._encodeCut(enc, a, b);
  enc.copyBufferToBuffer(fi.cutO, 0, cutBuf, 0, 16);
  const rb = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  enc.copyBufferToBuffer(fi.cutO, 0, rb, 0, 16);
  return rb;
}
function encodeCutFix(enc, a, b, t) {
  device.queue.writeBuffer(cutT, 0, new Float32Array([t, 0, 0, 0]));
  const pass = enc.beginRenderPass({ colorAttachments: [{ view: outView, loadOp: 'load', storeOp: 'store' }] });
  pass.setPipeline(cutPipe);
  pass.setBindGroup(0, cutGroup(a, b));
  pass.draw(3);
  pass.end();
}

// ---------------------------------------------------------------- pilotage (StudioSmooth.ingest)
function freeSlot() {
  const used = new Set();
  const add = (en) => en && en.tag != null && !en.dropped && used.add(en.tag);
  for (const k of fi.timeline.keys) add(k);
  for (const p of fi.timeline.pending) add(p);
  if (fi.last) used.add(fi.last.tag);
  for (let i = 0; i < RING; i++) if (!used.has(i)) return i;
  return -1;
}

const stats = { frames: 0, out: 0, mids: 0, pairs: 0, chained: 0, cuts: 0, resets: 0 };
let pair = null, lastB = null, t0 = null, k = 0;
const delay = 3 * fd, step = 1 / fps;
const t00 = performance.now();
let tick = t00;
for (let i = 0; ; i++) {
  const img = await nextFrame();
  if (!img) break;
  stats.frames++;
  const ts = i * fd;
  let slot = freeSlot();
  if (slot < 0) { fi.reset(); stats.resets++; slot = freeSlot(); }
  device.queue.writeTexture({ texture: raw[slot] }, img, { bytesPerRow: W * 4 }, [W, H]);
  let enc = device.createCommandEncoder();
  if (!fi.push(enc, rawViews[slot], ts, slot)) { fi.reset(); stats.resets++; }
  device.queue.submit([enc.finish()]);
  const last = ts + fd >= end - fd / 2;
  // dawn.node rend les lectures GPU moins vite que Chrome : sans attente, les tests de dessin tenu s'accumulent
  // jusqu'à remplir les 8 emplacements et le suivi repart de zéro. On attend dès que 3 tests sont en suspens.
  if (last || fi.timeline.pending.length > 2) await fi.settle(); else fi.poll();
  if (t0 == null) t0 = ts;
  const pend = fi.timeline.pending;
  const known = pend.length ? pend[0].t : ts;
  const limit = last ? ts + fd - 1e-6 : known - delay;
  for (let m = t0 + k * step; m <= limit; m = t0 + ++k * step) {
    let sel = fi.select(m);
    if (!sel) break;
    const between = !(sel.hold || sel.a === sel.b) && sel.t > 0 && sel.t < 1;
    let tex = null;
    if (between) {
      if (!pair || pair.a !== sel.a || pair.b !== sel.b) {
        pair = { a: sel.a, b: sel.b, mids: 0, cut: false };
        const P = pair;
        const chain = lastB === sel.a;
        stats.pairs++; if (chain) stats.chained++;
        P.chain = chain;
        allPairs.push(P);
        enc = device.createCommandEncoder();
        const rb = encodeCut(enc, sel.a, sel.b);
        nakawari.encodePair(enc, rawViews[sel.a.tag], rawViews[sel.b.tag], chain);
        device.queue.submit([enc.finish()]);
        cutReads.push(rb.mapAsync(GPUMapMode.READ).then(() => { P.cut = new Float32Array(rb.getMappedRange())[0] > 0.5; if (P.cut) { stats.cuts++; stats.chained -= P.chain ? 1 : 0; } rb.destroy(); }));
        lastB = sel.b;
      }
      enc = device.createCommandEncoder();
      nakawari.encodeMid(enc, sel.t, outView);
      encodeCutFix(enc, sel.a.tag, sel.b.tag, sel.t);
      device.queue.submit([enc.finish()]);
      stats.mids++; pair.mids++;
      tex = outTex;
    } else tex = raw[(sel.hold || sel.a === sel.b || sel.t < 1 ? sel.a : sel.b).tag];
    await emit(tex);
    stats.out++;
    fi.prune(m);
  }
  if (performance.now() - tick > 5000) {
    tick = performance.now();
    console.log(`  ${(ts + from).toFixed(1)} s, ${stats.out} images, ${(stats.out / ((tick - t00) / 1000)).toFixed(1)} i/s`);
  }
}
while (inflight.length) await flushOne();
await Promise.all(cutReads);
stats.cutMids = allPairs.reduce((n, p) => n + (p.cut ? p.mids : 0), 0);
encp.stdin.end();
await encDone;
const total = (performance.now() - t00) / 1000;
console.log(`Terminé en ${total.toFixed(1)} s : ${stats.frames} images source → ${written} images (${stats.mids - stats.cutMids} ajoutées par Nakawari, ` +
  `${stats.pairs - stats.cuts} paires dont ${stats.chained} enchaînées, ${stats.cuts} coupes, ${stats.resets} remises à zéro) → ${output}`);
if (DBG) { console.log('seuil', fi.hold.maxFrac, 'clés', DBG.filter((d) => !d[2]).length, '/', DBG.length); console.log(DBG.slice(0, 40).map((d) => d.join(' ')).join(String.fromCharCode(10))); }
if (gpuErrors) console.log(`${gpuErrors} erreur(s) GPU`);
process.exit(0);
