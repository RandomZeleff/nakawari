// Banc des cœurs tensoriels (chromium-experimental-subgroup-matrix) avec dawn.node, backend Vulkan.
//   node native/gemm.mjs <dossier contenant node_modules/webgpu>
// C[M×N] = A[M×K] · B[K×N], f16 en entrée, cumul f32. Deux noyaux sur les mêmes données :
//   « matrices » : chaque sous-groupe calcule 32×32 de sortie en tuiles 16×16×16 (4 sous-groupes = 64×64 par groupe)
//   « classique » : tuiles 64×64 en mémoire de groupe, 4×4 sorties par thread (le style de nos convolutions)
// Formes : carré 4096 (débit maximal) et deux convolutions 3×3 de la fusion vues en produit matriciel
// (pixels × 9·cin × cout, demi-taille 960×576).
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const deps = process.argv[2];
const { create, globals } = await import(pathToFileURL(path.join(deps, 'node_modules', 'webgpu', 'index.js')).href);
Object.assign(globalThis, globals);

const gpu = create(['backend=vulkan', 'enable-dawn-features=allow_unsafe_apis']);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
const device = await adapter.requestDevice({
  requiredFeatures: ['chromium-experimental-subgroup-matrix', 'shader-f16', 'subgroups', 'timestamp-query'],
  requiredLimits: { maxStorageBufferBindingSize, maxBufferSize, maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize },
});
device.addEventListener?.('uncapturederror', (e) => console.log('ERREUR GPU', e.error.message));

const matrixWGSL = (M, N, K) => `
enable chromium_experimental_subgroup_matrix;
enable subgroups;
enable f16;
alias L = subgroup_matrix_left<f16, 16, 16>;
alias R = subgroup_matrix_right<f16, 16, 16>;
alias C = subgroup_matrix_result<f32, 16, 16>;
@group(0) @binding(0) var<storage, read> A: array<f16>;
@group(0) @binding(1) var<storage, read> B: array<f16>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(subgroup_id) sg: u32) {
  let row0 = wg.y * 64u + (sg >> 1u) * 32u;
  let col0 = wg.x * 64u + (sg & 1u) * 32u;
  if (row0 >= ${M}u || col0 >= ${N}u) { return; }
  var c00 = C(); var c01 = C(); var c10 = C(); var c11 = C();
  for (var k = 0u; k < ${K}u; k += 16u) {
    let a0 = subgroupMatrixLoad<L, row_major>(&A, row0 * ${K}u + k, ${K}u);
    let a1 = subgroupMatrixLoad<L, row_major>(&A, (row0 + 16u) * ${K}u + k, ${K}u);
    let b0 = subgroupMatrixLoad<R, row_major>(&B, k * ${N}u + col0, ${N}u);
    let b1 = subgroupMatrixLoad<R, row_major>(&B, k * ${N}u + col0 + 16u, ${N}u);
    c00 = subgroupMatrixMultiplyAccumulate(a0, b0, c00);
    c01 = subgroupMatrixMultiplyAccumulate(a0, b1, c01);
    c10 = subgroupMatrixMultiplyAccumulate(a1, b0, c10);
    c11 = subgroupMatrixMultiplyAccumulate(a1, b1, c11);
  }
  subgroupMatrixStore<row_major>(&O, row0 * ${N}u + col0, c00, ${N}u);
  subgroupMatrixStore<row_major>(&O, row0 * ${N}u + col0 + 16u, c01, ${N}u);
  subgroupMatrixStore<row_major>(&O, (row0 + 16u) * ${N}u + col0, c10, ${N}u);
  subgroupMatrixStore<row_major>(&O, (row0 + 16u) * ${N}u + col0 + 16u, c11, ${N}u);
}`;

// classique : 256 threads, tuile 64×64, 4×4 sorties par thread, K par pas de 16 en mémoire de groupe
const scalarWGSL = (M, N, K) => `
enable f16;
@group(0) @binding(0) var<storage, read> A: array<f16>;
@group(0) @binding(1) var<storage, read> B: array<f16>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
var<workgroup> As: array<array<f16, 64>, 16>;
var<workgroup> Bs: array<array<f16, 64>, 16>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let row0 = wg.y * 64u; let col0 = wg.x * 64u;
  var acc: array<array<f32, 4>, 4>;
  let t = l.y * 16u + l.x;
  for (var k = 0u; k < ${K}u; k += 16u) {
    for (var i = t; i < 1024u; i += 256u) {
      let r = i / 16u; let kk = i % 16u;
      let gr = row0 + r;
      As[kk][r] = select(f16(0), A[gr * ${K}u + k + kk], gr < ${M}u);
      let kr = i / 64u; let c = i % 64u;
      Bs[kr][c] = select(f16(0), B[(k + kr) * ${N}u + col0 + c], col0 + c < ${N}u);
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      var a: array<f32, 4>; var b: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { a[i] = f32(As[kk][l.y * 4u + i]); b[i] = f32(Bs[kk][l.x * 4u + i]); }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i][j] += a[i] * b[j]; } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let r = row0 + l.y * 4u + i;
    if (r >= ${M}u) { continue; }
    for (var j = 0u; j < 4u; j++) {
      let c = col0 + l.x * 4u + j;
      if (c < ${N}u) { O[r * ${N}u + c] = acc[i][j]; }
    }
  }
}`;

function f16bits(v) {
  const f = new Float32Array([v]), x = new Uint32Array(f.buffer)[0];
  const s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112, m = x & 0x7fffff;
  if (e <= 0) return s;
  return s | (e << 10) | (m >> 13);
}

async function bench(label, M, N, K) {
  const a = new Uint16Array(M * K), b = new Uint16Array(K * N);
  const av = new Float32Array(256), bv = new Float32Array(256);
  for (let i = 0; i < 256; i++) { av[i] = (Math.random() - 0.5); bv[i] = (Math.random() - 0.5); }
  for (let i = 0; i < a.length; i++) a[i] = f16bits(av[i & 255]);
  for (let i = 0; i < b.length; i++) b[i] = f16bits(bv[(i * 7) & 255]);
  const buf = (data, usage) => {
    const g = device.createBuffer({ size: Math.ceil(data.byteLength / 4) * 4, usage: usage | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(g, 0, data.buffer, 0, Math.floor(data.byteLength / 4) * 4);
    return g;
  };
  const A = buf(a, GPUBufferUsage.STORAGE), B = buf(b, GPUBufferUsage.STORAGE);
  const O = device.createBuffer({ size: M * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: 64 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  // référence CPU sur quelques sorties
  const fa = (i) => av[i & 255], fb = (i) => bv[(i * 7) & 255];
  const probes = Array.from({ length: 16 }, (_, i) => [Math.floor((i * 7919) % M), Math.floor((i * 104729) % N)]);
  const res = {};
  for (const [name, code] of [['matrices', matrixWGSL(M, N, K)], ['classique', scalarWGSL(M, N, K)]]) {
    const module = device.createShaderModule({ code });
    const info = await module.getCompilationInfo();
    for (const m of info.messages) if (m.type === 'error') { console.log(name, 'WGSL', m.lineNum, m.message); }
    const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [A, B, O].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const run = async (reps) => {
      const enc = device.createCommandEncoder();
      const p = enc.beginComputePass();
      p.setPipeline(pipe); p.setBindGroup(0, bg);
      for (let r = 0; r < reps; r++) p.dispatchWorkgroups(Math.ceil(N / 64), Math.ceil(M / 64));
      p.end();
      const t0 = performance.now();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      return performance.now() - t0;
    };
    await run(2);
    const reps = Math.max(3, Math.round(2e11 / (M * N * K)));
    const ms = Math.min(await run(reps), await run(reps), await run(reps)) / reps;
    // vérification
    let maxErr = 0;
    for (const [r, c] of probes) {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(O, (r * N + c) * 4, rb, 0, 4);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const got = new Float32Array(rb.getMappedRange().slice(0, 4))[0];
      rb.unmap();
      let want = 0;
      for (let k = 0; k < K; k++) want += fa(r * K + k) * fb(k * N + c);
      maxErr = Math.max(maxErr, Math.abs(got - want) / Math.max(1, Math.abs(want)));
    }
    res[name] = { ms, tmacs: (M * N * K) / ms / 1e9, maxErr };
  }
  const m = res.matrices, s = res.classique;
  console.log(`${label.padEnd(34)} matrices ${m.ms.toFixed(2)} ms ${m.tmacs.toFixed(1)} TMAC/s (err ${m.maxErr.toExponential(1)}) | classique ${s.ms.toFixed(2)} ms ${s.tmacs.toFixed(1)} TMAC/s (err ${s.maxErr.toExponential(1)}) | ×${(s.ms / m.ms).toFixed(1)}`);
  for (const g of [A, B, O]) g.destroy();
}

await bench('carré 4096', 4096, 4096, 4096);
await bench('conv 3×3 28→32, 960×576 (fusion)', 960 * 576, 32, 256);
await bench('conv 3×3 128→32, 960×576 (tête 1)', 960 * 576, 32, 1152);
await bench('conv 3×3 64→64, 480×288', 480 * 288, 64, 576);
process.exit(0);
