// Sonde dawn.node hors navigateur : fonctions de l'adaptateur et formes de matrices de sous-groupe, par backend.
//   node native/probe.mjs <dossier contenant node_modules/webgpu>
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const deps = process.argv[2];
const { create, globals } = await import(pathToFileURL(path.join(deps, 'node_modules', 'webgpu', 'index.js')).href);
Object.assign(globalThis, globals);

for (const backend of ['d3d12', 'vulkan']) {
  const gpu = create([`backend=${backend}`, 'enable-dawn-features=allow_unsafe_apis', ...(process.env.DAWN_ARGS ? process.env.DAWN_ARGS.split(' ') : [])]);
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) { console.log(`${backend} : aucun adaptateur`); continue; }
  const info = adapter.info || {};
  const feats = [...adapter.features].sort();
  console.log(`== ${backend} : ${info.vendor} ${info.architecture} ${info.description}`);
  console.log('   subgroup matrix :', feats.includes('chromium-experimental-subgroup-matrix'));
  const cfgs = info.subgroupMatrixConfigs ?? adapter.subgroupMatrixConfigs ?? [];
  console.log('   configs :', cfgs.map((c) => `${c.componentType}->${c.resultComponentType} ${c.M}x${c.N}x${c.K}`).join(' | '));
  console.log('   sous-groupe :', info.subgroupMinSize, info.subgroupMaxSize);
  console.log('   fonctions :', feats.filter((f) => /subgroup|f16|timestamp/.test(f)).join(', '));
}
process.exit(0);
