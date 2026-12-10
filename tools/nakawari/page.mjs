// Ouvre une page de test dans Chrome sans fenêtre (WebGPU), attend window.done et affiche son journal.
//   node tools/nakawari/page.mjs "test/nakawari.html?half=1"     (dépôt servi sur le port 8123 : python -m http.server 8123 --bind 127.0.0.1)
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = process.env.PORT || 8123;
const page = process.argv[2] || 'test/nakawari.html';
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'nakawari-'));
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--disable-dawn-features=timestamp_quantization', '--no-first-run', ...(process.env.CHROME_ARGS ? process.env.CHROME_ARGS.split(' ') : []), 'about:blank']);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function connect(url) {
  const ws = new WebSocket(url);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const waiting = new Map();
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.id) { waiting.get(m.id)?.(m); waiting.delete(m.id); }
    else if (m.method === 'Runtime.consoleAPICalled' && m.params.type !== 'log') console.log('[page]', m.params.args.map((a) => a.value ?? a.description).join(' ').slice(0, 600));
    else if (m.method === 'Runtime.exceptionThrown') console.log('[exception]', m.params.exceptionDetails.exception?.description);
  };
  return (method, params = {}) => new Promise((r) => { waiting.set(++id, (m) => r(m.result)); ws.send(JSON.stringify({ id, method, params })); });
}

try {
  const active = path.join(profile, 'DevToolsActivePort');
  while (!fs.existsSync(active)) await sleep(100);
  await sleep(200);
  const [port] = fs.readFileSync(active, 'utf8').split('\n');
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const send = await connect(targets.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await send('Runtime.enable');
  await send('Page.navigate', { url: `http://127.0.0.1:${PORT}/${page}` });
  const run = async (expression) => (await send('Runtime.evaluate', { expression, returnByValue: true })).result?.value;
  const start = Date.now();
  while (!(await run('!!window.done'))) {
    await sleep(500);
    if (Date.now() - start > 480000) { console.log('trop long'); break; }
  }
  console.log(await run("document.getElementById('log')?.textContent"));
} finally {
  chrome.kill();
  await sleep(500);
  fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
