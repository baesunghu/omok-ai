// Packs the player, the threat table and the books into page/engine.js, so that page/index.html works by a double click.
//   ./build_web.sh && node build_page.mjs
// The books are those of the first move f5, one for each reply of white (books/11x11/f5). For every position in them this
// also works out how many quiet moves black still needs at most. White's best defence is judged by that number.
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
const here = path.dirname(fileURLToPath(import.meta.url)), root = path.dirname(here), N = 11, B = (N * N + 7) >> 3;
const dir = path.join(root, 'books', '11x11', 'f5'), book = new Map();
const files = fs.readdirSync(dir).filter((f) => /^f5-.*\.book$/.test(f)).sort();
for (const f of files) {
  const all = fs.readFileSync(path.join(dir, f)), data = all.subarray(all.indexOf('\ndata\n') + 6);
  for (let i = 0; i < data.length; i += 2 * B + 1) { const k = data.toString('latin1', i, i + 2 * B); if (!book.has(k)) book.set(k, data[i + 2 * B]); }
}
const SYM = [...Array(8).keys()].map((k) => [...Array(N * N).keys()].map((c) => {
  let r = Math.floor(c / N), q = c % N; if (k & 1) r = N - 1 - r; if (k & 2) q = N - 1 - q; return k & 4 ? q * N + r : r * N + q; }));
const text = (black, white, m) => { const b = new Uint8Array(2 * B); for (const c of black) b[m[c] >> 3] |= 1 << (m[c] & 7); for (const c of white) b[B + (m[c] >> 3)] |= 1 << (m[c] & 7); return String.fromCharCode(...b); };
const key = (black, white) => SYM.map((m) => text(black, white, m)).reduce((a, b) => (b < a ? b : a));
const cells = (k, at) => [...Array(N * N).keys()].filter((c) => k.charCodeAt(at + (c >> 3)) >> (c & 7) & 1);
const left = new Map(), order = [...book.keys()].map((k) => [k, cells(k, 0), cells(k, B)]).sort((a, b) => b[1].length - a[1].length);
for (const [k, black, white] of order) {                 // positions with more stones first
  const after = [...black, book.get(k)], used = new Set([...after, ...white]); let most = 0;
  for (let c = 0; c < N * N; c++) if (!used.has(c)) most = Math.max(most, left.get(key(after, [...white, c])) ?? 0);
  left.set(k, most + 1);
}
const lines = [...book], body = Buffer.concat([Buffer.from(`gomoku-certificate 1\nsize ${N}\nattacker black\nstart f5\nlines ${lines.length}\ndata\n`),
  ...lines.map(([k, m]) => Buffer.from(k + String.fromCharCode(m), 'latin1'))]);
const b64 = (x) => Buffer.from(x).toString('base64'), out = path.join(here, 'page', 'engine.js');
fs.writeFileSync(out, `// made by build_page.mjs: the player (WebAssembly), net/threat.net and the books of the finished replies
const ENGINE = {
  wasm: "${b64(fs.readFileSync(path.join(root, 'build', `player${N}.wasm`)))}",
  net: "${b64(fs.readFileSync(path.join(root, 'net', 'threat.net')))}",
  book: "${b64(body)}",
  left: "${lines.map(([k]) => left.get(k).toString(36).padStart(2, '0')).join('')}"  // quiet moves needed at most, two digits (base 36) for each line of the book
};
`);
console.log(`${lines.length} quiet moves, at most ${Math.max(...left.values())} in one line, ${fs.statSync(out).size} bytes`);
