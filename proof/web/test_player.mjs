// Plays games against the proven black of page/engine.js, the file that the page uses.
//   node build_page.mjs && node test_player.mjs [games]
// White takes a five, blocks a four, and otherwise plays either at random near the stones or the reply after which black still
// needs the most quiet moves. Every game must end with a black five, and black must not need more quiet moves than promised.
// This tests the player, not the proof: that is the checker's job.
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
const games = +(process.argv[2] ?? 1000), here = path.dirname(fileURLToPath(import.meta.url));
const ENGINE = new Function(fs.readFileSync(path.join(here, 'page', 'engine.js'), 'utf8') + '; return ENGINE;')();
const wasi = new Proxy({}, { get: () => () => 0 }), bytes = (s) => new Uint8Array(Buffer.from(s, 'base64'));
const { instance } = await WebAssembly.instantiate(bytes(ENGINE.wasm), { wasi_snapshot_preview1: wasi });
const w = instance.exports; w._initialize();
const give = (b) => { const at = w.input(b.length); new Uint8Array(w.memory.buffer).set(b, at); };            // input() may grow the memory
give(bytes(ENGINE.net)); if (!w.loadNet()) throw Error('net');
const book = bytes(ENGINE.book); give(book); const quiet = w.loadBook(); if (!quiet) throw Error('book');
const N = w.size(), B = (N * N + 7) >> 3, all = [...Array(N * N).keys()], name = (c) => String.fromCharCode(97 + c % N) + (Math.floor(c / N) + 1);
const SYM = [...Array(8).keys()].map((k) => all.map((c) => { let r = Math.floor(c / N), q = c % N; if (k & 1) r = N - 1 - r; if (k & 2) q = N - 1 - q; return k & 4 ? q * N + r : r * N + q; }));
const key = (line) => SYM.map((m) => { const b = new Uint8Array(2 * B); line.forEach((c, i) => { const x = m[c]; b[(i % 2 ? B : 0) + (x >> 3)] |= 1 << (x & 7); }); return String.fromCharCode(...b); }).reduce((a, b) => (b < a ? b : a));
const left = new Map(), at0 = Buffer.from(book).indexOf('\ndata\n') + 6;
for (let i = at0, n = 0; i < book.length; i += 2 * B + 1, n++) left.set(String.fromCharCode(...book.subarray(i, i + 2 * B)), parseInt(ENGINE.left.slice(2 * n, 2 * n + 2), 36));
let seed = 1; const rnd = (n) => (seed = (seed * 48271) % 2147483647) % n;
const five = (at, c) => [[0, 1], [1, 0], [1, 1], [1, -1]].some(([dr, dc]) => { let k = 1; for (const s of [1, -1]) for (let r = Math.floor(c / N) + s * dr, q = c % N + s * dc; r >= 0 && r < N && q >= 0 && q < N && at[r * N + q] === at[c]; r += s * dr, q += s * dc) k++; return k >= 5; });
let lost = 0, longest = 0, slowest = 0, most = 0; const how = [0, 0, 0, 0], replies = all.filter((c) => c !== 49);
for (let g = 0; g < games; g++) {
  const at = Array(N * N).fill(-1), line = []; w.clear();
  const play = (c, s) => { if (at[c] !== -1) throw Error('occupied'); at[c] = s; w.put(c, s); line.push(c); return five(at, c); };
  const fail = (why) => { lost++; console.log(why, line.map(name).join(' ')); };
  play(49, 0); play(replies[g % replies.length], 1);                                                          // f5, and all 120 replies in turn
  let promised = left.get(key(line)) ?? 0, used = 0; const stubborn = g % 4;
  for (;;) {
    const t = performance.now(), a = w.answer(20000000); slowest = Math.max(slowest, performance.now() - t);
    if (a < 0) { fail('no answer after'); break; }
    how[a >> 8]++; if (a >> 8 === 3 && ++used > promised) { fail(`more than ${promised} quiet moves`); break; }
    if (play(a & 255, 0)) break;
    const free = all.filter((c) => at[c] < 0), wins = (s) => free.find((c) => { at[c] = s; const x = five(at, c); at[c] = -1; return x; });
    let r = wins(1) ?? wins(0);
    if (r === undefined && stubborn) {                                                                        // the reply that costs black the most
      const cost = free.map((c) => left.get(key([...line, c])) ?? 0), max = Math.max(...cost);
      if (max) { const best = free.filter((_, i) => cost[i] === max); r = best[rnd(best.length)]; }
    }
    if (r === undefined) { const near = free.filter((c) => at.some((v, d) => v >= 0 && Math.max(Math.abs(c % N - d % N), Math.abs(Math.floor(c / N) - Math.floor(d / N))) <= 2)); r = near[rnd(near.length)]; }
    if (play(r, 1)) { fail('white won:'); break; }
  }
  longest = Math.max(longest, line.length); most = Math.max(most, used);
}
console.log(`${games} games, ${lost} not won by black; longest ${longest} moves; slowest answer ${slowest.toFixed(0)} ms; ${quiet} quiet moves in the book, at most ${most} in a game (promised: ${Math.max(...left.values())}); black moves: five ${how[0]}, fours ${how[1]}, threats ${how[2]}, quiet ${how[3]}`);
process.exit(lost ? 1 : 0);
