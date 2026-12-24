// Plays games against the proven black with a white that blocks fives and otherwise moves at random near the stones.
//   node test_player.mjs <player.wasm> <threat.net> <games> f6-d4.book ... e5-g5-e7.book
// (e5-g5-e7: after f6 e5 g5 white plays anything but e7.)
// Every game must end with a black five. This tests the player, not the proof: that is the checker's job.
import fs from 'fs';
const [wasmFile, netFile, games, ...books] = process.argv.slice(2);
const wasi = new Proxy({}, { get: () => () => 0 });
const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmFile), { wasi_snapshot_preview1: wasi });
const w = instance.exports; w._initialize();
const give = (bytes) => { const at = w.input(bytes.length); new Uint8Array(w.memory.buffer).set(bytes, at); };   // input() may grow the memory
give(fs.readFileSync(netFile)); if (!w.loadNet()) throw 'net';
let quiet = 0; for (const b of books) { give(fs.readFileSync(b)); quiet = w.loadBook(); }
const N = w.size(), cell = (s) => (s.charCodeAt(0) - 97) + (parseInt(s.slice(1)) - 1) * N, name = (c) => String.fromCharCode(97 + c % N) + (Math.floor(c / N) + 1);
const starts = books.map((b) => b.split(/[\\/]/).pop().replace('.book', '').split('-')).map((m) => (m.length === 2 ? m : ['f6', ...m]).map(cell));
let seed = 1; const rnd = (n) => (seed = (seed * 48271) % 2147483647) % n;
const five = (at, c) => [[0, 1], [1, 0], [1, 1], [1, -1]].some(([dr, dc]) => { let k = 1; for (const s of [1, -1]) for (let r = Math.floor(c / N) + s * dr, q = c % N + s * dc; r >= 0 && r < N && q >= 0 && q < N && at[r * N + q] === at[c]; r += s * dr, q += s * dc) k++; return k >= 5; });
let lost = 0, longest = 0, slowest = 0; const how = [0, 0, 0, 0];
for (let g = 0; g < +games; g++) {
  const at = Array(N * N).fill(-1), line = []; w.clear();
  const play = (c, s) => { if (at[c] >= 0) throw 'occupied'; at[c] = s; w.put(c, s); line.push(c); return five(at, c); };
  const k = rnd(8), turn = (c) => { let r = Math.floor(c / N), q = c % N; if (k & 1) r = N - 1 - r; if (k & 2) q = N - 1 - q; return k & 4 ? q * N + r : r * N + q; };   // any mirror image
  const [first, second, third, except] = starts[g % starts.length].map(turn); play(first, 0); play(second, 1);
  for (;;) {
    const t = performance.now(), a = line.length === 2 && third !== undefined ? third + 768 : w.answer(20000000); slowest = Math.max(slowest, performance.now() - t);
    if (a < 0) { lost++; console.log('no answer after', line.map(name).join(' ')); break; }
    how[a >> 8]++;
    if (play(a & 255, 0)) break;
    const free = [...at.keys()].filter((c) => at[c] < 0 && (line.length > 3 || c !== except)), wins = (s) => free.find((c) => { at[c] = s; const x = five(at, c); at[c] = -1; return x; });
    let r = wins(1) ?? wins(0);
    if (r === undefined) { const near = free.filter((c) => at.some((v, d) => v >= 0 && Math.max(Math.abs(c % N - d % N), Math.abs(Math.floor(c / N) - Math.floor(d / N))) <= 2)); r = near[rnd(near.length)]; }
    if (play(r, 1)) { lost++; console.log('white won:', line.map(name).join(' ')); break; }
  }
  longest = Math.max(longest, line.length);
}
console.log(`${games} games, ${lost} not won by black; longest ${longest} moves; slowest answer ${slowest.toFixed(0)} ms; quiet moves in the books ${quiet}; black moves: five ${how[0]}, fours ${how[1]}, threats ${how[2]}, quiet ${how[3]}`);
process.exit(lost ? 1 : 0);
