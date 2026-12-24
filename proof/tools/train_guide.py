"""Trains the guide network (src/guide.hpp) on records written by lessons.cpp.

    python train_guide.py out.net --size 11 --channels 32 --blocks 5 --epochs 6 data1.bin data2.bin ...

Three output maps, all over the board:
  0  score of an attacker move:  softmax over the empty cells, target = the quiet move that won
  1  log2(work) after an attacker move   } regression where the search has the answer; where it gave up, only
  2  log2(work) after a defender reply   } predictions BELOW the work already spent are punished
Needs numpy and jax (pip install jax).
"""
import argparse, struct, time
import numpy as np, jax, jax.numpy as jnp

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("data", nargs="+")
ap.add_argument("--size", type=int, default=11); ap.add_argument("--channels", type=int, default=32)
ap.add_argument("--blocks", type=int, default=5); ap.add_argument("--epochs", type=float, default=6)
ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--init"); ap.add_argument("--seconds", type=float, default=1e9)
a = ap.parse_args()
N, NC, C, P, M = a.size, a.size ** 2, a.channels, 18, 3

rec = np.dtype([("side", "u1"), ("solved", "u1"), ("cell", "u1", NC), ("raw", "<u2", (2, NC)), ("status", "u1", NC), ("cost", "u1", NC)])
D = np.concatenate([np.fromfile(f, rec) for f in a.data])
rng = np.random.default_rng(1)
# hold out whole blocks of records: neighbours in a file come from the same search
block = np.arange(len(D)) // 2000
test = rng.permutation(block.max() + 1)[: max(1, (block.max() + 1) // 20)]
is_test = np.isin(block, test)
T, D = D[is_test], D[~is_test]
print(f"{len(D)} records, {len(T)} held out; attacker to move {np.mean(D['side'] == 0):.2f}, of these solved {np.mean(D['solved'][D['side'] == 0]):.2f}", flush=True)

count = np.zeros((4096, 8), np.float32)
for d in range(4): np.add.at(count, (np.arange(4096), np.arange(4096) >> 3 * d & 7), 1)

def batch(r, sym):
    n = len(r); x = np.zeros((n, NC, P), np.float32); e = r["cell"] == 0
    x[..., 0] = r["cell"] == 1; x[..., 1] = r["cell"] == 2; x[..., 2] = 1; x[..., 3] = r["side"][:, None]
    x[..., 4:11] = count[r["raw"][:, 0]][..., 1:] * e[..., None]; x[..., 11:18] = count[r["raw"][:, 1]][..., 1:] * e[..., None]
    f = [x.reshape(n, N, N, P)] + [r[k].reshape(n, N, N) for k in ("cell", "status", "cost")]
    if sym & 4: f = [v.swapaxes(1, 2) for v in f]
    if sym & 1: f = [v[:, ::-1] for v in f]
    if sym & 2: f = [v[:, :, ::-1] for v in f]
    return dict(x=f[0], empty=f[1] == 0, status=f[2].astype(np.int32), cost=f[3].astype(np.float32) / 8, side=r["side"].astype(np.int32))

def init(key):
    p = {}; ks = jax.random.split(key, 2 + 2 * a.blocks)
    he = lambda k, i, s=1.0: s * jax.random.normal(k, (3, 3, i, C)) * (2 / (9 * i)) ** 0.5
    p["c0"] = (he(ks[0], P, 0.5), jnp.zeros(C))
    for b in range(a.blocks): p[f"b{b}"] = (he(ks[1 + 2 * b], C), jnp.zeros(C), he(ks[2 + 2 * b], C, 0.1), jnp.zeros(C))
    p["head"] = (jnp.zeros((C, M)), jnp.array([0.0, 14.0, 10.0]), jnp.zeros((C, M)))
    return p

conv = lambda x, w, b: jax.lax.conv_general_dilated(x, w, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + b
def net(p, x):
    x = conv(x, *p["c0"])
    for b in range(a.blocks):
        w1, b1, w2, b2 = p[f"b{b}"]; x = x + conv(jax.nn.relu(conv(jax.nn.relu(x), w1, b1)), w2, b2)
    x = jax.nn.relu(x); w, b, g = p["head"]
    return x @ w + b + (x.mean((1, 2)) @ g)[:, None, None, :]

def parts(p, d):
    o = net(p, d["x"]); att = (d["side"] == 0)[:, None, None]
    won = d["status"] == 1; opened = d["status"] == 2
    lp = jax.nn.log_softmax(jnp.where(d["empty"], o[..., 0], -1e9).reshape(len(o), -1)).reshape(o.shape[:3])
    t = won & att; k = jnp.maximum(t.sum((1, 2)), 1); has = t.any((1, 2))
    ce = -(jnp.where(t, lp, 0).sum((1, 2)) / k)
    pred = jnp.where(att, o[..., 1], o[..., 2]); e = pred - d["cost"]
    h = lambda v: jnp.where(jnp.abs(v) < 1, 0.5 * v * v, jnp.abs(v) - 0.5)
    reg = jnp.where(won, h(e), 0) + jnp.where(opened, h(jnp.minimum(e, 0)), 0)
    return o, lp, ce, has, e, reg, won, opened, att

def loss(p, d):
    o, lp, ce, has, e, reg, won, opened, att = parts(p, d); seen = (won | opened)
    return (ce * has).sum() / jnp.maximum(has.sum(), 1) + reg.sum() / jnp.maximum(seen.sum(), 1)

@jax.jit
def step(p, m, v, t, lr, d):
    l, g = jax.value_and_grad(loss)(p, d)
    n = jnp.sqrt(sum(jnp.vdot(x, x) for x in jax.tree.leaves(g))); g = jax.tree.map(lambda x: x * jnp.minimum(1, 1 / (n + 1e-9)), g)
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g); v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, v, g)
    p = jax.tree.map(lambda p, m, v: p - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8), p, m, v)
    return p, m, v, l

@jax.jit
def test_step(p, d):
    o, lp, ce, has, e, reg, won, opened, att = parts(p, d)
    target = jnp.where(won & att, lp, -1e9).reshape(len(o), -1).max(1); rank = (lp.reshape(len(o), -1) > target[:, None]).sum(1)
    A = won & att; B = won & ~att
    return dict(n=has.sum(), ce=(ce * has).sum(), top1=((rank < 1) & has).sum(), top3=((rank < 3) & has).sum(), top5=((rank < 5) & has).sum(),
                nA=A.sum(), eA=jnp.where(A, jnp.abs(e), 0).sum(), nB=B.sum(), eB=jnp.where(B, jnp.abs(e), 0).sum(),
                nO=opened.sum(), below=(opened & (e < 0)).sum())

def report(p):
    s = {}
    for i in range(0, len(T), a.batch):
        r = test_step(p, batch(T[i:i + a.batch], 0)); s = {k: s.get(k, 0) + float(v) for k, v in r.items()}
    return (f"winner top-1 {s['top1'] / s['n']:.3f} top-3 {s['top3'] / s['n']:.3f} top-5 {s['top5'] / s['n']:.3f} loss {s['ce'] / s['n']:.3f} | "
            f"log2 work error: attacker {s['eA'] / max(s['nA'], 1):.2f}, reply {s['eB'] / s['nB']:.2f}, open below {s['below'] / s['nO']:.2f}")

def save(p):
    with open(a.out, "wb") as f:
        f.write(struct.pack("<4i", 0x31444947, P, C, a.blocks)); w = lambda v: f.write(np.asarray(v, "<f4").tobytes())
        for v in p["c0"]: w(v)
        for b in range(a.blocks):
            for v in p[f"b{b}"]: w(v)
        for v in p["head"]: w(v)

def load(file):
    with open(file, "rb") as f:
        f.read(16); g = lambda *s: jnp.asarray(np.frombuffer(f.read(4 * int(np.prod(s))), "<f4").reshape(s)); p = {"c0": (g(3, 3, P, C), g(C))}
        for b in range(a.blocks): p[f"b{b}"] = (g(3, 3, C, C), g(C), g(3, 3, C, C), g(C))
        p["head"] = (g(C, M), g(M), g(C, M)); return p

p = load(a.init) if a.init else init(jax.random.key(0))
m = jax.tree.map(jnp.zeros_like, p); v = m; t = 0; t0 = time.time(); total = int(a.epochs * len(D) / a.batch); order = None; run = 0
while t < total and time.time() - t0 < a.seconds:
    k = t % (len(D) // a.batch)
    if k == 0: order = rng.permutation(len(D))
    t += 1; frac = max(t / total, (time.time() - t0) / a.seconds)
    lr = a.lr * min(1, t / 200) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, frac))))
    p, m, v, l = step(p, m, v, t, lr, batch(D[np.sort(order[k * a.batch:(k + 1) * a.batch])], int(rng.integers(8))))
    run = 0.99 * run + 0.01 * float(l)
    if t % 500 == 0: print(f"step {t}/{total} {time.time() - t0:.0f}s loss {run / (1 - 0.99 ** t):.3f}  {report(p)}", flush=True); save(p)
save(p); print("final:", report(p), f"({t} steps, {time.time() - t0:.0f}s)")
