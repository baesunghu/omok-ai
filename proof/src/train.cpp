// Teaches net.hpp from the prover's own results.
//   train gen <seed> <seconds> <work per position> <out.tape> [net]   random positions -> solve -> record settled nodes
//   train fit <out.net> <epochs> <a.tape> ... <held-out.tape>         logistic value + reply tables, softmax attack table
#include "threat.hpp"
#include <chrono>
#include <random>
using namespace gp;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// A plausible random position: both sides choose moves by shape score with some temperature.
static bool randomPosition(Pos& p, std::mt19937_64& rng, const Net& shapes) {
    int len = 4 + (int)(rng() % 20), s = (int)(rng() & 1);
    double temp = 100 + (double)(rng() % 500);
    int c = NC / 2 + (int)(rng() % 3) - 1 + N * ((int)(rng() % 3) - 1);
    p.put(c, s); s ^= 1;
    while (p.n < len || s != ATT) {
        Eval ev; ev.set(p, shapes);
        std::vector<int> cell; std::vector<double> w; double top = -1e9;
        Cells occ = p.st[0] | p.st[1];
        p.empties().each([&](int x) {
            bool near = false;
            occ.each([&](int y) { near |= G.dist[x][y] <= 2; });
            if (!near) return;
            double v = shapes.attack[Eval::index(ev.raw[s][x], ev.raw[s ^ 1][x])];
            cell.push_back(x); w.push_back(v); top = std::max(top, v);
        });
        if (cell.empty()) return false;
        double sum = 0;
        for (double& v : w) sum += v = std::exp((v - top) / temp);
        double r = std::uniform_real_distribution<>(0, sum)(rng);
        size_t i = 0; while (i + 1 < cell.size() && (r -= w[i]) > 0) i++;
        if ((s ? fives<1>(p) : fives<0>(p)).has(cell[i])) return false;
        p.put(cell[i], s); s ^= 1;
    }
    return !fives<0>(p).any();
}

static int gen(int argc, char** argv) {
    if (argc < 6) return 1;
    std::mt19937_64 rng(std::stoull(argv[2]));
    double end = now() + std::stod(argv[3]);
    uint64_t budget = std::stoull(argv[4]);
    std::ofstream out(argv[5], std::ios::binary);
    Net shapes, net;
    if (argc > 6 && !net.load(argv[6])) { std::printf("cannot read %s\n", argv[6]); return 1; }
    Threat t(&net);
    std::vector<uint8_t> tape;
    t.tape = &tape;
    long st[3] = {0}, kept = 0;
    const size_t R = Threat::RECORD;
    while (now() < end) {
        Pos p;
        if (!randomPosition(p, rng, shapes)) continue;
        tape.clear();
        st[t.solve(p, budget) + 1]++;
        size_t n = tape.size() / R, take = std::min<size_t>(n, 400);      // no single position may dominate
        for (size_t i = 0; i < take; i++) { size_t k = rng() % n; out.write((const char*)&tape[k * R], (std::streamsize)R); }
        kept += (long)take;
    }
    std::printf("positions: %ld won, %ld no win by threats, %ld undecided; %ld samples\n", st[2], st[0], st[1], kept);
    return 0;
}

struct Sample { uint32_t at, cand; int32_t reply; uint8_t n, nc, win; int16_t pick; };
struct Data {
    std::vector<uint32_t> cell, cand;
    std::vector<Sample> s;
    void read(const char* file) {
        std::ifstream in(file, std::ios::binary);
        std::vector<char> b((std::istreambuf_iterator<char>(in)), {});
        const size_t R = Threat::RECORD;
        Net none; Eval ev;
        for (size_t i = 0; i + R <= b.size(); i += R) {
            Pos p; Cells st[2];
            std::memcpy(st, &b[i + 3], 2 * sizeof(Cells));
            for (int k = 0; k < 2; k++) st[k].each([&](int c) { p.put(c, k); });
            int came = (uint8_t)b[i + 2];
            Sample x{(uint32_t)cell.size(), 0, -1, 0, 0, (uint8_t)b[i], -1};
            if (came != NONE) {                      // outcome, seen from the position before the reply
                p.del(came, DEF); ev.set(p, none);
                p.empties().each([&](int c) { cell.push_back((uint32_t)ev.at(c)); });
                x.n = (uint8_t)(cell.size() - x.at); x.reply = ev.at(came);
                p.put(came, DEF);
            }
            ev.set(p, none);
            Lane w[4]; liveWindows<ATT>(p, w);
            Cells threat; addCells(w[2], threat);
            x.cand = (uint32_t)cand.size();          // which of the threats won
            if ((uint8_t)b[i + 1] != NONE) threat.each([&](int c) { if (c == (uint8_t)b[i + 1]) x.pick = (int16_t)(cand.size() - x.cand); cand.push_back((uint32_t)ev.at(c)); });
            x.nc = (uint8_t)(cand.size() - x.cand);
            s.push_back(x);
        }
    }
};

static int fit(int argc, char** argv) {
    if (argc < 6) return 1;
    int epochs = std::stoi(argv[3]);
    Data tr, te;
    for (int i = 4; i + 1 < argc; i++) tr.read(argv[i]);
    te.read(argv[argc - 1]);
    std::printf("samples: %zu train, %zu held out\n", tr.s.size(), te.s.size());
    const size_t K = NCODE * NCODE;
    std::vector<float> v(K), gv(K, 1e-3f), w(K), gw(K, 1e-3f), q(K), gq(K, 1e-3f);
    float bias = 0;
    std::mt19937 rng(1);
    auto value = [&](const Data& d, const Sample& s) { float x = bias + w[(size_t)s.reply]; for (int k = 0; k < s.n; k++) x += v[d.cell[s.at + (uint32_t)k]]; return x; };
    float prob[256];
    auto softmax = [&](const Data& d, const Sample& s) {
        float top = -1e9f, z = 0;
        for (int k = 0; k < s.nc; k++) top = std::max(top, q[d.cand[s.cand + (uint32_t)k]]);
        for (int k = 0; k < s.nc; k++) z += prob[k] = std::exp(q[d.cand[s.cand + (uint32_t)k]] - top);
        for (int k = 0; k < s.nc; k++) prob[k] /= z;
    };
    for (int e = 0; e < epochs; e++) {
        std::shuffle(tr.s.begin(), tr.s.end(), rng);
        float lr = 0.05f * (1 - (float)e / (float)epochs) + 0.002f;
        for (const Sample& s : tr.s) {               // Adagrad on logistic loss / softmax cross-entropy
            if (s.reply >= 0) {
            float d = 1 / (1 + std::exp(-value(tr, s))) - s.win, h = d + 1e-4f * w[(size_t)s.reply];
            bias -= 0.001f * d;
            gw[(size_t)s.reply] += h * h; w[(size_t)s.reply] -= lr * h / std::sqrt(gw[(size_t)s.reply]);
            for (int k = 0; k < s.n; k++) { uint32_t j = tr.cell[s.at + (uint32_t)k]; float g = d + 1e-4f * v[j]; gv[j] += g * g; v[j] -= lr * g / std::sqrt(gv[j]); }
            }
            if (s.pick >= 0 && s.nc > 1) {
                softmax(tr, s);
                for (int k = 0; k < s.nc; k++) { uint32_t j = tr.cand[s.cand + (uint32_t)k]; float g = prob[k] - (float)(k == s.pick) + 1e-4f * q[j]; gq[j] += g * g; q[j] -= lr * g / std::sqrt(gq[j]); }
            }
        }
        double loss = 0, hit = 0, ce = 0, np = 0, rank = 0, pos = 0;
        std::vector<std::pair<float, int>> r;
        for (const Sample& s : te.s) {
            if (s.reply >= 0) { float x = value(te, s); r.push_back({x, s.win}); loss += std::log1p(std::exp(s.win ? -x : x)); }
            if (s.pick >= 0 && s.nc > 1) { softmax(te, s); np++; ce -= std::log(prob[s.pick]); hit += std::max_element(prob, prob + s.nc) - prob == s.pick; }
        }
        std::sort(r.begin(), r.end());
        for (size_t i = 0; i < r.size(); i++) if (r[i].second) { rank += (double)i + 1; pos++; }
        double neg = (double)r.size() - pos;
        std::printf("epoch %d  value: loss %.4f auc %.4f (won %.2f)  attack: top-1 %.3f loss %.3f\n", e + 1, loss / (double)r.size(), (rank - pos * (pos + 1) / 2) / (pos * neg), pos / (double)r.size(), hit / np, ce / np);
        std::fflush(stdout);
    }
    Net n;
    auto fixed = [](float x) { return (int16_t)std::clamp(std::lround(x * 256), -32000L, 32000L); };
    n.bias = (int)std::lround(bias * 256);
    for (size_t i = 0; i < K; i++) { n.value[i] = fixed(v[i]); n.reply[i] = fixed(w[i]); n.attack[i] = fixed(q[i]); }
    n.save(argv[2]);
    return 0;
}

int main(int argc, char** argv) {
    std::string cmd = argc > 1 ? argv[1] : "";
    int r = cmd == "gen" ? gen(argc, argv) : cmd == "fit" ? fit(argc, argv) : 1;
    if (r) std::printf("usage: train gen <seed> <seconds> <work> <out.tape> [net] | train fit <out.net> <epochs> <tape>... <held-out tape>\n");
    return r;
}
