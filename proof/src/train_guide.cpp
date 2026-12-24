// Trains the guide network (guide.hpp) on records written by lessons.cpp and prove --lessons. Plain C++, no libraries.
//
//   train_guide <out.net> --channels 32 --blocks 5 --epochs 6 [--seconds S] [--threads T] [--init old.net] data.bin ...
//
// Loss:
//   score map        softmax over the empty cells, target = the quiet attacker move(s) that won
//   log2(work) maps  Huber loss where the search has the answer; where it gave up, only predictions BELOW the work
//                    already spent are punished
//   threats map      logistic loss of its log-sum: did the threat search win?
// Back-propagation uses the same scatter scheme as Guide::Conv: every active input touches its 9 output cells.
#include "guide.hpp"
#include <chrono>
#include <atomic>
#include <random>
#include <thread>
using namespace gp;

constexpr int P0 = Guide::PLANES, M = Guide::MAPS, S = Guide::S, CELLS = S * S;
struct Record { uint8_t flags, result, cell[NC]; uint8_t raw[4 * NC]; uint8_t status[NC], cost[NC]; };
static_assert(sizeof(Record) == 2 + 7 * NC);
static int sideOf(const Record& r) { return r.flags & 1; }
static float labelWeight(const Record& r) { return r.flags & 128 ? r.flags & 64 ? 3.f : 1.f : 0.f; }

struct Shape { size_t w, b; int in, out; bool conv; };       // offsets into the parameter vector
static int C = 32, B = 5;
static std::vector<Shape> layer;                             // convolutions, then head and pool
static size_t count = 0;
static void layout() {
    layer.clear(); count = 0;
    auto add = [&](int in, int out, bool conv, bool bias) { Shape s{count, 0, in, out, conv}; count += (size_t)(in * out * (conv ? 9 : 1)); s.b = count; if (bias) count += (size_t)out; layer.push_back(s); };
    add(P0, C, true, true);
    for (int i = 0; i < 2 * B; i++) add(C, C, true, true);
    add(C, M, false, true); add(C, M, false, false);
}
// Convolution weights are kept as [in][tap][out] while training and written as [tap][in][out].
static void save(const std::string& file, const std::vector<float>& p) {
    std::ofstream f(file, std::ios::binary);
    int32_t h[4] = {0x32444947, P0, C, B}; f.write((char*)h, 16);
    for (auto& s : layer) {
        if (s.conv) for (int t = 0; t < 9; t++) for (int i = 0; i < s.in; i++) f.write((char*)&p[s.w + (size_t)((i * 9 + t) * s.out)], 4 * s.out);
        else f.write((char*)&p[s.w], 4 * s.in * s.out);
        if (s.b != count && (s.conv || &s == &layer[layer.size() - 2])) f.write((char*)&p[s.b], 4 * s.out);
    }
}
static bool load(const std::string& file, std::vector<float>& p) {
    std::ifstream f(file, std::ios::binary); int32_t h[4]{}; f.read((char*)h, 16);
    const int maps = h[0] == 0x32444947 ? M : 3;             // the first version had no threats map
    if (!f || (h[0] != 0x31444947 && maps == 3) || h[1] != P0) return false;
    C = h[2]; B = h[3]; layout(); p.assign(count, 0);
    for (auto& s : layer) {
        if (s.conv) for (int t = 0; t < 9; t++) for (int i = 0; i < s.in; i++) f.read((char*)&p[s.w + (size_t)((i * 9 + t) * s.out)], 4 * s.out);
        else for (int i = 0; i < s.in; i++) f.read((char*)&p[s.w + (size_t)(i * M)], 4 * maps);
        if (s.conv || &s == &layer[layer.size() - 2]) f.read((char*)&p[s.b], 4 * (s.conv ? s.out : maps));
    }
    if (maps == 3) p[layer[layer.size() - 2].b + 3] = -std::log((float)NC);
    return (bool)f;
}

static int turnCell(int c, int k) { int r = c / N, q = c % N; if (k & 4) std::swap(r, q); if (k & 1) r = N - 1 - r; if (k & 2) q = N - 1 - q; return r * N + q; }
static int padded(int c) { return (c / N + 1) * S + c % N + 1; }

struct Stats {
    double ce = 0, n = 0, top1 = 0, top3 = 0, top5 = 0, eA = 0, nA = 0, eB = 0, nB = 0, open = 0, below = 0;
    double bce = 0, nT = 0, won = 0, lost = 0, wonLow = 0, lostLow = 0;      // threats: low = predicted chance under 5 %
    void add(const Stats& o) { for (size_t i = 0; i < sizeof(Stats) / sizeof(double); i++) ((double*)this)[i] += ((const double*)&o)[i]; }
};

struct Worker {
    std::vector<float> grad, plane, act;                     // act: x0, then per block relu(x), conv1, relu, conv2 ... kept for the way back
    std::vector<float> gx, gz, gy;
    Stats st;

    static void forward(const float* w, const float* bias, int in, int out, const float* x, float* y) {
        for (int c = 0; c < NC; c++) std::memcpy(y + padded(c) * out, bias, (size_t)out * 4);
        for (int c = 0; c < NC; c++) {
            const int q = padded(c); const float* a = x + q * in;
            float* at[9]; for (int t = 0; t < 9; t++) at[t] = y + (q + (1 - t / 3) * S + 1 - t % 3) * out;
            for (int i = 0; i < in; i++) {
                if (a[i] == 0) continue;
                const float v = a[i]; const float* f = w + i * 9 * out;
                for (int t = 0; t < 9; t++) { float* o = at[t]; const float* g = f + t * out; for (int j = 0; j < out; j++) o[j] += v * g[j]; }
            }
        }
    }
    // g: gradient at the output (border cells must be zero). Adds to dw, db; writes the input gradient for active inputs.
    static void backward(const float* w, float* dw, float* db, int in, int out, const float* x, const float* g, float* gin) {
        for (int c = 0; c < NC; c++) { const float* o = g + padded(c) * out; for (int j = 0; j < out; j++) db[j] += o[j]; }
        for (int c = 0; c < NC; c++) {
            const int q = padded(c); const float* a = x + q * in;
            const float* at[9]; for (int t = 0; t < 9; t++) at[t] = g + (q + (1 - t / 3) * S + 1 - t % 3) * out;
            for (int i = 0; i < in; i++) {
                if (a[i] == 0) { if (gin) gin[q * in + i] = 0; continue; }
                const float v = a[i]; const float* f = w + i * 9 * out; float* d = dw + i * 9 * out;
                float sum = 0;
                for (int t = 0; t < 9; t++) { const float* o = at[t]; const float* h = f + t * out; float* e = d + t * out; float s = 0; for (int j = 0; j < out; j++) { s += h[j] * o[j]; e[j] += v * o[j]; } sum += s; }
                if (gin) gin[q * in + i] = sum;
            }
        }
    }

    // One record: forward, loss, and (if train) gradient. wCe, wReg, wThr: weights of the three loss parts.
    void run(const std::vector<float>& p, const Record& r, int sym, bool train, float wCe, float wReg, float wThr) {
        const int side = sideOf(r);
        static const auto counts = [] { std::vector<uint8_t> t(4096 * 8, 0); for (int x = 0; x < 4096; x++) for (int d = 0; d < 12; d += 3) t[(size_t)(x * 8 + (x >> d & 7))]++; return t; }();
        const size_t size = (size_t)(CELLS * C);
        plane.assign((size_t)(CELLS * P0), 0);
        uint16_t raw[2][NC]; std::memcpy(raw, r.raw, sizeof raw);
        uint8_t empty[NC], status[NC]; float cost[NC];
        for (int c = 0; c < NC; c++) {
            const int d = turnCell(c, sym); float* a = &plane[(size_t)(padded(d) * P0)];
            empty[d] = r.cell[c] == 0; status[d] = r.status[c]; cost[d] = (float)r.cost[c] / 8;
            a[2] = 1; a[3] = (float)side;
            if (r.cell[c]) { a[r.cell[c] - 1] = 1; continue; }
            for (int k = 1; k < 8; k++) { a[3 + k] = counts[(size_t)(raw[0][c] * 8 + k)]; a[10 + k] = counts[(size_t)(raw[1][c] * 8 + k)]; }
        }
        act.resize(size * (size_t)(2 + 4 * B));
        auto A = [&](int i) { return act.data() + size * (size_t)i; };          // 0: x; per block b: 1+4b relu(x), 2+4b conv1, 3+4b relu, 4+4b x after the block
        auto relu = [&](const float* f, float* t) { for (size_t i = 0; i < size; i++) t[i] = f[i] > 0 ? f[i] : 0; };
        std::fill(act.begin(), act.end(), 0.f);
        forward(&p[layer[0].w], &p[layer[0].b], P0, C, plane.data(), A(0)); clean(A(0));
        int x = 0;
        for (int b = 0; b < B; b++) {
            const Shape &s1 = layer[(size_t)(1 + 2 * b)], &s2 = layer[(size_t)(2 + 2 * b)]; const int q = 1 + 4 * b;
            relu(A(x), A(q));
            forward(&p[s1.w], &p[s1.b], C, C, A(q), A(q + 1)); clean(A(q + 1));
            relu(A(q + 1), A(q + 2));
            forward(&p[s2.w], &p[s2.b], C, C, A(q + 2), A(q + 3)); clean(A(q + 3));
            const float* from = A(x); float* to = A(q + 3);
            for (size_t i = 0; i < size; i++) to[i] += from[i];
            x = q + 3;
        }
        const Shape &hd = layer[layer.size() - 2], &pl = layer.back();
        float* top = A(1 + 4 * B); relu(A(x), top);
        std::vector<float> mean((size_t)C, 0); float out[NC][M], shift[M]{};
        for (int c = 0; c < NC; c++) { const float* a = top + padded(c) * C; for (int i = 0; i < C; i++) mean[(size_t)i] += a[i] / NC; }
        for (int i = 0; i < C; i++) for (int m = 0; m < M; m++) shift[m] += mean[(size_t)i] * p[pl.w + (size_t)(i * M + m)];
        for (int c = 0; c < NC; c++) { const float* a = top + padded(c) * C; for (int m = 0; m < M; m++) { float s = p[hd.b + (size_t)m] + shift[m]; for (int i = 0; i < C; i++) s += a[i] * p[hd.w + (size_t)(i * M + m)]; out[c][m] = s; } }

        // loss
        float g[NC][M]{};
        const int map = side ? 2 : 1;
        for (int c = 0; c < NC; c++) {
            if (!status[c]) continue;
            float e = out[c][map] - cost[c];
            if (status[c] == 1) { (side ? st.eB : st.eA) += std::fabs(e); (side ? st.nB : st.nA)++; }
            else { st.open++; st.below += e < 0; if (e > 0) e = 0; }
            g[c][map] = wReg * std::clamp(e, -1.f, 1.f);
        }
        int winners = 0; for (int c = 0; c < NC; c++) winners += status[c] == 1;
        if (!side && winners) {
            float hi = -1e30f, sum = 0; for (int c = 0; c < NC; c++) if (empty[c]) hi = std::max(hi, out[c][0]);
            for (int c = 0; c < NC; c++) if (empty[c]) sum += std::exp(out[c][0] - hi);
            float best = -1e30f;
            for (int c = 0; c < NC; c++) if (empty[c]) {
                const float q = std::exp(out[c][0] - hi) / sum, t = status[c] == 1 ? 1.f / (float)winners : 0;
                g[c][0] = wCe * (q - t);
                if (t > 0) { st.ce -= t * std::log(std::max(q, 1e-30f)); best = std::max(best, out[c][0]); }
            }
            int rank = 0; for (int c = 0; c < NC; c++) rank += empty[c] && out[c][0] > best;
            st.n++; st.top1 += rank < 1; st.top3 += rank < 3; st.top5 += rank < 5;
        }
        if (const float weight = labelWeight(r); weight > 0) {
            float hi = -1e30f, sum = 0; for (int c = 0; c < NC; c++) if (empty[c]) hi = std::max(hi, out[c][3]);
            for (int c = 0; c < NC; c++) if (empty[c]) sum += std::exp(out[c][3] - hi);
            const float logit = hi + std::log(std::max(sum, 1e-30f)), q = 1 / (1 + std::exp(-logit)); const bool won = r.result & 2;
            for (int c = 0; c < NC; c++) if (empty[c]) g[c][3] = wThr * weight * (q - (float)won) * std::exp(out[c][3] - hi) / sum;
            st.bce += weight * (won ? std::log1p(std::exp(-logit)) : std::log1p(std::exp(logit))); st.nT += weight;
            (won ? st.won : st.lost) += weight; if (q < 0.05f) (won ? st.wonLow : st.lostLow) += weight;
        }
        if (!train) return;

        // way back
        gx.assign(size, 0); gy.resize(size); gz.resize(size);
        float total[M]{};
        for (int c = 0; c < NC; c++) for (int m = 0; m < M; m++) { grad[hd.b + (size_t)m] += g[c][m]; total[m] += g[c][m]; }
        for (int i = 0; i < C; i++) for (int m = 0; m < M; m++) grad[pl.w + (size_t)(i * M + m)] += mean[(size_t)i] * total[m];
        for (int c = 0; c < NC; c++) {
            const float* a = top + padded(c) * C; float* o = &gx[(size_t)(padded(c) * C)];
            for (int i = 0; i < C; i++) {
                if (a[i] == 0) continue;
                float s = 0;
                for (int m = 0; m < M; m++) { s += p[hd.w + (size_t)(i * M + m)] * g[c][m] + p[pl.w + (size_t)(i * M + m)] * total[m] / NC; grad[hd.w + (size_t)(i * M + m)] += a[i] * g[c][m]; }
                o[i] = s;
            }
        }
        for (int b = B; b-- > 0; ) {
            const Shape &s1 = layer[(size_t)(1 + 2 * b)], &s2 = layer[(size_t)(2 + 2 * b)]; const int q = 1 + 4 * b;
            std::fill(gy.begin(), gy.end(), 0.f); std::fill(gz.begin(), gz.end(), 0.f);
            backward(&p[s2.w], &grad[s2.w], &grad[s2.b], C, C, A(q + 2), gx.data(), gz.data());
            backward(&p[s1.w], &grad[s1.w], &grad[s1.b], C, C, A(q), gz.data(), gy.data());
            for (size_t i = 0; i < size; i++) gx[i] += gy[i];
        }
        backward(&p[layer[0].w], &grad[layer[0].w], &grad[layer[0].b], P0, C, plane.data(), gx.data(), nullptr);
    }
    static void clean(float* y) {                            // border cells received contributions that belong to no cell
        for (int r = 0; r < S; r++) for (int c = 0; c < S; c++) if (!r || !c || r == S - 1 || c == S - 1) std::memset(y + (r * S + c) * C, 0, (size_t)C * 4);
    }
};

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: train_guide <out.net> [--channels 32] [--blocks 5] [--epochs 6] [--seconds S] [--threads T] [--batch 256] [--lr 0.002] [--init old.net] data.bin ...\n"); return 2; }
    std::string outFile = argv[1], init; std::vector<std::string> files;
    double epochs = 6, limit = 1e18, lr0 = 2e-3; int threads = (int)std::max(1u, std::thread::hardware_concurrency()), batch = 256;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i]; auto v = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string("0"); };
        if (a == "--channels") C = std::stoi(v()); else if (a == "--blocks") B = std::stoi(v()); else if (a == "--epochs") epochs = std::stod(v());
        else if (a == "--seconds") limit = std::stod(v()); else if (a == "--threads") threads = std::stoi(v()); else if (a == "--batch") batch = std::stoi(v());
        else if (a == "--lr") lr0 = std::stod(v()); else if (a == "--init") init = v(); else files.push_back(a);
    }
    std::vector<Record> data;
    for (auto& f : files) {
        std::ifstream in(f, std::ios::binary | std::ios::ate); const size_t n = in ? (size_t)in.tellg() / sizeof(Record) : 0, at = data.size();
        if (!n) { std::printf("no records in %s\n", f.c_str()); return 1; }
        data.resize(at + n); in.seekg(0); in.read((char*)&data[at], (std::streamsize)(n * sizeof(Record)));
    }
    // hold out whole blocks of records: neighbours in a file come from the same search
    std::mt19937_64 rng(1);
    std::vector<uint32_t> train, test;
    { const size_t blocks = data.size() / 2000 + 1; std::vector<char> held(blocks, 0); for (size_t i = 0; i < std::max<size_t>(1, blocks / 20); i++) held[rng() % blocks] = 1; for (size_t i = 0; i < data.size(); i++) (held[i / 2000] ? test : train).push_back((uint32_t)i); }
    std::vector<float> p;
    if (!init.empty()) { if (!load(init, p)) { std::printf("cannot read %s\n", init.c_str()); return 1; } }
    else {
        layout(); p.assign(count, 0); std::normal_distribution<float> normal;
        for (size_t k = 0; k + 2 < layer.size(); k++) { auto& s = layer[k]; const float sd = std::sqrt(2.f / (float)(9 * s.in)) * (k == 0 ? 0.5f : k % 2 ? 1.f : 0.1f); for (size_t i = s.w; i < s.b; i++) p[i] = sd * normal(rng); }
        const float b[M] = {0, 14, 10, -std::log((float)NC)}; for (int m = 0; m < M; m++) p[layer[layer.size() - 2].b + (size_t)m] = b[m];
    }
    std::printf("%zu records, %zu held out, %zu parameters, %d threads\n", train.size(), test.size(), count, threads); std::fflush(stdout);

    std::vector<Worker> w((size_t)threads);
    for (auto& x : w) x.grad.assign(count, 0);
    auto parallel = [&](auto&& f) { std::vector<std::thread> t; for (int i = 0; i < threads; i++) t.emplace_back([&, i] { f(i); }); for (auto& x : t) x.join(); };
    auto report = [&](const char* name) {
        for (auto& x : w) x.st = {};
        parallel([&](int k) { for (size_t i = (size_t)k; i < test.size(); i += (size_t)threads) w[(size_t)k].run(p, data[test[i]], 0, false, 0, 0, 0); });
        Stats s; for (auto& x : w) s.add(x.st);
        auto per = [](double a, double b) { return a / std::max(1., b); };
        std::printf("%s winner top-1 %.3f top-3 %.3f top-5 %.3f loss %.3f | log2 work error: attacker %.2f, reply %.2f, open below %.2f | threats loss %.3f, under 5%%: %.3f of the wins, %.3f of the rest\n", name,
            per(s.top1, s.n), per(s.top3, s.n), per(s.top5, s.n), per(s.ce, s.n), per(s.eA, s.nA), per(s.eB, s.nB), per(s.below, s.open), per(s.bce, s.nT), per(s.wonLow, s.won), per(s.lostLow, s.lost)); std::fflush(stdout);
    };
    std::vector<float> m1(count, 0), m2(count, 0), g(count);
    auto t0 = std::chrono::steady_clock::now(); auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const long total = (long)(epochs * (double)train.size() / batch), perEpoch = (long)(train.size() / (size_t)batch);
    double shown = 0; long t = 0;
    for (; t < total && seconds() < limit; ) {
        if (t % perEpoch == 0) std::shuffle(train.begin(), train.end(), rng);
        const uint32_t* id = &train[(size_t)(t % perEpoch * batch)];
        const int sym = (int)(rng() % 8); t++;
        long nCe = 0, nReg = 0; float nThr = 0;
        for (int i = 0; i < batch; i++) { const Record& r = data[id[i]]; int won = 0, seen = 0; for (uint8_t s : r.status) { won += s == 1; seen += s != 0; } nCe += !sideOf(r) && won; nReg += seen; nThr += labelWeight(r); }
        const float wCe = 1.f / (float)std::max(1L, nCe), wReg = 1.f / (float)std::max(1L, nReg), wThr = 1.f / std::max(1.f, nThr);
        std::atomic<int> next{0};
        parallel([&](int k) { auto& x = w[(size_t)k]; std::fill(x.grad.begin(), x.grad.end(), 0.f); for (int i; (i = next.fetch_add(8)) < batch; ) for (int j = i; j < std::min(i + 8, batch); j++) x.run(p, data[id[j]], (sym + j) & 7, true, wCe, wReg, wThr); });
        double norm = 0;
        for (size_t i = 0; i < count; i++) { float s = 0; for (auto& x : w) s += x.grad[i]; g[i] = s; norm += (double)s * s; }
        const float clip = (float)std::min(1.0, 1 / (std::sqrt(norm) + 1e-9));
        const double done = std::min(1.0, std::max((double)t / (double)total, seconds() / limit));
        const double lr = lr0 * std::min(1.0, (double)t / 200) * (0.02 + 0.98 * 0.5 * (1 + std::cos(3.14159265 * done)));
        const double c1 = 1 - std::pow(0.9, (double)t), c2 = 1 - std::pow(0.999, (double)t);
        for (size_t i = 0; i < count; i++) { const float v = g[i] * clip; m1[i] = 0.9f * m1[i] + 0.1f * v; m2[i] = 0.999f * m2[i] + 0.001f * v * v; p[i] -= (float)(lr * m1[i] / c1 / (std::sqrt(m2[i] / c2) + 1e-8)); }
        if (seconds() - shown > 60) { shown = seconds(); char b[64]; std::snprintf(b, sizeof b, "step %ld/%ld %.0fs", t, total, shown); report(b); save(outFile, p); }
    }
    save(outFile, p);
    char b[64]; std::snprintf(b, sizeof b, "final (%ld steps, %.0fs)", t, seconds()); report(b);
    return 0;
}
