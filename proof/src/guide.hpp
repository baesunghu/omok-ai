// The guide: a small convolutional network that predicts how much work it costs to prove a win after each move.
// Like the tables in net.hpp it only decides what to look at first; a wrong guess wastes time but cannot make a
// proof wrong. Trained by train_guide.cpp on the prover's own searches.
//
// Input: 18 planes per cell (stones, side to move, number of directions with each shape class for both sides).
// Body:  3x3 convolution, then residual blocks  x += conv(relu(conv(relu(x)))), no normalisation.
// Output: 4 maps  0 score of a quiet attacker move (higher = more likely to be the one that wins)
//                 1 log2 of the work after an attacker move,  2 log2 of the work after a defender reply
//                 3 threats: sigmoid(log(sum of exp over the empty cells)) = chance that the threat search succeeds,
//                   with the defender to move: chance that it succeeds if the defender passes
//
// Activations are about half zeros, so each non-zero input is added to its 9 output cells ("scatter"); that keeps
// all accumulators of one input cell in registers. Works for every board size.
#pragma once
#include "net.hpp"
#include <array>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace gp {

#if defined(__AVX512F__)
struct Vec { __m512 x; static constexpr int W = 16, PASS = 2;
    static Vec load(const float* p) { return {_mm512_loadu_ps(p)}; }
    static Vec all(float v) { return {_mm512_set1_ps(v)}; }
    void store(float* p) const { _mm512_storeu_ps(p, x); }
    void add(Vec a, const float* w) { x = _mm512_fmadd_ps(a.x, _mm512_loadu_ps(w), x); } };
#elif defined(__AVX2__)
struct Vec { __m256 x; static constexpr int W = 8, PASS = 1;
    static Vec load(const float* p) { return {_mm256_loadu_ps(p)}; }
    static Vec all(float v) { return {_mm256_set1_ps(v)}; }
    void store(float* p) const { _mm256_storeu_ps(p, x); }
    void add(Vec a, const float* w) { x = _mm256_fmadd_ps(a.x, _mm256_loadu_ps(w), x); } };
#else
struct Vec { float x; static constexpr int W = 1, PASS = 1;
    static Vec load(const float* p) { return {*p}; }
    static Vec all(float v) { return {v}; }
    void store(float* p) const { *p = x; }
    void add(Vec a, const float* w) { x += a.x * *w; } };
#endif

// Floats aligned to whole vectors.
struct Floats {
    std::vector<Vec> v;
    void resize(size_t n) { v.resize((n + Vec::W - 1) / Vec::W); }
    float* data() { return (float*)v.data(); }
    const float* data() const { return (const float*)v.data(); }
};

struct Guide {
    static constexpr int PLANES = 18, MAPS = 4, S = N + 2;       // S: board with a border of one cell
    struct Conv {
        int in = 0, out = 0;
        Floats w; std::vector<float> bias;           // w: [pass][in][tap][PASS * W]
        void set(const std::vector<float>& k, const std::vector<float>& b, int i, int o) {   // k: [3][3][in][out]
            in = i; out = o; bias = b; w.resize((size_t)(9 * i * o));
            const int P = Vec::PASS * Vec::W;
            for (int q = 0; q < o / P; q++) for (int c = 0; c < i; c++) for (int t = 0; t < 9; t++) for (int j = 0; j < P; j++)
                w.data()[(size_t)(((q * i + c) * 9 + t) * P + j)] = k[(size_t)((t * i + c) * o + q * P + j)];
        }
        // x: [S*S][in], y: [S*S][out]; border cells of x are never read, those of y receive garbage.
        void run(const float* x, float* y) const {
            constexpr int G = Vec::PASS, P = G * Vec::W;
            for (int r = 1; r <= N; r++) for (int c = 1; c <= N; c++) std::memcpy(y + (r * S + c) * out, bias.data(), (size_t)out * 4);
            int nz[256];
            for (int r = 1; r <= N; r++) for (int c = 1; c <= N; c++) {
                const float* a = x + (r * S + c) * in;
                int n = 0;
                for (int i = 0; i < in; i++) { nz[n] = i; n += a[i] != 0; }
                if (!n) continue;
                for (int q = 0; q < out / P; q++) {
                    // the output cell at (r - dr, c - dc) sees this input through tap (dr, dc)
                    Vec v[9][G];
                    float* at[9];
                    for (int t = 0; t < 9; t++) { at[t] = y + ((r + 1 - t / 3) * S + c + 1 - t % 3) * out + q * P; for (int g = 0; g < G; g++) v[t][g] = Vec::load(at[t] + g * Vec::W); }
                    const float* base = w.data() + (size_t)q * in * 9 * P;
                    for (int k = 0; k < n; k++) {
                        Vec s = Vec::all(a[nz[k]]);
                        const float* f = base + nz[k] * 9 * P;
                        for (int t = 0; t < 9; t++) for (int g = 0; g < G; g++) v[t][g].add(s, f + t * P + g * Vec::W);
                    }
                    for (int t = 0; t < 9; t++) for (int g = 0; g < G; g++) v[t][g].store(at[t] + g * Vec::W);
                }
            }
        }
    };
    int C = 0;
    std::vector<Conv> conv;                          // input, then two per block
    std::vector<float> head, headBias, pool;         // [C][MAPS], [MAPS], [C][MAPS]
    bool ready() const { return C > 0; }

    bool load(const std::string& file) {
        std::ifstream f(file, std::ios::binary);
        int32_t h[4]{};
        f.read((char*)h, 16);
        if (!f || h[0] != 0x32444947 || h[1] != PLANES || h[2] % 32) return false;   // "GID2"
        auto get = [&](size_t n) { std::vector<float> v(n); f.read((char*)v.data(), (std::streamsize)(4 * n)); return v; };
        const int c = h[2];
        conv.assign(1 + 2 * (size_t)h[3], {});
        for (size_t i = 0; i < conv.size(); i++) { int in = i ? c : PLANES; auto k = get((size_t)(9 * in * c)); auto b = get((size_t)c); conv[i].set(k, b, in, c); }
        head = get((size_t)(c * MAPS)); headBias = get(MAPS); pool = get((size_t)(c * MAPS));
        if (!f) return false;
        C = c;
        return true;
    }

    struct Out { float map[MAPS][NC]; float threats; };
    // ev must be set for p.
    void run(const Pos& p, const Eval& ev, bool defToMove, Out& out) const {
        static const auto counts = [] { std::vector<std::array<uint8_t, 8>> t(4096); for (int x = 0; x < 4096; x++) { t[(size_t)x].fill(0); for (int d = 0; d < 12; d += 3) t[(size_t)x][x >> d & 7]++; } return t; }();
        thread_local std::vector<float> in;
        thread_local Floats bx, by, bz;
        const size_t cells = (size_t)(S * S), size = cells * (size_t)C;
        in.assign(cells * PLANES, 0); bx.resize(size); by.resize(size); bz.resize(size);
        float *x = bx.data(), *y = by.data(), *z = bz.data();
        for (int c = 0; c < NC; c++) {
            float* a = &in[(size_t)(((c / N + 1) * S + c % N + 1) * PLANES)];
            int who = p.at(c);
            a[2] = 1; a[3] = defToMove;
            if (who >= 0) { a[who] = 1; continue; }
            for (int k = 1; k < 8; k++) { a[3 + k] = (float)counts[ev.raw[0][c]][(size_t)k]; a[10 + k] = (float)counts[ev.raw[1][c]][(size_t)k]; }
        }
        auto relu = [&](const float* from, float* to) { for (size_t i = 0; i < size; i++) to[i] = from[i] > 0 ? from[i] : 0; };
        conv[0].run(in.data(), x);
        for (size_t b = 1; b < conv.size(); b += 2) {
            relu(x, y);
            conv[b].run(y, z);
            relu(z, y);
            conv[b + 1].run(y, z);
            for (size_t i = 0; i < size; i++) x[i] += z[i];
        }
        std::vector<float> mean((size_t)C, 0);
        for (int m = 0; m < MAPS; m++) for (int c = 0; c < NC; c++) out.map[m][c] = headBias[(size_t)m];
        for (int c = 0; c < NC; c++) {
            const float* a = &x[(size_t)(((c / N + 1) * S + c % N + 1) * C)];
            for (int i = 0; i < C; i++) if (a[i] > 0) { mean[(size_t)i] += a[i]; for (int m = 0; m < MAPS; m++) out.map[m][c] += a[i] * head[(size_t)(i * MAPS + m)]; }
        }
        for (int m = 0; m < MAPS; m++) { float s = 0; for (int i = 0; i < C; i++) s += mean[(size_t)i] / NC * pool[(size_t)(i * MAPS + m)]; for (int c = 0; c < NC; c++) out.map[m][c] += s; }
        float top = -1e30f, sum = 0;
        for (int c = 0; c < NC; c++) if (p.empty(c)) top = std::max(top, out.map[3][c]);
        for (int c = 0; c < NC; c++) if (p.empty(c)) sum += std::exp(out.map[3][c] - top);
        out.threats = 1 / (1 + std::exp(-top) / std::max(sum, 1e-30f));
    }
};

}  // namespace gp
