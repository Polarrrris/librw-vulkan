// BC1, BC2 and BC3 blocks as ASTC 4x4, for GPUs that sample ASTC but not BC (Mali).
//
// A BC colour ramp is two endpoints and a 2-bit index a texel, which ASTC holds as it is: 8-bit
// endpoints and weights 0, 21, 43, 64 of 64. So an opaque block converts exactly, but for
// rounding, and with no search. Alpha takes a second plane of weights, and coarser endpoints.
#include "vkmaterial.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {
struct Rgba { int c[4]; };

struct Bits {
    uint64_t w[2] = {};
    void put(unsigned at, unsigned count, uint32_t v)
    {
        const uint64_t bits = uint64_t(v) & ((uint64_t(1) << count) - 1);
        w[at / 64] |= bits << (at % 64);
        if (at % 64 + count > 64) w[1] |= bits >> (64 - at % 64);
    }
};

// Five trits in eight bits, as the ASTC specification decodes them.
struct Tables {
    uint8_t trits[243];
    uint8_t code48[256], value48[256]; // The nearest of the 48 endpoint levels, and what it decodes to.
    Tables()
    {
        // From the top, so that trailing zero trits leave the high bits clear.
        for (int t = 255; t >= 0; --t) {
            unsigned c, d[5];
            if (((t >> 2) & 7) == 7) {
                c = ((t >> 5) & 7) << 2 | (t & 3);
                d[4] = d[3] = 2;
            } else {
                c = t & 31;
                if (((t >> 5) & 3) == 3) d[4] = 2, d[3] = (t >> 7) & 1;
                else d[4] = (t >> 7) & 1, d[3] = (t >> 5) & 3;
            }
            if ((c & 3) == 3) {
                d[2] = 2;
                d[1] = (c >> 4) & 1;
                d[0] = ((c >> 3) & 1) << 1 | ((c >> 2) & 1 & ~((c >> 3) & 1));
            } else if (((c >> 2) & 3) == 3) {
                d[2] = d[1] = 2;
                d[0] = c & 3;
            } else {
                d[2] = (c >> 4) & 1;
                d[1] = (c >> 2) & 3;
                d[0] = ((c >> 1) & 1) << 1 | (c & 1 & ~((c >> 1) & 1));
            }
            trits[d[0] + 3 * d[1] + 9 * d[2] + 27 * d[3] + 81 * d[4]] = uint8_t(t);
        }
        int best[256];
        std::fill(best, best + 256, 256);
        for (unsigned code = 0; code < 48; ++code) { // The trit above the four bits.
            const unsigned a = code & 1 ? 0x1ff : 0, dcb = (code >> 1) & 7;
            const unsigned t = ((code >> 4) * 22 + (dcb << 6 | dcb)) ^ a;
            const int v = int((a & 0x80) | (t >> 2));
            for (int i = 0; i < 256; ++i)
                if (std::abs(i - v) < best[i]) best[i] = std::abs(i - v), code48[i] = uint8_t(code), value48[i] = uint8_t(v);
        }
    }
};
const Tables tables;

unsigned pack(const uint8_t *d) { return tables.trits[d[0] + 3 * d[1] + 9 * d[2] + 27 * d[3] + 81 * d[4]]; }

// Eight endpoint values of 48 levels: 45 bits.
void put48(Bits &b, unsigned at, const int v[8])
{
    static const unsigned tritBits[5] = {2, 2, 1, 2, 1};
    for (unsigned i = 0; i < 8; i += 5) {
        uint8_t code[5] = {}, d[5] = {};
        for (unsigned j = 0; j < 5 && i + j < 8; ++j) code[j] = tables.code48[v[i + j]], d[j] = code[j] >> 4;
        for (unsigned j = 0, t = pack(d); j < 5 && i + j < 8; ++j) {
            b.put(at, 4, code[j] & 15);
            b.put(at += 4, tritBits[j], t);
            at += tritBits[j];
            t >>= tritBits[j];
        }
    }
}

// Weights go from the block's last bit down, each with its low bit first from there.
void putWeights(Bits &b, const uint8_t *w, unsigned count, unsigned bits)
{
    static const uint8_t reversed[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
    for (unsigned i = 0; i < count; ++i) b.put(128 - (i + 1) * bits, bits, reversed[w[i] & 15] >> (4 - bits));
}

unsigned word(const uint8_t *s) { return s[0] | unsigned(s[1]) << 8; }
Rgba rgb565(unsigned c)
{
    return {{int((c >> 11) << 3 | c >> 13), int(((c >> 5) & 63) << 2 | ((c >> 9) & 3)), int((c & 31) << 3 | (c & 31) >> 2), 255}};
}
int sum(const Rgba &c) { return c.c[0] + c.c[1] + c.c[2]; }

enum { RAMP4 = 0x42, RAMP8 = 0x53, RAMP16 = 0x242, TWO_PLANES4 = 0x442, TWO_PLANES3 = 0x451 };
enum { MODE_LA = 4, MODE_RGB = 8, MODE_RGBA = 12 };

// Pairs of endpoint values. ASTC reads the pair with the smaller RGB sum first.
void header(Bits &b, unsigned blockMode, unsigned colorMode)
{
    b.put(0, 11, blockMode);
    b.put(13, 4, colorMode);
}

int distance(const Rgba &a, const int *c)
{
    int d = 0;
    for (int i = 0; i < 3; ++i) d += (a.c[i] - c[i]) * (a.c[i] - c[i]);
    return d;
}

// An opaque BC1 block whose fourth index is black: the line that fits its colors best.
void blackBlock(Bits &b, const Rgba &p, const Rgba &q, const uint8_t *index)
{
    const Rgba color[4] = {p, q, {{(p.c[0] + q.c[0]) / 2, (p.c[1] + q.c[1]) / 2, (p.c[2] + q.c[2]) / 2, 255}}, {{0, 0, 0, 255}}};
    static const int level[8] = {0, 9, 18, 27, 37, 46, 55, 64};
    unsigned used[4] = {};
    for (int i = 0; i < 16; ++i) ++used[index[i]];
    long bestError = -1;
    uint8_t bestLevel[4] = {};
    int bestLow = 0, bestHigh = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            if (i == j || sum(color[i]) > sum(color[j])) continue;
            long error = 0;
            uint8_t chosen[4] = {};
            for (int k = 0; k < 4; ++k) {
                if (!used[k]) continue;
                int best = -1;
                for (int l = 0; l < 8; ++l) {
                    int c[3];
                    for (int n = 0; n < 3; ++n) c[n] = (color[i].c[n] * (64 - level[l]) + color[j].c[n] * level[l] + 32) >> 6;
                    const int d = distance(color[k], c);
                    if (best < 0 || d < best) best = d, chosen[k] = uint8_t(l);
                }
                error += long(best) * used[k];
            }
            if (bestError >= 0 && error >= bestError) continue;
            bestError = error;
            bestLow = i;
            bestHigh = j;
            std::memcpy(bestLevel, chosen, 4);
        }
    header(b, RAMP8, MODE_RGB);
    for (int i = 0; i < 3; ++i) b.put(17 + 16 * i, 8, color[bestLow].c[i]), b.put(25 + 16 * i, 8, color[bestHigh].c[i]);
    uint8_t w[16];
    for (int i = 0; i < 16; ++i) w[i] = bestLevel[index[i]];
    putWeights(b, w, 16, 3);
}

void colorBlock(Bits &b, const uint8_t *s, bool cutout)
{
    const unsigned c0 = word(s), c1 = word(s + 2);
    Rgba p = rgb565(c0), q = rgb565(c1);
    uint8_t index[16];
    bool last = false;
    for (int i = 0; i < 16; ++i) last |= (index[i] = (s[4 + i / 4] >> (2 * (i % 4))) & 3) == 3;
    const bool three = c0 <= c1;
    if (three && last && !cutout) return blackBlock(b, p, q, index);
    if (three) // The endpoints are kept in 7 bits here.
        for (Rgba *c : {&p, &q})
            for (int i = 0; i < 3; ++i) c->c[i] = (c->c[i] & 254) | c->c[i] >> 7;
    const bool swap = sum(p) > sum(q); // In the levels that ASTC compares.
    if (swap) std::swap(p, q);
    if (three) {
        // Index 3 is clear, in its neighbours' color: a black one would darken the filtered edge.
        uint8_t d[35] = {};
        for (int i = 0; i < 16; ++i) {
            static const uint8_t ramp[4] = {0, 2, 1, 1};
            d[2 * i] = uint8_t(swap ? 2 - ramp[index[i]] : ramp[index[i]]);
            d[2 * i + 1] = index[i] == 3 ? 0 : 2;
        }
        header(b, TWO_PLANES3, MODE_RGBA);
        for (int i = 0; i < 4; ++i) b.put(17 + 14 * i, 7, i == 3 ? 0 : p.c[i] >> 1), b.put(24 + 14 * i, 7, i == 3 ? 127 : q.c[i] >> 1);
        b.put(128 - 52 - 2, 2, 3); // The second plane is alpha's.
        for (int i = 0; i < 7; ++i) {
            const unsigned t = pack(d + 5 * i);
            for (int j = 0; j < (i == 6 ? 4 : 8); ++j) b.put(127 - (8 * i + j), 1, t >> j);
        }
        return;
    }
    header(b, RAMP4, MODE_RGB);
    for (int i = 0; i < 3; ++i) b.put(17 + 16 * i, 8, p.c[i]), b.put(25 + 16 * i, 8, q.c[i]);
    uint8_t w[16];
    static const uint8_t ramp[4] = {0, 3, 1, 2};
    for (int i = 0; i < 16; ++i) w[i] = uint8_t(swap ? 3 - ramp[index[i]] : ramp[index[i]]);
    putWeights(b, w, 16, 2);
}

void alphaBlock(Bits &b, const uint8_t *s, bool bc3)
{
    int alpha[16], low = 255, high = 0;
    if (bc3) {
        int table[8] = {s[0], s[1], 0, 0, 0, 0, 0, 255};
        const int d = s[0] > s[1] ? 7 : 5;
        for (int i = 1; i < d; ++i) table[1 + i] = ((d - i) * s[0] + i * s[1]) / d;
        uint64_t bits = 0;
        for (int i = 0; i < 6; ++i) bits |= uint64_t(s[2 + i]) << (8 * i);
        for (int i = 0; i < 16; ++i) alpha[i] = table[(bits >> (3 * i)) & 7];
    } else {
        for (int i = 0; i < 16; ++i) alpha[i] = ((s[i / 2] >> (4 * (i % 2))) & 15) * 17;
    }
    for (int a : alpha) low = std::min(low, a), high = std::max(high, a);

    s += 8;
    Rgba p = rgb565(word(s)), q = rgb565(word(s + 2));
    static const uint8_t ramp[4] = {0, 3, 1, 2};
    uint8_t color[16];
    bool flat = true;
    for (int i = 0; i < 16; ++i) flat &= (color[i] = ramp[(s[4 + i / 4] >> (2 * (i % 4))) & 3]) == color[0];
    if (flat && low != high) {
        for (int i = 0; i < 3; ++i) p.c[i] = q.c[i] = ((3 - color[0]) * p.c[i] + color[0] * q.c[i]) / 3;
        std::memset(color, 0, sizeof(color));
    }
    const bool one = !std::memcmp(p.c, q.c, 3 * sizeof(int));

    if (low == high) { // One plane, exact.
        const bool swap = sum(p) > sum(q);
        if (swap) std::swap(p, q);
        header(b, RAMP4, MODE_RGBA);
        for (int i = 0; i < 4; ++i) b.put(17 + 16 * i, 8, i == 3 ? low : p.c[i]), b.put(25 + 16 * i, 8, i == 3 ? low : q.c[i]);
        for (uint8_t &c : color) c = uint8_t(swap ? 3 - c : c);
        return putWeights(b, color, 16, 2);
    }
    const int range = high - low;
    if (one) { // The one plane is alpha's: 16 levels. Greys keep 8-bit endpoints too.
        const bool grey = std::max({p.c[0], p.c[1], p.c[2]}) - std::min({p.c[0], p.c[1], p.c[2]}) <= 5;
        uint8_t w[16];
        if (grey) {
            const int l = sum(p) / 3;
            header(b, RAMP16, MODE_LA);
            b.put(17, 8, l), b.put(25, 8, l), b.put(33, 8, low), b.put(41, 8, high);
        } else {
            header(b, RAMP16, MODE_RGBA);
            const int v[8] = {p.c[0], p.c[0], p.c[1], p.c[1], p.c[2], p.c[2], low, high};
            put48(b, 17, v);
        }
        for (int i = 0; i < 16; ++i) w[i] = uint8_t(((alpha[i] - low) * 15 + range / 2) / range);
        return putWeights(b, w, 16, 4);
    }
    const auto level = [](int v) { return int(tables.value48[v]); };
    const auto rounded = [&](const Rgba &c) { return level(c.c[0]) + level(c.c[1]) + level(c.c[2]); };
    const bool swap = rounded(p) > rounded(q);
    if (swap) std::swap(p, q);
    uint8_t w[32];
    for (int i = 0; i < 16; ++i) {
        w[2 * i] = uint8_t(swap ? 3 - color[i] : color[i]);
        w[2 * i + 1] = uint8_t(((alpha[i] - low) * 3 + range / 2) / range);
    }
    header(b, TWO_PLANES4, MODE_RGBA);
    const int v[8] = {p.c[0], q.c[0], p.c[1], q.c[1], p.c[2], q.c[2], low, high};
    put48(b, 17, v);
    b.put(128 - 64 - 2, 2, 3);
    putWeights(b, w, 32, 2);
}
}

bool rwvkAstc(uint32_t f, uint32_t w, uint32_t h, const void *src, size_t bytes, void *out, size_t capacity)
{
    if (f < 7 || f > 10 || !w || !h || !src || !out) return false;
    const size_t blocks = size_t((w + 3ull) / 4) * ((h + 3ull) / 4), size = f < 9 ? 8 : 16;
    if (bytes != blocks * size || capacity < blocks * 16) return false;
    const auto *s = static_cast<const uint8_t *>(src);
    auto *d = static_cast<uint8_t *>(out);
    for (size_t i = 0; i < blocks; ++i, s += size, d += 16) {
        Bits b;
        if (f < 9) colorBlock(b, s, f == 8);
        else alphaBlock(b, s, f == 10);
        std::memcpy(d, b.w, 16); // The targets are little-endian.
    }
    return true;
}
