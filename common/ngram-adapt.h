#pragma once
//
// common/ngram-adapt.h: prompt lookup that drafts only what is worth a wider pass
//
// The last 1..6, 9 and 12 tokens each map to the up to four tokens that followed them, with counts, in the current
// conversation and (optionally) in what the model wrote for earlier requests. All lengths and both sources vote, longer
// ones with more weight. Every generated token also scores the guess that would have been made for it, by the winner's
// share of the votes and by where its strongest vote came from, so the odds are measured on the running model. A draft is
// as long as its expected tokens pay for the wider pass. A pass costs about 6 us of table work.
//

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <vector>

struct common_ngram_adapt {
    using token = llama_token;
    static constexpr int N_MAX = 12;
    static constexpr int DRAFT_MAX = 3;

    // What a pass with 1..3 guessed tokens costs more than a plain one, in tokens emitted in that time: (cost ratio - 1)
    // times the 1.28 tokens a plain pass is worth. LFM3-1.7B and Ministral-3-3B Q4_K_M on a Radeon 840M have the same ratios.
    static constexpr float EXTRA[DRAFT_MAX] = { 0.15f, 0.515f, 0.92f };

    struct entry {
        uint64_t key = 0;
        token id[4] = {-1, -1, -1, -1};
        int count[4] = {};
        int total = 0;

        void add(uint64_t k, token t) {
            if (key != k || total >= 32768) {
                *this = entry{};
                key = k;
            }
            int i = 0;
            while (i < 4 && id[i] != t) {
                ++i;
            }
            // Protect the most recent continuation. Evicted observations
            // remain in total so the remaining votes don't look unanimous.
            if (i == 4) {
                i = int(std::min_element(count + 1, count + 4) - count);
                count[i] = 0;
            }
            ++total;
            ++count[i];
            id[i] = t;
            std::swap(id[0], id[i]);
            std::swap(count[0], count[i]);
        }
    };

    using table = std::vector<entry>;
    struct sequence {
        table ctx = table(1u << 17);
        std::vector<token> hist;
        size_t n_prompt = 0;
    };
    const bool use_past;
    std::vector<sequence> seqs;
    table past;
    struct odds { float hit = 0, all = 0; };
    odds stats[2][N_MAX + 1][10]{};

    common_ngram_adapt(uint32_t n, bool p) : use_past(p), seqs(n), past(p ? 1u << 19 : 0) {}

    template<class F>
    static void keys(const std::vector<token> & h, F visit) {
        uint64_t hash = 1;
        for (int n = 1; n <= N_MAX && size_t(n) <= h.size(); ++n) {
            hash = (hash ^ uint32_t(h[h.size() - n]))*0x9E3779B97F4A7C15ull;
            hash ^= hash >> 29;
            if (n <= 6 || n == 9 || n == 12) {
                visit(hash | (1ull << 63), n);
            }
        }
    }

    struct result {
        token id = -1;
        int src = 0, n = 0, bin = 0;
        float p = 0;
    };

    result predict(const sequence & s) const {
        struct candidate { token id; float score; int src, n; float peak; };
        candidate a[4*2*N_MAX];
        int m = 0;
        float sum = 0;
        keys(s.hist, [&](uint64_t k, int n) {
            for (int j = 0; j <= int(use_past); ++j) {
                const auto & tab = j ? past : s.ctx;
                const auto & e = tab[k & (tab.size() - 1)];
                if (e.key != k) {
                    continue;
                }
                const float w = (1 << std::min(n, 10))*(j ? 1.5f : 1.f);
                const float scale = w/e.total;
                sum += w;
                for (int i = 0; i < 4 && e.count[i]; ++i) {
                    const float v = scale*e.count[i];
                    int z = 0;
                    while (z < m && a[z].id != e.id[i]) {
                        ++z;
                    }
                    if (z == m) {
                        a[m++] = {e.id[i], 0, 0, 0, 0};
                    }
                    a[z].score += v;
                    if (v > a[z].peak) {
                        a[z].peak = v;
                        a[z].src = j;
                        a[z].n = n;
                    }
                }
            }
        });
        if (!m) {
            return {};
        }
        for (int i = 1; i < m; ++i) {
            if (a[i].score > a[0].score) std::swap(a[0], a[i]);
        }
        // Calibrate the winning share by the source and length of its strongest vote.
        const int b = std::min(9, int(10*a[0].score/sum));
        const int n = a[0].n;
        const odds o = stats[a[0].src][n][b];
        const float prior = (.12f + .055f*std::min(9, n))*(.35f + .07f*b);
        return {a[0].id, a[0].src, n, b, (o.hit + 8*prior)/(o.all + 8)};
    }

    void push(sequence & s, token t, bool generated) {
        if (generated) {
            const result r = predict(s);
            if (r.id >= 0) {
                auto & o = stats[r.src][r.n][r.bin];
                o.hit += r.id == t;
                ++o.all;
                if (o.all >= 65536) {
                    o.hit *= .5f;
                    o.all *= .5f;
                }
            }
        }
        keys(s.hist, [&](uint64_t k, int) {
            s.ctx[k & (s.ctx.size() - 1)].add(k, t);
            if (generated && use_past) {
                past[k & (past.size() - 1)].add(k, t);
            }
        });
        s.hist.push_back(t);
    }

    void begin(llama_seq_id seq_id, const std::vector<llama_token> & prompt) {
        sequence & s = seqs[seq_id];
        // the next turn of a conversation extends the indexed tokens, anything else starts over
        if (s.hist.size() > prompt.size() || !std::equal(s.hist.begin(), s.hist.end(), prompt.begin())) {
            s.hist.clear();
            std::fill(s.ctx.begin(), s.ctx.end(), entry{});
        }
        s.hist.reserve(prompt.size() + 4096);
        for (size_t i = s.hist.size(); i < prompt.size(); ++i) {
            push(s, prompt[i], false);
        }
        s.n_prompt = prompt.size();
    }
    void draft(llama_seq_id seq_id, const std::vector<llama_token> & prompt, llama_token last, int n_max, std::vector<llama_token> & out) {
        sequence & s = seqs[seq_id];
        const size_t n_tail = std::min<size_t>(s.hist.size(), 16);
        if (s.hist.size() > prompt.size() || !std::equal(s.hist.end() - n_tail, s.hist.end(), prompt.begin() + (s.hist.size() - n_tail))) {
            begin(seq_id, prompt); // the caller went back or replaced tokens
        }
        for (size_t i = s.hist.size(); i < prompt.size(); ++i) {
            push(s, prompt[i], i >= s.n_prompt);
        }
        push(s, last, true);

        // Hypothetical continuations never enter the tables.
        out.clear();
        const size_t committed = s.hist.size();
        float survival = 1, gain = 0, best = 0;
        int take = 0;
        for (int i = 0; i < std::min(n_max, DRAFT_MAX); ++i) {
            const result r = predict(s);
            if (r.id < 0) break;
            survival *= r.p;
            gain += survival;
            s.hist.push_back(r.id);
            out.push_back(r.id);
            const float value = gain - EXTRA[i];
            if (value > best) {
                best = value;
                take = i + 1;
            }
        }
        s.hist.resize(committed);
        out.resize(take);
    }
};
