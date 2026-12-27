#pragma once
//
// common/ngram-adapt.h: prompt lookup that drafts only what is worth a wider pass
//
// Contexts of 1..N_MAX tokens map to the token that followed them last, in the current conversation and (optionally)
// in what the model wrote for earlier requests. Every generated token also scores the guess the tables would have
// made for it, by context length and by how consistent that context has been, so the chance that a guess is right is
// measured on the running model. A draft is as long as its expected tokens pay for the wider pass.
//

#include "llama.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

struct common_ngram_adapt {
    static constexpr int N_MAX     = 6;
    static constexpr int N_BUCKETS = 2*N_MAX*4*4;
    static constexpr int DRAFT_MAX = 3;

    // time of a pass with 0..3 guessed tokens next to a plain one: LFM3-1.7B and Ministral-3-3B Q4_K_M on a Radeon 840M
    static constexpr float COST[DRAFT_MAX + 1] = { 1.0f, 1.12f, 1.40f, 1.72f };
    // tokens that the time of a plain pass is worth
    static constexpr float RATE = 1.15f;

    struct entry {
        uint64_t    key  = 0;
        llama_token next = -1;
        uint16_t    hits = 0; // how often in a row it was this token
        uint16_t    seen = 0;
    };

    struct table {
        std::vector<entry> slots;

        explicit table(size_t n_slots) : slots(n_slots) {} // a power of two

        void clear() { std::fill(slots.begin(), slots.end(), entry()); }

        const entry * find(uint64_t key) const {
            const entry & e = slots[key & (slots.size() - 1)];
            return e.key == key ? &e : nullptr;
        }

        // the newest context takes the slot
        void add(uint64_t key, llama_token next) {
            entry & e = slots[key & (slots.size() - 1)];
            if (e.key != key) {
                e = { key, next, 1, 1 };
                return;
            }
            e.hits = e.next == next ? std::min(e.hits + 1, 60000) : 1;
            e.next = next;
            e.seen = std::min(e.seen + 1, 60000);
        }
    };

    struct sequence {
        table ctx { 1u << 18 };
        std::vector<llama_token> hist;
        size_t n_prompt = 0;
    };

    struct guess {
        llama_token token  = -1;
        int         bucket = -1;
    };

    const bool use_past;

    std::vector<sequence> seqs;
    table past;

    std::array<float, N_BUCKETS> n_hit;
    std::array<float, N_BUCKETS> n_all;

    common_ngram_adapt(uint32_t n_seq, bool use_past) : use_past(use_past), seqs(n_seq), past(use_past ? 1u << 20 : 1) {
        // start from a cautious guess that a few dozen tokens overrule
        for (int b = 0; b < N_BUCKETS; ++b) {
            const int n = b/16 % N_MAX, ratio = b % 4;
            n_all[b] = 4.0f;
            n_hit[b] = 4.0f*(0.10f + 0.06f*n + 0.08f*ratio);
        }
    }

    // keys[n - 1] is the hash of the last n tokens of [toks, toks + len)
    static int hash(const llama_token * toks, size_t len, uint64_t * keys) {
        const int n_max = (int) std::min<size_t>(len, N_MAX);
        uint64_t h = 0;
        for (int n = 1; n <= n_max; ++n) {
            h = (h ^ (uint64_t) (uint32_t) toks[len - n])*0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
            keys[n - 1] = (h ^ (uint64_t) n) | (1ull << 63);
        }
        return n_max;
    }

    static int bucket_of(bool from_past, int n, const entry & e) {
        const int seen  = std::min<int>(e.seen, 4) - 1;
        const int ratio = std::min<int>(3, 4*e.hits/e.seen);
        return ((from_past ? N_MAX : 0) + n - 1)*16 + seen*4 + ratio;
    }

    // the longest known context decides; the conversation wins unless its context is short and the past one is longer
    guess predict(const sequence & s, const llama_token * toks, size_t len) const {
        uint64_t keys[N_MAX];
        const int n_max = hash(toks, len, keys);

        const entry * ec = nullptr; int nc = n_max;
        for (; nc > 0 && !(ec = s.ctx.find(keys[nc - 1])); --nc) {}

        if (use_past && nc <= 2) {
            const entry * ep = nullptr; int np = n_max;
            for (; np > nc && !(ep = past.find(keys[np - 1])); --np) {}
            if (ep && (ep->seen >= 2 || !ec)) {
                return { ep->next, bucket_of(true, np, *ep) };
            }
        }
        if (ec) {
            return { ec->next, bucket_of(false, nc, *ec) };
        }
        return {};
    }

    void push(sequence & s, llama_token tok, bool generated) {
        const size_t len = s.hist.size();
        if (generated) {
            const guess g = predict(s, s.hist.data(), len);
            if (g.bucket >= 0) {
                if (n_all[g.bucket] > 1000.0f) { // follow the current work
                    n_all[g.bucket] *= 0.5f;
                    n_hit[g.bucket] *= 0.5f;
                }
                n_all[g.bucket] += 1.0f;
                n_hit[g.bucket] += g.token == tok;
            }
        }
        uint64_t keys[N_MAX];
        const int n_max = hash(s.hist.data(), len, keys);
        for (int n = 1; n <= n_max; ++n) {
            s.ctx.add(keys[n - 1], tok);
            if (generated && use_past) {
                past.add(keys[n - 1], tok);
            }
        }
        s.hist.push_back(tok);
    }

    void begin(llama_seq_id seq_id, const std::vector<llama_token> & prompt) {
        sequence & s = seqs[seq_id];
        // the next turn of a conversation extends the indexed tokens, anything else starts over
        if (s.hist.size() > prompt.size() || !std::equal(s.hist.begin(), s.hist.end(), prompt.begin())) {
            s.hist.clear();
            s.ctx.clear();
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

        llama_token tail[N_MAX + DRAFT_MAX];
        size_t len = std::min<size_t>(s.hist.size(), N_MAX);
        std::copy(s.hist.end() - len, s.hist.end(), tail);

        float p = 1.0f, gain = 0.0f, best = 0.0f;
        int   n_best = 0;
        n_max = std::min(n_max, (int) DRAFT_MAX);
        for (int k = 1; k <= n_max; ++k) {
            const guess g = predict(s, tail, len);
            if (g.bucket < 0) {
                break;
            }
            p    *= n_hit[g.bucket]/n_all[g.bucket];
            gain += p;
            out.push_back(g.token);
            tail[len++] = g.token;
            const float value = gain - (COST[k] - COST[0])*RATE;
            if (value > best) {
                best   = value;
                n_best = k;
            }
        }
        out.resize(n_best);
    }
};
