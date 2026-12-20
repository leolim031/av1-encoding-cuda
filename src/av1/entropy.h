// AV1 symbol (range) encoder with adaptive CDFs.
//
// The arithmetic is a port of the daala entropy encoder in libaom
// (aom_dsp/entenc.c, entenc.h, prob.h), which carries this notice:
//
//   Copyright (c) 2001-2016, Alliance for Open Media. All rights reserved.
//   This source code is subject to the terms of the BSD 2 Clause License and
//   the Alliance for Open Media Patent License 1.0.
//
// CDFs are stored inverted: icdf[i] = 32768 - cdf[i], icdf[N - 1] = 0, and
// icdf[N] is the adaptation counter.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#define AV1C_EC_INLINE __forceinline
#else
#define AV1C_EC_INLINE inline __attribute__((always_inline))
#endif

namespace av1c {

class SymbolEncoder {
 public:
  SymbolEncoder() { reset(); }

  void reset() {
    buf_.clear();
    st_.low = 0;
    st_.rng = 0x8000;
    st_.cnt = -9;
  }

  // The state of the arithmetic coder. Code that writes many symbols in a
  // row takes a copy with state(), passes it to the symbol functions below
  // and hands it back with set_state(): as a local it stays in registers,
  // which the members cannot, since the bytes the coder writes may alias them.
  // Until it is handed back the other functions of the encoder must not be used.
  struct State {
    uint64_t low;
    unsigned rng;
    int cnt;
  };
  State state() const { return st_; }
  void set_state(const State& st) { st_ = st; }
  AV1C_EC_INLINE void symbol(State& st, int s, uint16_t* icdf, int n) {
    if (dry_) {
      dry_bits_ += cost_q8(icdf, s);
      return;
    }
    if (trace_) trace_symbol(s, icdf, n);
    if (probe_) probe_(probe_ctx_, s, icdf, n);
    encode_cdf(st, s, icdf, n);
    update_cdf(icdf, s, n);
  }
  AV1C_EC_INLINE void bit(State& st, int b) {
    static const uint16_t half[3] = {16384, 0, 0};
    if (dry_) {
      dry_bits_ += 256;
      return;
    }
    if (rec_) {
      record(b, half, 2, true);
      return;
    }
    if (trace_) fprintf(trace_, "B %d 128\n", b);
    encode_cdf(st, b, half, 2);
  }

  // Optional symbol trace, one line per symbol, comparable with the trace
  // printed by the patched libaom decoder (tools/libaom_trace.patch).
  void set_trace(FILE* f) { trace_ = f; }

  // Optional observer of every adaptive symbol, called before the CDF adapts.
  typedef void (*Probe)(void* ctx, int s, const uint16_t* icdf, int n);
  void set_probe(Probe fn, void* ctx) {
    probe_ = fn;
    probe_ctx_ = ctx;
  }

  // Counting mode: the symbol functions write nothing and leave the CDFs as
  // they are, and add up what the symbols would cost instead, in 1/256 bit.
  // For trying out a choice before it is coded.
  void set_dry(bool on) { dry_ = on; }
  bool dry() const { return dry_; }
  uint64_t dry_bits() const { return dry_bits_; }
  // Cost of symbol s with the given inverse CDF, in 1/256 bit.
  static unsigned cost_q8(const uint16_t* icdf, int s) {
    static const CostTable table;
    return table.v[((s > 0 ? icdf[s - 1] : 32768u) - icdf[s]) >> 4];
  }

  // Encodes symbol s of an N-symbol alphabet and adapts the CDF. Inlined:
  // n is a constant where it is called, which fixes the length of the
  // adaptation loop.
  AV1C_EC_INLINE void symbol(int s, uint16_t* icdf, int n) {
    if (dry_) {
      dry_bits_ += cost_q8(icdf, s);
      return;
    }
    if (trace_) trace_symbol(s, icdf, n);
    if (probe_) probe_(probe_ctx_, s, icdf, n);
    encode_cdf(st_, s, icdf, n);
    update_cdf(icdf, s, n);
  }

  // Encodes with a CDF that is not adapted.
  void symbol_static(int s, const uint16_t* icdf, int n) {
    if (dry_) {
      dry_bits_ += cost_q8(icdf, s);
      return;
    }
    if (trace_) trace_symbol(s, icdf, n);
    encode_cdf(st_, s, icdf, n);
  }

  // One equiprobable bit (the L(1) descriptor of the specification).
  void bit(int b) {
    static const uint16_t half[3] = {16384, 0, 0};
    if (dry_) {
      dry_bits_ += 256;
      return;
    }
    if (rec_) {
      record(b, half, 2, true);
      return;
    }
    if (trace_) fprintf(trace_, "B %d 128\n", b);
    encode_cdf(st_, b, half, 2);
  }

  void literal(int value, int bits) {
    for (int i = bits - 1; i >= 0; i--) bit((value >> i) & 1);
  }

  // Terminates the stream and returns the bytes of the tile.
  const std::vector<uint8_t>& finish() {
    uint64_t l = st_.low;
    int c = st_.cnt;
    int s = 10;
    const uint64_t m = 0x3FFF;
    uint64_t e = ((l + m) & ~m) | (m + 1);
    s += c;
    if (s > 0) {
      uint64_t n = ((uint64_t)1 << (c + 16)) - 1;
      do {
        const uint16_t val = (uint16_t)(e >> (c + 16));
        buf_.push_back((uint8_t)(val & 0xFF));
        if (val & 0x100) propagate_carry(buf_.size() - 2);
        e &= n;
        s -= 8;
        c -= 8;
        n >>= 8;
      } while (s > 0);
    }
    return buf_;
  }

  // The tile bytes; complete once finish() has been called.
  const std::vector<uint8_t>& bytes() const { return buf_; }

  // Bits written so far, rounded up (for rate estimates).
  size_t bits_used() const { return buf_.size() * 8 + (size_t)(st_.cnt + 10); }

  // Recording: the symbols are kept with what coding them takes instead of
  // being coded, while the CDFs adapt as usual. replay() codes them later,
  // so that other symbols can go in between (key frames with loop
  // restoration, whose parameters are known only after the frame is).
  struct Rec {
    uint16_t fl, fh;        // the inverse CDF below and at the symbol
    uint8_t ns, flags;      // symbols above it; 1: not the first symbol, 2: an L(1) bit
    uint8_t s, n;           // for the trace: the symbol, the size of its alphabet
    uint32_t sum;           // and the sum of the CDF
  };
  void start_recording(std::vector<Rec>* log) {
    rec_ = log;
    rec_trace_ = trace_;
    trace_ = nullptr;
  }
  void stop_recording() {
    rec_ = nullptr;
    trace_ = rec_trace_;
  }
  void replay(const Rec* r, size_t n) {
    for (size_t i = 0; i < n; i++) {
      if (trace_) {
        if (r[i].flags & 2) fprintf(trace_, "B %d 128\n", r[i].s);
        else fprintf(trace_, "S %d %d %u\n", r[i].s, r[i].n, r[i].sum);
      }
      const unsigned rng = st_.rng, r8 = rng >> 8, fl = r[i].fl;
      const unsigned pu = r8 * (fl >> 6) >> 1, pv = r8 * (r[i].fh >> 6) >> 1;
      const unsigned rk = rng - 4 * (unsigned)r[i].ns;
      const unsigned um = ((r[i].flags & 1) && fl < 32768) ? pu + 4 : rk;
      normalize(st_, st_.low + (rk - um), um - pv);
    }
  }

 private:
  void record(int s, const uint16_t* icdf, int nsyms, bool is_bit) {
    Rec r;
    r.fl = icdf[s - (s > 0)];
    r.fh = icdf[s];
    r.ns = (uint8_t)(nsyms - 1 - s);
    r.flags = (uint8_t)((s > 0) | (is_bit ? 2 : 0));
    r.s = (uint8_t)s;
    r.n = (uint8_t)nsyms;
    r.sum = 0;
    if (rec_trace_)
      for (int i = 0; i < nsyms - 1; i++) r.sum += icdf[i];
    rec_->push_back(r);
  }
  std::vector<Rec>* rec_ = nullptr;
  FILE* rec_trace_ = nullptr;

  // -log2 of a probability in 1/2048, in 1/256 bit.
  struct CostTable {
    uint16_t v[2049];
    CostTable() {
      for (int i = 0; i <= 2048; i++)
        v[i] = (uint16_t)(-std::log2((i < 2048 ? i + 0.5 : 2048.0) / 2048.0) * 256.0 + 0.5);
    }
  };
  // Position of the highest set bit of v, which is not zero.
  static AV1C_EC_INLINE int msb(unsigned v) {
#ifdef _MSC_VER
    unsigned long n;
    _BitScanReverse(&n, v);
    return (int)n;
#else
    return 31 - __builtin_clz(v);
#endif
  }

  void propagate_carry(size_t offs) {
    for (;;) {
      const unsigned sum = (unsigned)buf_[offs] + 1;
      buf_[offs] = (uint8_t)sum;
      if (!(sum >> 8)) break;
      offs--;
    }
  }

  uint64_t flush(uint64_t low, int c, int s) {
    const int num_bytes_ready = (s >> 3) + 1;
    c += 24 - (num_bytes_ready << 3);
    uint64_t output = low >> c;
    low &= ((uint64_t)1 << c) - 1;
    uint64_t mask = (uint64_t)1 << (num_bytes_ready << 3);
    const uint64_t carry = output & mask;
    output &= mask - 1;
    const size_t offs = buf_.size();
    for (int i = num_bytes_ready - 1; i >= 0; i--) buf_.push_back((uint8_t)(output >> (8 * i)));
    if (carry) propagate_carry(offs - 1);
    return low;
  }

  AV1C_EC_INLINE void normalize(State& st, uint64_t low, unsigned rng) {
    const int d = 15 ^ msb(rng);
    int s = st.cnt + d;
    if (s >= 40) {
      low = flush(low, st.cnt, s);
      s = (s & 7) - 8;
    }
    st.low = low << d;
    st.rng = rng << d;
    st.cnt = s;
  }

  AV1C_EC_INLINE void encode_cdf(State& st, int s, const uint16_t* icdf, int nsyms) {
    if (rec_) {
      record(s, icdf, nsyms, false);
      return;
    }
    const unsigned r = st.rng;
    const int N = nsyms - 1;
    const unsigned fl = icdf[s - (s > 0)];
    const unsigned fh = icdf[s];
    const unsigned r8 = r >> 8;
    const unsigned pu = r8 * (fl >> 6) >> 1;
    const unsigned pv = r8 * (fh >> 6) >> 1;
    const unsigned rk = r - 4 * (unsigned)(N - s);
    const unsigned um = (s > 0 && fl < 32768) ? pu + 4 : rk;
    normalize(st, st.low + (rk - um), um - pv);
  }

  static AV1C_EC_INLINE void update_cdf(uint16_t* icdf, int val, int nsymbs) {
    const int count = icdf[nsymbs];
    const int rate = 3 + (count > 15) + (count > 31) + (nsymbs > 3 ? 2 : (nsymbs > 1 ? 1 : 0));
    for (int i = 0; i < nsymbs - 1; i++) {
      const unsigned c = icdf[i];
      const unsigned up = c + ((32768 - c) >> rate), down = c - (c >> rate);
      icdf[i] = (uint16_t)(i < val ? up : down);
    }
    icdf[nsymbs] += (count < 32);
  }

  void trace_symbol(int s, const uint16_t* icdf, int n) {
    unsigned sum = 0;
    for (int i = 0; i < n - 1; i++) sum += icdf[i];
    fprintf(trace_, "S %d %d %u\n", s, n, sum);
  }

  std::vector<uint8_t> buf_;
  State st_;
  bool dry_ = false;
  uint64_t dry_bits_ = 0;
  FILE* trace_ = nullptr;
  Probe probe_ = nullptr;
  void* probe_ctx_ = nullptr;
};

}  // namespace av1c
