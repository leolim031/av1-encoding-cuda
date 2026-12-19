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
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace av1c {

class SymbolEncoder {
 public:
  SymbolEncoder() { reset(); }

  void reset() {
    buf_.clear();
    low_ = 0;
    rng_ = 0x8000;
    cnt_ = -9;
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

  // Encodes symbol s of an N-symbol alphabet and adapts the CDF.
  void symbol(int s, uint16_t* icdf, int n) {
    if (trace_) trace_symbol(s, icdf, n);
    if (probe_) probe_(probe_ctx_, s, icdf, n);
    encode_cdf(s, icdf, n);
    update_cdf(icdf, s, n);
  }

  // Encodes with a CDF that is not adapted.
  void symbol_static(int s, const uint16_t* icdf, int n) {
    if (trace_) trace_symbol(s, icdf, n);
    encode_cdf(s, icdf, n);
  }

  // One equiprobable bit (the L(1) descriptor of the specification).
  void bit(int b) {
    static const uint16_t half[3] = {16384, 0, 0};
    if (trace_) fprintf(trace_, "B %d 128\n", b);
    encode_cdf(b, half, 2);
  }

  void literal(int value, int bits) {
    for (int i = bits - 1; i >= 0; i--) bit((value >> i) & 1);
  }

  // Terminates the stream and returns the bytes of the tile.
  const std::vector<uint8_t>& finish() {
    uint64_t l = low_;
    int c = cnt_;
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
  size_t bits_used() const { return buf_.size() * 8 + (size_t)(cnt_ + 10); }

 private:
  static int msb(unsigned v) {
    int n = 0;
    while (v >>= 1) n++;
    return n;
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

  void normalize(uint64_t low, unsigned rng) {
    const int d = 15 ^ msb(rng);
    int s = cnt_ + d;
    if (s >= 40) {
      low = flush(low, cnt_, s);
      s = (s & 7) - 8;
    }
    low_ = low << d;
    rng_ = rng << d;
    cnt_ = s;
  }

  void encode_cdf(int s, const uint16_t* icdf, int nsyms) {
    const unsigned r = rng_;
    const int N = nsyms - 1;
    const unsigned fl = icdf[s - (s > 0)];
    const unsigned fh = icdf[s];
    const unsigned r8 = r >> 8;
    const unsigned pu = r8 * (fl >> 6) >> 1;
    const unsigned pv = r8 * (fh >> 6) >> 1;
    const unsigned rk = r - 4 * (unsigned)(N - s);
    const unsigned um = (s > 0 && fl < 32768) ? pu + 4 : rk;
    normalize(low_ + (rk - um), um - pv);
  }

  static void update_cdf(uint16_t* icdf, int val, int nsymbs) {
    const int count = icdf[nsymbs];
    const int rate = 3 + (count > 15) + (count > 31) + (nsymbs > 3 ? 2 : (nsymbs > 1 ? 1 : 0));
    for (int i = 0; i < nsymbs - 1; i++) {
      if (i < val) {
        icdf[i] += (uint16_t)((32768 - icdf[i]) >> rate);
      } else {
        icdf[i] -= (uint16_t)(icdf[i] >> rate);
      }
    }
    icdf[nsymbs] += (count < 32);
  }

  void trace_symbol(int s, const uint16_t* icdf, int n) {
    unsigned sum = 0;
    for (int i = 0; i < n - 1; i++) sum += icdf[i];
    fprintf(trace_, "S %d %d %u\n", s, n, sum);
  }

  std::vector<uint8_t> buf_;
  uint64_t low_;
  unsigned rng_;
  int cnt_;
  FILE* trace_ = nullptr;
  Probe probe_ = nullptr;
  void* probe_ctx_ = nullptr;
};

}  // namespace av1c
