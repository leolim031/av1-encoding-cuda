// 8-bit 4:2:0 picture buffers, a y4m reader and an IVF writer.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace av1c {

struct Plane {
  int width = 0, height = 0;  // visible size
  int stride = 0, rows = 0;   // allocated size
  std::vector<uint8_t> data;

  void alloc(int w, int h, int align) {
    width = w;
    height = h;
    stride = (w + align - 1) / align * align;
    rows = (h + align - 1) / align * align;
    data.assign((size_t)stride * rows, 0);
  }
  uint8_t* row(int y) { return data.data() + (size_t)y * stride; }
  const uint8_t* row(int y) const { return data.data() + (size_t)y * stride; }

  // Replicates the last visible column and row into the allocated margin.
  void extend_edges() {
    for (int y = 0; y < height; y++) {
      uint8_t* r = row(y);
      for (int x = width; x < stride; x++) r[x] = r[width - 1];
    }
    for (int y = height; y < rows; y++) {
      const uint8_t* s = row(height - 1);
      uint8_t* d = row(y);
      for (int x = 0; x < stride; x++) d[x] = s[x];
    }
  }
};

struct Frame {
  int width = 0, height = 0;
  Plane p[3];

  // Luma is padded to a multiple of 64 so that superblocks crossing the
  // picture edge stay inside the buffers.
  void alloc(int w, int h) {
    width = w;
    height = h;
    p[0].alloc(w, h, 64);
    p[1].alloc((w + 1) >> 1, (h + 1) >> 1, 32);
    p[2].alloc((w + 1) >> 1, (h + 1) >> 1, 32);
  }
  void extend_edges() {
    for (auto& pl : p) pl.extend_edges();
  }
};

// A picture that is in GPU memory already (see enc/nvdec.h): its planes have
// the layout of Frame, margins filled as by extend_edges().
struct DeviceFrame {
  const uint8_t* plane[3] = {nullptr, nullptr, nullptr};  // device memory
  // On the host: the luma at 1/8 size, (width / 8) x (height / 8) samples,
  // each the rounded mean of 8x8.
  const uint8_t* thumb = nullptr;
  bool same_as_last = false;  // sample for sample the picture before it
};

class Y4mReader {
 public:
  ~Y4mReader() { if (f_) fclose(f_); }
  // "-" reads the standard input.
  bool open(const std::string& path, std::string* err);
  // Reads the next frame into dst (allocated by the caller) and pads its edges.
  bool read(Frame& dst);
  // Frames in the file, or -1 when that cannot be told (a pipe, or frame
  // headers with parameters).
  long long frame_count() const { return frames_; }
  // Makes frame n the next one to read; only when frame_count() is known.
  bool seek_frame(long long n);
  int width() const { return width_; }
  int height() const { return height_; }
  int fps_num() const { return fps_num_; }
  int fps_den() const { return fps_den_; }
  bool full_range() const { return full_range_; }

 private:
  FILE* f_ = nullptr;
  int width_ = 0, height_ = 0, fps_num_ = 30, fps_den_ = 1;
  bool full_range_ = false;
  long long data_start_ = 0, frame_bytes_ = 0, frames_ = -1;
};

class IvfWriter {
 public:
  ~IvfWriter() { close(); }
  // "-" writes to the standard output.
  bool open(const std::string& path, int width, int height, int fps_num, int fps_den);
  void write_frame(const uint8_t* data, size_t size, uint64_t pts);
  void close();

 private:
  FILE* f_ = nullptr;
  bool seekable_ = true;
  uint32_t frames_ = 0;
};

// Appends the visible area of a frame as planar YUV.
void write_yuv(FILE* f, const Frame& frame);

}  // namespace av1c
