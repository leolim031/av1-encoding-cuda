#include "frame.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace av1c {

// A standard stream as a binary one with a large buffer.
static FILE* binary_stream(FILE* f) {
#ifdef _WIN32
  _setmode(_fileno(f), _O_BINARY);
#endif
  setvbuf(f, nullptr, _IOFBF, 1 << 22);
  return f;
}

static long long tell64(FILE* f) {
#ifdef _WIN32
  return _ftelli64(f);
#else
  return ftello(f);
#endif
}
static int seek64(FILE* f, long long off, int whence) {
#ifdef _WIN32
  return _fseeki64(f, off, whence);
#else
  return fseeko(f, off, whence);
#endif
}

bool Y4mReader::open(const std::string& path, std::string* err) {
  f_ = path == "-" ? binary_stream(stdin) : fopen(path.c_str(), "rb");
  if (!f_) {
    *err = "cannot open " + path;
    return false;
  }
  std::string header;
  for (int c; (c = fgetc(f_)) != EOF && c != '\n';) header.push_back((char)c);
  if (header.compare(0, 9, "YUV4MPEG2") != 0) {
    *err = "not a y4m file";
    return false;
  }
  std::string chroma = "420";
  size_t pos = 9;
  while (pos < header.size()) {
    while (pos < header.size() && header[pos] == ' ') pos++;
    size_t end = header.find(' ', pos);
    if (end == std::string::npos) end = header.size();
    const std::string tok = header.substr(pos, end - pos);
    pos = end;
    if (tok.empty()) continue;
    const char* v = tok.c_str() + 1;
    switch (tok[0]) {
      case 'W': width_ = atoi(v); break;
      case 'H': height_ = atoi(v); break;
      case 'F': sscanf(v, "%d:%d", &fps_num_, &fps_den_); break;
      case 'C': chroma = v; break;
      case 'X':
        if (tok == "XCOLORRANGE=FULL") full_range_ = true;
        break;
      default: break;
    }
  }
  if (width_ <= 0 || height_ <= 0) {
    *err = "y4m header has no size";
    return false;
  }
  // "420p10" and friends are high bit depth; "420jpeg", "420mpeg2", "420paldv" are 8-bit.
  const bool high_depth = chroma.size() > 4 && chroma[3] == 'p' && isdigit((unsigned char)chroma[4]);
  if (chroma.compare(0, 3, "420") != 0 || high_depth) {
    *err = "only 8-bit 4:2:0 y4m input is supported (got C" + chroma + ")";
    return false;
  }
  if (fps_den_ <= 0) fps_den_ = 1;
  // A file whose frames all have the plain 6-byte header can be read from
  // any frame on.
  if (path != "-") {
    const long long cw = (width_ + 1) >> 1, ch = (height_ + 1) >> 1;
    frame_bytes_ = 6 + (long long)width_ * height_ + 2 * cw * ch;
    data_start_ = tell64(f_);
    char mark[6];
    const bool plain = fread(mark, 1, 6, f_) == 6 && memcmp(mark, "FRAME\n", 6) == 0;
    if (plain && seek64(f_, 0, SEEK_END) == 0) {
      const long long size = tell64(f_) - data_start_;
      if (size % frame_bytes_ == 0) frames_ = size / frame_bytes_;
    }
    seek64(f_, data_start_, SEEK_SET);
  }
  return true;
}

bool Y4mReader::seek_frame(long long n) {
  if (frames_ < 0 || n < 0 || n > frames_) return false;
  return seek64(f_, data_start_ + n * frame_bytes_, SEEK_SET) == 0;
}

bool Y4mReader::read(Frame& dst) {
  char line[256];
  if (!fgets(line, sizeof(line), f_)) return false;
  if (strncmp(line, "FRAME", 5) != 0) return false;
  for (int i = 0; i < 3; i++) {
    Plane& pl = dst.p[i];
    for (int y = 0; y < pl.height; y++)
      if (fread(pl.row(y), 1, pl.width, f_) != (size_t)pl.width) return false;
  }
  dst.extend_edges();
  return true;
}

static void put_le(FILE* f, uint64_t v, int bytes) {
  for (int i = 0; i < bytes; i++) fputc((int)((v >> (8 * i)) & 0xFF), f);
}

bool IvfWriter::open(const std::string& path, int width, int height, int fps_num, int fps_den) {
  seekable_ = path != "-";
  f_ = seekable_ ? fopen(path.c_str(), "wb") : binary_stream(stdout);
  if (!f_) return false;
  fwrite("DKIF", 1, 4, f_);
  put_le(f_, 0, 2);   // version
  put_le(f_, 32, 2);  // header size
  fwrite("AV01", 1, 4, f_);
  put_le(f_, width, 2);
  put_le(f_, height, 2);
  put_le(f_, fps_num, 4);  // timebase denominator
  put_le(f_, fps_den, 4);  // timebase numerator
  put_le(f_, 0, 4);        // frame count, patched on close
  put_le(f_, 0, 4);
  return true;
}

void IvfWriter::write_frame(const uint8_t* data, size_t size, uint64_t pts) {
  put_le(f_, size, 4);
  put_le(f_, pts, 8);
  fwrite(data, 1, size, f_);
  frames_++;
}

void IvfWriter::close() {
  if (!f_) return;
  if (seekable_) {
    fseek(f_, 24, SEEK_SET);
    put_le(f_, frames_, 4);
    fclose(f_);
  } else {
    fflush(f_);  // the frame count stays 0: readers go on to the end of the stream
  }
  f_ = nullptr;
}

void write_yuv(FILE* f, const Frame& frame) {
  for (const Plane& pl : frame.p)
    for (int y = 0; y < pl.height; y++) fwrite(pl.row(y), 1, pl.width, f);
}

}  // namespace av1c
