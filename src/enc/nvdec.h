// Input from the hardware decoder of the GPU (NVDEC): an H.264 or HEVC
// stream is decoded and its pictures are handed to the encoder in GPU memory,
// without passing through the host.
#pragma once
#include <cstdio>
#include <memory>
#include <string>

#include "../common/frame.h"

namespace av1c {

enum NvCodec { NV_CODEC_H264, NV_CODEC_HEVC };

class NvDecoder {
 public:
  virtual ~NvDecoder() {}
  virtual int width() const = 0;
  virtual int height() const = 0;
  // 0 when the stream does not tell its frame rate.
  virtual int fps_num() const = 0;
  virtual int fps_den() const = 0;
  virtual bool full_range() const = 0;
  // The next picture in display order, or null at the end of the stream and
  // after an error. A picture stays as it is until `hold` further calls have
  // returned (see open_nvdec).
  virtual const DeviceFrame* next() = 0;
  // Empty unless decoding failed.
  virtual std::string error() = 0;
};

// Starts decoding the file at path ("-": the standard input), a byte stream
// with start codes ("Annex B"), on a thread of its own, and returns once the
// size of its pictures is known. Only 8-bit 4:2:0. Returns null and sets err
// when the stream cannot be decoded. hold: for how many further calls of
// next() a picture stays as it is (Encoder::hold()).
std::unique_ptr<NvDecoder> open_nvdec(const std::string& path, NvCodec codec, std::string* err,
                                      int hold = 1);

}  // namespace av1c
