// GPU motion-estimation feasibility benchmark.
// Measures how fast this GPU can do block motion search, the stage of a video
// encoder that parallelises best. Two variants are timed:
//   full  : exhaustive +-R integer search per block
//   hier  : 3-level pyramid search (4x, 2x, 1x), the shape a real encoder uses
//
// Usage: me_bench [width height] [block] [range] [iters]
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t e_ = (call);                                           \
        if (e_ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(e_), __FILE__, __LINE__);           \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

struct MV {
    int16_t x, y;
    uint32_t sad;
};

// One CUDA block per picture block. Threads split the candidate list, each
// keeps its own best, then a shared-memory reduction picks the winner.
// `pred` (optional) gives a per-block starting vector from a coarser level.
template <int BS>
__global__ void me_search(const uint8_t* __restrict__ cur, int cur_stride,
                          const uint8_t* __restrict__ ref, int ref_stride,
                          int pad, int blocks_x, int range,
                          const MV* __restrict__ pred, int pred_blocks_x,
                          int pred_shift, MV* __restrict__ out) {
    const int bx = blockIdx.x, by = blockIdx.y;
    const int side = 2 * range + 1;
    const int ncand = side * side;

    int px = 0, py = 0;
    if (pred) {
        const MV p = pred[(by >> pred_shift) * pred_blocks_x + (bx >> pred_shift)];
        px = p.x * 2;
        py = p.y * 2;
    }

    const uint8_t* c = cur + (by * BS) * cur_stride + bx * BS;
    const uint8_t* r0 = ref + (by * BS + pad) * ref_stride + bx * BS + pad;

    uint32_t best = 0xffffffffu;
    int best_i = 0;
    for (int i = threadIdx.x; i < ncand; i += blockDim.x) {
        const int dx = px + (i % side) - range;
        const int dy = py + (i / side) - range;
        const uint8_t* r = r0 + dy * ref_stride + dx;
        uint32_t sad = 0;
        for (int y = 0; y < BS; ++y)
            for (int x = 0; x < BS; ++x)
                sad += abs(int(c[y * cur_stride + x]) - int(r[y * ref_stride + x]));
        if (sad < best) {
            best = sad;
            best_i = i;
        }
    }

    __shared__ uint32_t s_sad[256];
    __shared__ int s_idx[256];
    s_sad[threadIdx.x] = best;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const uint32_t o = s_sad[threadIdx.x + s];
            if (o < s_sad[threadIdx.x] ||
                (o == s_sad[threadIdx.x] && s_idx[threadIdx.x + s] < s_idx[threadIdx.x])) {
                s_sad[threadIdx.x] = o;
                s_idx[threadIdx.x] = s_idx[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        MV m;
        m.x = int16_t(px + (s_idx[0] % side) - range);
        m.y = int16_t(py + (s_idx[0] / side) - range);
        m.sad = s_sad[0];
        out[by * blocks_x + bx] = m;
    }
}

// 2x2 box downsample, used to build the pyramid on the GPU.
__global__ void downsample2(const uint8_t* __restrict__ src, int src_stride,
                            uint8_t* __restrict__ dst, int dst_stride,
                            int dst_w, int dst_h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    const uint8_t* s = src + (2 * y) * src_stride + 2 * x;
    dst[y * dst_stride + x] =
        uint8_t((s[0] + s[1] + s[src_stride] + s[src_stride + 1] + 2) >> 2);
}

struct Plane {
    uint8_t* d = nullptr;  // device pointer, includes `pad` border on all sides
    int w = 0, h = 0, pad = 0, stride = 0;
    const uint8_t* origin() const { return d + pad * stride + pad; }
    uint8_t* origin() { return d + pad * stride + pad; }
};

static Plane alloc_plane(int w, int h, int pad) {
    Plane p;
    p.w = w;
    p.h = h;
    p.pad = pad;
    p.stride = w + 2 * pad;
    const size_t n = size_t(p.stride) * (h + 2 * pad);
    CHECK(cudaMalloc(&p.d, n));
    CHECK(cudaMemset(p.d, 128, n));
    return p;
}

static float lattice(int ix, int iy, uint32_t salt) {
    uint32_t n = uint32_t(ix) * 73856093u ^ uint32_t(iy) * 19349663u ^ salt * 83492791u;
    n ^= n >> 13;
    n *= 0x5bd1e995u;
    n ^= n >> 15;
    return float(n & 0xffff) / 65535.0f - 0.5f;
}

// Smooth value noise in [-0.5, 0.5].
static float vnoise(float x, float y, uint32_t salt) {
    const int ix = int(floorf(x)), iy = int(floorf(y));
    float fx = x - ix, fy = y - iy;
    fx = fx * fx * (3 - 2 * fx);
    fy = fy * fy * (3 - 2 * fy);
    const float a = lattice(ix, iy, salt), b = lattice(ix + 1, iy, salt);
    const float c = lattice(ix, iy + 1, salt), d = lattice(ix + 1, iy + 1, salt);
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
}

// Deterministic frame: three octaves of smooth texture plus mild per-frame
// sensor-like noise, so neither search gets an exact zero-SAD match.
// `shift` moves the content to simulate motion.
static std::vector<uint8_t> make_frame(int w, int h, int shift_x, int shift_y,
                                       uint32_t seed) {
    std::vector<uint8_t> f(size_t(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float sx = float(x + shift_x), sy = float(y + shift_y);
            float v = 128.0f + 140.0f * vnoise(sx / 48, sy / 48, 1) +
                      90.0f * vnoise(sx / 12, sy / 12, 2) +
                      50.0f * vnoise(sx / 4, sy / 4, 3) +
                      6.0f * lattice(x, y, seed);
            v = v < 0 ? 0 : (v > 255 ? 255 : v);
            f[size_t(y) * w + x] = uint8_t(v + 0.5f);
        }
    }
    return f;
}

static void upload(Plane& p, const std::vector<uint8_t>& host) {
    CHECK(cudaMemcpy2D(p.origin(), p.stride, host.data(), p.w, p.w, p.h,
                       cudaMemcpyHostToDevice));
}

template <typename F>
static double time_ms(int iters, F&& fn) {
    fn();  // warm-up
    CHECK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    CHECK(cudaDeviceSynchronize());
    const auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

template <int BS>
static void launch(const Plane& cur, const Plane& ref, int range, const MV* pred,
                   int pred_blocks_x, int pred_shift, MV* out) {
    const int bxn = cur.w / BS, byn = cur.h / BS;
    const int ncand = (2 * range + 1) * (2 * range + 1);
    int threads = 32;
    while (threads < 256 && threads < ncand) threads <<= 1;
    me_search<BS><<<dim3(bxn, byn), threads>>>(cur.origin(), cur.stride, ref.d,
                                              ref.stride, ref.pad, bxn, range,
                                              pred, pred_blocks_x, pred_shift, out);
}

static void run(int w, int h, int range, int iters) {
    const int BS = 16;
    w &= ~63;
    h &= ~63;
    const int pad = 96;  // covers full-search range and pyramid refinement drift
    const int true_dx = 7, true_dy = -5;

    Plane cur[3], ref[3];
    for (int l = 0; l < 3; ++l) {
        cur[l] = alloc_plane(w >> l, h >> l, pad);
        ref[l] = alloc_plane(w >> l, h >> l, pad);
    }
    {
        Plane tmp = cur[0];
        upload(tmp, make_frame(w, h, 0, 0, 101));
        tmp = ref[0];
        upload(tmp, make_frame(w, h, true_dx, true_dy, 202));
    }

    const int bxn = w / BS, byn = h / BS;
    MV *mv_full, *mv_l2, *mv_l1, *mv_l0;
    CHECK(cudaMalloc(&mv_full, sizeof(MV) * bxn * byn));
    CHECK(cudaMalloc(&mv_l0, sizeof(MV) * bxn * byn));
    CHECK(cudaMalloc(&mv_l1, sizeof(MV) * (bxn / 2) * (byn / 2)));
    CHECK(cudaMalloc(&mv_l2, sizeof(MV) * (bxn / 4) * (byn / 4)));

    auto pyramid = [&](Plane* p) {
        for (int l = 1; l < 3; ++l) {
            const dim3 b(16, 16), g((p[l].w + 15) / 16, (p[l].h + 15) / 16);
            downsample2<<<g, b>>>(p[l - 1].origin(), p[l - 1].stride,
                                  p[l].origin(), p[l].stride, p[l].w, p[l].h);
        }
    };

    const double t_full = time_ms(iters, [&] {
        launch<16>(cur[0], ref[0], range, nullptr, 0, 0, mv_full);
    });

    // Pyramid: 16x16 blocks at every level, so a level-2 block covers 64x64
    // picture pixels. Coarse +-(range/4) search, then +-2 refinements.
    const int coarse = range / 4 > 2 ? range / 4 : 2;
    const double t_hier = time_ms(iters, [&] {
        pyramid(cur);
        pyramid(ref);
        launch<16>(cur[2], ref[2], coarse, nullptr, 0, 0, mv_l2);
        launch<16>(cur[1], ref[1], 2, mv_l2, bxn / 4, 1, mv_l1);
        launch<16>(cur[0], ref[0], 2, mv_l1, bxn / 2, 1, mv_l0);
    });

    std::vector<MV> hf(size_t(bxn) * byn), hh(hf.size());
    CHECK(cudaMemcpy(hf.data(), mv_full, sizeof(MV) * hf.size(), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hh.data(), mv_l0, sizeof(MV) * hh.size(), cudaMemcpyDeviceToHost));

    // Interior blocks only: border blocks reference the grey padding.
    int interior = 0, ok_full = 0, ok_hier = 0;
    double sad_full = 0, sad_hier = 0;
    for (int by = 2; by < byn - 2; ++by) {
        for (int bx = 2; bx < bxn - 2; ++bx) {
            ++interior;
            const MV a = hf[size_t(by) * bxn + bx], b = hh[size_t(by) * bxn + bx];
            ok_full += (a.x == -true_dx && a.y == -true_dy);
            ok_hier += (b.x == -true_dx && b.y == -true_dy);
            sad_full += a.sad;
            sad_hier += b.sad;
        }
    }
    const double px = double(interior) * BS * BS;

    printf("%dx%d  blocks %dx%d (16x16)  range +-%d\n", w, h, bxn, byn, range);
    printf("  full search : %7.3f ms/frame  %8.1f fps   true MV %5.1f%%   SAD/px %.3f\n",
           t_full, 1000.0 / t_full, 100.0 * ok_full / interior, sad_full / px);
    printf("  pyramid     : %7.3f ms/frame  %8.1f fps   true MV %5.1f%%   SAD/px %.3f\n",
           t_hier, 1000.0 / t_hier, 100.0 * ok_hier / interior, sad_hier / px);

    for (int l = 0; l < 3; ++l) {
        cudaFree(cur[l].d);
        cudaFree(ref[l].d);
    }
    cudaFree(mv_full);
    cudaFree(mv_l0);
    cudaFree(mv_l1);
    cudaFree(mv_l2);
}

int main(int argc, char** argv) {
    int range = 16, iters = 50;
    if (argc >= 5) range = atoi(argv[4]);
    if (argc >= 6) iters = atoi(argv[5]);

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s  (SM %d.%d, %d SMs, %.1f GB)\n", prop.name, prop.major,
           prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    if (argc >= 3) {
        run(atoi(argv[1]), atoi(argv[2]), range, iters);
    } else {
        run(1920, 1080, range, iters);
        run(3840, 2160, range, iters);
    }
    return 0;
}
