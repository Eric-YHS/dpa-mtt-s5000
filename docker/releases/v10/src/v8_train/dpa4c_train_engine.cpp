// Pure C++17 Stage-1 Full-Parameter DPA4C-Nano MTT S5000 Training Engine (v9: Eh<=2800 Warp32 k2a + par6/par24/st4 m4 & coop + 1-Barrier k6 + SMEM-MV k57).
// Drives 24 offline-compiled native MTGPU LLVM-IR `.mubin` kernels via libmusa.so.1 (`muLaunchKernel`) + libmusart.so.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <musa_runtime.h>
#include <sstream>
#include <string>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

typedef int MUresult;
typedef void* MUmodule;
typedef void* MUfunction;
typedef void* MUstream;

typedef MUresult (*pfn_muModuleLoadData)(MUmodule*, const void*);
typedef MUresult (*pfn_muModuleUnload)(MUmodule);
typedef MUresult (*pfn_muModuleGetFunction)(MUfunction*, MUmodule, const char*);
typedef MUresult (*pfn_muLaunchKernel)(
    MUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, MUstream hStream,
    void** kernelParams, void** extra);
typedef MUresult (*pfn_muGetErrorString)(MUresult, const char**);

constexpr int N_THETA = 28889;
constexpr int N_WTH = 55296;
constexpr int OFF_W0 = 3352;
constexpr int OFF_W1 = 10168;
constexpr int OFF_W2 = 19480;
constexpr int WTH_W0  = 0;
constexpr int WTH_W1  = 9216;
constexpr int WTH_W2  = 18432;
constexpr int WTH_W2T = 27648;
constexpr int WTH_W1T = 36864;
constexpr int WTH_W0T = 46080;

static inline uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t r = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (r & 0x800000u) { r = 0; exp += 1; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}
constexpr int PF_CACHE_SIZE = 4608;
constexpr int EPHI_CHANS = 16;
constexpr int HEC_CHANS = 48;
constexpr int HECH_CHANS = 192;
constexpr int RAD_PART_STRIDE = 1232;
constexpr int RO_ACC_SIZE = 72;
constexpr int RO_ACC_MAX_STRIPES = 16;
constexpr int N_SCALARS = 12;

struct Kernel {
    MUmodule mod = nullptr;
    MUfunction fn = nullptr;
    int num_warps = 1;
    int smem = 0;
};

static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

template <typename T>
static void gpu_free(T*& ptr) {
    if (ptr) {
        musaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T>
static bool gpu_alloc(T*& ptr, size_t count) {
    gpu_free(ptr);
    if (count == 0) return true;
    musaError_t err = musaMalloc((void**)&ptr, count * sizeof(T));
    if (err != musaSuccess) {
        fprintf(stderr, "[dpa4c_train] musaMalloc(%zu bytes) failed err=%d\n", count * sizeof(T), (int)err);
        return false;
    }
    return true;
}

template <typename T>
static bool gpu_upload(T*& dst, const T* src, size_t count) {
    if (!gpu_alloc(dst, count)) return false;
    if (count == 0) return true;
    musaError_t err = musaMemcpy(dst, src, count * sizeof(T), musaMemcpyHostToDevice);
    if (err != musaSuccess) {
        fprintf(stderr, "[dpa4c_train] musaMemcpy H2D(%zu bytes) failed err=%d\n", count * sizeof(T), (int)err);
        return false;
    }
    return true;
}

static bool parse_manifest(
    const std::string& dir,
    std::unordered_map<std::string, std::tuple<std::string, std::string, int, int>>& out
) {
    std::ifstream ifs(dir + "/manifest.json");
    if (!ifs.is_open()) return false;
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string s = ss.str();

    size_t pos = 0;
    while (true) {
        size_t q1 = s.find('"', pos);
        if (q1 == std::string::npos) break;
        size_t q2 = s.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        std::string key = s.substr(q1 + 1, q2 - q1 - 1);
        size_t colon = s.find(':', q2 + 1);
        if (colon == std::string::npos) break;
        size_t brace = s.find_first_not_of(" \t\r\n", colon + 1);
        if (brace == std::string::npos || s[brace] != '{') {
            pos = q2 + 1;
            continue;
        }
        size_t end_brace = s.find('}', brace + 1);
        if (end_brace == std::string::npos) break;
        std::string block = s.substr(brace, end_brace - brace + 1);

        auto get_str = [&](const char* fld) -> std::string {
            std::string pat = std::string("\"") + fld + "\"";
            size_t p = block.find(pat);
            if (p == std::string::npos) return "";
            size_t c = block.find(':', p + pat.size());
            size_t a = block.find('"', c + 1);
            size_t b = block.find('"', a + 1);
            return (a != std::string::npos && b != std::string::npos) ? block.substr(a + 1, b - a - 1) : "";
        };
        auto get_int = [&](const char* fld) -> int {
            std::string pat = std::string("\"") + fld + "\"";
            size_t p = block.find(pat);
            if (p == std::string::npos) return 0;
            size_t c = block.find(':', p + pat.size());
            if (c == std::string::npos) return 0;
            return std::atoi(block.c_str() + c + 1);
        };

        std::string file = get_str("file");
        std::string sym = get_str("symbol");
        int nw = get_int("num_warps");
        int sm = get_int("shared");
        if (!file.empty() && !sym.empty()) {
            out[key] = std::make_tuple(file, sym, nw, sm);
        }
        pos = end_brace + 1;
    }
    return !out.empty();
}

struct HalfEdgeData {
    int E_half = 0;
    std::vector<int32_t> rev_e;
    std::vector<int32_t> he_e0, he_e1, he_p0, he_p1, he_src, he_dst;
    std::vector<float> he_r, he_inv_r, he_u_soa, he_chi, he_dchi, he_b2_soa;
};

static HalfEdgeData build_half_edges(
    int N, int E,
    const int32_t* row_ptr,
    const int32_t* src,
    const int32_t* dst,
    const int32_t* pair_idx,
    const float* r,
    const float* inv_r,
    const float* u_soa,
    const float* chi,
    const float* dchi_dr,
    const float* b2_soa
) {
    HalfEdgeData hd;
    hd.rev_e.assign((size_t)E, -1);
    int unpaired = 0;
    for (int e = 0; e < E; ++e) {
        if (hd.rev_e[e] >= 0) continue;
        int i = dst[e], j = src[e];
        float re = r[e];
        float ux = u_soa[e], uy = u_soa[(size_t)E + e], uz = u_soa[(size_t)2 * E + e];
        int match = -1;
        int jb = row_ptr[j], je = row_ptr[j + 1];
        for (int c = jb; c < je; ++c) {
            if (c == e || hd.rev_e[c] >= 0 || src[c] != i) continue;
            if (std::fabs(r[c] - re) < 1e-4f) {
                float dot = ux * u_soa[c] + uy * u_soa[(size_t)E + c] + uz * u_soa[(size_t)2 * E + c];
                if (dot < -0.9995f) {
                    match = c;
                    break;
                }
            }
        }
        if (match >= 0) {
            hd.rev_e[e] = match;
            hd.rev_e[match] = e;
        } else {
            ++unpaired;
        }
    }
    if (unpaired > 0) {
        fprintf(stderr, "[dpa4c_train] WARN: %d unpaired edges out of E=%d\n", unpaired, E);
    }

    int est = (E + 1) / 2 + unpaired;
    hd.he_e0.reserve(est); hd.he_e1.reserve(est);
    hd.he_p0.reserve(est); hd.he_p1.reserve(est);
    hd.he_src.reserve(est); hd.he_dst.reserve(est);
    hd.he_r.reserve(est); hd.he_inv_r.reserve(est);
    hd.he_chi.reserve(est); hd.he_dchi.reserve(est);
    std::vector<float> hux, huy, huz, hb0, hb1, hb2, hb3, hb4;
    hux.reserve(est); huy.reserve(est); huz.reserve(est);
    hb0.reserve(est); hb1.reserve(est); hb2.reserve(est); hb3.reserve(est); hb4.reserve(est);

    for (int e = 0; e < E; ++e) {
        int re = hd.rev_e[e];
        if (re >= 0 && e > re) continue;
        hd.he_e0.push_back(e);
        hd.he_e1.push_back(re);
        hd.he_p0.push_back(pair_idx[e]);
        hd.he_p1.push_back(re >= 0 ? pair_idx[re] : 0);
        hd.he_src.push_back(src[e]);
        hd.he_dst.push_back(dst[e]);
        hd.he_r.push_back(r[e]);
        hd.he_inv_r.push_back(inv_r[e]);
        hd.he_chi.push_back(chi[e]);
        hd.he_dchi.push_back(dchi_dr[e]);
        hux.push_back(u_soa[e]);
        huy.push_back(u_soa[(size_t)E + e]);
        huz.push_back(u_soa[(size_t)2 * E + e]);
        hb0.push_back(b2_soa[e]);
        hb1.push_back(b2_soa[(size_t)E + e]);
        hb2.push_back(b2_soa[(size_t)2 * E + e]);
        hb3.push_back(b2_soa[(size_t)3 * E + e]);
        hb4.push_back(b2_soa[(size_t)4 * E + e]);
        if (re < 0) hd.rev_e[e] = e;
    }

    int Eh = (int)hd.he_e0.size();
    hd.E_half = Eh;
    hd.he_u_soa.resize((size_t)Eh * 3);
    hd.he_b2_soa.resize((size_t)Eh * 5);
    if (Eh > 0) {
        std::memcpy(hd.he_u_soa.data() + (size_t)0 * Eh, hux.data(), (size_t)Eh * sizeof(float));
        std::memcpy(hd.he_u_soa.data() + (size_t)1 * Eh, huy.data(), (size_t)Eh * sizeof(float));
        std::memcpy(hd.he_u_soa.data() + (size_t)2 * Eh, huz.data(), (size_t)Eh * sizeof(float));
        std::memcpy(hd.he_b2_soa.data() + (size_t)0 * Eh, hb0.data(), (size_t)Eh * sizeof(float));
        std::memcpy(hd.he_b2_soa.data() + (size_t)1 * Eh, hb1.data(), (size_t)Eh * sizeof(float));
        std::memcpy(hd.he_b2_soa.data() + (size_t)2 * Eh, hb2.data(), (size_t)Eh * sizeof(float));
        std::memcpy(hd.he_b2_soa.data() + (size_t)3 * Eh, hb3.data(), (size_t)Eh * sizeof(float));
        std::memcpy(hd.he_b2_soa.data() + (size_t)4 * Eh, hb4.data(), (size_t)Eh * sizeof(float));
    }
    return hd;
}

struct FrameHost {
    int N = 0;
    int E = 0;
    float e_target_net = 0.0f;
    std::vector<int32_t> ltype, src, dst, pair_idx, row_ptr;
    std::vector<float> r, inv_r, u_soa, chi, dchi_dr, b2_soa, div0, divp, inv0, invp, f_true;
};

struct FrameGPU {
    int N = 0;
    int E = 0;
    int E_half = 0;
    int B = 1;
    int N_frame = 0;
    float e_target_net = 0.0f;
    float* d_e_tgts = nullptr;        // [B]
    int32_t* d_ltype = nullptr;       // [N]
    int32_t* d_src = nullptr;         // [E]
    int32_t* d_row_ptr = nullptr;     // [N + 1]
    int32_t* d_rev_e = nullptr;       // [E]
    float* d_inv_r = nullptr;         // [E]
    float* d_u = nullptr;             // [3, E] SoA!
    float* d_chi = nullptr;           // [E]
    float* d_dchi_dr = nullptr;       // [E]
    float* d_b2 = nullptr;            // [5, E] SoA!
    // Half-edge buffers [E_half]
    int32_t* d_he_e0 = nullptr;
    int32_t* d_he_e1 = nullptr;
    int32_t* d_he_p0 = nullptr;
    int32_t* d_he_p1 = nullptr;
    int32_t* d_he_src = nullptr;
    int32_t* d_he_dst = nullptr;
    float* d_he_r = nullptr;
    float* d_he_inv_r = nullptr;
    float* d_he_u = nullptr;          // [3, E_half] SoA!
    float* d_he_chi = nullptr;
    float* d_he_dchi = nullptr;
    float* d_he_b2 = nullptr;         // [5, E_half] SoA!
    // Per-atom buffers [N]
    float* d_div0 = nullptr;
    float* d_divp = nullptr;
    float* d_inv0 = nullptr;
    float* d_invp = nullptr;
    float* d_f_true = nullptr;        // [N * 3]

    void release() {
        gpu_free(d_e_tgts);
        gpu_free(d_ltype); gpu_free(d_src); gpu_free(d_row_ptr); gpu_free(d_rev_e);
        gpu_free(d_inv_r); gpu_free(d_u); gpu_free(d_chi); gpu_free(d_dchi_dr); gpu_free(d_b2);
        gpu_free(d_he_e0); gpu_free(d_he_e1); gpu_free(d_he_p0); gpu_free(d_he_p1);
        gpu_free(d_he_src); gpu_free(d_he_dst);
        gpu_free(d_he_r); gpu_free(d_he_inv_r); gpu_free(d_he_u);
        gpu_free(d_he_chi); gpu_free(d_he_dchi); gpu_free(d_he_b2);
        gpu_free(d_div0); gpu_free(d_divp); gpu_free(d_inv0); gpu_free(d_invp);
        gpu_free(d_f_true);
    }
};

struct TrainEngine {
    void* dl_musa = nullptr;
    pfn_muModuleLoadData muModuleLoadData = nullptr;
    pfn_muModuleUnload muModuleUnload = nullptr;
    pfn_muModuleGetFunction muModuleGetFunction = nullptr;
    pfn_muLaunchKernel muLaunchKernel = nullptr;
    pfn_muGetErrorString muGetErrorString = nullptr;

    musaStream_t stream = nullptr;
    musaStream_t stream_fit = nullptr;
    musaEvent_t sync_ev = nullptr;
    musaEvent_t drain_ev[2] = {nullptr, nullptr};
    musaEvent_t ev_after_k5b = nullptr;
    musaEvent_t ev_fit_done = nullptr;
    bool fit_pending = false;
    bool pf_valid = false;
    bool rad_pf_dirty = false;
    std::unordered_map<std::string, Kernel> kernels;

    Kernel k1_pf_fwd, k2a_v8h_16p, k2a_warp32_12p, k2a_warp32_24p, m2_v7, m2_p20_384;
    bool has_k2a_24p = false;
    Kernel k4_atom_force_v, k4_no_sc_384, k4_no_sc_256, m4_v7_s1, m4_v7_s16, m4_p20_384;
    Kernel m2k4m4_n1, m2k4m4_coop;
    bool has_m2k4m4_n1 = false;
    bool has_m2k4m4_coop = false;
    Kernel k6_2st_256_2, k6_2st_4, k6_2st_768_24, k6_2st_20;
    Kernel k6_512_h2, k6_512_h4, k6_tc_h16, k6_1st_256_h1, k6_1st_256_h2;
    bool has_k6_512c = false;
    bool has_k6_tc = false;
    bool has_k6_1st_256 = false;
    Kernel k57_v7_b8, k57_v7_b16, k57_v7_r16;
    Kernel k57_v8_k2_b8_ao, k57_v8_k2_b16_ao, k57_v8_p16_r1_ao, k57_v8_p16_r16_ao;
    Kernel k57_v10_k2_r1_ao, k57_v10_k3_r1_ao, k57_v10_k3_r16_ao;
    bool has_k57_v10 = false;
    bool has_k57_v11_split56 = false;
    Kernel k67_bwd_tail_768;
    bool has_k67 = false;
    Kernel k_pers_chunk;
    bool has_pers = false;

    // Stage-1 v12 Zero-mv2 + Loop-Free <31.1KB Fused Pair Kernels + Pure-Spatial k6tc16_k57_v4
    // Stage-1 v13 5-CTA/SM Tensor Core k2a_tc_h16 (Eh>1200) + 5-CTA/SM W0+W1+pad k6_tc_h16_5cta_v13 (Eh>750, K<=3)
    Kernel m2_v12, m4_v12_s1, m4_v12_s16;
    Kernel k2a12_m2_v12;
    Kernel k4_m4_v12_s1, k4_m4_v12_s16;
    Kernel k57_v12_k2_ute;
    Kernel k6tc16_k57_v4;
    Kernel k2a_tc_h16, k6_tc_h16_5cta;
    Kernel k2a_tc_h16_h4, k6_tc_h16_5cta_h4;
    bool has_v12_nomv2 = false;
    bool has_v12_k2am2 = false;
    bool has_v12_k4m4 = false;
    bool has_v12_k57_ute = false;
    bool has_v12_k6k57_v4 = false;
    bool has_v13_k2a_tc = false;
    bool has_v13_k6_5cta = false;
    bool has_v15_h4_pair = false;
    int32_t gen_k2am2 = 0;
    int32_t gen_k4m4 = 0;
    int32_t gen_k6k57 = 0;
    // Stage-1 v13_b2: Buffer-Disjoint Zero-Fence 1-launch/step megakernels (A08/G06) + occ=2 fused front-half (G06/A01)
    Kernel step_a08_n8_v13, step_g06_n36_v13;
    Kernel m2_k4_m4_s1, m2_k4_m4_s16, k2a12_m2_k4_m4_s1, k2a12_m2_k4_m4_s16;
    Kernel k2a12_m2_k4_m4_s1_pf0;
    bool has_v13_step_a08 = false;
    bool has_v13_step_g06 = false;
    bool has_v13_m2k4m4 = false;
    bool has_v13_k2am2k4m4 = false;
    bool has_v16_g64_pf0 = false;
    int32_t gen_m2k4m4 = 0;
    int32_t gen_step_a08 = 0;
    int32_t gen_step_g06 = 0;

    int K = 0;
    int64_t adam_step = 0;

    float* d_theta = nullptr;     // [28889]
    uint16_t* d_wT = nullptr;     // [55296] FP16 [6_lay, 12_cg, 96_K, 8_cols]
    float* d_grad = nullptr;      // [28889]
    float* d_adam_m = nullptr;    // [28889]
    float* d_adam_v = nullptr;    // [28889]
    float* d_mean = nullptr;      // [70]
    float* d_inv_std = nullptr;   // [70]

    float* d_pf_cache = nullptr;  // [4608]
    float* d_rad_acc = nullptr;   // [1232] (atomic-accumulated in k6_ebh, zeroed in k7_tail!)
    float* d_ro_acc = nullptr;    // [72]   (atomic-accumulated in m4_dual_atom, zeroed in k7_tail!)
    float* d_scalars = nullptr;   // [12]
    float* d_sc_acc = nullptr;    // [16]
    int32_t* d_sc_cnt = nullptr;  // [1]
    int32_t* d_k6_cnt = nullptr;  // [1] (last-block election counter for fused k6+k7!)

    int cap_N = 0;
    int cap_E = 0;
    int cap_Eh = 0;
    float* d_ephi = nullptr;      // [cap_E, 16] Coalesced AoS
    float* d_hec = nullptr;       // [cap_Eh, 48] Coalesced AoS FP32
    uint16_t* d_hec_h = nullptr;  // [cap_Eh, 144] Coalesced AoS FP16
    float* d_moments = nullptr;   // [40 * cap_N]
    float* d_ro_cache = nullptr;  // [80 * cap_N] (a1/p/q/inv/a2/Q/qv cache from m2_p21 -> m4_p21!)
    float* d_desc = nullptr;      // [72 * cap_N]
    float* d_desc_dot = nullptr;  // [72 * cap_N]
    float* d_fc = nullptr;        // [9 * 96 * cap_N]
    float* d_dfc = nullptr;       // [9 * 96 * cap_N]
    float* d_dm = nullptr;        // [48 * cap_N] AoS
    float* d_bm = nullptr;        // [40 * cap_N] AoS
    float* d_bmd = nullptr;       // [40 * cap_N] AoS
    float* d_y_atom = nullptr;    // [cap_N]
    float* d_v = nullptr;         // [cap_N * 3]

    // Persistent 1-launch chunk buffers
    uint64_t* d_ws_ptrs = nullptr;    // [32]
    uint64_t* d_frame_ptrs = nullptr; // [pers_n_frames * 32]
    int32_t* d_frame_dims = nullptr;  // [pers_n_frames * 8]
    int32_t* d_sched_fid = nullptr;   // [cap_sched]
    float* d_sched_f32 = nullptr;     // [cap_sched * 8]
    int32_t* d_bar_cnt = nullptr;     // [4]
    int32_t* d_bar_gen = nullptr;     // [4]
    int pers_n_frames = 0;
    int cap_sched = 0;
    bool ws_ptrs_dirty = true;

    std::vector<FrameGPU> frames;
    std::vector<FrameHost> host_frames;

    bool init_driver(const char* mubin_dir_c) {
        if (musaSetDevice(0) != musaSuccess) return false;
        void* dummy = nullptr;
        if (musaMalloc(&dummy, 64) != musaSuccess) return false;
        musaFree(dummy);
        if (musaStreamCreateWithFlags(&stream, musaStreamNonBlocking) != musaSuccess) return false;
        if (musaStreamCreateWithFlags(&stream_fit, musaStreamNonBlocking) != musaSuccess) return false;
        musaEventCreateWithFlags(&sync_ev, musaEventDisableTiming);
        musaEventCreateWithFlags(&drain_ev[0], musaEventDisableTiming);
        musaEventCreateWithFlags(&drain_ev[1], musaEventDisableTiming);
        musaEventCreateWithFlags(&ev_after_k5b, musaEventDisableTiming);
        musaEventCreateWithFlags(&ev_fit_done, musaEventDisableTiming);

        const char* libs[] = {
            "libmusa.so.1", "libmusa.so",
            "/usr/local/musa/lib/libmusa.so.1", "/usr/local/musa/lib/libmusa.so"
        };
        for (const char* p : libs) {
            dl_musa = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
            if (dl_musa) break;
        }
        if (!dl_musa) return false;
        muModuleLoadData = (pfn_muModuleLoadData)dlsym(dl_musa, "muModuleLoadData");
        muModuleUnload = (pfn_muModuleUnload)dlsym(dl_musa, "muModuleUnload");
        muModuleGetFunction = (pfn_muModuleGetFunction)dlsym(dl_musa, "muModuleGetFunction");
        muLaunchKernel = (pfn_muLaunchKernel)dlsym(dl_musa, "muLaunchKernel");
        muGetErrorString = (pfn_muGetErrorString)dlsym(dl_musa, "muGetErrorString");
        if (!muModuleLoadData || !muModuleGetFunction || !muLaunchKernel) return false;

        std::string mdir(mubin_dir_c);
        std::unordered_map<std::string, std::tuple<std::string, std::string, int, int>> man;
        if (!parse_manifest(mdir, man)) return false;
        for (const auto& kv : man) {
            const std::string& key = kv.first;
            std::string fpath = mdir + "/" + std::get<0>(kv.second);
            const std::string& sym = std::get<1>(kv.second);
            int nw = std::get<2>(kv.second);
            int sm = std::get<3>(kv.second);

            std::ifstream ifs(fpath, std::ios::binary | std::ios::ate);
            if (!ifs.is_open()) return false;
            std::streamsize sz = ifs.tellg();
            ifs.seekg(0, std::ios::beg);
            std::vector<char> buf((size_t)sz);
            if (!ifs.read(buf.data(), sz)) return false;

            Kernel k;
            if (muModuleLoadData(&k.mod, buf.data()) != 0) return false;
            if (muModuleGetFunction(&k.fn, k.mod, sym.c_str()) != 0) return false;
            k.num_warps = nw;
            k.smem = sm;
            kernels[key] = k;
        }

        auto bind_k = [&](const char* name, Kernel& dst) -> bool {
            auto it = kernels.find(name);
            if (it == kernels.end()) {
                fprintf(stderr, "[dpa4c_train] missing kernel %s\n", name);
                return false;
            }
            dst = it->second;
            return true;
        };
        auto bind_k2 = [&](const char* primary, const char* fallback, Kernel& dst) -> bool {
            auto it = kernels.find(primary);
            if (it == kernels.end() && fallback) it = kernels.find(fallback);
            if (it == kernels.end()) {
                fprintf(stderr, "[dpa4c_train] missing kernel %s\n", primary);
                return false;
            }
            dst = it->second;
            return true;
        };
        if (!bind_k("tr_k1_pf_fwd", k1_pf_fwd) ||
            !bind_k("tr_k2a_v8h_16p", k2a_v8h_16p) ||
            !bind_k("tr_k2a_warp32_12p", k2a_warp32_12p) ||
            !bind_k("tr_m2_v7", m2_v7) ||
            !bind_k("tr_m2_p20_384", m2_p20_384) ||
            !bind_k("tr_k4_atom_force_v", k4_atom_force_v) ||
            !bind_k("tr_k4_no_sc_384", k4_no_sc_384) ||
            !bind_k("tr_k4_no_sc_256", k4_no_sc_256) ||
            !bind_k2("tr_m4_v9_s1", "tr_m4_v7_s1", m4_v7_s1) ||
            !bind_k2("tr_m4_v9_s16", "tr_m4_v7_s16", m4_v7_s16) ||
            !bind_k("tr_m4_p20_384", m4_p20_384) ||
            !bind_k2("tr_k6_1st_warp_1", "tr_k6_2st_256_2", k6_2st_256_2) ||
            !bind_k("tr_k6_2st_4", k6_2st_4) ||
            !bind_k("tr_k6_2st_768_24", k6_2st_768_24) ||
            !bind_k("tr_k6_2st_20", k6_2st_20) ||
            !bind_k("tr_k57_v7_b8", k57_v7_b8) ||
            !bind_k("tr_k57_v7_b16", k57_v7_b16) ||
            !bind_k("tr_k57_v7_r16", k57_v7_r16) ||
            !bind_k2("tr_k57_v9_k2_b8_ao", "tr_k57_v8_k2_b8_ao", k57_v8_k2_b8_ao) ||
            !bind_k2("tr_k57_v9_k2_b16_ao", "tr_k57_v8_k2_b16_ao", k57_v8_k2_b16_ao) ||
            !bind_k2("tr_k57_v9_p16_r1_ao", "tr_k57_v8_p16_r1_ao", k57_v8_p16_r1_ao) ||
            !bind_k2("tr_k57_v9_p16_r16_ao", "tr_k57_v8_p16_r16_ao", k57_v8_p16_r16_ao)) {
            return false;
        }
        auto it_n1 = kernels.find("tr_m2k4m4_n1_v9");
        if (it_n1 == kernels.end()) it_n1 = kernels.find("tr_m2k4m4_n1_v8");
        if (it_n1 == kernels.end()) it_n1 = kernels.find("tr_m2k4m4_n1_v7");
        if (it_n1 != kernels.end()) {
            m2k4m4_n1 = it_n1->second;
            has_m2k4m4_n1 = true;
        }
        auto it_cp = kernels.find("tr_m2k4m4_coop_v9");
        if (it_cp == kernels.end()) it_cp = kernels.find("tr_m2k4m4_coop_v8");
        if (it_cp == kernels.end()) it_cp = kernels.find("tr_m2k4m4_coop_v7");
        if (it_cp != kernels.end()) {
            m2k4m4_coop = it_cp->second;
            has_m2k4m4_coop = true;
        }
        if (kernels.count("tr_k2a_warp32_24p")) {
            k2a_warp32_24p = kernels["tr_k2a_warp32_24p"];
            has_k2a_24p = true;
        }
        if (kernels.count("tr_k6_1st_256_h1") && kernels.count("tr_k6_1st_256_h2")) {
            k6_1st_256_h1 = kernels["tr_k6_1st_256_h1"];
            k6_1st_256_h2 = kernels["tr_k6_1st_256_h2"];
            has_k6_1st_256 = true;
        }
        if (kernels.count("tr_k6_512_2_u1") && kernels.count("tr_k6_512_4_u2")) {
            k6_512_h2 = kernels["tr_k6_512_2_u1"];
            k6_512_h4 = kernels["tr_k6_512_4_u2"];
            has_k6_512c = true;
        }
        if (kernels.count("tr_k6_tc_h16")) {
            k6_tc_h16 = kernels["tr_k6_tc_h16"];
            has_k6_tc = true;
        }
        if (kernels.count("tr_k57_v11_k2_r1_ao") && kernels.count("tr_k57_v11_k3_r1_ao") && kernels.count("tr_k57_v11_k3_r16_ao")) {
            k57_v10_k2_r1_ao = kernels["tr_k57_v11_k2_r1_ao"];
            k57_v10_k3_r1_ao = kernels["tr_k57_v11_k3_r1_ao"];
            k57_v10_k3_r16_ao = kernels["tr_k57_v11_k3_r16_ao"];
            has_k57_v10 = true;
            has_k57_v11_split56 = true;
        } else if (kernels.count("tr_k57_v10_k2_r1_ao") && kernels.count("tr_k57_v10_k3_r1_ao") && kernels.count("tr_k57_v10_k3_r16_ao")) {
            k57_v10_k2_r1_ao = kernels["tr_k57_v10_k2_r1_ao"];
            k57_v10_k3_r1_ao = kernels["tr_k57_v10_k3_r1_ao"];
            k57_v10_k3_r16_ao = kernels["tr_k57_v10_k3_r16_ao"];
            has_k57_v10 = true;
            has_k57_v11_split56 = false;
        }
        auto it_k67 = kernels.find("tr_k67_bwd_tail_768");
        if (it_k67 != kernels.end()) {
            k67_bwd_tail_768 = it_k67->second;
            has_k67 = true;
        }
        auto it_p = kernels.find("tr_persistent_chunk");
        if (it_p != kernels.end()) {
            k_pers_chunk = it_p->second;
            has_pers = true;
        }
        if (kernels.count("tr_m2_v12") && kernels.count("tr_m4_v12_s1") && kernels.count("tr_m4_v12_s16")) {
            m2_v12 = kernels["tr_m2_v12"];
            m4_v12_s1 = kernels["tr_m4_v12_s1"];
            m4_v12_s16 = kernels["tr_m4_v12_s16"];
            has_v12_nomv2 = true;
        }
        if (kernels.count("tr_k2a12_m2_v12")) {
            k2a12_m2_v12 = kernels["tr_k2a12_m2_v12"];
            has_v12_k2am2 = true;
        }
        if (kernels.count("tr_k4_m4_v12_s1") && kernels.count("tr_k4_m4_v12_s16")) {
            k4_m4_v12_s1 = kernels["tr_k4_m4_v12_s1"];
            k4_m4_v12_s16 = kernels["tr_k4_m4_v12_s16"];
            has_v12_k4m4 = true;
        }
        if (kernels.count("tr_k57_v12_k2_ute")) {
            k57_v12_k2_ute = kernels["tr_k57_v12_k2_ute"];
            has_v12_k57_ute = true;
        }
        if (kernels.count("tr_k6tc16_k57_v4")) {
            k6tc16_k57_v4 = kernels["tr_k6tc16_k57_v4"];
            has_v12_k6k57_v4 = true;
        }
        if (kernels.count("tr_k2a_tc_h16")) {
            k2a_tc_h16 = kernels["tr_k2a_tc_h16"];
            has_v13_k2a_tc = true;
        }
        if (kernels.count("tr_k6_tc_h16_5cta_v13")) {
            k6_tc_h16_5cta = kernels["tr_k6_tc_h16_5cta_v13"];
            has_v13_k6_5cta = true;
        }
        if (kernels.count("tr_k2a_tc_h16_h4") && kernels.count("tr_k6_tc_h16_5cta_h4")) {
            k2a_tc_h16_h4 = kernels["tr_k2a_tc_h16_h4"];
            k6_tc_h16_5cta_h4 = kernels["tr_k6_tc_h16_5cta_h4"];
            has_v15_h4_pair = true;
        }
        if (kernels.count("tr_step_a08_n8_v13")) {
            step_a08_n8_v13 = kernels["tr_step_a08_n8_v13"];
            has_v13_step_a08 = true;
        }
        if (kernels.count("tr_step_g06_n36_v13")) {
            step_g06_n36_v13 = kernels["tr_step_g06_n36_v13"];
            has_v13_step_g06 = true;
        }
        if (kernels.count("tr_m2_k4_m4_s1") && kernels.count("tr_m2_k4_m4_s16")) {
            m2_k4_m4_s1 = kernels["tr_m2_k4_m4_s1"];
            m2_k4_m4_s16 = kernels["tr_m2_k4_m4_s16"];
            has_v13_m2k4m4 = true;
        }
        if (kernels.count("tr_k2a12_m2_k4_m4_s1") && kernels.count("tr_k2a12_m2_k4_m4_s16")) {
            k2a12_m2_k4_m4_s1 = kernels["tr_k2a12_m2_k4_m4_s1"];
            k2a12_m2_k4_m4_s16 = kernels["tr_k2a12_m2_k4_m4_s16"];
            has_v13_k2am2k4m4 = true;
        }
        if (kernels.count("tr_k2a12_m2_k4_m4_s1_pf0")) {
            k2a12_m2_k4_m4_s1_pf0 = kernels["tr_k2a12_m2_k4_m4_s1_pf0"];
            has_v16_g64_pf0 = true;
        }

        if (!gpu_alloc(d_theta, N_THETA) ||
            !gpu_alloc(d_wT, N_WTH) ||
            !gpu_alloc(d_grad, N_THETA) ||
            !gpu_alloc(d_adam_m, N_THETA) ||
            !gpu_alloc(d_adam_v, N_THETA) ||
            !gpu_alloc(d_mean, 70) ||
            !gpu_alloc(d_inv_std, 70) ||
            !gpu_alloc(d_pf_cache, PF_CACHE_SIZE) ||
            !gpu_alloc(d_rad_acc, 8 * RAD_PART_STRIDE) ||
            !gpu_alloc(d_ro_acc, RO_ACC_MAX_STRIPES * RO_ACC_SIZE) ||
            !gpu_alloc(d_scalars, N_SCALARS) ||
            !gpu_alloc(d_sc_acc, 16) ||
            !gpu_alloc(d_sc_cnt, 4) ||
            !gpu_alloc(d_k6_cnt, 4) ||
            !gpu_alloc(d_ws_ptrs, 32) ||
            !gpu_alloc(d_bar_cnt, 64) ||
            !gpu_alloc(d_bar_gen, 64)) {
            return false;
        }
        musaMemsetAsync(d_adam_m, 0, N_THETA * sizeof(float), stream);
        musaMemsetAsync(d_adam_v, 0, N_THETA * sizeof(float), stream);
        musaMemsetAsync(d_grad, 0, N_THETA * sizeof(float), stream);
        musaMemsetAsync(d_rad_acc, 0, 8 * RAD_PART_STRIDE * sizeof(float), stream);
        musaMemsetAsync(d_ro_acc, 0, RO_ACC_MAX_STRIPES * RO_ACC_SIZE * sizeof(float), stream);
        musaMemsetAsync(d_sc_acc, 0, 16 * sizeof(float), stream);
        musaMemsetAsync(d_sc_cnt, 0, 4 * sizeof(int32_t), stream);
        musaMemsetAsync(d_k6_cnt, 0, 4 * sizeof(int32_t), stream);
        musaMemsetAsync(d_bar_cnt, 0, 64 * sizeof(int32_t), stream);
        musaMemsetAsync(d_bar_gen, 0, 64 * sizeof(int32_t), stream);
        musaStreamSynchronize(stream);
        gen_k2am2 = gen_k4m4 = gen_k6k57 = 0;
        ws_ptrs_dirty = true;
        return true;
    }

    bool ensure_workspace(int N, int E, int E_half) {
        int new_N = std::max(cap_N, std::max(N, 1));
        int new_E = std::max(cap_E, std::max(E, 1));
        int new_Eh = std::max(cap_Eh, std::max(E_half, 1));
        if (new_N > cap_N) {
            cap_N = new_N;
            if (!gpu_alloc(d_moments, (size_t)40 * cap_N) ||
                !gpu_alloc(d_ro_cache, (size_t)80 * cap_N) ||
                !gpu_alloc(d_desc, (size_t)72 * cap_N) ||
                !gpu_alloc(d_desc_dot, (size_t)72 * cap_N) ||
                !gpu_alloc(d_fc, (size_t)9 * 96 * cap_N) ||
                !gpu_alloc(d_dfc, (size_t)9 * 96 * cap_N) ||
                !gpu_alloc(d_dm, (size_t)48 * cap_N) ||
                !gpu_alloc(d_bm, (size_t)40 * cap_N) ||
                !gpu_alloc(d_bmd, (size_t)40 * cap_N) ||
                !gpu_alloc(d_y_atom, (size_t)cap_N) ||
                !gpu_alloc(d_v, (size_t)3 * cap_N)) {
                return false;
            }
        }
        if (new_E > cap_E) {
            cap_E = new_E;
            if (!gpu_alloc(d_ephi, (size_t)EPHI_CHANS * cap_E)) return false;
        }
        if (new_Eh > cap_Eh) {
            cap_Eh = new_Eh;
            if (!gpu_alloc(d_hec, (size_t)HEC_CHANS * cap_Eh) ||
                !gpu_alloc(d_hec_h, (size_t)HECH_CHANS * cap_Eh)) return false;
            ws_ptrs_dirty = true;
        }
        if (new_N == cap_N || new_E == cap_E) ws_ptrs_dirty = true;
        return true;
    }

    bool sync_pers_tables(int n_steps) {
        if (ws_ptrs_dirty) {
            uint64_t ws[32]{};
            ws[0]  = (uint64_t)d_theta;    ws[1]  = (uint64_t)d_wT;
            ws[2]  = (uint64_t)d_grad;     ws[3]  = (uint64_t)d_adam_m;
            ws[4]  = (uint64_t)d_adam_v;   ws[5]  = (uint64_t)d_mean;
            ws[6]  = (uint64_t)d_inv_std;  ws[7]  = (uint64_t)d_pf_cache;
            ws[8]  = (uint64_t)d_rad_acc;  ws[9]  = (uint64_t)d_ro_acc;
            ws[10] = (uint64_t)d_scalars;  ws[11] = (uint64_t)d_sc_acc;
            ws[12] = (uint64_t)d_sc_cnt;   ws[13] = (uint64_t)d_k6_cnt;
            ws[14] = (uint64_t)d_ephi;     ws[15] = (uint64_t)d_hec;
            ws[16] = (uint64_t)d_hec_h;    ws[17] = (uint64_t)d_moments;
            ws[18] = (uint64_t)d_desc;     ws[19] = (uint64_t)d_desc_dot;
            ws[20] = (uint64_t)d_fc;       ws[21] = (uint64_t)d_dfc;
            ws[22] = (uint64_t)d_dm;       ws[23] = (uint64_t)d_bm;
            ws[24] = (uint64_t)d_bmd;      ws[25] = (uint64_t)d_y_atom;
            ws[26] = (uint64_t)d_v;
            if (musaMemcpyAsync(d_ws_ptrs, ws, 32 * sizeof(uint64_t), musaMemcpyHostToDevice, stream) != musaSuccess) return false;
            ws_ptrs_dirty = false;
        }
        int nf = (int)frames.size();
        if (pers_n_frames != nf && nf > 0) {
            std::vector<uint64_t> fp((size_t)nf * 32, 0);
            std::vector<int32_t> fd((size_t)nf * 8, 0);
            for (int i = 0; i < nf; ++i) {
                const FrameGPU& f = frames[i];
                uint64_t* p = fp.data() + (size_t)i * 32;
                p[0]  = (uint64_t)f.d_e_tgts;   p[1]  = (uint64_t)f.d_ltype;
                p[2]  = (uint64_t)f.d_src;      p[3]  = (uint64_t)f.d_row_ptr;
                p[4]  = (uint64_t)f.d_rev_e;    p[5]  = (uint64_t)f.d_inv_r;
                p[6]  = (uint64_t)f.d_u;        p[7]  = (uint64_t)f.d_chi;
                p[8]  = (uint64_t)f.d_dchi_dr;  p[9]  = (uint64_t)f.d_b2;
                p[10] = (uint64_t)f.d_he_e0;    p[11] = (uint64_t)f.d_he_e1;
                p[12] = (uint64_t)f.d_he_p0;    p[13] = (uint64_t)f.d_he_p1;
                p[14] = (uint64_t)f.d_he_src;   p[15] = (uint64_t)f.d_he_dst;
                p[16] = (uint64_t)f.d_he_r;     p[17] = (uint64_t)f.d_he_inv_r;
                p[18] = (uint64_t)f.d_he_u;     p[19] = (uint64_t)f.d_he_chi;
                p[20] = (uint64_t)f.d_he_dchi;  p[21] = (uint64_t)f.d_he_b2;
                p[22] = (uint64_t)f.d_div0;     p[23] = (uint64_t)f.d_divp;
                p[24] = (uint64_t)f.d_inv0;     p[25] = (uint64_t)f.d_invp;
                p[26] = (uint64_t)f.d_f_true;
                int32_t* d = fd.data() + (size_t)i * 8;
                d[0] = f.N; d[1] = f.E; d[2] = f.E_half; d[3] = f.B; d[4] = f.N_frame;
            }
            if (!gpu_alloc(d_frame_ptrs, fp.size()) || !gpu_alloc(d_frame_dims, fd.size())) return false;
            if (musaMemcpyAsync(d_frame_ptrs, fp.data(), fp.size() * sizeof(uint64_t), musaMemcpyHostToDevice, stream) != musaSuccess) return false;
            if (musaMemcpyAsync(d_frame_dims, fd.data(), fd.size() * sizeof(int32_t), musaMemcpyHostToDevice, stream) != musaSuccess) return false;
            pers_n_frames = nf;
        }
        if (n_steps > cap_sched) {
            cap_sched = std::max(n_steps, 2048);
            if (!gpu_alloc(d_sched_fid, (size_t)cap_sched) || !gpu_alloc(d_sched_f32, (size_t)cap_sched * 8)) return false;
        }
        return true;
    }

    void spin_wait_event(musaEvent_t ev) {
        for (int i = 0; i < 64; ++i) {
            if (musaEventQuery(ev) != musaErrorNotReady) return;
        }
        while (musaEventQuery(ev) == musaErrorNotReady) {
            usleep(50);
        }
    }

    void spin_sync_stream() {
        // Low-jitter sync: brief poll then light sleep to avoid 1ms CFS wakeup stalls on busy hosts.
        if (sync_ev) {
            musaEventRecord(sync_ev, stream);
            for (int i = 0; i < 64; ++i) {
                if (musaEventQuery(sync_ev) != musaErrorNotReady) return;
            }
            while (musaEventQuery(sync_ev) == musaErrorNotReady) {
                usleep(50);
            }
        } else {
            musaStreamSynchronize(stream);
        }
    }

    inline void wait_fit_on_main() {
        if (fit_pending) {
            musaStreamWaitEvent(stream, ev_fit_done, 0);
            fit_pending = false;
        }
    }

    inline bool launch_on(musaStream_t st, const Kernel& k, int gx, int gy, int gz, void** args) {
        MUresult r = muLaunchKernel(
            k.fn, (unsigned int)gx, (unsigned int)gy, (unsigned int)gz,
            (unsigned int)(k.num_warps * 32), 1, 1, (unsigned int)k.smem,
            (MUstream)st, args, nullptr
        );
        if (r != 0) {
            const char* msg = nullptr;
            if (muGetErrorString) muGetErrorString(r, &msg);
            fprintf(stderr, "[dpa4c_train] muLaunchKernel err=%d (%s) g=(%d,%d,%d) b=%d sm=%d\n",
                    r, msg ? msg : "?", gx, gy, gz, k.num_warps * 32, k.smem);
            return false;
        }
        return true;
    }

    inline bool launch(const Kernel& k, int gx, int gy, int gz, void** args) {
        return launch_on(stream, k, gx, gy, gz, args);
    }

    inline bool launch_k2a(const FrameGPU& f) {
        int Eh = f.E_half;
        if (Eh <= 0) return true;
        void* a2a[] = {
            &d_theta, &d_pf_cache, (void*)&f.d_he_e0, (void*)&f.d_he_e1,
            (void*)&f.d_he_p0, (void*)&f.d_he_p1, (void*)&f.d_he_r,
            (void*)&f.d_he_chi, (void*)&f.d_he_dchi, &d_ephi, &d_hec, &d_hec_h, &Eh
        };
        if (has_v15_h4_pair && Eh > 1200 && K <= 3) {
            return launch(k2a_tc_h16_h4, cdiv(Eh, 16), 1, 1, a2a);
        }
        if (has_v13_k2a_tc && Eh > 1200) {
            return launch(k2a_tc_h16, cdiv(Eh, 16), 1, 1, a2a);
        }
        if (has_k2a_24p) {
            if (Eh <= 1200) return launch(k2a_warp32_12p, cdiv(Eh, 12), 1, 1, a2a);
            if (Eh <= 2900) return launch(k2a_warp32_24p, cdiv(Eh, 24), 1, 1, a2a);
            return launch(k2a_v8h_16p, cdiv(Eh, 16), 1, 1, a2a);
        }
        if (Eh > 40 && Eh <= 2800) return launch(k2a_warp32_12p, cdiv(Eh, 12), 1, 1, a2a);
        return launch(k2a_v8h_16p, cdiv(Eh, 16), 1, 1, a2a);
    }

    inline void pick_k6(int Eh, const Kernel*& out_k, int& out_H, int& out_nstr) const {
        // Stage-1 v11 real-dataset ablation-verified dispatch (`n_str` in {2, 4, 8}).
        if (Eh <= 150 && has_k6_1st_256) {
            out_k = &k6_1st_256_h1; out_H = 1;  out_nstr = 4;
        } else if (Eh <= 260 && has_k6_1st_256) {
            out_k = &k6_1st_256_h2; out_H = 2;  out_nstr = 4;
        } else if (Eh <= 40 && has_k6_512c) {
            out_k = &k6_512_h2;     out_H = 2;  out_nstr = 2;
        } else if (Eh <= 150 && has_k6_512c) {
            out_k = &k6_512_h4;     out_H = 4;  out_nstr = 2;
        } else if (Eh <= 280 && has_k6_512c) {
            out_k = &k6_512_h4;     out_H = 4;  out_nstr = 4;
        } else if (Eh <= 750 && has_k6_tc) {
            out_k = &k6_tc_h16;     out_H = 16; out_nstr = 4;
        } else if (has_v15_h4_pair && Eh > 1200 && K <= 3) {
            out_k = &k6_tc_h16_5cta_h4; out_H = 16; out_nstr = 8;
        } else if (has_v13_k6_5cta && K <= 3) {
            out_k = &k6_tc_h16_5cta; out_H = 16; out_nstr = 8;
        } else if (has_k6_tc) {
            out_k = &k6_tc_h16;     out_H = 16; out_nstr = 8;
        } else if (Eh <= 40) {
            out_k = &k6_2st_256_2;  out_H = 1;  out_nstr = 4;
        } else if (Eh <= 150) {
            out_k = &k6_2st_256_2;  out_H = 1;  out_nstr = 8;
        } else if (Eh <= 900) {
            out_k = &k6_2st_4;      out_H = 4;  out_nstr = 8;
        } else if (Eh <= 2800) {
            out_k = &k6_2st_768_24; out_H = 24; out_nstr = 8;
        } else {
            out_k = &k6_2st_20;     out_H = 20; out_nstr = 8;
        }
    }

    inline void pick_k57_grid(int do_adam, bool use_ro16, int Bv, int N, int Kv, const Kernel*& out_k, int& out_gx) const {
        if (has_k57_v10 && do_adam != 0 && Bv == 1 && ((Kv == 2 && !use_ro16) || Kv == 3)) {
            out_k = (Kv == 2) ? (has_v12_k57_ute ? &k57_v12_k2_ute : &k57_v10_k2_r1_ao) : (use_ro16 ? &k57_v10_k3_r16_ao : &k57_v10_k3_r1_ao);
            out_gx = (has_k57_v11_split56 && Kv == 3) ? 56 : 55;
            return;
        }
        out_k = &pick_k57(do_adam, use_ro16, N, Kv);
        out_gx = 56;
    }

    inline const Kernel& pick_k57(int do_adam, bool use_ro16, int N, int Kv) const {
        if (do_adam == 0) {
            return use_ro16 ? k57_v7_r16 : ((N <= 36) ? k57_v7_b8 : k57_v7_b16);
        }
        if (use_ro16) return k57_v8_p16_r16_ao;
        if (Kv <= 2) return (N <= 36) ? k57_v8_k2_b8_ao : k57_v8_k2_b16_ao;
        return k57_v8_p16_r1_ao;
    }

    inline bool launch_v12_k2a_and_m2(const FrameGPU& f) {
        int N = f.N, E = f.E, Eh = f.E_half;
        if (N <= 112 && has_v12_nomv2) {
            if (has_v12_k2am2 && Eh > 0 && Eh <= 1200) {
                int nb_k2a = cdiv(Eh, 12);
                int G_use = std::max(nb_k2a, N);
                if (G_use <= 112) {
                    int32_t* bc0 = d_bar_cnt + 0;
                    int32_t* bg0 = d_bar_gen + 0;
                    int32_t gw = ++gen_k2am2;
                    void* a_km[] = {
                        &d_theta, &d_wT, &d_pf_cache,
                        (void*)&f.d_he_e0, (void*)&f.d_he_e1,
                        (void*)&f.d_he_p0, (void*)&f.d_he_p1,
                        (void*)&f.d_he_r, (void*)&f.d_he_chi, (void*)&f.d_he_dchi,
                        &d_ephi, &d_hec, &d_hec_h,
                        (void*)&f.d_row_ptr, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_b2,
                        (void*)&f.d_ltype, (void*)&f.d_div0, (void*)&f.d_divp,
                        (void*)&f.d_inv0, (void*)&f.d_invp,
                        &d_mean, &d_inv_std, &d_moments, &d_desc, &d_fc, &d_y_atom, &d_dm, &d_ro_cache, &d_dfc,
                        &bc0, &bg0, &N, &E, &Eh, &nb_k2a, &gw
                    };
                    return launch(k2a12_m2_v12, G_use, 1, 1, a_km);
                }
            }
            if (!launch_k2a(f)) return false;
            void* am2_12[] = {
                &d_theta, &d_wT, (void*)&f.d_row_ptr, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_b2, &d_ephi,
                (void*)&f.d_ltype, (void*)&f.d_div0, (void*)&f.d_divp, (void*)&f.d_inv0, (void*)&f.d_invp,
                &d_mean, &d_inv_std, &d_moments, &d_desc, &d_fc, &d_y_atom, &d_dm, &d_ro_cache, &d_dfc, &N, &E
            };
            return launch(m2_v12, N, 1, 1, am2_12);
        }
        if (!launch_k2a(f)) return false;
        if (N <= 112) {
            void* am2_v7[] = {
                &d_theta, &d_wT, (void*)&f.d_row_ptr, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_b2, &d_ephi,
                (void*)&f.d_ltype, (void*)&f.d_div0, (void*)&f.d_divp, (void*)&f.d_inv0, (void*)&f.d_invp,
                &d_mean, &d_inv_std, &d_moments, &d_desc, &d_fc, &d_y_atom, &d_dm, &d_ro_cache, &N, &E
            };
            return launch(m2_v7, N, 1, 1, am2_v7);
        }
        void* am2[] = {
            &d_theta, &d_wT, (void*)&f.d_row_ptr, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_b2, &d_ephi,
            (void*)&f.d_ltype, (void*)&f.d_div0, (void*)&f.d_divp, (void*)&f.d_inv0, (void*)&f.d_invp,
            &d_mean, &d_inv_std, &d_moments, &d_desc, &d_fc, &d_y_atom, &d_dm, &N, &E
        };
        return launch(m2_p20_384, N, 1, 1, am2);
    }

    inline void clean_rad_pf_if_dirty() {
        if (rad_pf_dirty) {
            musaMemsetAsync(d_rad_acc, 0, 8 * RAD_PART_STRIDE * sizeof(float), stream);
            rad_pf_dirty = false;
        }
    }

    bool enqueue_forward_and_loss(const FrameGPU& f, float pe, float pf, bool need_scalars = true) {
        clean_rad_pf_if_dirty();
        int N = f.N, E = f.E, Bv = f.B, Nf = f.N_frame, Kv = K, P = K * K;
        if (!pf_valid) {
            void* a1[] = { &d_theta, &d_pf_cache, &Kv };
            if (!launch(k1_pf_fwd, P, 1, 1, a1)) return false;
            pf_valid = true;
        }
        if (!launch_v12_k2a_and_m2(f)) return false;

        void* a4[] = {
            (void*)&f.d_row_ptr, (void*)&f.d_src, (void*)&f.d_rev_e, (void*)&f.d_inv_r,
            (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2,
            &d_ephi, &d_dm, (void*)&f.d_f_true, &d_y_atom, (void*)&f.d_e_tgts,
            &d_v, &d_sc_acc, &d_sc_cnt, &d_scalars, &pe, &pf, &Bv, &Nf, &N, &E
        };
        const Kernel& k4_use = (!need_scalars && Bv == 1) ? ((N > 112) ? k4_no_sc_256 : k4_no_sc_384) : k4_atom_force_v;
        return launch(k4_use, N, 1, 1, a4);
    }

    bool enqueue_k6_and_k57(const FrameGPU& f, int do_adam, float lr, float b1, float b2, float eps, bool use_ro16 = false) {
        clean_rad_pf_if_dirty();
        int N = f.N, Eh = f.E_half, Nf = f.N_frame, Kv = K;
        float inv_bc1 = 1.0f, inv_bc2 = 1.0f;
        if (do_adam) {
            adam_step += 1;
            inv_bc1 = (float)(1.0 / (1.0 - std::pow((double)b1, (double)adam_step)));
            inv_bc2 = (float)(1.0 / (1.0 - std::pow((double)b2, (double)adam_step)));
        }

        // Unified Pure-Spatial G=56 Fused `tr_k6tc16_k57_v4` for K=2, 1 <= Eh <= 864, B=1, do_adam=1, !use_ro16
        if (has_v12_k6k57_v4 && do_adam != 0 && f.B == 1 && Kv == 2 && !use_ro16 && Eh > 0 && Eh <= 864) {
            int nb_k6 = cdiv(Eh, 16);
            if (nb_k6 >= 1 && nb_k6 <= 54) {
                int Pv = 4, n_str = has_v16_g64_pf0 ? 8 : 4;
                int32_t* bc2 = d_bar_cnt + 32;
                int32_t* bg2 = d_bar_gen + 32;
                int32_t gw = ++gen_k6k57;
                void* a657[] = {
                    &d_theta, &d_pf_cache,
                    (void*)&f.d_he_src, (void*)&f.d_he_dst, (void*)&f.d_he_e1,
                    (void*)&f.d_he_p0, (void*)&f.d_he_p1, (void*)&f.d_he_r, (void*)&f.d_he_inv_r,
                    (void*)&f.d_he_u, (void*)&f.d_he_chi, (void*)&f.d_he_dchi, (void*)&f.d_he_b2,
                    &d_hec, &d_hec_h, &d_v, &d_bm, &d_bmd,
                    &d_rad_acc, &d_ro_acc, &d_desc, &d_desc_dot, &d_fc, &d_dfc, &d_scalars,
                    &d_grad, &d_wT, &d_adam_m, &d_adam_v,
                    &bc2, &bg2,
                    &N, &Nf, &Eh, &Kv, &Pv, &n_str,
                    &do_adam, &nb_k6, &gw,
                    &lr, &b1, &b2, &inv_bc1, &inv_bc2, &eps
                };
                if (!launch(k6tc16_k57_v4, 56, 1, 1, a657)) return false;
                pf_valid = !has_v16_g64_pf0;
                return true;
            }
        }

        const Kernel* k6_use = nullptr;
        int H_k6 = 8, n_str = 8;
        pick_k6(Eh, k6_use, H_k6, n_str);
        int Pv = Kv * Kv;
        if (Eh > 0) {
            void* a6[] = {
                &d_theta, &d_pf_cache, (void*)&f.d_he_src, (void*)&f.d_he_dst, (void*)&f.d_he_e1,
                (void*)&f.d_he_p0, (void*)&f.d_he_p1, (void*)&f.d_he_r, (void*)&f.d_he_inv_r,
                (void*)&f.d_he_u, (void*)&f.d_he_chi, (void*)&f.d_he_dchi, (void*)&f.d_he_b2,
                &d_hec, &d_hec_h, &d_v, &d_bm, &d_bmd, &d_rad_acc, &N, &Eh, &Pv, &n_str
            };
            if (!launch(*k6_use, cdiv(Eh, H_k6), 1, 1, a6)) return false;
        }
        void* a57[] = {
            &d_theta, &d_pf_cache, &d_rad_acc, &d_ro_acc,
            &d_desc, &d_desc_dot, &d_fc, &d_dfc, &d_scalars,
            &d_grad, &d_wT, &d_adam_m, &d_adam_v,
            &N, &Nf, &Kv, &n_str,
            &do_adam, &lr, &b1, &b2, &inv_bc1, &inv_bc2, &eps
        };
        const Kernel* k57_use = nullptr;
        int k57_gx = 56;
        pick_k57_grid(do_adam, use_ro16, f.B, N, Kv, k57_use, k57_gx);
        if (!launch(*k57_use, k57_gx, 1, 1, a57)) return false;
        if (do_adam) pf_valid = true;
        return true;
    }

    bool enqueue_dual_and_grads(const FrameGPU& f, int do_adam, float lr, float b1, float b2, float eps, float pe) {
        clean_rad_pf_if_dirty();
        int N = f.N, E = f.E, Nf = f.N_frame;
        bool use_ro16 = (N > (K >= 3 ? 64 : 72) && N <= 112);
        if (N <= 112) {
            void* am4_v7[] = {
                &d_theta, &d_wT, (void*)&f.d_row_ptr, (void*)&f.d_src, (void*)&f.d_inv_r,
                (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2,
                &d_ephi, &d_v, &d_moments, (void*)&f.d_inv0, (void*)&f.d_invp,
                &d_inv_std, &d_fc, &d_scalars, &d_desc_dot, &d_dfc, &d_bm, &d_bmd,
                &d_ro_acc, (void*)&f.d_ltype, &N, &E, &Nf,
                &d_y_atom, (void*)&f.d_e_tgts, &pe, &d_ro_cache
            };
            const Kernel& m4k = has_v12_nomv2 ? (use_ro16 ? m4_v12_s16 : m4_v12_s1) : (use_ro16 ? m4_v7_s16 : m4_v7_s1);
            if (!launch(m4k, N, 1, 1, am4_v7)) return false;
        } else {
            void* am4[] = {
                &d_theta, &d_wT, (void*)&f.d_row_ptr, (void*)&f.d_src, (void*)&f.d_inv_r,
                (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2,
                &d_ephi, &d_v, &d_moments, (void*)&f.d_inv0, (void*)&f.d_invp,
                &d_inv_std, &d_fc, &d_scalars, &d_desc_dot, &d_dfc, &d_bm, &d_bmd,
                &d_ro_acc, (void*)&f.d_ltype, &N, &E, &Nf,
                &d_y_atom, (void*)&f.d_e_tgts, &pe
            };
            if (!launch(m4_p20_384, N, 1, 1, am4)) return false;
        }
        return enqueue_k6_and_k57(f, do_adam, lr, b1, b2, eps, use_ro16);
    }

    bool enqueue_train_step(const FrameGPU& f, float pe, float pf, bool need_scalars, int do_adam, float lr, float b1, float b2, float eps) {
        // Stage-1 v14_b2: 1-launch/step buffer-disjoint zero-fence megakernels (K==2, B==1, !need_scalars, do_adam!=0)
        // Strict boundary guards ensure any empty-neighbor, multi-frame-batch, scalar-readback, or large-N frame safely falls back.
        if (f.B == 1 && !need_scalars && do_adam != 0 && K == 2 && f.N >= 1 && f.E > 0 && f.E_half > 0) {
            if (has_v13_step_a08 && f.N <= 8 && f.E_half <= 272) {
                int N = f.N, E = f.E, Eh = f.E_half;
                adam_step += 1;
                float ib1 = (float)(1.0 / (1.0 - std::pow((double)b1, (double)adam_step)));
                float ib2 = (float)(1.0 / (1.0 - std::pow((double)b2, (double)adam_step)));
                int32_t* bc = d_bar_cnt + 40;
                int32_t* bg = d_bar_gen + 40;
                int32_t gv = ++gen_step_a08;
                void* ag[] = {
                    &d_theta, &d_wT, &d_grad, &d_adam_m, &d_adam_v,
                    &d_mean, &d_inv_std, &d_pf_cache, &d_rad_acc, &d_ro_acc,
                    &d_scalars, &d_sc_acc, &d_sc_cnt,
                    &d_ephi, &d_hec, &d_hec_h, &d_moments, &d_desc, &d_desc_dot,
                    &d_fc, &d_dfc, &d_dm, &d_bm, &d_bmd, &d_y_atom, &d_v, &d_ro_cache,
                    (void*)&f.d_e_tgts, (void*)&f.d_ltype, (void*)&f.d_src, (void*)&f.d_row_ptr, (void*)&f.d_rev_e,
                    (void*)&f.d_inv_r, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2,
                    (void*)&f.d_he_e0, (void*)&f.d_he_e1, (void*)&f.d_he_p0, (void*)&f.d_he_p1,
                    (void*)&f.d_he_src, (void*)&f.d_he_dst, (void*)&f.d_he_r, (void*)&f.d_he_inv_r,
                    (void*)&f.d_he_u, (void*)&f.d_he_chi, (void*)&f.d_he_dchi, (void*)&f.d_he_b2,
                    (void*)&f.d_div0, (void*)&f.d_divp, (void*)&f.d_inv0, (void*)&f.d_invp, (void*)&f.d_f_true,
                    &bc, &bg, &N, &E, &Eh, &gv, &pe, &pf, &lr, &b1, &b2, &ib1, &ib2, &eps
                };
                if (!launch(step_a08_n8_v13, 56, 1, 1, ag)) return false;
                pf_valid = false;
                rad_pf_dirty = true;
                return true;
            }
            if (has_v13_step_g06 && f.N <= 36 && (!has_v16_g64_pf0 || f.E_half <= 432)) {
                int N = f.N, E = f.E, Eh = f.E_half, Kv = K, P = K * K;
                if (!has_v16_g64_pf0) {
                    clean_rad_pf_if_dirty();
                    if (!pf_valid) {
                        void* a1[] = { &d_theta, &d_pf_cache, &Kv };
                        if (!launch(k1_pf_fwd, P, 1, 1, a1)) return false;
                        pf_valid = true;
                    }
                }
                adam_step += 1;
                float ib1 = (float)(1.0 / (1.0 - std::pow((double)b1, (double)adam_step)));
                float ib2 = (float)(1.0 / (1.0 - std::pow((double)b2, (double)adam_step)));
                int32_t* bc = d_bar_cnt + 48;
                int32_t* bg = d_bar_gen + 48;
                int32_t gv = ++gen_step_g06;
                void* ag[] = {
                    &d_theta, &d_wT, &d_grad, &d_adam_m, &d_adam_v,
                    &d_mean, &d_inv_std, &d_pf_cache, &d_rad_acc, &d_ro_acc,
                    &d_scalars, &d_sc_acc, &d_sc_cnt,
                    &d_ephi, &d_hec, &d_hec_h, &d_moments, &d_desc, &d_desc_dot,
                    &d_fc, &d_dfc, &d_dm, &d_bm, &d_bmd, &d_y_atom, &d_v, &d_ro_cache,
                    (void*)&f.d_e_tgts, (void*)&f.d_ltype, (void*)&f.d_src, (void*)&f.d_row_ptr, (void*)&f.d_rev_e,
                    (void*)&f.d_inv_r, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2,
                    (void*)&f.d_he_e0, (void*)&f.d_he_e1, (void*)&f.d_he_p0, (void*)&f.d_he_p1,
                    (void*)&f.d_he_src, (void*)&f.d_he_dst, (void*)&f.d_he_r, (void*)&f.d_he_inv_r,
                    (void*)&f.d_he_u, (void*)&f.d_he_chi, (void*)&f.d_he_dchi, (void*)&f.d_he_b2,
                    (void*)&f.d_div0, (void*)&f.d_divp, (void*)&f.d_inv0, (void*)&f.d_invp, (void*)&f.d_f_true,
                    &bc, &bg, &N, &E, &Eh, &gv, &pe, &pf, &lr, &b1, &b2, &ib1, &ib2, &eps
                };
                if (!launch(step_g06_n36_v13, 56, 1, 1, ag)) return false;
                pf_valid = !has_v16_g64_pf0;
                return true;
            }
        }
        // Stage-1 v16: occ=2 (maxG=112) zero-fence SMEM-Reloc fused front-half (`[k2a ->] m2 -> k4 -> m4`) for G06 N=64 & A01 N=72/108
        clean_rad_pf_if_dirty();
        if (f.B == 1 && !need_scalars && f.N >= 1 && f.N <= 112 && f.E > 0 && (has_v13_m2k4m4 || has_v13_k2am2k4m4)) {
            int N = f.N, E = f.E, Eh = f.E_half, Bv = f.B, Nf = f.N_frame, Kv = K, P = K * K;
            bool use_ro16 = (N > (Kv >= 3 ? 64 : 72) && N <= 112);
            int nb_k2a = (Eh > 0) ? cdiv(Eh, 12) : 0;
            int G_full = std::max(nb_k2a, N);
            int G_pf0  = std::max(nb_k2a + 1, N);
            bool use_g64_pf0 = (has_v16_g64_pf0 && Kv == 2 && !use_ro16 && Eh > 0 && Eh <= 1200 && G_pf0 <= 112);
            if (!use_g64_pf0 && !pf_valid) {
                void* a1[] = { &d_theta, &d_pf_cache, &Kv };
                if (!launch(k1_pf_fwd, P, 1, 1, a1)) return false;
                pf_valid = true;
            }
            int32_t* bcm = d_bar_cnt + 4;
            int32_t* bgm = d_bar_gen + 4;
            int32_t gw = ++gen_m2k4m4;
            void* af[] = {
                &d_theta, &d_wT, &d_pf_cache,
                (void*)&f.d_he_e0, (void*)&f.d_he_e1,
                (void*)&f.d_he_p0, (void*)&f.d_he_p1,
                (void*)&f.d_he_r, (void*)&f.d_he_chi, (void*)&f.d_he_dchi,
                &d_ephi, &d_hec, &d_hec_h,
                (void*)&f.d_row_ptr, (void*)&f.d_src, (void*)&f.d_rev_e, (void*)&f.d_inv_r,
                (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2,
                (void*)&f.d_ltype, (void*)&f.d_div0, (void*)&f.d_divp,
                (void*)&f.d_inv0, (void*)&f.d_invp,
                &d_mean, &d_inv_std, (void*)&f.d_f_true, (void*)&f.d_e_tgts,
                &d_moments, &d_desc, &d_fc, &d_y_atom, &d_dm, &d_ro_cache, &d_dfc, &d_v,
                &d_sc_acc, &d_sc_cnt, &d_scalars,
                &d_desc_dot, &d_bm, &d_bmd, &d_ro_acc,
                &bcm, &bgm, &pe, &pf, &Bv, &Nf, &N, &E, &Eh, &nb_k2a, &gw
            };
            if (use_g64_pf0) {
                if (!launch(k2a12_m2_k4_m4_s1_pf0, G_pf0, 1, 1, af)) return false;
                pf_valid = true;
                return enqueue_k6_and_k57(f, do_adam, lr, b1, b2, eps, use_ro16);
            }
            if (has_v13_k2am2k4m4 && Eh > 0 && Eh <= 1200 && G_full <= 112) {
                if (!launch(use_ro16 ? k2a12_m2_k4_m4_s16 : k2a12_m2_k4_m4_s1, G_full, 1, 1, af)) return false;
                return enqueue_k6_and_k57(f, do_adam, lr, b1, b2, eps, use_ro16);
            }
            if (has_v13_m2k4m4) {
                if (!launch_k2a(f)) return false;
                if (!launch(use_ro16 ? m2_k4_m4_s16 : m2_k4_m4_s1, N, 1, 1, af)) return false;
                return enqueue_k6_and_k57(f, do_adam, lr, b1, b2, eps, use_ro16);
            }
        }
        if (f.B == 1 && !need_scalars && f.N <= 112 && has_v12_nomv2 && has_v12_k4m4) {
            int N = f.N, E = f.E, Bv = f.B, Nf = f.N_frame, Kv = K, P = K * K;
            if (!pf_valid) {
                void* a1[] = { &d_theta, &d_pf_cache, &Kv };
                if (!launch(k1_pf_fwd, P, 1, 1, a1)) return false;
                pf_valid = true;
            }
            if (!launch_v12_k2a_and_m2(f)) return false;
            bool use_ro16 = (N > (Kv >= 3 ? 64 : 72) && N <= 112);
            int32_t* bc1 = d_bar_cnt + 16;
            int32_t* bg1 = d_bar_gen + 16;
            int32_t gw = (N > 1) ? (++gen_k4m4) : 0;
            void* ak4m4[] = {
                &d_theta, &d_wT,
                (void*)&f.d_row_ptr, (void*)&f.d_src, (void*)&f.d_rev_e, (void*)&f.d_inv_r,
                (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2,
                &d_ephi, &d_dm, (void*)&f.d_f_true, &d_y_atom, (void*)&f.d_e_tgts,
                &d_v, &d_sc_acc, &d_sc_cnt, &d_scalars,
                &d_moments, (void*)&f.d_inv0, (void*)&f.d_invp, &d_inv_std,
                &d_fc, &d_desc_dot, &d_dfc, &d_bm, &d_bmd, &d_ro_acc,
                (void*)&f.d_ltype, &d_ro_cache,
                &bc1, &bg1, &pe, &pf, &Bv, &Nf, &N, &E, &gw
            };
            if (!launch(use_ro16 ? k4_m4_v12_s16 : k4_m4_v12_s1, N, 1, 1, ak4m4)) return false;
            return enqueue_k6_and_k57(f, do_adam, lr, b1, b2, eps, use_ro16);
        }
        if (!enqueue_forward_and_loss(f, pe, pf, need_scalars)) return false;
        return enqueue_dual_and_grads(f, do_adam, lr, b1, b2, eps, pe);
    }

    ~TrainEngine() {
        for (auto& f : frames) f.release();
        frames.clear();
        gpu_free(d_theta); gpu_free(d_wT); gpu_free(d_grad); gpu_free(d_adam_m); gpu_free(d_adam_v);
        gpu_free(d_mean); gpu_free(d_inv_std);
        gpu_free(d_pf_cache); gpu_free(d_rad_acc); gpu_free(d_ro_acc); gpu_free(d_scalars);
        gpu_free(d_sc_acc); gpu_free(d_sc_cnt); gpu_free(d_k6_cnt);
        gpu_free(d_ephi); gpu_free(d_hec); gpu_free(d_hec_h);
        gpu_free(d_moments); gpu_free(d_ro_cache);
        gpu_free(d_desc); gpu_free(d_desc_dot);
        gpu_free(d_fc); gpu_free(d_dfc);
        gpu_free(d_dm); gpu_free(d_bm); gpu_free(d_bmd);
        gpu_free(d_y_atom); gpu_free(d_v);
        gpu_free(d_ws_ptrs); gpu_free(d_frame_ptrs); gpu_free(d_frame_dims);
        gpu_free(d_sched_fid); gpu_free(d_sched_f32);
        gpu_free(d_bar_cnt); gpu_free(d_bar_gen);
        if (muModuleUnload) {
            for (auto& kv : kernels) {
                if (kv.second.mod) muModuleUnload(kv.second.mod);
            }
        }
        kernels.clear();
        if (ev_after_k5b) { musaEventDestroy(ev_after_k5b); ev_after_k5b = nullptr; }
        if (ev_fit_done) { musaEventDestroy(ev_fit_done); ev_fit_done = nullptr; }
        if (sync_ev) { musaEventDestroy(sync_ev); sync_ev = nullptr; }
        if (drain_ev[0]) { musaEventDestroy(drain_ev[0]); drain_ev[0] = nullptr; }
        if (drain_ev[1]) { musaEventDestroy(drain_ev[1]); drain_ev[1] = nullptr; }
        if (stream_fit) { musaStreamDestroy(stream_fit); stream_fit = nullptr; }
        if (stream) { musaStreamDestroy(stream); stream = nullptr; }
        if (dl_musa) { dlclose(dl_musa); dl_musa = nullptr; }
    }
};

} // namespace

extern "C" {

void* dpa4c_train_create(const char* mubin_dir) {
    auto* eng = new TrainEngine();
    if (!eng->init_driver(mubin_dir)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void dpa4c_train_destroy(void* handle) {
    delete static_cast<TrainEngine*>(handle);
}

int dpa4c_train_set_model(
    void* handle,
    int K,
    const float* theta,     // [28889]
    const float* mean,      // [70]
    const float* inv_std    // [70]
) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || K < 1 || K > 4) return -1;
    eng->K = K;
    eng->adam_step = 0;
    eng->fit_pending = false;
    eng->pf_valid = false;

    // Build initial packed FP16 Fitting MLP weights `d_wT[55296]` (`ks8` [6_lay, 24_w, 3_u, 32_lane, 4_half])
    std::vector<uint16_t> h_wT(N_WTH, 0);
    auto pack_h = [&](int base, int k, int col, float v) {
        h_wT[base + (col >> 2) * 384 + (k >> 5) * 128 + (((col & 3) << 3) | ((k >> 2) & 7)) * 4 + (k & 3)] = f32_to_f16(v);
    };
    for (int r = 0; r < 70; ++r)
        for (int c = 0; c < 96; ++c) {
            float v = theta[OFF_W0 + r * 96 + c];
            pack_h(WTH_W0, r, c, v);
            pack_h(WTH_W0T, c, r, v);
        }
    for (int r = 0; r < 96; ++r)
        for (int c = 0; c < 96; ++c) {
            float v1 = theta[OFF_W1 + r * 96 + c];
            pack_h(WTH_W1, r, c, v1);
            pack_h(WTH_W1T, c, r, v1);
            float v2 = theta[OFF_W2 + r * 96 + c];
            pack_h(WTH_W2, r, c, v2);
            pack_h(WTH_W2T, c, r, v2);
        }

    if (musaMemcpy(eng->d_theta, theta, N_THETA * sizeof(float), musaMemcpyHostToDevice) != musaSuccess) return -2;
    if (musaMemcpy(eng->d_wT, h_wT.data(), N_WTH * sizeof(uint16_t), musaMemcpyHostToDevice) != musaSuccess) return -3;
    if (musaMemcpy(eng->d_mean, mean, 70 * sizeof(float), musaMemcpyHostToDevice) != musaSuccess) return -4;
    if (musaMemcpy(eng->d_inv_std, inv_std, 70 * sizeof(float), musaMemcpyHostToDevice) != musaSuccess) return -5;
    musaMemsetAsync(eng->d_grad, 0, N_THETA * sizeof(float), eng->stream);
    musaMemsetAsync(eng->d_adam_m, 0, N_THETA * sizeof(float), eng->stream);
    musaMemsetAsync(eng->d_adam_v, 0, N_THETA * sizeof(float), eng->stream);
    musaMemsetAsync(eng->d_rad_acc, 0, 8 * RAD_PART_STRIDE * sizeof(float), eng->stream);
    musaMemsetAsync(eng->d_ro_acc, 0, RO_ACC_MAX_STRIPES * RO_ACC_SIZE * sizeof(float), eng->stream);
    musaMemsetAsync(eng->d_bar_cnt, 0, 64 * sizeof(int32_t), eng->stream);
    musaMemsetAsync(eng->d_bar_gen, 0, 64 * sizeof(int32_t), eng->stream);
    musaStreamSynchronize(eng->stream);
    eng->rad_pf_dirty = false;
    eng->gen_k2am2 = eng->gen_k4m4 = eng->gen_k6k57 = 0;
    eng->gen_m2k4m4 = eng->gen_step_a08 = eng->gen_step_g06 = 0;
    return 0;
}

int dpa4c_train_reset_adam(void* handle) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng) return -1;
    eng->adam_step = 0;
    musaMemsetAsync(eng->d_grad, 0, N_THETA * sizeof(float), eng->stream);
    musaMemsetAsync(eng->d_adam_m, 0, N_THETA * sizeof(float), eng->stream);
    musaMemsetAsync(eng->d_adam_v, 0, N_THETA * sizeof(float), eng->stream);
    musaMemsetAsync(eng->d_rad_acc, 0, 8 * RAD_PART_STRIDE * sizeof(float), eng->stream);
    musaMemsetAsync(eng->d_ro_acc, 0, RO_ACC_MAX_STRIPES * RO_ACC_SIZE * sizeof(float), eng->stream);
    musaMemsetAsync(eng->d_bar_cnt, 0, 64 * sizeof(int32_t), eng->stream);
    musaMemsetAsync(eng->d_bar_gen, 0, 64 * sizeof(int32_t), eng->stream);
    musaStreamSynchronize(eng->stream);
    eng->rad_pf_dirty = false;
    eng->gen_k2am2 = eng->gen_k4m4 = eng->gen_k6k57 = 0;
    eng->gen_m2k4m4 = eng->gen_step_a08 = eng->gen_step_g06 = 0;
    return 0;
}

// Note: `u_soa` is `[3, E]`, `b2_soa` is `[5, E]` (SoA!)
int dpa4c_train_add_frame(
    void* handle,
    int N, int E, float e_target_net,
    const int32_t* ltype,
    const int32_t* src,
    const int32_t* dst,
    const int32_t* pair_idx,
    const int32_t* row_ptr,
    const int32_t* col_ptr,
    const int32_t* src_edge_idx,
    const float* r,
    const float* inv_r,
    const float* u_soa,
    const float* chi,
    const float* dchi_dr,
    const float* b2_soa,
    const float* div0,
    const float* divp,
    const float* inv0,
    const float* invp,
    const float* f_true
) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || N <= 0 || E < 0) return -1;
    HalfEdgeData hd = build_half_edges(N, E, row_ptr, src, dst, pair_idx, r, inv_r, u_soa, chi, dchi_dr, b2_soa);
    int Eh = hd.E_half;
    if (!eng->ensure_workspace(N, E, Eh)) return -2;

    FrameGPU f;
    f.N = N; f.E = E; f.E_half = Eh; f.B = 1; f.N_frame = N; f.e_target_net = e_target_net;
    bool ok =
        gpu_upload(f.d_e_tgts, &e_target_net, 1) &&
        gpu_upload(f.d_ltype, ltype, (size_t)N) &&
        gpu_upload(f.d_src, src, (size_t)E) &&
        gpu_upload(f.d_row_ptr, row_ptr, (size_t)(N + 1)) &&
        gpu_upload(f.d_rev_e, E ? hd.rev_e.data() : nullptr, (size_t)E) &&
        gpu_upload(f.d_inv_r, inv_r, (size_t)E) &&
        gpu_upload(f.d_u, u_soa, (size_t)E * 3) &&
        gpu_upload(f.d_chi, chi, (size_t)E) &&
        gpu_upload(f.d_dchi_dr, dchi_dr, (size_t)E) &&
        gpu_upload(f.d_b2, b2_soa, (size_t)E * 5) &&
        gpu_upload(f.d_he_e0, Eh ? hd.he_e0.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_e1, Eh ? hd.he_e1.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_p0, Eh ? hd.he_p0.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_p1, Eh ? hd.he_p1.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_src, Eh ? hd.he_src.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_dst, Eh ? hd.he_dst.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_r, Eh ? hd.he_r.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_inv_r, Eh ? hd.he_inv_r.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_u, Eh ? hd.he_u_soa.data() : nullptr, (size_t)Eh * 3) &&
        gpu_upload(f.d_he_chi, Eh ? hd.he_chi.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_dchi, Eh ? hd.he_dchi.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_b2, Eh ? hd.he_b2_soa.data() : nullptr, (size_t)Eh * 5) &&
        gpu_upload(f.d_div0, div0, (size_t)N) &&
        gpu_upload(f.d_divp, divp, (size_t)N) &&
        gpu_upload(f.d_inv0, inv0, (size_t)N) &&
        gpu_upload(f.d_invp, invp, (size_t)N) &&
        gpu_upload(f.d_f_true, f_true, (size_t)N * 3);
    if (!ok) { f.release(); return -3; }

    FrameHost fh;
    fh.N = N; fh.E = E; fh.e_target_net = e_target_net;
    fh.ltype.assign(ltype, ltype + N);
    fh.row_ptr.assign(row_ptr, row_ptr + N + 1);
    fh.div0.assign(div0, div0 + N); fh.divp.assign(divp, divp + N);
    fh.inv0.assign(inv0, inv0 + N); fh.invp.assign(invp, invp + N);
    fh.f_true.assign(f_true, f_true + (size_t)N * 3);
    if (E > 0) {
        fh.src.assign(src, src + E); fh.dst.assign(dst, dst + E);
        fh.pair_idx.assign(pair_idx, pair_idx + E);
        fh.r.assign(r, r + E); fh.inv_r.assign(inv_r, inv_r + E);
        fh.u_soa.assign(u_soa, u_soa + (size_t)E * 3);
        fh.chi.assign(chi, chi + E); fh.dchi_dr.assign(dchi_dr, dchi_dr + E);
        fh.b2_soa.assign(b2_soa, b2_soa + (size_t)E * 5);
    }

    int fid = (int)eng->frames.size();
    eng->frames.push_back(f);
    eng->host_frames.push_back(std::move(fh));
    return fid;
}

int dpa4c_train_update_frame_etgt(void* handle, int fid, float e_target_net) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || fid < 0 || fid >= (int)eng->frames.size()) return -1;
    eng->frames[fid].e_target_net = e_target_net;
    if (musaMemcpy(eng->frames[fid].d_e_tgts, &e_target_net, sizeof(float), musaMemcpyHostToDevice) != musaSuccess) return -2;
    if (fid < (int)eng->host_frames.size()) eng->host_frames[fid].e_target_net = e_target_net;
    return 0;
}

int dpa4c_train_make_batch(void* handle, int B, const int32_t* fids) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || B < 1 || B > 8 || !fids) return -1;
    int nf_base = -1, tot_E = 0;
    for (int b = 0; b < B; ++b) {
        int fid = fids[b];
        if (fid < 0 || fid >= (int)eng->host_frames.size() || eng->host_frames[fid].N <= 0) return -2;
        if (nf_base < 0) nf_base = eng->host_frames[fid].N;
        else if (eng->host_frames[fid].N != nf_base) return -3;
        tot_E += eng->host_frames[fid].E;
    }
    int tot_N = B * nf_base;

    std::vector<float> e_tgts((size_t)B);
    std::vector<int32_t> ltype((size_t)tot_N), row_ptr((size_t)(tot_N + 1), 0);
    std::vector<int32_t> src((size_t)tot_E), dst((size_t)tot_E), pair_idx((size_t)tot_E);
    std::vector<float> r((size_t)tot_E), inv_r((size_t)tot_E), chi((size_t)tot_E), dchi_dr((size_t)tot_E);
    std::vector<float> u_soa((size_t)tot_E * 3), b2_soa((size_t)tot_E * 5);
    std::vector<float> div0((size_t)tot_N), divp((size_t)tot_N), inv0((size_t)tot_N), invp((size_t)tot_N);
    std::vector<float> f_true((size_t)tot_N * 3);

    int n_off = 0, e_off = 0;
    for (int b = 0; b < B; ++b) {
        const FrameHost& h = eng->host_frames[fids[b]];
        e_tgts[b] = h.e_target_net;
        std::memcpy(ltype.data() + n_off, h.ltype.data(), (size_t)h.N * sizeof(int32_t));
        std::memcpy(div0.data() + n_off, h.div0.data(), (size_t)h.N * sizeof(float));
        std::memcpy(divp.data() + n_off, h.divp.data(), (size_t)h.N * sizeof(float));
        std::memcpy(inv0.data() + n_off, h.inv0.data(), (size_t)h.N * sizeof(float));
        std::memcpy(invp.data() + n_off, h.invp.data(), (size_t)h.N * sizeof(float));
        std::memcpy(f_true.data() + (size_t)n_off * 3, h.f_true.data(), (size_t)h.N * 3 * sizeof(float));
        for (int i = 0; i < h.N; ++i) {
            row_ptr[n_off + i + 1] = e_off + h.row_ptr[i + 1];
        }
        if (h.E > 0) {
            for (int e = 0; e < h.E; ++e) {
                src[e_off + e] = h.src[e] + n_off;
                dst[e_off + e] = h.dst[e] + n_off;
            }
            std::memcpy(pair_idx.data() + e_off, h.pair_idx.data(), (size_t)h.E * sizeof(int32_t));
            std::memcpy(r.data() + e_off, h.r.data(), (size_t)h.E * sizeof(float));
            std::memcpy(inv_r.data() + e_off, h.inv_r.data(), (size_t)h.E * sizeof(float));
            std::memcpy(chi.data() + e_off, h.chi.data(), (size_t)h.E * sizeof(float));
            std::memcpy(dchi_dr.data() + e_off, h.dchi_dr.data(), (size_t)h.E * sizeof(float));
            for (int c = 0; c < 3; ++c)
                std::memcpy(u_soa.data() + (size_t)c * tot_E + e_off, h.u_soa.data() + (size_t)c * h.E, (size_t)h.E * sizeof(float));
            for (int c = 0; c < 5; ++c)
                std::memcpy(b2_soa.data() + (size_t)c * tot_E + e_off, h.b2_soa.data() + (size_t)c * h.E, (size_t)h.E * sizeof(float));
        }
        n_off += h.N;
        e_off += h.E;
    }

    HalfEdgeData hd = build_half_edges(
        tot_N, tot_E, row_ptr.data(),
        tot_E ? src.data() : nullptr, tot_E ? dst.data() : nullptr, tot_E ? pair_idx.data() : nullptr,
        tot_E ? r.data() : nullptr, tot_E ? inv_r.data() : nullptr,
        tot_E ? u_soa.data() : nullptr, tot_E ? chi.data() : nullptr, tot_E ? dchi_dr.data() : nullptr,
        tot_E ? b2_soa.data() : nullptr
    );
    int Eh = hd.E_half;
    if (!eng->ensure_workspace(tot_N, tot_E, Eh)) return -4;

    FrameGPU f;
    f.N = tot_N; f.E = tot_E; f.E_half = Eh; f.B = B; f.N_frame = nf_base; f.e_target_net = e_tgts[0];
    bool ok =
        gpu_upload(f.d_e_tgts, e_tgts.data(), (size_t)B) &&
        gpu_upload(f.d_ltype, ltype.data(), (size_t)tot_N) &&
        gpu_upload(f.d_src, tot_E ? src.data() : nullptr, (size_t)tot_E) &&
        gpu_upload(f.d_row_ptr, row_ptr.data(), (size_t)(tot_N + 1)) &&
        gpu_upload(f.d_rev_e, tot_E ? hd.rev_e.data() : nullptr, (size_t)tot_E) &&
        gpu_upload(f.d_inv_r, tot_E ? inv_r.data() : nullptr, (size_t)tot_E) &&
        gpu_upload(f.d_u, tot_E ? u_soa.data() : nullptr, (size_t)tot_E * 3) &&
        gpu_upload(f.d_chi, tot_E ? chi.data() : nullptr, (size_t)tot_E) &&
        gpu_upload(f.d_dchi_dr, tot_E ? dchi_dr.data() : nullptr, (size_t)tot_E) &&
        gpu_upload(f.d_b2, tot_E ? b2_soa.data() : nullptr, (size_t)tot_E * 5) &&
        gpu_upload(f.d_he_e0, Eh ? hd.he_e0.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_e1, Eh ? hd.he_e1.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_p0, Eh ? hd.he_p0.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_p1, Eh ? hd.he_p1.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_src, Eh ? hd.he_src.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_dst, Eh ? hd.he_dst.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_r, Eh ? hd.he_r.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_inv_r, Eh ? hd.he_inv_r.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_u, Eh ? hd.he_u_soa.data() : nullptr, (size_t)Eh * 3) &&
        gpu_upload(f.d_he_chi, Eh ? hd.he_chi.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_dchi, Eh ? hd.he_dchi.data() : nullptr, (size_t)Eh) &&
        gpu_upload(f.d_he_b2, Eh ? hd.he_b2_soa.data() : nullptr, (size_t)Eh * 5) &&
        gpu_upload(f.d_div0, div0.data(), (size_t)tot_N) &&
        gpu_upload(f.d_divp, divp.data(), (size_t)tot_N) &&
        gpu_upload(f.d_inv0, inv0.data(), (size_t)tot_N) &&
        gpu_upload(f.d_invp, invp.data(), (size_t)tot_N) &&
        gpu_upload(f.d_f_true, f_true.data(), (size_t)tot_N * 3);
    if (!ok) { f.release(); return -5; }
    int fid = (int)eng->frames.size();
    eng->frames.push_back(f);
    return fid;
}

int dpa4c_train_clear_host_cache(void* handle) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng) return -1;
    eng->host_frames.clear();
    eng->host_frames.shrink_to_fit();
    return 0;
}

int dpa4c_train_add_frame_raw(
    void* handle,
    int N,
    float e_target_net,
    double rcut,
    const int32_t* ltype,
    const double* pos,
    const double* cell,
    const float* f_true
) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || N <= 0 || eng->K <= 0) return -1;
    const int K = eng->K;

    double c00 = cell[4] * cell[8] - cell[5] * cell[7];
    double c01 = cell[5] * cell[6] - cell[3] * cell[8];
    double c02 = cell[3] * cell[7] - cell[4] * cell[6];
    double c10 = cell[2] * cell[7] - cell[1] * cell[8];
    double c11 = cell[0] * cell[8] - cell[2] * cell[6];
    double c12 = cell[1] * cell[6] - cell[0] * cell[7];
    double c20 = cell[1] * cell[5] - cell[2] * cell[4];
    double c21 = cell[2] * cell[3] - cell[0] * cell[5];
    double c22 = cell[0] * cell[4] - cell[1] * cell[3];
    double det = cell[0] * c00 + cell[1] * c01 + cell[2] * c02;
    if (std::fabs(det) < 1e-12) return -2;
    double id = 1.0 / det;
    double inv_c[9] = {
        c00 * id, c10 * id, c20 * id,
        c01 * id, c11 * id, c21 * id,
        c02 * id, c12 * id, c22 * id
    };

    int n_rep[3];
    for (int k = 0; k < 3; ++k) {
        double col_n = std::sqrt(inv_c[k]*inv_c[k] + inv_c[3+k]*inv_c[3+k] + inv_c[6+k]*inv_c[6+k]);
        n_rep[k] = (int)std::ceil(rcut / std::max(1.0 / std::max(col_n, 1e-12), 1e-12)) + 1;
    }

    std::vector<double> pw((size_t)N * 3);
    for (int i = 0; i < N; ++i) {
        double x = pos[3*i], y = pos[3*i+1], z = pos[3*i+2];
        double f0 = x*inv_c[0] + y*inv_c[3] + z*inv_c[6];
        double f1 = x*inv_c[1] + y*inv_c[4] + z*inv_c[7];
        double f2 = x*inv_c[2] + y*inv_c[5] + z*inv_c[8];
        f0 -= std::floor(f0); f1 -= std::floor(f1); f2 -= std::floor(f2);
        pw[3*i+0] = f0*cell[0] + f1*cell[3] + f2*cell[6];
        pw[3*i+1] = f0*cell[1] + f1*cell[4] + f2*cell[7];
        pw[3*i+2] = f0*cell[2] + f1*cell[5] + f2*cell[8];
    }

    double max_box = std::sqrt(cell[0]*cell[0] + cell[1]*cell[1] + cell[2]*cell[2])
                   + std::sqrt(cell[3]*cell[3] + cell[4]*cell[4] + cell[5]*cell[5])
                   + std::sqrt(cell[6]*cell[6] + cell[7]*cell[7] + cell[8]*cell[8]);
    double max_s2 = (rcut + max_box) * (rcut + max_box);
    struct Shift { double sx, sy, sz; bool is_zero; };
    std::vector<Shift> shifts;
    for (int ix = -n_rep[0]; ix <= n_rep[0]; ++ix)
        for (int iy = -n_rep[1]; iy <= n_rep[1]; ++iy)
            for (int iz = -n_rep[2]; iz <= n_rep[2]; ++iz) {
                double sx = ix*cell[0] + iy*cell[3] + iz*cell[6];
                double sy = ix*cell[1] + iy*cell[4] + iz*cell[7];
                double sz = ix*cell[2] + iy*cell[5] + iz*cell[8];
                if (sx*sx + sy*sy + sz*sz <= max_s2)
                    shifts.push_back({sx, sy, sz, (ix == 0 && iy == 0 && iz == 0)});
            }

    const double cut2 = rcut * rcut;
    const double s3 = std::sqrt(3.0);
    std::vector<int32_t> row_ptr((size_t)(N + 1), 0);
    std::vector<int32_t> src_v, dst_v, pair_v;
    std::vector<float> r_v, inv_r_v, ux_v, uy_v, uz_v, chi_v, dchi_v;
    std::vector<float> b2_0, b2_1, b2_2, b2_3, b2_4;
    std::vector<double> d0_v((size_t)N, 0.0), dp_v((size_t)N, 0.0);
    size_t est = (size_t)N * 64;
    src_v.reserve(est); dst_v.reserve(est); pair_v.reserve(est);
    r_v.reserve(est); inv_r_v.reserve(est); ux_v.reserve(est); uy_v.reserve(est); uz_v.reserve(est);
    chi_v.reserve(est); dchi_v.reserve(est);
    b2_0.reserve(est); b2_1.reserve(est); b2_2.reserve(est); b2_3.reserve(est); b2_4.reserve(est);

    const int n_sh = (int)shifts.size();
    for (int i = 0; i < N; ++i) {
        double xi = pw[3*i], yi = pw[3*i+1], zi = pw[3*i+2];
        int lti = ltype[i] * K;
        double d0i = 0.0, dpi = 0.0;
        for (int j = 0; j < N; ++j) {
            double bx = pw[3*j] - xi, by = pw[3*j+1] - yi, bz = pw[3*j+2] - zi;
            int pidx = lti + ltype[j];
            for (int si = 0; si < n_sh; ++si) {
                const Shift& sh = shifts[si];
                if (i == j && sh.is_zero) continue;
                double dx = bx + sh.sx, dy = by + sh.sy, dz = bz + sh.sz;
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 > 0.0 && r2 <= cut2) {
                    double r = std::sqrt(r2 + 1e-14);
                    double inv_r = 1.0 / r;
                    double ux = dx * inv_r, uy = dy * inv_r, uz = dz * inv_r;
                    double un2 = ux*ux + uy*uy + uz*uz;
                    double ue = std::min(1.0, std::max(0.0, (rcut - r) / rcut));
                    double se = 1.0 - ue;
                    double ue2 = ue*ue, ue3 = ue2*ue, ue4 = ue2*ue2;
                    double se2 = se*se, se4 = se2*se2;
                    double chi = ue4 * (1.0 + se * (4.0 + se * (10.0 + se * (20.0 + se * 35.0))));
                    double dchi = (-280.0 / rcut) * se4 * ue3;
                    double c2 = chi * chi;
                    d0i += c2; dpi += c2 * c2;

                    src_v.push_back(j); dst_v.push_back(i); pair_v.push_back(pidx);
                    r_v.push_back((float)r); inv_r_v.push_back((float)inv_r);
                    ux_v.push_back((float)ux); uy_v.push_back((float)uy); uz_v.push_back((float)uz);
                    chi_v.push_back((float)chi); dchi_v.push_back((float)dchi);
                    b2_0.push_back((float)(s3 * ux * uy));
                    b2_1.push_back((float)(s3 * uy * uz));
                    b2_2.push_back((float)(0.5 * (3.0 * uz * uz - un2)));
                    b2_3.push_back((float)(s3 * ux * uz));
                    b2_4.push_back((float)(0.5 * s3 * (ux * ux - uy * uy)));
                }
            }
        }
        d0_v[i] = d0i; dp_v[i] = dpi;
        row_ptr[i + 1] = (int32_t)src_v.size();
    }

    int E = (int)src_v.size();
    std::vector<float> u_soa((size_t)E * 3), b2_soa((size_t)E * 5);
    if (E > 0) {
        std::memcpy(u_soa.data() + 0 * E, ux_v.data(), (size_t)E * sizeof(float));
        std::memcpy(u_soa.data() + 1 * E, uy_v.data(), (size_t)E * sizeof(float));
        std::memcpy(u_soa.data() + 2 * E, uz_v.data(), (size_t)E * sizeof(float));
        std::memcpy(b2_soa.data() + 0 * E, b2_0.data(), (size_t)E * sizeof(float));
        std::memcpy(b2_soa.data() + 1 * E, b2_1.data(), (size_t)E * sizeof(float));
        std::memcpy(b2_soa.data() + 2 * E, b2_2.data(), (size_t)E * sizeof(float));
        std::memcpy(b2_soa.data() + 3 * E, b2_3.data(), (size_t)E * sizeof(float));
        std::memcpy(b2_soa.data() + 4 * E, b2_4.data(), (size_t)E * sizeof(float));
    }

    std::vector<int32_t> col_ptr((size_t)(N + 1), 0);
    for (int e = 0; e < E; ++e) col_ptr[src_v[e] + 1] += 1;
    for (int i = 0; i < N; ++i) col_ptr[i + 1] += col_ptr[i];
    std::vector<int32_t> cur(col_ptr.begin(), col_ptr.end());
    std::vector<int32_t> src_e((size_t)E);
    for (int e = 0; e < E; ++e) src_e[cur[src_v[e]]++] = e;

    std::vector<float> div0((size_t)N), divp((size_t)N), inv0((size_t)N), invp((size_t)N);
    for (int i = 0; i < N; ++i) {
        double v0 = std::sqrt(d0_v[i] + 0.25), vp = std::sqrt(dp_v[i] + 0.25);
        div0[i] = (float)v0; divp[i] = (float)vp;
        inv0[i] = (float)(1.0 / v0); invp[i] = (float)(1.0 / vp);
    }

    return dpa4c_train_add_frame(
        handle, N, E, e_target_net,
        ltype,
        E ? src_v.data() : nullptr, E ? dst_v.data() : nullptr, E ? pair_v.data() : nullptr,
        row_ptr.data(), col_ptr.data(), E ? src_e.data() : nullptr,
        E ? r_v.data() : nullptr, E ? inv_r_v.data() : nullptr,
        E ? u_soa.data() : nullptr, E ? chi_v.data() : nullptr, E ? dchi_v.data() : nullptr,
        E ? b2_soa.data() : nullptr,
        div0.data(), divp.data(), inv0.data(), invp.data(),
        f_true
    );
}

int dpa4c_train_eval_frame(void* handle, int fid, float pe, float pf, float* out_scalars) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || fid < 0 || fid >= (int)eng->frames.size()) return -1;
    if (!eng->enqueue_forward_and_loss(eng->frames[fid], pe, pf)) return -2;
    float sc12[N_SCALARS]{};
    if (musaMemcpyAsync(sc12, eng->d_scalars, N_SCALARS * sizeof(float), musaMemcpyDeviceToHost, eng->stream) != musaSuccess) return -3;
    if (musaStreamSynchronize(eng->stream) != musaSuccess) return -4;
    if (out_scalars) {
        out_scalars[0] = sc12[0];
        out_scalars[1] = sc12[8];
        out_scalars[2] = sc12[9];
        out_scalars[3] = sc12[10];
    }
    return 0;
}

int dpa4c_train_step_grads(void* handle, int fid, float pe, float pf, float* out_grads, float* out_scalars) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || fid < 0 || fid >= (int)eng->frames.size()) return -1;
    const FrameGPU& f = eng->frames[fid];
    musaMemsetAsync(eng->d_grad, 0, N_THETA * sizeof(float), eng->stream);
    eng->pf_valid = false;
    if (!eng->enqueue_forward_and_loss(f, pe, pf, true)) return -2;
    if (!eng->enqueue_dual_and_grads(f, 0, 0.0f, 0.9f, 0.999f, 1e-8f, pe)) return -3;
    eng->wait_fit_on_main();
    if (out_grads)
        if (musaMemcpyAsync(out_grads, eng->d_grad, N_THETA * sizeof(float), musaMemcpyDeviceToHost, eng->stream) != musaSuccess) return -4;
    float sc12[N_SCALARS]{};
    if (out_scalars)
        if (musaMemcpyAsync(sc12, eng->d_scalars, N_SCALARS * sizeof(float), musaMemcpyDeviceToHost, eng->stream) != musaSuccess) return -5;
    if (musaStreamSynchronize(eng->stream) != musaSuccess) return -6;
    if (out_scalars) {
        out_scalars[0] = sc12[0];
        out_scalars[1] = sc12[8];
        out_scalars[2] = sc12[9];
        out_scalars[3] = sc12[10];
    }
    return 0;
}

int dpa4c_train_profile_step(void* handle, int fid, float pe, float pf, float lr, double* out_us10) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || fid < 0 || fid >= (int)eng->frames.size()) return -1;
    eng->clean_rad_pf_if_dirty();
    const FrameGPU& f = eng->frames[fid];
    int N = f.N, E = f.E, Eh = f.E_half, Bv = f.B, Nf = f.N_frame, Kv = eng->K;
    int do_adam = 1;
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, ib1 = 10.0f, ib2 = 1000.0f;

    if (!eng->pf_valid) {
        int P = Kv * Kv;
        void* a1[] = { &eng->d_theta, &eng->d_pf_cache, &Kv };
        eng->launch(eng->k1_pf_fwd, P, 1, 1, a1);
        eng->pf_valid = true;
    }
    eng->wait_fit_on_main();
    musaStreamSynchronize(eng->stream);

    // Measure 7 main-stream kernels (0..6) + k5c (7) + stream OVL_WALL (8) + musaGraph GRAPH_WALL (9)!
    musaEvent_t ev[10];
    for (int i = 0; i < 10; ++i) musaEventCreate(&ev[i]);

    musaEventRecord(ev[0], eng->stream);
    eng->launch_k2a(f);
    musaEventRecord(ev[1], eng->stream);

    bool use_ro16 = false;
    if (Bv == 1 && ((N == 1 && eng->has_m2k4m4_n1) || (N >= 2 && N <= 16 && eng->has_m2k4m4_coop))) {
        if (N == 1) {
            void* an1[] = {
                &eng->d_theta, &eng->d_wT,
                (void*)&f.d_row_ptr, (void*)&f.d_src, (void*)&f.d_rev_e, (void*)&f.d_inv_r,
                (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2,
                &eng->d_ephi, (void*)&f.d_ltype,
                (void*)&f.d_div0, (void*)&f.d_divp, (void*)&f.d_inv0, (void*)&f.d_invp,
                &eng->d_mean, &eng->d_inv_std, &eng->d_moments, &eng->d_desc, &eng->d_fc, &eng->d_y_atom, &eng->d_dm, &eng->d_ro_cache,
                (void*)&f.d_f_true, (void*)&f.d_e_tgts, &eng->d_v, &eng->d_sc_acc, &eng->d_sc_cnt, &eng->d_scalars,
                &eng->d_desc_dot, &eng->d_dfc, &eng->d_bm, &eng->d_bmd, &eng->d_ro_acc,
                &pe, &pf, &Bv, &Nf, &N, &E
            };
            eng->launch(eng->m2k4m4_n1, 1, 1, 1, an1);
        } else {
            void* acp[] = {
                &eng->d_theta, &eng->d_wT,
                (void*)&f.d_row_ptr, (void*)&f.d_src, (void*)&f.d_rev_e, (void*)&f.d_inv_r,
                (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2,
                &eng->d_ephi, (void*)&f.d_ltype,
                (void*)&f.d_div0, (void*)&f.d_divp, (void*)&f.d_inv0, (void*)&f.d_invp,
                &eng->d_mean, &eng->d_inv_std, &eng->d_moments, &eng->d_desc, &eng->d_fc, &eng->d_y_atom, &eng->d_dm, &eng->d_ro_cache,
                (void*)&f.d_f_true, (void*)&f.d_e_tgts, &eng->d_v, &eng->d_sc_acc, &eng->d_sc_cnt, &eng->d_scalars,
                &eng->d_desc_dot, &eng->d_dfc, &eng->d_bm, &eng->d_bmd, &eng->d_ro_acc,
                &pe, &pf, &Bv, &Nf, &N, &E,
                &eng->d_bar_cnt, &eng->d_bar_gen
            };
            eng->launch(eng->m2k4m4_coop, N, 1, 1, acp);
        }
        musaEventRecord(ev[2], eng->stream);
        musaEventRecord(ev[3], eng->stream);
        musaEventRecord(ev[4], eng->stream);
    } else {
        if (N <= 112) {
            void* am2_v7[] = { &eng->d_theta, &eng->d_wT, (void*)&f.d_row_ptr, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_b2, &eng->d_ephi, (void*)&f.d_ltype, (void*)&f.d_div0, (void*)&f.d_divp, (void*)&f.d_inv0, (void*)&f.d_invp, &eng->d_mean, &eng->d_inv_std, &eng->d_moments, &eng->d_desc, &eng->d_fc, &eng->d_y_atom, &eng->d_dm, &eng->d_ro_cache, &N, &E };
            eng->launch(eng->m2_v7, N, 1, 1, am2_v7);
        } else {
            void* am2[] = { &eng->d_theta, &eng->d_wT, (void*)&f.d_row_ptr, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_b2, &eng->d_ephi, (void*)&f.d_ltype, (void*)&f.d_div0, (void*)&f.d_divp, (void*)&f.d_inv0, (void*)&f.d_invp, &eng->d_mean, &eng->d_inv_std, &eng->d_moments, &eng->d_desc, &eng->d_fc, &eng->d_y_atom, &eng->d_dm, &N, &E };
            eng->launch(eng->m2_p20_384, N, 1, 1, am2);
        }
        musaEventRecord(ev[2], eng->stream);

        void* a4[] = { (void*)&f.d_row_ptr, (void*)&f.d_src, (void*)&f.d_rev_e, (void*)&f.d_inv_r, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2, &eng->d_ephi, &eng->d_dm, (void*)&f.d_f_true, &eng->d_y_atom, (void*)&f.d_e_tgts, &eng->d_v, &eng->d_sc_acc, &eng->d_sc_cnt, &eng->d_scalars, &pe, &pf, &Bv, &Nf, &N, &E };
        eng->launch((Bv == 1) ? ((N > 112) ? eng->k4_no_sc_256 : eng->k4_no_sc_384) : eng->k4_atom_force_v, N, 1, 1, a4);
        musaEventRecord(ev[3], eng->stream);

        use_ro16 = (N > 72 && N <= 112);
        if (N <= 112) {
            void* am4_v7[] = { &eng->d_theta, &eng->d_wT, (void*)&f.d_row_ptr, (void*)&f.d_src, (void*)&f.d_inv_r, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2, &eng->d_ephi, &eng->d_v, &eng->d_moments, (void*)&f.d_inv0, (void*)&f.d_invp, &eng->d_inv_std, &eng->d_fc, &eng->d_scalars, &eng->d_desc_dot, &eng->d_dfc, &eng->d_bm, &eng->d_bmd, &eng->d_ro_acc, (void*)&f.d_ltype, &N, &E, &Nf, &eng->d_y_atom, (void*)&f.d_e_tgts, &pe, &eng->d_ro_cache };
            eng->launch(use_ro16 ? eng->m4_v7_s16 : eng->m4_v7_s1, N, 1, 1, am4_v7);
        } else {
            void* am4[] = { &eng->d_theta, &eng->d_wT, (void*)&f.d_row_ptr, (void*)&f.d_src, (void*)&f.d_inv_r, (void*)&f.d_u, (void*)&f.d_chi, (void*)&f.d_dchi_dr, (void*)&f.d_b2, &eng->d_ephi, &eng->d_v, &eng->d_moments, (void*)&f.d_inv0, (void*)&f.d_invp, &eng->d_inv_std, &eng->d_fc, &eng->d_scalars, &eng->d_desc_dot, &eng->d_dfc, &eng->d_bm, &eng->d_bmd, &eng->d_ro_acc, (void*)&f.d_ltype, &N, &E, &Nf, &eng->d_y_atom, (void*)&f.d_e_tgts, &pe };
            eng->launch(eng->m4_p20_384, N, 1, 1, am4);
        }
        musaEventRecord(ev[4], eng->stream);
    }

    const Kernel* k6_use = nullptr;
    int H_k6 = 8, n_str = 8;
    eng->pick_k6(Eh, k6_use, H_k6, n_str);
    int Pv = Kv * Kv;
    if (Eh > 0) {
        void* a6[] = {
            &eng->d_theta, &eng->d_pf_cache, (void*)&f.d_he_src, (void*)&f.d_he_dst, (void*)&f.d_he_e1,
            (void*)&f.d_he_p0, (void*)&f.d_he_p1, (void*)&f.d_he_r, (void*)&f.d_he_inv_r,
            (void*)&f.d_he_u, (void*)&f.d_he_chi, (void*)&f.d_he_dchi, (void*)&f.d_he_b2,
            &eng->d_hec, &eng->d_hec_h, &eng->d_v, &eng->d_bm, &eng->d_bmd, &eng->d_rad_acc, &N, &Eh, &Pv, &n_str
        };
        eng->launch(*k6_use, cdiv(Eh, H_k6), 1, 1, a6);
    }
    musaEventRecord(ev[5], eng->stream);
    musaEventRecord(ev[6], eng->stream);
    void* a57[] = {
        &eng->d_theta, &eng->d_pf_cache, &eng->d_rad_acc, &eng->d_ro_acc,
        &eng->d_desc, &eng->d_desc_dot, &eng->d_fc, &eng->d_dfc, &eng->d_scalars,
        &eng->d_grad, &eng->d_wT, &eng->d_adam_m, &eng->d_adam_v,
        &N, &Nf, &Kv, &n_str,
        &do_adam, &lr, &b1, &b2, &ib1, &ib2, &eps
    };
    const Kernel* k57_use = nullptr;
    int k57_gx = 56;
    eng->pick_k57_grid(do_adam, use_ro16, f.B, N, Kv, k57_use, k57_gx);
    eng->launch(*k57_use, k57_gx, 1, 1, a57);
    musaEventRecord(ev[7], eng->stream);
    musaEventRecord(ev[8], eng->stream);

    musaStreamSynchronize(eng->stream);
    for (int i = 0; i < 8; ++i) {
        float ms = 0.0f;
        musaEventElapsedTime(&ms, ev[i], ev[i + 1]);
        out_us10[i] = (double)ms * 1000.0;
    }

    const int n_rep = 20;
    musaEventRecord(ev[0], eng->stream);
    for (int r = 0; r < n_rep; ++r) {
        eng->enqueue_train_step(f, pe, pf, false, 1, lr, b1, b2, eps);
    }
    eng->wait_fit_on_main();
    musaEventRecord(ev[9], eng->stream);
    musaStreamSynchronize(eng->stream);
    float ms_tot = 0.0f;
    musaEventElapsedTime(&ms_tot, ev[0], ev[9]);
    out_us10[8] = (double)ms_tot * 1000.0 / n_rep;

    // Also measure 20-step `musaGraph` capture+replay wall time (`out_us10[9]`)!
    out_us10[9] = 0.0;
    musaGraph_t g = nullptr;
    musaGraphExec_t ge = nullptr;
    if (musaStreamBeginCapture(eng->stream, musaStreamCaptureModeThreadLocal) == musaSuccess) {
        for (int r = 0; r < n_rep; ++r) {
            eng->enqueue_train_step(f, pe, pf, false, 1, lr, b1, b2, eps);
        }
        eng->wait_fit_on_main();
        if (musaStreamEndCapture(eng->stream, &g) == musaSuccess && g) {
            if (musaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == musaSuccess && ge) {
                musaGraphLaunch(ge, eng->stream);
                musaStreamSynchronize(eng->stream);
                musaEventRecord(ev[0], eng->stream);
                musaGraphLaunch(ge, eng->stream);
                musaEventRecord(ev[9], eng->stream);
                musaStreamSynchronize(eng->stream);
                float ms_g = 0.0f;
                musaEventElapsedTime(&ms_g, ev[0], ev[9]);
                out_us10[9] = (double)ms_g * 1000.0 / n_rep;
                musaGraphExecDestroy(ge);
            }
            musaGraphDestroy(g);
        }
    }

    for (int i = 0; i < 10; ++i) musaEventDestroy(ev[i]);
    return 0;
}

int dpa4c_train_run_chunk(
    void* handle,
    int n_steps,
    const int32_t* frame_ids,
    int start_step,
    int decay_steps,
    double start_lr,
    double decay_rate,
    double start_pref_e,
    double limit_pref_e,
    double start_pref_f,
    double limit_pref_f,
    float beta1,
    float beta2,
    float eps,
    int val_fid,
    float* out_trn_scalars,
    float* out_val_scalars,
    double* out_last_lr,
    double* out_last_pe,
    double* out_last_pf
) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || n_steps <= 0) return -1;
    int n_frames = (int)eng->frames.size();

    double lr = start_lr, pe = start_pref_e, pf = start_pref_f;
    int ring_slot = 0;
    bool ring_primed = false;
    for (int s = 0; s < n_steps; ++s) {
        int fid = frame_ids[s];
        if (fid < 0 || fid >= n_frames) return -2;
        int gstep = start_step + s;
        int dec_idx = (decay_steps > 0) ? (gstep / decay_steps) : 0;
        lr = start_lr * std::pow(decay_rate, (double)dec_idx);
        double coef = (start_lr > 0.0) ? (lr / start_lr) : 0.0;
        pe = limit_pref_e * (1.0 - coef) + start_pref_e * coef;
        pf = limit_pref_f * (1.0 - coef) + start_pref_f * coef;

        const FrameGPU& f = eng->frames[fid];
        bool need_sc = (s == n_steps - 1);
        if (!eng->enqueue_train_step(f, (float)pe, (float)pf, need_sc, 1, (float)lr, beta1, beta2, eps)) return -3;
        // Double-buffered pipelined throttling every 64 steps: keeps 64..128 steps (~4.5-9ms) in flight
        // -> immune to 1-2ms host CFS wakeup jitter, ZERO GPU idle drain bubble!
        if (((s + 1) % 64 == 0) && (s + 1 < n_steps)) {
            musaEventRecord(eng->drain_ev[ring_slot], eng->stream);
            if (ring_primed) {
                eng->spin_wait_event(eng->drain_ev[ring_slot ^ 1]);
            }
            ring_slot ^= 1;
            ring_primed = true;
        }
    }

    eng->wait_fit_on_main();
    float trn_sc12[N_SCALARS]{}, val_sc12[N_SCALARS]{};
    if (out_trn_scalars)
        if (musaMemcpyAsync(trn_sc12, eng->d_scalars, N_SCALARS * sizeof(float), musaMemcpyDeviceToHost, eng->stream) != musaSuccess) return -6;
    if (val_fid >= 0 && val_fid < n_frames && out_val_scalars) {
        if (!eng->enqueue_forward_and_loss(eng->frames[val_fid], (float)pe, (float)pf)) return -7;
        if (musaMemcpyAsync(val_sc12, eng->d_scalars, N_SCALARS * sizeof(float), musaMemcpyDeviceToHost, eng->stream) != musaSuccess) return -8;
    }
    eng->spin_sync_stream();

    if (out_trn_scalars) {
        out_trn_scalars[0] = trn_sc12[0]; out_trn_scalars[1] = trn_sc12[8];
        out_trn_scalars[2] = trn_sc12[9]; out_trn_scalars[3] = trn_sc12[10];
    }
    if (val_fid >= 0 && val_fid < n_frames && out_val_scalars) {
        out_val_scalars[0] = val_sc12[0]; out_val_scalars[1] = val_sc12[8];
        out_val_scalars[2] = val_sc12[9]; out_val_scalars[3] = val_sc12[10];
    }
    if (out_last_lr) *out_last_lr = lr;
    if (out_last_pe) *out_last_pe = pe;
    if (out_last_pf) *out_last_pf = pf;
    return 0;
}

int dpa4c_train_run_chunk_pers(
    void* handle,
    int n_steps,
    const int32_t* frame_ids,
    int start_step,
    int decay_steps,
    double start_lr,
    double decay_rate,
    double start_pref_e,
    double limit_pref_e,
    double start_pref_f,
    double limit_pref_f,
    float beta1,
    float beta2,
    float eps,
    int val_fid,
    int G_grid,
    int G_fit,
    float* out_trn_scalars,
    float* out_val_scalars,
    double* out_last_lr,
    double* out_last_pe,
    double* out_last_pf
) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || n_steps <= 0 || !eng->has_pers) return -1;
    eng->clean_rad_pf_if_dirty();
    int n_frames = (int)eng->frames.size();
    eng->wait_fit_on_main();
    if (!eng->sync_pers_tables(n_steps)) return -2;

    if (!eng->pf_valid) {
        int Kv = eng->K, P = Kv * Kv;
        void* a1[] = { &eng->d_theta, &eng->d_pf_cache, &Kv };
        if (!eng->launch(eng->k1_pf_fwd, P, 1, 1, a1)) return -3;
        eng->pf_valid = true;
    }

    std::vector<float> h_sched((size_t)n_steps * 8, 0.0f);
    double lr = start_lr, pe = start_pref_e, pf = start_pref_f;
    for (int s = 0; s < n_steps; ++s) {
        int fid = frame_ids[s];
        if (fid < 0 || fid >= n_frames) return -4;
        int gstep = start_step + s;
        int dec_idx = (decay_steps > 0) ? (gstep / decay_steps) : 0;
        lr = start_lr * std::pow(decay_rate, (double)dec_idx);
        double coef = (start_lr > 0.0) ? (lr / start_lr) : 0.0;
        pe = limit_pref_e * (1.0 - coef) + start_pref_e * coef;
        pf = limit_pref_f * (1.0 - coef) + start_pref_f * coef;
        eng->adam_step += 1;
        float ib1 = (float)(1.0 / (1.0 - std::pow((double)beta1, (double)eng->adam_step)));
        float ib2 = (float)(1.0 / (1.0 - std::pow((double)beta2, (double)eng->adam_step)));
        float* row = h_sched.data() + (size_t)s * 8;
        row[0] = (float)pe; row[1] = (float)pf; row[2] = (float)lr;
        row[3] = ib1; row[4] = ib2;
    }
    if (musaMemcpyAsync(eng->d_sched_fid, frame_ids, (size_t)n_steps * sizeof(int32_t), musaMemcpyHostToDevice, eng->stream) != musaSuccess) return -5;
    if (musaMemcpyAsync(eng->d_sched_f32, h_sched.data(), h_sched.size() * sizeof(float), musaMemcpyHostToDevice, eng->stream) != musaSuccess) return -5;

    int Kv = eng->K;
    int Gv = G_grid;
    int Gfv = G_fit;
    void* ap[] = {
        &eng->d_ws_ptrs, &eng->d_frame_ptrs, &eng->d_frame_dims,
        &eng->d_sched_fid, &eng->d_sched_f32,
        &eng->d_bar_cnt, &eng->d_bar_gen,
        &n_steps, &Kv, &Gv, &Gfv, &beta1, &beta2, &eps
    };
    if (!eng->launch(eng->k_pers_chunk, Gv, 1, 1, ap)) return -6;
    eng->pf_valid = true;

    float trn_sc12[N_SCALARS]{}, val_sc12[N_SCALARS]{};
    if (out_trn_scalars)
        if (musaMemcpyAsync(trn_sc12, eng->d_scalars, N_SCALARS * sizeof(float), musaMemcpyDeviceToHost, eng->stream) != musaSuccess) return -7;
    if (val_fid >= 0 && val_fid < n_frames && out_val_scalars) {
        if (!eng->enqueue_forward_and_loss(eng->frames[val_fid], (float)pe, (float)pf)) return -8;
        if (musaMemcpyAsync(val_sc12, eng->d_scalars, N_SCALARS * sizeof(float), musaMemcpyDeviceToHost, eng->stream) != musaSuccess) return -9;
    }
    eng->spin_sync_stream();

    if (out_trn_scalars) {
        out_trn_scalars[0] = trn_sc12[0]; out_trn_scalars[1] = trn_sc12[8];
        out_trn_scalars[2] = trn_sc12[9]; out_trn_scalars[3] = trn_sc12[10];
    }
    if (val_fid >= 0 && val_fid < n_frames && out_val_scalars) {
        out_val_scalars[0] = val_sc12[0]; out_val_scalars[1] = val_sc12[8];
        out_val_scalars[2] = val_sc12[9]; out_val_scalars[3] = val_sc12[10];
    }
    if (out_last_lr) *out_last_lr = lr;
    if (out_last_pe) *out_last_pe = pe;
    if (out_last_pf) *out_last_pf = pf;
    return 0;
}

int dpa4c_train_get_theta(void* handle, float* out_theta) {
    auto* eng = static_cast<TrainEngine*>(handle);
    if (!eng || !out_theta) return -1;
    eng->wait_fit_on_main();
    eng->spin_sync_stream();
    if (musaMemcpy(out_theta, eng->d_theta, N_THETA * sizeof(float), musaMemcpyDeviceToHost) != musaSuccess) return -2;
    return 0;
}

} // extern "C"
