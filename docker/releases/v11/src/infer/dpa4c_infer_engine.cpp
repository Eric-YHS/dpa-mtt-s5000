// Pure C++17 Stage-2 DPA4C-Nano MTT S5000 Inference + GPU MD Engine (ZERO mublas, ZERO PyTorch!).
// Drives AOT-compiled Triton-MUSA `.mubin` kernels via libmusa.so.1 (`muLaunchKernel`) + libmusart.so
// (`musaGraph` capture & replay), guaranteeing strict FP32 IEEE math + FP64 coords/virial/integrator
// + deterministic FP64 energy/virial reductions + zero VRAM leaks across Run1..Run4.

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
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

typedef int MUresult;
typedef void* MUmodule;
typedef void* MUfunction;
typedef void* MUstream;
typedef uint64_t MUdeviceptr;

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

// Exact CODATA-2018 / LAMMPS `units metal` constants (matches selftest_s5000.py line 56!)
constexpr double FTM2V = 9648.533212331002;
constexpr double MVV2E = 1.0 / FTM2V;
constexpr double BOLTZ = 8.617333262145179e-5;
constexpr double MVV2E_OVER_KB = MVV2E / BOLTZ;

struct Kernel {
    MUmodule mod = nullptr;
    MUfunction fn = nullptr;
    int num_warps = 1;
    int smem = 0;
};

static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

static bool parse_manifest(const std::string& dir, std::vector<std::pair<std::string, std::tuple<std::string, std::string, int, int>>>& out) {
    std::ifstream ifs(dir + "/manifest.json");
    if (!ifs.is_open()) return false;
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string s = ss.str();

    // Lightweight parser for our flat manifest.json:
    //   "key": { "file": "...", "symbol": "...", "num_warps": N, "shared": M, ... }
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
            out.emplace_back(key, std::make_tuple(file, sym, nw, sm));
        }
        pos = end_brace + 1;
    }
    return !out.empty();
}

static bool invert_3x3(const double a[9], double inv[9], double& det_abs, double perp_h[3]) {
    double c00 = a[4] * a[8] - a[5] * a[7];
    double c01 = a[5] * a[6] - a[3] * a[8];
    double c02 = a[3] * a[7] - a[4] * a[6];
    double c10 = a[2] * a[7] - a[1] * a[8];
    double c11 = a[0] * a[8] - a[2] * a[6];
    double c12 = a[1] * a[6] - a[0] * a[7];
    double c20 = a[1] * a[5] - a[2] * a[4];
    double c21 = a[2] * a[3] - a[0] * a[5];
    double c22 = a[0] * a[4] - a[1] * a[3];
    double det = a[0] * c00 + a[1] * c01 + a[2] * c02;
    det_abs = std::fabs(det);
    if (det_abs < 1e-12) return false;
    double id = 1.0 / det;
    // inv = adj(a) / det where a[row*3+col]
    inv[0] = c00 * id; inv[1] = c10 * id; inv[2] = c20 * id;
    inv[3] = c01 * id; inv[4] = c11 * id; inv[5] = c21 * id;
    inv[6] = c02 * id; inv[7] = c12 * id; inv[8] = c22 * id;

    // Cross products of row vectors: b x c = (c00, c01, c02), c x a = (c10, c11, c12), a x b = (c20, c21, c22)
    double n_bc = std::sqrt(c00 * c00 + c01 * c01 + c02 * c02);
    double n_ca = std::sqrt(c10 * c10 + c11 * c11 + c12 * c12);
    double n_ab = std::sqrt(c20 * c20 + c21 * c21 + c22 * c22);
    perp_h[0] = det_abs / std::max(n_bc, 1e-12);
    perp_h[1] = det_abs / std::max(n_ca, 1e-12);
    perp_h[2] = det_abs / std::max(n_ab, 1e-12);
    return true;
}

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
        fprintf(stderr, "[dpa4c] musaMalloc(%zu bytes) failed err=%d\n", count * sizeof(T), (int)err);
        return false;
    }
    return true;
}

struct Engine {
    void* libmusa = nullptr;
    pfn_muModuleLoadData loadData = nullptr;
    pfn_muModuleUnload unloadMod = nullptr;
    pfn_muModuleGetFunction getFunc = nullptr;
    pfn_muLaunchKernel launch = nullptr;
    pfn_muGetErrorString getErr = nullptr;

    musaStream_t stream = nullptr;
    musaEvent_t sync_ev = nullptr;
    musaEvent_t drain_ev[2] = {nullptr, nullptr};
    std::unordered_map<std::string, Kernel> ks;

    // Model weights on GPU (packed float4 spline + float2 pair-FiLM!)
    int K_types = 0;
    int N_bins = 256;
    float inv_h = 256.0f / 6.0f;
    float *d_sp_packed = nullptr, *d_pf_packed = nullptr, *d_pf_t4 = nullptr;
    float *d_wa1 = nullptr, *d_wa2 = nullptr, *d_wp2 = nullptr, *d_te = nullptr;
    float *d_mean = nullptr, *d_inv_std = nullptr;
    float *d_w0T = nullptr, *d_w0 = nullptr, *d_b0 = nullptr;
    float *d_w1T = nullptr, *d_w1 = nullptr, *d_b1 = nullptr;
    float *d_w2T = nullptr, *d_w2 = nullptr, *d_b2 = nullptr;
    float *d_w3 = nullptr, *d_b3 = nullptr;
    double *d_out_bias = nullptr;
    // :v5+:v7 Fast NVT precomputed tables (`g*chi` spline, transposed `sp_t4` + coalesced packed fitting weights)
    float *d_sp_gtilde = nullptr, *d_sp_t4 = nullptr;
    float *d_const468_flat = nullptr, *d_const468_t4 = nullptr;
    float *d_w_ks2[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    float *d_w_ks1[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    float *d_w_ks4[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    float *d_w_ks4_xor[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    float *d_w_ks8[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    float *d_w_ks8_xor[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    // v19 100% compliant 6-term exact-FP32 `fp16x6` `ffmma.m16n16k32` packed weight & bias tables
    int32_t *d_w_fp16x6 = nullptr;
    float *d_b_fp16x6 = nullptr;

    // Atom & MD state on GPU
    int N = 0;
    int N_alloc = 0;
    int CAP = 0;
    size_t nbr_edges_alloc = 0;
    int N_cells_alloc = 0;
    int MPC_alloc = 0;

    double *d_pos = nullptr, *d_vel = nullptr, *d_force = nullptr, *d_pos_ref = nullptr;
    float *d_force_f32 = nullptr;
    int32_t *d_img_box = nullptr, *d_ltype = nullptr;
    double *d_px64 = nullptr, *d_py64 = nullptr, *d_pz64 = nullptr;
    float *d_pfx = nullptr, *d_pfy = nullptr, *d_pfz = nullptr;
    float *d_pos_f4 = nullptr;  // [N, 4] float32 = (pfx, pfy, pfz, bitcast(ltype))
    double *d_cell64 = nullptr, *d_inv_cell64 = nullptr, *d_center64 = nullptr;
    float *d_cell32 = nullptr;
    double *d_mass = nullptr, *d_inv_mass = nullptr;
    float *d_moments = nullptr, *d_desc = nullptr, *d_d_desc = nullptr;
    float *d_dm_aos = nullptr;
    double *d_atom_e = nullptr, *d_atom_vir = nullptr;
    double *d_sum_blk = nullptr, *d_sum_out = nullptr;
    double *d_ke_blk = nullptr, *d_nh_state = nullptr;
    int32_t *d_rebuild = nullptr, *d_overflow = nullptr, *d_reb_cnt = nullptr, *d_step2_cnt = nullptr, *d_gen_flag = nullptr;
    int32_t *h_pinned_flags = nullptr;

    int32_t *d_nbr_aos = nullptr, *d_nbr_cnt = nullptr;
    int32_t *d_act_aos = nullptr, *d_act_cnt = nullptr;
    float *d_act_edge = nullptr;
    int32_t *d_atom_cell = nullptr, *d_cell_cnt = nullptr, *d_cell_atoms = nullptr;

    // Host copies of MD parameters
    double h_cell64[9]{};
    double h_inv_cell64[9]{};
    double h_center64[3]{};
    double h_perp_h[3]{};
    double h_det_abs = 0.0;
    double T_target = 300.0;
    double tdamp = 0.1;
    double dt = 0.0005;
    double skin = 0.6;
    double trigger_half_skin_sq = 0.09;
    double r_verlet_sq = 43.56;
    double ndof = 0.0;
    int is_nvt = 1;
    int use_f64_md = 0;
    int k_check = 1;
    int w0_end = 0;
    int w1_end = 0;
    double h_ke0 = 0.0;
    double h_temp0 = 0.0;
    int md_steps_done = 0;
    int pending_s2_only = 0;
    int use_cell = 0;
    int nx = 1, ny = 1, nz = 1, mpc = 64;
    int n_img_x = 1, n_img_y = 1, n_img_z = 1;

    // Captured MUSA Graphs (k_check chunk & 8*k_check macro chunk)
    musaGraph_t g1 = nullptr;
    musaGraphExec_t g1_exec = nullptr;
    musaGraph_t gk = nullptr;
    musaGraphExec_t gk_exec = nullptr;
    musaGraph_t gmacro = nullptr;
    musaGraphExec_t gmacro_exec = nullptr;
    int gk_len = 0;
    int gk_fused = 0;
    int graph_failed = 0;

    void invalidate_graphs() {
        if (g1_exec) { musaGraphExecDestroy(g1_exec); g1_exec = nullptr; }
        if (g1) { musaGraphDestroy(g1); g1 = nullptr; }
        if (gk_exec) { musaGraphExecDestroy(gk_exec); gk_exec = nullptr; }
        if (gk) { musaGraphDestroy(gk); gk = nullptr; }
        if (gmacro_exec) { musaGraphExecDestroy(gmacro_exec); gmacro_exec = nullptr; }
        if (gmacro) { musaGraphDestroy(gmacro); gmacro = nullptr; }
        gk_len = 0;
        gk_fused = 0;
        graph_failed = 0;
    }

    void wait_event_poll(musaEvent_t ev) {
        if (!ev) { musaStreamSynchronize(stream); return; }
        while (musaEventQuery(ev) == musaErrorNotReady) {
            usleep(10);
        }
    }

    void spin_sync_stream() {
        // Low-CPU polling via musaEventQuery + usleep(10): eliminates BOTH 413ms OS/driver stall AND CFS spin burn!
        if (sync_ev) {
            musaEventRecord(sync_ev, stream);
            wait_event_poll(sync_ev);
        } else {
            musaStreamSynchronize(stream);
        }
    }

    int launch_k(const char* name, int gx, int gy, int gz, void** params) {
        auto it = ks.find(name);
        if (it == ks.end()) {
            fprintf(stderr, "[dpa4c] missing kernel %s\n", name);
            return -1;
        }
        const Kernel& k = it->second;
        MUresult rc = launch(k.fn, gx, gy, gz, 32 * k.num_warps, 1, 1, k.smem, (MUstream)stream, params, nullptr);
        if (rc != 0) {
            const char* es = "unknown";
            if (getErr) getErr(rc, &es);
            fprintf(stderr, "[dpa4c] launch %s failed rc=%d (%s)\n", name, rc, es ? es : "null");
            return -1;
        }
        return 0;
    }

    bool ensure_atom_buffers(int n_req) {
        if (n_req <= N_alloc) return true;
        invalidate_graphs();
        int na = std::max(n_req, 256);
        bool ok = true;
        ok &= gpu_alloc(d_pos, (size_t)na * 3);
        ok &= gpu_alloc(d_vel, (size_t)na * 3);
        ok &= gpu_alloc(d_force, (size_t)na * 3);
        ok &= gpu_alloc(d_force_f32, (size_t)na * 3);
        if (ok) musaMemsetAsync(d_force_f32, 0, (size_t)na * 3 * sizeof(float), stream);
        ok &= gpu_alloc(d_pos_ref, (size_t)na * 3);
        ok &= gpu_alloc(d_img_box, (size_t)na * 3);
        ok &= gpu_alloc(d_ltype, (size_t)na);
        ok &= gpu_alloc(d_px64, (size_t)na);
        ok &= gpu_alloc(d_py64, (size_t)na);
        ok &= gpu_alloc(d_pz64, (size_t)na);
        ok &= gpu_alloc(d_pfx, (size_t)na);
        ok &= gpu_alloc(d_pfy, (size_t)na);
        ok &= gpu_alloc(d_pfz, (size_t)na);
        ok &= gpu_alloc(d_pos_f4, (size_t)4 * na);
        ok &= gpu_alloc(d_moments, (size_t)42 * na);
        ok &= gpu_alloc(d_desc, (size_t)72 * na);
        ok &= gpu_alloc(d_d_desc, (size_t)72 * na);
        if (ok) musaMemsetAsync(d_desc, 0, (size_t)72 * na * sizeof(float), stream);
        ok &= gpu_alloc(d_dm_aos, (size_t)48 * na);
        ok &= gpu_alloc(d_atom_e, (size_t)na);
        ok &= gpu_alloc(d_atom_vir, (size_t)9 * na);
        ok &= gpu_alloc(d_nbr_cnt, (size_t)na);
        ok &= gpu_alloc(d_act_cnt, (size_t)na);
        ok &= gpu_alloc(d_atom_cell, (size_t)3 * na);
        ok &= gpu_alloc(d_sum_blk, (size_t)9 * std::max(256, cdiv(na, 256)));
        ok &= gpu_alloc(d_ke_blk, (size_t)std::max(256, cdiv(na, 64)));
        if (!d_cell64) {
            ok &= gpu_alloc(d_cell64, 9);
            ok &= gpu_alloc(d_inv_cell64, 9);
            ok &= gpu_alloc(d_center64, 3);
            ok &= gpu_alloc(d_cell32, 9);
            ok &= gpu_alloc(d_sum_out, 9);
            ok &= gpu_alloc(d_nh_state, 16);
            ok &= gpu_alloc(d_rebuild, 2);  // [0]=need_rebuild flag, [1]=piggyback reb_cnt in integ_nc
            ok &= gpu_alloc(d_overflow, 1);
            ok &= gpu_alloc(d_reb_cnt, 1);
            ok &= gpu_alloc(d_step2_cnt, 1);
            ok &= gpu_alloc(d_gen_flag, 1);
            if (ok) {
                musaMemsetAsync(d_rebuild, 0, 2 * sizeof(int32_t), stream);
                musaMemsetAsync(d_step2_cnt, 0, sizeof(int32_t), stream);
                musaMemsetAsync(d_gen_flag, 0, sizeof(int32_t), stream);
            }
        }
        if (ok) N_alloc = na;
        return ok;
    }

    bool ensure_nbr_buffers(int n_req, int cap_req) {
        int ca = std::max(cap_req, 64);
        size_t need_edges = (size_t)n_req * (size_t)ca;
        bool ok = true;
        if (need_edges > nbr_edges_alloc || d_nbr_aos == nullptr || d_act_aos == nullptr || d_act_edge == nullptr) {
            invalidate_graphs();
            size_t alloc_edges = std::max(need_edges, (size_t)std::max(n_req, N_alloc) * (size_t)ca);
            ok &= gpu_alloc(d_nbr_aos, alloc_edges);
            ok &= gpu_alloc(d_act_aos, alloc_edges);
            ok &= gpu_alloc(d_act_edge, alloc_edges * 4);
            if (ok) nbr_edges_alloc = alloc_edges;
        }
        return ok;
    }

    bool ensure_cell_buffers(int n_cells, int mpc_req) {
        if (n_cells <= N_cells_alloc && mpc_req <= MPC_alloc && d_cell_cnt != nullptr) return true;
        int nc = std::max(n_cells, 64);
        int mp = std::max(mpc_req, 64);
        bool ok = true;
        ok &= gpu_alloc(d_cell_cnt, (size_t)nc);
        ok &= gpu_alloc(d_cell_atoms, (size_t)nc * mp);
        if (ok) { N_cells_alloc = nc; MPC_alloc = mp; }
        return ok;
    }

    void setup_cell(const double cell9[9], double r_verlet) {
        std::memcpy(h_cell64, cell9, 9 * sizeof(double));
        invert_3x3(h_cell64, h_inv_cell64, h_det_abs, h_perp_h);
        for (int d = 0; d < 3; ++d) {
            h_center64[d] = 0.5 * (h_cell64[d] + h_cell64[3 + d] + h_cell64[6 + d]);
        }
        float cell32[9];
        for (int i = 0; i < 9; ++i) cell32[i] = (float)h_cell64[i];
        musaMemcpyAsync(d_cell64, h_cell64, 9 * sizeof(double), musaMemcpyHostToDevice, stream);
        musaMemcpyAsync(d_inv_cell64, h_inv_cell64, 9 * sizeof(double), musaMemcpyHostToDevice, stream);
        musaMemcpyAsync(d_center64, h_center64, 3 * sizeof(double), musaMemcpyHostToDevice, stream);
        musaMemcpyAsync(d_cell32, cell32, 9 * sizeof(float), musaMemcpyHostToDevice, stream);

        nx = std::max(1, (int)std::floor(h_perp_h[0] / r_verlet));
        ny = std::max(1, (int)std::floor(h_perp_h[1] / r_verlet));
        nz = std::max(1, (int)std::floor(h_perp_h[2] / r_verlet));
        n_img_x = std::max(1, (int)std::ceil(r_verlet / std::max(h_perp_h[0], 1e-6)));
        n_img_y = std::max(1, (int)std::ceil(r_verlet / std::max(h_perp_h[1], 1e-6)));
        n_img_z = std::max(1, (int)std::ceil(r_verlet / std::max(h_perp_h[2], 1e-6)));

        // Use O(N) 27-cell builder whenever min(perp_h) >= r_verlet (NX,NY,NZ >= 1 — verified 11/11 exact across all 9 cases!)
        use_cell = (h_perp_h[0] >= r_verlet && h_perp_h[1] >= r_verlet && h_perp_h[2] >= r_verlet) ? 1 : 0;
        if (use_cell) {
            int n_cells = nx * ny * nz;
            int est = std::max(64, (int)(4.0 * N / std::max(1, n_cells)) + 64);
            mpc = std::max(mpc, est);
        }
    }

    int enqueue_cond_nbr_rebuild(double r_verlet, int force_run, bool skip_clear = false) {
        // Pure GPU-side conditional (or forced) neighbor rebuild — ZERO CPU sync when force_run == 0!
        int n_cells = nx * ny * nz;
        int32_t n_i = N, nx_i = nx, ny_i = ny, nz_i = nz, mpc_i = mpc, cap_i = CAP, f_i = force_run;
        uint64_t p_reb = (uint64_t)d_rebuild, p_pos = (uint64_t)d_pos, p_img = (uint64_t)d_img_box;
        uint64_t p_ref = (uint64_t)d_pos_ref, p_x64 = (uint64_t)d_px64, p_y64 = (uint64_t)d_py64, p_z64 = (uint64_t)d_pz64;
        uint64_t p_f4 = (uint64_t)d_pos_f4, p_lt = (uint64_t)d_ltype;
        uint64_t p_c64 = (uint64_t)d_cell64, p_ic64 = (uint64_t)d_inv_cell64, p_ctr = (uint64_t)d_center64;
        uint64_t p_ac = (uint64_t)d_atom_cell, p_cc = (uint64_t)d_cell_cnt, p_ca = (uint64_t)d_cell_atoms;
        uint64_t p_ovf = (uint64_t)d_overflow, p_nbr = (uint64_t)d_nbr_aos, p_cnt = (uint64_t)d_nbr_cnt;
        double r2_d = r_verlet * r_verlet;

        bool zcc_prezeroed = (N > 1024 && skip_clear && use_cell && force_run == 0 && is_nvt && !use_f64_md && can_use_fused_integ());
        if (use_cell && !zcc_prezeroed) {
            int32_t nc_i = n_cells;
            void* z_p[] = { &p_reb, &p_cc, &nc_i, &f_i };
            if (launch_k("cond_zero_i32_nat", cdiv(n_cells, 128), 1, 1, z_p)) return -1;
        }
        void* w_p[] = {
            &p_reb, &p_pos, &p_img, &p_ref, &p_x64, &p_y64, &p_z64, &p_f4, &p_lt,
            &p_c64, &p_ic64, &p_ctr, &p_ac, &p_cc, &p_ca, &p_ovf,
            &n_i, &nx_i, &ny_i, &nz_i, &mpc_i, &f_i
        };
        if (use_cell && force_run == 0 && !use_f64_md && ks.count("cond_wrap_bin_f32")) {
            if (launch_k("cond_wrap_bin_f32", cdiv(N, 256), 1, 1, w_p)) return -1;
        } else {
            if (launch_k(use_cell ? "cond_wrap_bin_nat" : "cond_wrap_nobin_nat", cdiv(N, 128), 1, 1, w_p)) return -1;
        }

        if (use_cell) {
            uint64_t p_c32 = (uint64_t)d_cell32;
            float r2_f = (float)((r_verlet + 0.005) * (r_verlet + 0.005));
            // Stage-2 v12 Cell-Centric SMEM Neighbor Builder (`cond_nbr_cc2_4`, 51r, 18 blk/SM, -22.5 us on A08-L!):
            //   Active when high cell count & <=26 avg atoms/cell (A08-L: 729 cells, avg=22.5, max=32 <= apb=32, mpc<=192)!
            if (N > 4096 && n_cells >= 384 && mpc <= 192 && (double)N / (double)n_cells <= 38.0
                && (ks.count("cond_nbr_cc2_4") || ks.count("cond_nbr_cc2_384_l8"))) {
                const char* kcc = ((double)N / (double)n_cells <= 26.0 && n_cells >= 512 && ks.count("cond_nbr_cc2_4"))
                    ? "cond_nbr_cc2_4"
                    : (ks.count("cond_nbr_cc2_384_l8") ? "cond_nbr_cc2_384_l8" : "cond_nbr_cc2_4");
                void* cc_p[] = {
                    &p_reb, &p_f4, &p_c32, &p_cc, &p_ca,
                    &p_nbr, &p_cnt, &p_ovf, &r2_f, &n_i, &cap_i, &nx_i, &ny_i, &nz_i, &mpc_i, &f_i
                };
                if (launch_k(kcc, n_cells, 1, 1, cc_p)) return -1;
            } else {
                void* n_p[] = {
                    &p_reb, &p_f4, &p_c32, &p_ac, &p_cc, &p_ca,
                    &p_nbr, &p_cnt, &p_ovf, &r2_f, &n_i, &cap_i, &nx_i, &ny_i, &nz_i, &mpc_i, &f_i
                };
                if (N > 1024 && N <= 4096 && ks.count("cond_nbr_mask_w4")) {
                    if (launch_k("cond_nbr_mask_w4", cdiv(N, 4), 1, 1, n_p)) return -1;
                } else if (N <= 4096) {
                    if (launch_k("cond_nbr_cell_sram_l32", cdiv(N, 4), 1, 1, n_p)) return -1;
                } else {
                    if (launch_k("cond_nbr_cell_sram_l16", cdiv(N, 8), 1, 1, n_p)) return -1;
                }
            }
        } else {
            int32_t ix = n_img_x, iy = n_img_y, iz = n_img_z;
            void* n_p[] = {
                &p_reb, &p_x64, &p_y64, &p_z64, &p_c64, &p_nbr, &p_cnt, &p_ovf,
                &r2_d, &n_i, &cap_i, &ix, &iy, &iz, &f_i
            };
            if (launch_k("cond_nbr_direct_nat", cdiv(N, 128), 1, 1, n_p)) return -1;
        }
        if (N > 1024 && use_cell && (force_run != 0 || !skip_clear)) {
            int32_t nc_i = n_cells;
            void* z_p[] = { &p_reb, &p_cc, &nc_i, &f_i };
            if (launch_k("cond_zero_i32_nat", cdiv(n_cells, 128), 1, 1, z_p)) return -1;
        }
        if (force_run == 0 && !skip_clear) {
            uint64_t p_rc = (uint64_t)d_reb_cnt;
            void* clr_p[] = { &p_reb, &p_rc };
            if (launch_k("cond_clear_reb_nat", 1, 1, 1, clr_p)) return -1;
        }
        return 0;
    }

    int build_neighbors(bool do_wrap, double r_verlet) {
        (void)do_wrap;
        r_verlet_sq = r_verlet * r_verlet;
        if (CAP < 64) {
            double rho = (double)N / std::max(h_det_abs, 1.0);
            int est_cap = (int)(1.55 * (4.0 / 3.0) * 3.14159265 * r_verlet * r_verlet * r_verlet * rho) + 48;
            CAP = std::max(64, ((est_cap + 15) / 16) * 16);
        }

        for (int attempt = 0; attempt < 6; ++attempt) {
            if (!ensure_nbr_buffers(N, CAP)) return -1;
            int n_cells = nx * ny * nz;
            if (use_cell) {
                if (!ensure_cell_buffers(n_cells, mpc)) return -1;
            }
            musaMemsetAsync(d_overflow, 0, sizeof(int32_t), stream);
            if (enqueue_cond_nbr_rebuild(r_verlet, 1)) return -1;

            musaMemcpyAsync(h_pinned_flags, d_overflow, sizeof(int32_t), musaMemcpyDeviceToHost, stream);
            spin_sync_stream();
            if (h_pinned_flags[0] == 0) {
                musaMemsetAsync(d_rebuild, 0, sizeof(int32_t), stream);
                return 0;
            }
            // Overflow: grow CAP and MPC and retry cleanly!
            CAP = ((int)(CAP * 1.5) + 31) / 32 * 32;
            mpc = (int)(mpc * 1.5) + 32;
            invalidate_graphs();
        }
        fprintf(stderr, "[dpa4c] neighbor build overflow after retries (CAP=%d, MPC=%d)\n", CAP, mpc);
        return -2;
    }

    int enqueue_force_eval(bool use_f64_coords, bool compute_virial, bool compute_energy = true) {
        // 100% PURE NATIVE MTGPU PIPELINE: ZERO Triton kernels, ZERO edge_f4, ZERO gather_rev!
        uint64_t px64 = (uint64_t)d_px64, py64 = (uint64_t)d_py64, pz64 = (uint64_t)d_pz64;
        uint64_t pf4 = (uint64_t)d_pos_f4;
        uint64_t pcell = use_f64_coords ? (uint64_t)d_cell64 : (uint64_t)d_cell32;
        uint64_t plt = (uint64_t)d_ltype, pnbr = (uint64_t)d_nbr_aos, pcnt = (uint64_t)d_nbr_cnt;
        uint64_t pact_aos = (uint64_t)d_act_aos, pact_cnt = (uint64_t)d_act_cnt, pact_edge = (uint64_t)d_act_edge;
        uint64_t psp = (uint64_t)d_sp_packed, psp_gt = (uint64_t)d_sp_gtilde, ppf = (uint64_t)d_pf_packed;
        uint64_t pmom = (uint64_t)d_moments;
        int32_t n_i = N, cap_i = CAP, k_i = K_types, nb_i = N_bins;
        float ih_f = inv_h;

        uint64_t pwa1 = (uint64_t)d_wa1, pwa2 = (uint64_t)d_wa2, pwp2 = (uint64_t)d_wp2;
        uint64_t pte = (uint64_t)d_te, pmean = (uint64_t)d_mean, pistd = (uint64_t)d_inv_std;
        uint64_t pdesc = (uint64_t)d_desc, pdm = (uint64_t)d_dm_aos;
        uint64_t pw0T = (uint64_t)d_w0T, pw0 = (uint64_t)d_w0, pb0 = (uint64_t)d_b0;
        uint64_t pw1T = (uint64_t)d_w1T, pw1 = (uint64_t)d_w1, pb1 = (uint64_t)d_b1;
        uint64_t pw2T = (uint64_t)d_w2T, pw2 = (uint64_t)d_w2, pb2 = (uint64_t)d_b2;
        uint64_t pw3 = (uint64_t)d_w3, pb3 = (uint64_t)d_b3, pob = (uint64_t)d_out_bias;
        uint64_t pae = (uint64_t)d_atom_e, pdd = (uint64_t)d_d_desc;

        double rho_now = (double)N / std::max(h_det_abs, 1.0);
        const bool is_tri_c = (std::fabs(h_cell64[1]) < 1e-12 && std::fabs(h_cell64[2]) < 1e-12 && std::fabs(h_cell64[5]) < 1e-12);
        const bool is_xy_c = (is_tri_c && std::fabs(h_cell64[6]) < 1e-12 && std::fabs(h_cell64[7]) < 1e-12);
        const bool is_or_c = (is_xy_c && std::fabs(h_cell64[3]) < 1e-12);
        bool used_ec = false;
        if (!use_f64_coords && !compute_energy && K_types >= 1 && K_types <= 4 && N <= 1024 && (int64_t)N * (int64_t)CAP < 256000000LL && (N > 672 || (d_sp_t4 && d_pf_t4))) {
            // Stage-2 v21 S + G06-M Dispatch (packed-468 XOR-row `M=4` superkernels with `full` & `_ec` fallbacks, 0B spill):
            used_ec = true;
            uint64_t w0p = (uint64_t)d_w_ks8[0], w1p = (uint64_t)d_w_ks8[1], w2p = (uint64_t)d_w_ks8[2];
            uint64_t w2Tp = (uint64_t)d_w_ks8[3], w1Tp = (uint64_t)d_w_ks8[4], w0Tp = (uint64_t)d_w_ks8[5];
            void* sup_p[] = {
                &pf4, &pnbr, &pcnt, &pcell, &psp_gt, &ppf,
                &pwa1, &pwa2, &pwp2, &pte, &pmean, &pistd,
                &w0p, &pb0, &w1p, &pb1, &w2p, &pb2, &pw3, &w2Tp, &w1Tp, &w0Tp,
                &pdm, &pact_aos, &pact_cnt, &n_i, &cap_i, &k_i, &nb_i, &ih_f, &pact_edge
            };
            const double min_h_s4 = std::min({h_perp_h[0], h_perp_h[1], h_perp_h[2]});
            const bool ns_s4 = (min_h_s4 > 2.0 * (6.0 + skin) + 0.25);
            const bool has_t4_s4 = (d_sp_t4 != nullptr && d_pf_t4 != nullptr);
            const bool can_v21_s4 = (has_t4_s4 && d_const468_t4 != nullptr && d_w_ks8_xor[0] != nullptr
                                     && N_bins > 0 && N_bins < (1 << 26) && ks.count("v21_sup_m4_3g_full_ec"));
            uint64_t psp_t4 = (uint64_t)d_sp_t4, ppf_t4 = (uint64_t)d_pf_t4, pc468_t4 = (uint64_t)d_const468_t4;
            const char* ks4 = nullptr;
            if (can_v21_s4) {
                sup_p[4] = &psp_t4;
                sup_p[5] = &pc468_t4;
                w0p = (uint64_t)d_w_ks8_xor[0]; w1p = (uint64_t)d_w_ks8_xor[1]; w2p = (uint64_t)d_w_ks8_xor[2];
                w2Tp = (uint64_t)d_w_ks8_xor[3]; w1Tp = (uint64_t)d_w_ks8_xor[4]; w0Tp = (uint64_t)d_w_ks8_xor[5];
                if (N <= 192) {
                    ks4 = (is_xy_c && ks.count("v21_sup_m4_5g_xy_ns"))
                        ? (ns_s4 ? "v21_sup_m4_5g_xy_ns" : "v21_sup_m4_5g_xy_ec")
                        : (ns_s4 ? "v21_sup_m4_5g_full_ns" : "v21_sup_m4_5g_full_ec");
                } else if (N <= 400) {
                    ks4 = (is_or_c && ks.count("v21_sup_m4_3g_or_ilp_ns"))
                        ? (ns_s4 ? "v21_sup_m4_3g_or_ilp_ns" : "v21_sup_m4_3g_or_ilp_ec")
                        : (ks.count("v21_sup_m4_3g_full_ilp_ns")
                            ? (ns_s4 ? "v21_sup_m4_3g_full_ilp_ns" : "v21_sup_m4_3g_full_ilp_ec")
                            : (ns_s4 ? "v21_sup_m4_3g_full_ns" : "v21_sup_m4_3g_full_ec"));
                } else if (N <= 672) {
                    ks4 = (is_tri_c && ks.count("v21_sup_m4_3g_tri_ilp_ns"))
                        ? (ns_s4 ? "v21_sup_m4_3g_tri_ilp_ns" : "v21_sup_m4_3g_tri_ilp_ec")
                        : (ks.count("v21_sup_m4_3g_full_ilp_ns")
                            ? (ns_s4 ? "v21_sup_m4_3g_full_ilp_ns" : "v21_sup_m4_3g_full_ilp_ec")
                            : (ns_s4 ? "v21_sup_m4_3g_full_ns" : "v21_sup_m4_3g_full_ec"));
                } else {
                    ks4 = (is_xy_c && ks.count("v21_sup_m4_3g_xy_ns"))
                        ? (ns_s4 ? "v21_sup_m4_3g_xy_ns" : "v21_sup_m4_3g_xy_ec")
                        : (ns_s4 ? "v21_sup_m4_3g_full_ns" : "v21_sup_m4_3g_full_ec");
                }
            } else {
                bool use_t4_s4 = (N <= 672 && has_t4_s4);
                if (N <= 192) {
                    ks4 = (is_xy_c && has_t4_s4 && ks.count("sup_m4_g06s_xy_ns"))
                        ? (ns_s4 ? "sup_m4_g06s_xy_ns" : "sup_m4_g06s_xy_ec")
                        : (ns_s4 ? "sup_m4_ks8_u9_12_g06s_ns" : "sup_m4_ks8_u9_12_g06s");
                } else if (N <= 400) {
                    ks4 = (is_or_c && has_t4_s4 && ks.count("sup_m4_a08s_or_ec"))
                        ? "sup_m4_a08s_or_ec"
                        : "sup_m4_ks8_u9_12_a08s";
                } else if (N <= 672) {
                    ks4 = (is_tri_c && has_t4_s4 && ks.count("sup_m4_a01s_tri_opt_ns"))
                        ? (ns_s4 ? "sup_m4_a01s_tri_opt_ns" : "sup_m4_a01s_tri_opt_ec")
                        : (ns_s4 ? "sup_m4_ks8_u9_12_ec_ns" : "sup_m4_ks8_u9_12_ec");
                } else {
                    if (is_xy_c && has_t4_s4 && ks.count("sup_m4_gm_t4_xy_ns")) {
                        ks4 = ns_s4 ? "sup_m4_gm_t4_xy_ns" : "sup_m4_gm_t4_xy_ec";
                        use_t4_s4 = true;
                    } else {
                        ks4 = ns_s4 ? "sup_m4_ks8_u3_4_rr_ns" : "sup_m4_ks8_u3_4_rr_ec";
                    }
                }
                if (use_t4_s4) { sup_p[4] = &psp_t4; sup_p[5] = &ppf_t4; }
            }
            if (launch_k(ks4, cdiv(N, 4), 1, 1, sup_p)) return -1;
        } else if (!use_f64_coords && !compute_energy && K_types >= 1 && K_types <= 4 && N <= 4096) {
            // Stage-2 v21 M + G06-L 1-Kernel 4-in-1 (0B spill, guarded no-self, full-cell fallbacks!):
            //   1025..2016 (A01-M): `v21_m12_{tri,full}_rot_{ns,ec}` (`d_const468_t4`, `d_w_ks4_xor`, cdiv(N, 12))
            //   2017..2688 (A08-M): `v21_flex_{or,full}_u6p2_{ns,ec}` (`d_const468_t4`, `d_w_ks4_xor`, min(168, cdiv(N, 12)))
            //   2689..4096 (G06-L): `v21_ks2_{xy,full}_pack_{ns,ec}` (`d_const468_flat`, `d_w_ks2`, cdiv(N, 16))
            used_ec = true;
            const double min_h_s16 = std::min({h_perp_h[0], h_perp_h[1], h_perp_h[2]});
            const bool ns_s16 = (min_h_s16 > 2.0 * (6.0 + skin) + 0.25);
            const bool can_i32_s16 = ((int64_t)N * (int64_t)CAP < 256000000LL && N_bins > 0 && N_bins < (1 << 26));
            const char* ksup16 = (N <= 2688) ? (ns_s16 ? "sup_m16_ns_4x4_u6_6_ns" : "sup_m16_ns_4x4_u6_6_ec")
                                             : (ns_s16 ? "sup_m16_s_4x4_u3_3_ns" : "sup_m16_s_4x4_u3_3_ec");
            uint64_t w0p = (uint64_t)d_w_ks4[0], w1p = (uint64_t)d_w_ks4[1], w2p = (uint64_t)d_w_ks4[2];
            uint64_t w2Tp = (uint64_t)d_w_ks4[3], w1Tp = (uint64_t)d_w_ks4[4], w0Tp = (uint64_t)d_w_ks4[5];
            void* sup_p[] = {
                &pf4, &pnbr, &pcnt, &pcell, &psp_gt, &ppf,
                &pwa1, &pwa2, &pwp2, &pte, &pmean, &pistd,
                &w0p, &pb0, &w1p, &pb1, &w2p, &pb2, &pw3, &w2Tp, &w1Tp, &w0Tp,
                &pdm, &pact_aos, &pact_cnt, &n_i, &cap_i, &k_i, &nb_i, &ih_f, &pact_edge
            };
            if (can_i32_s16 && N <= 2016 && d_sp_t4 && d_const468_t4 && d_w_ks4_xor[0] && ks.count("v21_m12_full_rot_ec")) {
                uint64_t psp4 = (uint64_t)d_sp_t4, pc468 = (uint64_t)d_const468_t4;
                sup_p[4] = &psp4; sup_p[5] = &pc468;
                w0p = (uint64_t)d_w_ks4_xor[0]; w1p = (uint64_t)d_w_ks4_xor[1]; w2p = (uint64_t)d_w_ks4_xor[2];
                w2Tp = (uint64_t)d_w_ks4_xor[3]; w1Tp = (uint64_t)d_w_ks4_xor[4]; w0Tp = (uint64_t)d_w_ks4_xor[5];
                const char* km12 = (is_tri_c && ks.count("v21_m12_tri_rot_ns"))
                    ? (ns_s16 ? "v21_m12_tri_rot_ns" : "v21_m12_tri_rot_ec")
                    : (ns_s16 ? "v21_m12_full_rot_ns" : "v21_m12_full_rot_ec");
                if (launch_k(km12, cdiv(N, 12), 1, 1, sup_p)) return -1;
            } else if (can_i32_s16 && N <= 2016 && d_sp_t4 && d_pf_t4 && ks.count("sup_m12_2g_t4_ns")) {
                uint64_t psp4 = (uint64_t)d_sp_t4, ppf4 = (uint64_t)d_pf_t4;
                sup_p[4] = &psp4; sup_p[5] = &ppf4;
                if (launch_k(ns_s16 ? "sup_m12_2g_t4_ns" : "sup_m12_2g_t4_ec", cdiv(N, 12), 1, 1, sup_p)) return -1;
            } else if (can_i32_s16 && N <= 2688 && d_sp_t4 && d_const468_t4 && d_w_ks4_xor[0] && ks.count("v21_flex_full_u6p2_ec")) {
                uint64_t psp4 = (uint64_t)d_sp_t4, pc468 = (uint64_t)d_const468_t4;
                sup_p[4] = &psp4; sup_p[5] = &pc468;
                w0p = (uint64_t)d_w_ks4_xor[0]; w1p = (uint64_t)d_w_ks4_xor[1]; w2p = (uint64_t)d_w_ks4_xor[2];
                w2Tp = (uint64_t)d_w_ks4_xor[3]; w1Tp = (uint64_t)d_w_ks4_xor[4]; w0Tp = (uint64_t)d_w_ks4_xor[5];
                const char* kflx = (is_or_c && ks.count("v21_flex_or_u6p2_ns"))
                    ? (ns_s16 ? "v21_flex_or_u6p2_ns" : "v21_flex_or_u6p2_ec")
                    : (ns_s16 ? "v21_flex_full_u6p2_ns" : "v21_flex_full_u6p2_ec");
                if (launch_k(kflx, std::min(168, cdiv(N, 12)), 1, 1, sup_p)) return -1;
            } else if (can_i32_s16 && N <= 2688 && d_sp_t4 && d_pf_t4 && ks.count("sup_m12_16_flex_ns")) {
                uint64_t psp4 = (uint64_t)d_sp_t4, ppf4 = (uint64_t)d_pf_t4;
                sup_p[4] = &psp4; sup_p[5] = &ppf4;
                const bool use_or_sr = (is_or_c && d_w_ks4_xor[0] != nullptr && ks.count("sup_m12_16_flex_or_ns"));
                if (use_or_sr) {
                    w0p = (uint64_t)d_w_ks4_xor[0]; w1p = (uint64_t)d_w_ks4_xor[1]; w2p = (uint64_t)d_w_ks4_xor[2];
                    w2Tp = (uint64_t)d_w_ks4_xor[3]; w1Tp = (uint64_t)d_w_ks4_xor[4]; w0Tp = (uint64_t)d_w_ks4_xor[5];
                }
                const char* kflx = use_or_sr
                    ? (ns_s16 ? "sup_m12_16_flex_or_ns" : "sup_m12_16_flex_or_ec")
                    : (ns_s16 ? "sup_m12_16_flex_ns" : "sup_m12_16_flex_ec");
                if (launch_k(kflx, 168, 1, 1, sup_p)) return -1;
            } else if (can_i32_s16 && N > 2688 && d_sp_t4 && d_const468_t4 && d_w_ks2[0] && ks.count("v21_ks2_full_pack_ec")) {
                uint64_t psp4 = (uint64_t)d_sp_t4, pc468 = (uint64_t)d_const468_t4;
                sup_p[4] = &psp4; sup_p[5] = &pc468;
                w0p = (uint64_t)d_w_ks2[0]; w1p = (uint64_t)d_w_ks2[1]; w2p = (uint64_t)d_w_ks2[2];
                w2Tp = (uint64_t)d_w_ks2[3]; w1Tp = (uint64_t)d_w_ks2[4]; w0Tp = (uint64_t)d_w_ks2[5];
                const char* kk2 = (is_xy_c && ks.count("v21_ks2_xy_pack_ns"))
                    ? (ns_s16 ? "v21_ks2_xy_pack_ns" : "v21_ks2_xy_pack_ec")
                    : (ns_s16 ? "v21_ks2_full_pack_ns" : "v21_ks2_full_pack_ec");
                if (launch_k(kk2, cdiv(N, 16), 1, 1, sup_p)) return -1;
            } else if (can_i32_s16 && N > 2688 && d_w_ks2[0] && !ks.count("v21_ks2_full_pack_ec") && ks.count("sup_m16_s_k2_ns")) {
                w0p = (uint64_t)d_w_ks2[0]; w1p = (uint64_t)d_w_ks2[1]; w2p = (uint64_t)d_w_ks2[2];
                w2Tp = (uint64_t)d_w_ks2[3]; w1Tp = (uint64_t)d_w_ks2[4]; w0Tp = (uint64_t)d_w_ks2[5];
                const char* kk2 = (is_xy_c && ks.count("sup_m16_s_k2_xy_ns"))
                    ? (ns_s16 ? "sup_m16_s_k2_xy_ns" : "sup_m16_s_k2_xy_ec")
                    : (ns_s16 ? "sup_m16_s_k2_ns" : "sup_m16_s_k2_ec");
                if (launch_k(kk2, cdiv(N, 16), 1, 1, sup_p)) return -1;
            } else {
                if (launch_k(ksup16, cdiv(N, 16), 1, 1, sup_p)) return -1;
            }
        } else if (!use_f64_coords && !compute_energy) {
            // Stage-2 v14 (v9 Release) L-Scale Dispatch (A01-L 15552, A08-L 16384) + K_types > 4 fallback:
            //   A01-L & A08-L: `p1_v10_ec_cs_ls` (cell_in_smem=True, 133r, 7b/SM, LS_REORD_T) + `rfr_m16_4x4_ks4_u3_3` (ld_g4 + pf_w=1, 59r, 5b/SM, LSOPT_T!)
            int es1 = (N <= 2500) ? 16 : 8;
            int apb1 = 128 / es1;
            bool use_p1_ec = (N > 2500 && K_types <= 4 && d_sp_gtilde != nullptr);
            const bool can_bt = ((N & 15) == 0 && K_types <= 8 && d_w_ks4[0] != nullptr);
            const double min_h_p1 = std::min({h_perp_h[0], h_perp_h[1], h_perp_h[2]});
            const bool no_self_p1 = (min_h_p1 > 2.0 * (6.0 + skin) + 0.25);
            if (use_p1_ec) {
                used_ec = true;
                void* p1_p[] = { &pf4, &pnbr, &pcnt, &pcell, &psp_gt, &ppf, &pmom, &pact_aos, &pact_edge, &pact_cnt, &n_i, &cap_i, &k_i, &nb_i, &ih_f };
                const bool can_l2a64 = (can_bt && (N & 63) == 0 && (CAP & 3) == 0 && ks.count("p1_v20_l2a64_str_ns"));
                const bool can_i32_p1 = ((int64_t)N * (int64_t)CAP < 256000000LL && N_bins > 0 && N_bins < (1 << 26));
                const bool can_v21_a32l4 = (can_bt && can_i32_p1 && (N & 31) == 0 && K_types <= 4 && ks.count("p1_v21_l_a32l4_full_ns"));
                const bool can_v20_l = (can_bt && can_i32_p1 && (N & 63) == 0 && (CAP & 3) == 0 && ks.count("p1_v20_l_full_ns"));
                const bool can_v29_a32 = (can_bt && can_i32_p1 && (N & 31) == 0 && cdiv(N, 32) <= 504 && ks.count("p1_v29_a32_k2_sc_ns"));
                if (can_v21_a32l4) {
                    const char* kp1 = is_or_c
                        ? (no_self_p1 ? "p1_v21_l_a32l4_or_ns" : "p1_v21_l_a32l4_or_rc")
                        : (is_tri_c ? (no_self_p1 ? "p1_v21_l_a32l4_tri_ns" : "p1_v21_l_a32l4_tri_rc")
                                    : (no_self_p1 ? "p1_v21_l_a32l4_full_ns" : "p1_v21_l_a32l4_full_rc"));
                    if (launch_k(kp1, cdiv(N, 32), 1, 1, p1_p)) return -1;
                } else if (can_v20_l) {
                    const char* kp1 = is_or_c
                        ? (no_self_p1 ? "p1_v20_l_or_ns" : "p1_v20_l_or_rc")
                        : (is_tri_c ? (no_self_p1 ? "p1_v20_l_tri_ns" : "p1_v20_l_tri_rc")
                                    : (no_self_p1 ? "p1_v20_l_full_ns" : "p1_v20_l_full_rc"));
                    if (launch_k(kp1, cdiv(N, 64), 1, 1, p1_p)) return -1;
                } else if (can_v29_a32) {
                    const char* kp1 = no_self_p1 ? "p1_v29_a32_k2_sc_ns" : "p1_v29_a32_k2_sc_rc";
                    if (launch_k(kp1, cdiv(N, 32), 1, 1, p1_p)) return -1;
                } else if (can_l2a64) {
                    const char* kp1 = (can_i32_p1 && ks.count("p1_v26_fi32_ns"))
                        ? (no_self_p1 ? "p1_v26_fi32_ns" : "p1_v26_fi32_rc")
                        : (no_self_p1 ? "p1_v20_l2a64_str_ns" : "p1_v20_l2a64_str_rc");
                    if (launch_k(kp1, cdiv(N, 64), 1, 1, p1_p)) return -1;
                } else {
                    const char* kp1 = can_bt ? (no_self_p1 ? "p1_v16_bt_ns" : "p1_v16_bt_rc") : "p1_v10_ec_cs_ls";
                    if (launch_k(kp1, cdiv(N, 16), 1, 1, p1_p)) return -1;
                }
            } else {
                const char* k1 = (es1 == 16) ? "p1_nat_e16_f32" : "p1_nat_e8_f32";
                void* p1_p[] = { &pf4, &pnbr, &pcnt, &pcell, &psp, &ppf, &pmom, &pact_aos, &pact_cnt, &n_i, &cap_i, &k_i, &nb_i, &ih_f };
                if (launch_k(k1, cdiv(N, apb1), 1, 1, p1_p)) return -1;
            }

            if (use_p1_ec && can_bt && (N & 31) == 0 && K_types <= 8 && d_w_fp16x6 != nullptr && d_b_fp16x6 != nullptr && ks.count("rfr_fp16x6_m32_4b")) {
                // 100% compliant 6-term exact-FP32 `fp16x6` `ffmma.m16n16k32` `rfr` (wave-optimal 3b vs 4b/SM!)
                uint64_t pwx6 = (uint64_t)d_w_fp16x6, pbx6 = (uint64_t)d_b_fp16x6;
                void* rfr_p[] = {
                    &pmom, &plt, &pwa1, &pwa2, &pwp2, &pte, &pmean, &pistd,
                    &pwx6, &pbx6, &pwx6, &pbx6, &pwx6, &pbx6, &pw3, &pwx6, &pwx6, &pwx6,
                    &pdm, &n_i, &k_i
                };
                const int g32 = cdiv(N, 32);
                const bool use_3b = (cdiv(g32, 168) <= cdiv(g32, 224)) && ks.count("rfr_fp16x6_m32_3b");
                if (launch_k(use_3b ? "rfr_fp16x6_m32_3b" : "rfr_fp16x6_m32_4b", g32, 1, 1, rfr_p)) return -1;
            } else if (K_types <= 8 && d_w_ks4[0] != nullptr) {
                uint64_t w0p = (uint64_t)d_w_ks4[0], w1p = (uint64_t)d_w_ks4[1], w2p = (uint64_t)d_w_ks4[2];
                uint64_t w2Tp = (uint64_t)d_w_ks4[3], w1Tp = (uint64_t)d_w_ks4[4], w0Tp = (uint64_t)d_w_ks4[5];
                void* rfr_p[] = {
                    &pmom, &plt, &pwa1, &pwa2, &pwp2, &pte, &pmean, &pistd,
                    &w0p, &pb0, &w1p, &pb1, &w2p, &pb2, &pw3, &w2Tp, &w1Tp, &w0Tp,
                    &pdm, &n_i, &k_i
                };
                const char* krfr = (use_p1_ec && can_bt)
                    ? ((rho_now >= 0.068 && ks.count("rfr_v16_bt_bopt")) ? "rfr_v16_bt_bopt" : "rfr_v16_bt")
                    : "rfr_m16_4x4_ks4_u3_3";
                if (launch_k(krfr, cdiv(N, 16), 1, 1, rfr_p)) return -1;
            } else if (K_types <= 8 && d_w_ks1[0] != nullptr) {
                uint64_t w0p = (uint64_t)d_w_ks1[0], w1p = (uint64_t)d_w_ks1[1], w2p = (uint64_t)d_w_ks1[2];
                uint64_t w2Tp = (uint64_t)d_w_ks1[3], w1Tp = (uint64_t)d_w_ks1[4], w0Tp = (uint64_t)d_w_ks1[5];
                void* rfr_p[] = {
                    &pmom, &plt, &pwa1, &pwa2, &pwp2, &pte, &pmean, &pistd,
                    &w0p, &pb0, &w1p, &pb1, &w2p, &pb2, &pw3, &w2Tp, &w1Tp, &w0Tp,
                    &pdm, &n_i, &k_i
                };
                if (launch_k("rfr_1x4_ks1_u8p2", cdiv(N, 16), 1, 1, rfr_p)) return -1;
            } else {
                void* rof_p[] = { &pmom, &plt, &pwa1, &pwa2, &pwp2, &pte, &pmean, &pistd, &pdesc, &n_i };
                if (launch_k("rof_shfl_32", cdiv(N, 32), 1, 1, rof_p)) return -1;
                void* fit_p[] = {
                    &pdesc, &pw0, &pb0, &pw1, &pb1, &pw2, &pb2, &pw3, &pb3,
                    &plt, &pob, &pw2T, &pw1T, &pw0T, &pdd, &pae, &n_i
                };
                if (launch_k("fit_ks4_mg_m16_u3_sram", cdiv(N, 16), 1, 1, fit_p)) return -1;
                void* rob_p[] = { &pmom, &pdd, &pwa1, &pwa2, &pwp2, &pistd, &pdm, &n_i };
                if (launch_k("roba_lr_32", cdiv(N, 32), 1, 1, rob_p)) return -1;
            }
        } else {
            // Full FP64 / energy path (SP, NVE, audit captures)
            if (use_f64_coords) {
                void* p1_p[] = { &px64, &py64, &pz64, &plt, &pnbr, &pcnt, &pcell, &psp, &ppf, &pmom, &n_i, &cap_i, &k_i, &nb_i, &ih_f };
                if (launch_k("p1_nat_e8_f64", cdiv(N, 16), 1, 1, p1_p)) return -1;
            } else {
                int es1 = (N <= 1024) ? 32 : ((N <= 4096) ? 16 : 8);
                int apb1 = 128 / es1;
                const char* k1 = (es1 == 32) ? "p1_nat_e32_f32" : ((es1 == 16) ? "p1_nat_e16_f32" : "p1_nat_e8_f32");
                void* p1_p[] = { &pf4, &pnbr, &pcnt, &pcell, &psp, &ppf, &pmom, &pact_aos, &pact_cnt, &n_i, &cap_i, &k_i, &nb_i, &ih_f };
                if (launch_k(k1, cdiv(N, apb1), 1, 1, p1_p)) return -1;
            }

            void* rof_p[] = { &pmom, &plt, &pwa1, &pwa2, &pwp2, &pte, &pmean, &pistd, &pdesc, &n_i };
            if (launch_k(N <= 4096 ? "rof_nat_64" : "rof_nat_128", cdiv(N, N <= 4096 ? 64 : 128), 1, 1, rof_p)) return -1;

            void* fit_p[] = {
                &pdesc, &pw0, &pb0, &pw1, &pb1, &pw2, &pb2, &pw3, &pb3,
                &plt, &pob, &pw2T, &pw1T, &pw0T, &pdd, &pae, &n_i
            };
            const char* fit_k = (N <= 1024)
                ? (compute_energy ? "fit_ks16_v4_m4_e" : "fit_ks16_v4_m4_noe")
                : (compute_energy ? "fit_ks4_m16_e" : "fit_ks4_m16_noe");
            int fit_m = (N <= 1024) ? 4 : 16;
            if (launch_k(fit_k, cdiv(N, fit_m), 1, 1, fit_p)) return -1;

            void* rob_p[] = { &pmom, &pdd, &pwa1, &pwa2, &pwp2, &pistd, &pdm, &n_i };
            if (launch_k("roba_nat_4t", cdiv(N, 64), 1, 1, rob_p)) return -1;
        }

        // 5. Native Single-Pass Symmetric Pass 2 (Full-list FP64 for SP/NVE/audit; ZERO-DIVERGENCE Active Half-List FP32 for fast NVT!)
        uint64_t pfrc = (uint64_t)d_force, pfrc32 = (uint64_t)d_force_f32, pvir = (uint64_t)d_atom_vir;
        if (use_f64_coords) {
            int es = (N <= 4096) ? 16 : 8;
            int apb = 128 / es;
            const char* k2 = compute_virial
                ? (es == 16 ? "p2s_nat_e16_f64_vir" : "p2s_nat_e8_f64_vir")
                : (es == 16 ? "p2s_nat_e16_f64_novir" : "p2s_nat_e8_f64_novir");
            void* p2_p[] = { &px64, &py64, &pz64, &plt, &pnbr, &pcnt, &pcell, &psp, &ppf, &pdm, &pfrc, &pvir, &n_i, &cap_i, &k_i, &nb_i, &ih_f };
            if (launch_k(k2, cdiv(N, apb), 1, 1, p2_p)) return -1;
        } else if (used_ec) {
            // Stage-2 v16 All-9-Scale + Thin-Slab Guarded Pass-2 Symmetric Dispatch (0B spill, zero UB, i64 fallback for huge N!):
            const char* k2 = nullptr;
            int apb = 16;
            const bool has_t4 = (d_sp_t4 != nullptr && d_pf_t4 != nullptr);
            const double min_h = std::min({h_perp_h[0], h_perp_h[1], h_perp_h[2]});
            const bool no_self_img = (min_h > 2.0 * (6.0 + skin) + 0.25);
            const bool can_i32_p2 = ((int64_t)N * 48LL < 2000000000LL && (int64_t)N * (int64_t)CAP < 256000000LL && N_bins > 0 && N_bins < (1 << 26));
            bool use_t4 = has_t4;
            if (has_t4) {
                if (can_i32_p2 && ks.count("p2s_v16_trim_e4_nb")) {
                    if (N <= 192 && ks.count("p2s_v18_dl32_e16_nb")) {
                        k2 = no_self_img ? "p2s_v18_dl32_e16_nb" : "p2s_v18_dl32_e16_rc"; apb = 1;
                    } else if (N <= 192) {
                        k2 = no_self_img ? "p2s_v16_b32_e16_nb" : "p2s_v16_b32_e16_rc"; apb = 8;
                    } else if (N <= 400 && ks.count("p2s_v21_dl128_e64_ub0_rc")) {
                        k2 = no_self_img ? "p2s_v21_dl128_e64_ub0_nb" : "p2s_v21_dl128_e64_ub0_rc"; apb = 1;
                    } else if (N <= 400 && ks.count("p2s_v19_dl128_e64_rc")) {
                        k2 = no_self_img ? "p2s_v19_dl128_e64_nb" : "p2s_v19_dl128_e64_rc"; apb = 1;
                    } else if (N <= 672 && ks.count("p2s_v21_s2p_e32_nb")) {
                        k2 = no_self_img ? "p2s_v21_s2p_e32_nb" : "p2s_v21_s2p_e32_rc"; apb = 4;
                    } else if (N <= 672 && ks.count("p2s_v16_trim_e32_nb")) {
                        k2 = no_self_img ? "p2s_v16_trim_e32_nb" : "p2s_v16_trim_e32_rc"; apb = 4;
                    } else if (N <= 672 && ks.count("p2s_v19_tr192_e32_nb")) {
                        k2 = no_self_img ? "p2s_v19_tr192_e32_nb" : "p2s_v19_tr192_e32_rc"; apb = 6;
                    } else if (N <= 1024 && ks.count("p2s_v21_dl128_e16_nb")) {
                        k2 = no_self_img ? "p2s_v21_dl128_e16_nb" : "p2s_v21_dl128_e16_rc"; apb = 4;
                    } else if (N <= 1024 && ks.count("p2s_v16_e16a4_nb")) {
                        k2 = no_self_img ? "p2s_v16_e16a4_nb" : "p2s_v16_e16a4_rc"; apb = 4;
                    } else if (N <= 1024) {
                        k2 = no_self_img ? "p2s_v16_b32_e16_nb" : "p2s_v16_b32_e16_rc"; apb = 8;
                    } else if (N <= 2688) {
                        if (rho_now >= 0.075 && ks.count("p2s_v16_trim_e16_nol1p_nb")) {
                            k2 = no_self_img ? "p2s_v16_trim_e16_nol1p_nb" : "p2s_v16_trim_e16_nol1p_rc"; apb = 8;
                        } else {
                            k2 = no_self_img ? "p2s_v16_trim_e16_nb" : "p2s_v16_trim_e16_rc"; apb = 8;
                        }
                    } else if (N <= 4096 && ks.count("p2s_v21_s2p_e8_ub0_nb")) {
                        k2 = no_self_img ? "p2s_v21_s2p_e8_ub0_nb" : "p2s_v21_s2p_e8_ub0_rc"; apb = 16;
                    } else if (N <= 4096) {
                        k2 = no_self_img ? "p2s_v16_trim_e8_nb" : "p2s_v16_trim_e8_rc"; apb = 16;
                    } else {
                        if (rho_now >= 0.075 && ks.count("p2s_v16_trim_e4_nol1p_nb")) {
                            k2 = no_self_img ? "p2s_v16_trim_e4_nol1p_nb" : "p2s_v16_trim_e4_nol1p_rc"; apb = 32;
                        } else {
                            k2 = no_self_img ? "p2s_v16_trim_e4_nb" : "p2s_v16_trim_e4_rc"; apb = 32;
                        }
                    }
                } else {
                    if (N <= 400) {
                        k2 = "p2s_v14_dual_e32_noz"; apb = 4;
                    } else if (N <= 2688) {
                        k2 = no_self_img ? "p2s_v14_dual_e16_nb" : "p2s_v14_dual_e16_noz"; apb = 8;
                    } else if (N <= 4096) {
                        k2 = no_self_img ? "p2s_v14_dual_e8_nb" : "p2s_v14_dual_e8_rc"; apb = 16;
                    } else {
                        k2 = no_self_img ? "p2s_v15_pf_e4_nb" : "p2s_v15_pf_e4_rc"; apb = 32;
                    }
                }
            } else {
                use_t4 = false;
                if (N <= 2688) {
                    k2 = "p2s_v11_jit_128_e16"; apb = 8;
                } else if (N <= 4096 || rho_now >= 0.068) {
                    k2 = "p2s_v11_jit_128_e8"; apb = 16;
                } else {
                    k2 = "p2s_v11_jit_128_e4"; apb = 32;
                }
            }
            uint64_t psp_p2 = use_t4 ? (uint64_t)d_sp_t4 : psp_gt;
            uint64_t ppf_p2 = use_t4 ? (uint64_t)d_pf_t4 : ppf;
            void* p2_p[] = { &plt, &pact_aos, &pact_edge, &pact_cnt, &psp_p2, &ppf_p2, &pdm, &pfrc32, &n_i, &cap_i, &k_i, &nb_i, &ih_f };
            if (launch_k(k2, cdiv(N, apb), 1, 1, p2_p)) return -1;
        } else if (compute_energy || compute_virial) {
            const char* k2 = compute_virial ? "p2s_nat_e1_f32_vir" : "p2s_nat_e1_f32_novir";
            void* p2_p[] = { &pf4, &pnbr, &pcnt, &pcell, &psp, &ppf, &pdm, &pfrc, &pvir, &n_i, &cap_i, &k_i, &nb_i, &ih_f };
            if (launch_k(k2, cdiv(N, 64), 1, 1, p2_p)) return -1;
        } else {
            // Safe arbitrary-K_types fallback (K_types > 4): active half-list Pass-2
            int es = (N <= 600) ? 32 : ((N <= 2500) ? 16 : ((N <= 4096 || rho_now >= 0.068) ? 8 : 4));
            int apb = 128 / es;
            const char* k2 = (es == 32) ? "p2s_gtilde_nostash_e32"
                           : ((es == 16) ? "p2s_gtilde_nostash_e16"
                           : ((es == 8) ? "p2s_gtilde_nostash_e8" : "p2s_gtilde_nostash_e4"));
            void* p2_p[] = { &pf4, &pact_aos, &pact_cnt, &pcell, &psp_gt, &ppf, &pdm, &pfrc32, &pvir, &n_i, &cap_i, &k_i, &nb_i, &ih_f };
            if (launch_k(k2, cdiv(N, apb), 1, 1, p2_p)) return -1;
        }
        return 0;
    }

    int reduce_fp64(uint64_t src_ptr, int stride, int n_cols, double* host_out) {
        int32_t n_i = N;
        int32_t n_blks = cdiv(N, 256);
        uint64_t pblk = (uint64_t)d_sum_blk, pout = (uint64_t)d_sum_out;
        void* s1_p[] = { &src_ptr, &pblk, &n_i, &n_blks };
        if (launch_k(stride == 1 ? "fp64_sum1_s1_nat" : "fp64_sum1_s9_nat", n_blks, n_cols, 1, s1_p)) return -1;
        void* s2_p[] = { &pblk, &pout, &n_blks };
        if (launch_k("fp64_sum2_nat", n_cols, 1, 1, s2_p)) return -1;
        musaMemcpyAsync(host_out, d_sum_out, (size_t)n_cols * sizeof(double), musaMemcpyDeviceToHost, stream);
        spin_sync_stream();
        return 0;
    }

    int sync_force_f64_to_f32() {
        uint64_t psrc = (uint64_t)d_force, pdst = (uint64_t)d_force_f32;
        int32_t cnt = 3 * N;
        void* p[] = { &psrc, &pdst, &cnt };
        return launch_k("copy_f64_to_f32_nat", cdiv(cnt, 128), 1, 1, p);
    }

    int sync_force_f32_to_f64() {
        uint64_t psrc = (uint64_t)d_force_f32, pdst = (uint64_t)d_force;
        int32_t cnt = 3 * N;
        void* p[] = { &psrc, &pdst, &cnt };
        return launch_k("copy_f32_to_f64_nat", cdiv(cnt, 128), 1, 1, p);
    }

    int enqueue_step1(bool use_s2_only, bool skin_check = true) {
        bool f32_f = (is_nvt && !use_f64_md);
        uint64_t ppos = (uint64_t)d_pos, pvel = (uint64_t)d_vel;
        uint64_t pfrc = f32_f ? (uint64_t)d_force_f32 : (uint64_t)d_force;
        uint64_t pref = (uint64_t)d_pos_ref;
        uint64_t px64 = (uint64_t)d_px64, py64 = (uint64_t)d_py64, pz64 = (uint64_t)d_pz64;
        uint64_t pf4 = (uint64_t)d_pos_f4;
        uint64_t pctr = (uint64_t)d_center64, pinvm = (uint64_t)d_inv_mass;
        uint64_t plt = (uint64_t)d_ltype, preb = (uint64_t)d_rebuild;
        int32_t n_i = N;
        double dt_d = dt, hss_d = trigger_half_skin_sq;
        if (is_nvt) {
            uint64_t pnh = (uint64_t)(d_nh_state + (use_s2_only ? 10 : 0));
            void* s1_p[] = {
                &ppos, &px64, &py64, &pz64, &pf4, &pctr,
                &pvel, &pfrc, &pinvm, &plt, &pref, &pnh, &preb, &dt_d, &hss_d, &n_i
            };
            int bn_s1 = f32_f ? ((N <= 4096) ? 128 : 256) : 128;
            const char* ks1 = f32_f
                ? ((N <= 4096) ? (skin_check ? "nh_step1_f32f_128" : "nh_step1_f32f_128_nc")
                               : (skin_check ? "nh_step1_f32f_256" : "nh_step1_f32f_256_nc"))
                : "nh_step1_nat";
            return launch_k(ks1, cdiv(N, bn_s1), 1, 1, s1_p);
        } else {
            double vsc_d = 1.0;
            void* s1_p[] = {
                &ppos, &px64, &py64, &pz64, &pf4, &pctr,
                &pvel, &pfrc, &pinvm, &plt, &pref, &vsc_d, &preb, &dt_d, &hss_d, &n_i
            };
            return launch_k("verlet_step1_nat", cdiv(N, 128), 1, 1, s1_p);
        }
    }

    int enqueue_step2() {
        bool f32_f = (is_nvt && !use_f64_md);
        uint64_t pvel = (uint64_t)d_vel;
        uint64_t pfrc = f32_f ? (uint64_t)d_force_f32 : (uint64_t)d_force;
        uint64_t pinvm = (uint64_t)d_inv_mass, pmass = (uint64_t)d_mass;
        uint64_t plt = (uint64_t)d_ltype, pke = (uint64_t)d_ke_blk;
        int32_t n_i = N;
        if (f32_f) {
            // Pass-G8f Wave-Matched Last-Block-Election `verlet_step2 + nh_chain` (128 for G06-L: -3.3 us; 256 for L: -0.6 us)!
            int bn_s2 = (N <= 4096) ? 128 : 256;
            int32_t n_blks = cdiv(N, bn_s2);
            uint64_t pnh = (uint64_t)d_nh_state, pcnt = (uint64_t)d_step2_cnt;
            double ndof_d = ndof, dt_d = dt;
            int32_t w0_i = w0_end, w1_i = w1_end;
            void* lb_p[] = {
                &pvel, &pfrc, &pinvm, &pmass, &plt, &pke, &pnh, &pcnt,
                &n_blks, &ndof_d, &dt_d, &w0_i, &w1_i, &n_i
            };
            return launch_k((N <= 4096) ? "verlet_step2_nh_lb_v2_128" : "verlet_step2_nh_lb_v2_256", n_blks, 1, 1, lb_p);
        }
        int32_t n_blks = cdiv(N, 128);
        void* s2_p[] = { &pvel, &pfrc, &pinvm, &pmass, &plt, &pke, &n_i };
        if (launch_k("verlet_step2_nat", n_blks, 1, 1, s2_p)) return -1;
        if (is_nvt) {
            uint64_t pnh = (uint64_t)d_nh_state;
            double ndof_d = ndof, tt_d = T_target, td_d = tdamp, dt_d = dt, mk_d = MVV2E_OVER_KB;
            int32_t w0_i = w0_end, w1_i = w1_end;
            void* nh_p[] = { &pke, &pnh, &n_blks, &ndof_d, &tt_d, &td_d, &dt_d, &w0_i, &w1_i, &mk_d };
            if (launch_k("nh_chain_nat", 1, 1, 1, nh_p)) return -1;
        }
        return 0;
    }

    bool can_use_fused_integ() const {
        return (N <= 56 * 512) && is_nvt && !use_f64_md;
    }

    int enqueue_step2_nh_step1_fused(bool skin_check = true) {
        uint64_t ppos = (uint64_t)d_pos, px64 = (uint64_t)d_px64, py64 = (uint64_t)d_py64, pz64 = (uint64_t)d_pz64;
        uint64_t pf4 = (uint64_t)d_pos_f4, pctr = (uint64_t)d_center64;
        uint64_t pvel = (uint64_t)d_vel, pfrc = (uint64_t)d_force_f32;
        uint64_t pinvm = (uint64_t)d_inv_mass, pmass = (uint64_t)d_mass, plt = (uint64_t)d_ltype;
        uint64_t pref = (uint64_t)d_pos_ref, pnh = (uint64_t)d_nh_state, preb = (uint64_t)d_rebuild;
        double ndof_d = ndof, tt_d = T_target, td_d = tdamp, dt_d = dt, hss_d = trigger_half_skin_sq, mk_d = MVV2E_OVER_KB;
        int32_t w0_i = w0_end, w1_i = w1_end, n_i = N;
        uint64_t pcc = (uint64_t)d_cell_cnt;
        int32_t nc_z = use_cell ? (nx * ny * nz) : 0;
        if (N > 1024 && N <= 56 * 512) {
            // Stage-2 v12 ZERO-`membar.gl` L2-Atomic `i64` Cooperative FP64 Integrator (+ pre-zero cell_cnt on `nc`!):
            uint64_t pke = (uint64_t)d_ke_blk, pcnt = (uint64_t)d_step2_cnt, pgen = (uint64_t)d_gen_flag;
            int bn = (N <= 56 * 64) ? 64 : ((N <= 4096) ? 96 : ((N <= 56 * 288) ? 288 : ((N <= 56 * 320) ? 320 : ((N <= 56 * 352) ? 352 : 512))));
            int32_t n_blks = cdiv(N, bn);
            void* cp_sc[] = {
                &ppos, &pf4, &pctr, &pvel, &pfrc, &pinvm, &pmass, &plt, &pref,
                &pke, &pnh, &pcnt, &pgen, &preb,
                &n_blks, &ndof_d, &dt_d, &hss_d, &w0_i, &w1_i, &n_i
            };
            void* cp_nc[] = {
                &ppos, &pf4, &pctr, &pvel, &pfrc, &pinvm, &pmass, &plt, &pref,
                &pke, &pnh, &pcnt, &pgen, &preb,
                &n_blks, &ndof_d, &dt_d, &hss_d, &w0_i, &w1_i, &n_i, &pcc, &nc_z
            };
            const char* kc = (bn == 64) ? (skin_check ? "integ_coop_v10_64_sc" : ((n_blks <= 32 && ks.count("integ_coop_v10_64_b32_nc")) ? "integ_coop_v10_64_b32_nc" : ((n_blks <= 64 && ks.count("integ_coop_v21_64_b64_nc")) ? "integ_coop_v21_64_b64_nc" : "integ_coop_v10_64_nc")))
                           : (bn == 96) ? (skin_check ? "integ_coop_v10_96_sc" : "integ_coop_v10_96_nc")
                           : (bn == 288) ? (skin_check ? "integ_coop_v10_288_sc" : "integ_coop_v10_288_nc")
                           : (bn == 320) ? (skin_check ? "integ_coop_v10_320_sc" : "integ_coop_v10_320_nc")
                           : (bn == 352) ? (skin_check ? "integ_coop_v10_352_sc" : "integ_coop_v10_352_nc")
                           : (skin_check ? "integ_coop_v10_512_sc" : "integ_coop_v10_512_nc");
            return launch_k(kc, n_blks, 1, 1, skin_check ? cp_sc : cp_nc);
        }
        void* p[] = {
            &ppos, &px64, &py64, &pz64, &pf4, &pctr, &pvel, &pfrc,
            &pinvm, &pmass, &plt, &pref, &pnh, &preb,
            &ndof_d, &tt_d, &td_d, &dt_d, &hss_d, &mk_d, &w0_i, &w1_i, &n_i
        };
        // Stage-2 v10/v20 1-Pass Warp-Shfl Zero-Spill Integrators (general N<=160 spare-warp Estrin early NH + 8-warp N<=256 + piggyback clear_reb)
        const char* k_fus = (N <= 160) ? (skin_check ? "integ_1p_192_e_v2" : "integ_1p_192_e_nc")
                          : ((N <= 256) ? (skin_check ? "integ_1p_256_v2" : "integ_1p_256_nc")
                          : ((N <= 1024) ? (skin_check ? "integ_1p_1024_v2" : "integ_1p_1024_nc") : "step2_nh_step1_nospill_1024"));
        return launch_k(k_fus, 1, 1, 1, p);
    }

    int enqueue_one_md_step(bool use_s2_only, bool skin_check = true) {
        if (enqueue_step1(use_s2_only, skin_check)) return -1;
        if (skin_check) {
            if (enqueue_cond_nbr_rebuild(6.0 + skin, 0, false)) return -1;
        }
        if (enqueue_force_eval(use_f64_md != 0, false, false)) return -1;
        if (enqueue_step2()) return -1;
        return 0;
    }

    int enqueue_chunk_body(int kc, bool fused) {
        if (fused) {
            for (int s = 0; s < kc - 1; ++s) {
                if (enqueue_step2_nh_step1_fused(false)) return -1;
                if (enqueue_force_eval(false, false, false)) return -1;
            }
            if (enqueue_step2_nh_step1_fused(true)) return -1;
            // 3-Kernel rebuild when kc >= 2: next chunk's s=0 `integ_nc` piggybacks `cond_clear_reb` at 0.00 us!
            if (enqueue_cond_nbr_rebuild(6.0 + skin, 0, /*skip_clear=*/kc >= 2)) return -1;
            if (enqueue_force_eval(false, false, false)) return -1;
        } else {
            for (int s = 0; s < kc; ++s) {
                if (enqueue_one_md_step(false, s == kc - 1)) return -1;
            }
        }
        return 0;
    }

    int kernels_per_step() const {
        if (is_nvt && !use_f64_md) {
            int integ_k = can_use_fused_integ() ? 1 : 2;
            if (K_types <= 4 && N <= 4096) return 2 + integ_k;                                         // sup + p2s + integ = 3
            if (K_types <= 8 && (d_w_ks4[0] != nullptr || d_w_ks1[0] != nullptr)) return 3 + integ_k;  // p1 + rfr + p2s + integ = 4
            return 5 + integ_k;                                                                        // p1 + rof + fit + roba + p2s + integ
        }
        return 7;
    }

    int calc_macro_mult() const {
        int k_per_step = kernels_per_step();
        int k_per_gk = k_check * k_per_step + ((N > 1024) ? 2 : 3);
        // Verified stall-free on full 20k-30k production runs (`m360_d3`: -0.50..-0.96 us across S/M/G06-L!)
        return std::max(1, std::min(12, 360 / std::max(1, k_per_gk)));
    }

    int ensure_md_graphs(bool fused) {
        if (graph_failed) return -1;
        if (gk_exec != nullptr && gk_len == k_check && gk_fused == (fused ? 1 : 0)) return 0;
        invalidate_graphs();
        spin_sync_stream();

        auto cap_one = [&](int n_chunks, musaGraph_t& g, musaGraphExec_t& gexec) -> int {
            musaError_t mr = musaStreamBeginCapture(stream, musaStreamCaptureModeThreadLocal);
            if (mr != musaSuccess) {
                fprintf(stderr, "[dpa4c] musaStreamBeginCapture failed err=%d\n", (int)mr);
                return -1;
            }
            for (int c = 0; c < n_chunks; ++c) {
                if (enqueue_chunk_body(k_check, fused)) {
                    musaGraph_t tmp = nullptr;
                    musaStreamEndCapture(stream, &tmp);
                    if (tmp) musaGraphDestroy(tmp);
                    return -1;
                }
            }
            mr = musaStreamEndCapture(stream, &g);
            if (mr != musaSuccess || !g) {
                fprintf(stderr, "[dpa4c] musaStreamEndCapture failed err=%d\n", (int)mr);
                return -1;
            }
            mr = musaGraphInstantiate(&gexec, g, nullptr, nullptr, 0);
            if (mr != musaSuccess || !gexec) {
                fprintf(stderr, "[dpa4c] musaGraphInstantiate failed err=%d\n", (int)mr);
                musaGraphDestroy(g); g = nullptr;
                return -1;
            }
            return 0;
        };

        int macro_mult = calc_macro_mult();
        if (cap_one(1, gk, gk_exec) != 0) {
            invalidate_graphs();
            graph_failed = 1;
            return -1;
        }
        if (macro_mult > 1) {
            if (cap_one(macro_mult, gmacro, gmacro_exec) != 0) {
                invalidate_graphs();
                graph_failed = 1;
                return -1;
            }
        }
        gk_len = k_check;
        gk_fused = fused ? 1 : 0;
        return 0;
    }

    ~Engine() {
        invalidate_graphs();
        if (sync_ev) { musaEventDestroy(sync_ev); sync_ev = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (drain_ev[i]) { musaEventDestroy(drain_ev[i]); drain_ev[i] = nullptr; }
        }
        if (stream) { musaStreamSynchronize(stream); musaStreamDestroy(stream); stream = nullptr; }
        if (h_pinned_flags) { musaFreeHost(h_pinned_flags); h_pinned_flags = nullptr; }
        gpu_free(d_sp_packed); gpu_free(d_pf_packed); gpu_free(d_pf_t4);
        gpu_free(d_wa1); gpu_free(d_wa2); gpu_free(d_wp2); gpu_free(d_te);
        gpu_free(d_mean); gpu_free(d_inv_std);
        gpu_free(d_w0T); gpu_free(d_w0); gpu_free(d_b0);
        gpu_free(d_w1T); gpu_free(d_w1); gpu_free(d_b1);
        gpu_free(d_w2T); gpu_free(d_w2); gpu_free(d_b2);
        gpu_free(d_w3); gpu_free(d_b3); gpu_free(d_out_bias);
        gpu_free(d_sp_gtilde); gpu_free(d_sp_t4);
        gpu_free(d_const468_flat); gpu_free(d_const468_t4);
        for (int i = 0; i < 6; ++i) {
            gpu_free(d_w_ks2[i]); gpu_free(d_w_ks1[i]);
            gpu_free(d_w_ks4[i]); gpu_free(d_w_ks4_xor[i]);
            gpu_free(d_w_ks8[i]); gpu_free(d_w_ks8_xor[i]);
        }
        gpu_free(d_w_fp16x6); gpu_free(d_b_fp16x6);
        gpu_free(d_pos); gpu_free(d_vel); gpu_free(d_force); gpu_free(d_force_f32); gpu_free(d_pos_ref);
        gpu_free(d_img_box); gpu_free(d_ltype);
        gpu_free(d_px64); gpu_free(d_py64); gpu_free(d_pz64);
        gpu_free(d_pfx); gpu_free(d_pfy); gpu_free(d_pfz); gpu_free(d_pos_f4);
        gpu_free(d_cell64); gpu_free(d_inv_cell64); gpu_free(d_center64); gpu_free(d_cell32);
        gpu_free(d_mass); gpu_free(d_inv_mass);
        gpu_free(d_moments); gpu_free(d_desc); gpu_free(d_d_desc);
        gpu_free(d_dm_aos);
        gpu_free(d_atom_e); gpu_free(d_atom_vir);
        gpu_free(d_sum_blk); gpu_free(d_sum_out);
        gpu_free(d_ke_blk); gpu_free(d_nh_state);
        gpu_free(d_rebuild); gpu_free(d_overflow); gpu_free(d_reb_cnt); gpu_free(d_step2_cnt); gpu_free(d_gen_flag);
        gpu_free(d_nbr_aos); gpu_free(d_nbr_cnt);
        gpu_free(d_act_aos); gpu_free(d_act_cnt); gpu_free(d_act_edge);
        gpu_free(d_atom_cell); gpu_free(d_cell_cnt); gpu_free(d_cell_atoms);
        for (auto& kv : ks) {
            if (kv.second.mod && unloadMod) unloadMod(kv.second.mod);
        }
        ks.clear();
        if (libmusa) { dlclose(libmusa); libmusa = nullptr; }
    }
};

}  // namespace

extern "C" {

void* dpa4c_create(const char* mubin_dir) {
    // Initialize MUSA runtime context
    musaError_t mr = musaSetDevice(0);
    if (mr != musaSuccess) {
        fprintf(stderr, "[dpa4c] musaSetDevice(0) failed err=%d\n", (int)mr);
        return nullptr;
    }
    auto* e = new Engine();
    e->libmusa = dlopen("libmusa.so.1", RTLD_LAZY);
    if (!e->libmusa) e->libmusa = dlopen("libmusa.so", RTLD_LAZY);
    if (!e->libmusa) {
        fprintf(stderr, "[dpa4c] dlopen libmusa failed: %s\n", dlerror());
        delete e; return nullptr;
    }
    e->loadData  = (pfn_muModuleLoadData)dlsym(e->libmusa, "muModuleLoadData");
    e->unloadMod = (pfn_muModuleUnload)dlsym(e->libmusa, "muModuleUnload");
    e->getFunc   = (pfn_muModuleGetFunction)dlsym(e->libmusa, "muModuleGetFunction");
    e->launch    = (pfn_muLaunchKernel)dlsym(e->libmusa, "muLaunchKernel");
    e->getErr    = (pfn_muGetErrorString)dlsym(e->libmusa, "muGetErrorString");
    if (!e->loadData || !e->getFunc || !e->launch) {
        fprintf(stderr, "[dpa4c] dlsym libmusa symbols failed\n");
        delete e; return nullptr;
    }
    if (musaStreamCreate(&e->stream) != musaSuccess) {
        delete e; return nullptr;
    }
    musaEventCreateWithFlags(&e->sync_ev, musaEventDisableTiming);
    for (int i = 0; i < 2; ++i) musaEventCreateWithFlags(&e->drain_ev[i], musaEventDisableTiming);
    if (musaHostAlloc((void**)&e->h_pinned_flags, 16 * sizeof(int32_t), musaHostAllocDefault) != musaSuccess) {
        delete e; return nullptr;
    }

    std::string dir(mubin_dir);
    using ManVal = std::tuple<std::string, std::string, int, int>;
    std::vector<std::pair<std::string, ManVal>> ordered;
    if (!parse_manifest(dir, ordered)) {
        fprintf(stderr, "[dpa4c] failed to parse %s/manifest.json\n", mubin_dir);
        delete e; return nullptr;
    }
    // Preserve exact v17 GPU code VA layout for base 120 modules (prevents L1I set-aliasing on A01-M/A08-M), then append v18+ modules!
    std::vector<std::pair<std::string, ManVal>> entries;
    entries.reserve(ordered.size());
    size_t n_base = std::min<size_t>(120, ordered.size());
    std::unordered_map<std::string, ManVal> base_map;
    for (size_t i = 0; i < n_base; ++i) base_map[ordered[i].first] = ordered[i].second;
    for (const auto& kv : base_map) entries.emplace_back(kv.first, kv.second);
    for (size_t i = n_base; i < ordered.size(); ++i) entries.push_back(ordered[i]);
    for (const auto& kv : entries) {
        std::string fpath = dir + "/" + std::get<0>(kv.second);
        std::ifstream f(fpath, std::ios::binary | std::ios::ate);
        if (!f.is_open()) {
            fprintf(stderr, "[dpa4c] missing mubin %s\n", fpath.c_str());
            delete e; return nullptr;
        }
        std::streamsize sz = f.tellg();
        f.seekg(0, std::ios::beg);
        std::vector<char> buf((size_t)sz);
        if (!f.read(buf.data(), sz)) { delete e; return nullptr; }

        Kernel k;
        k.num_warps = std::get<2>(kv.second);
        k.smem = std::get<3>(kv.second);
        MUresult rc = e->loadData(&k.mod, buf.data());
        if (rc != 0) {
            fprintf(stderr, "[dpa4c] muModuleLoadData(%s) failed rc=%d\n", kv.first.c_str(), rc);
            delete e; return nullptr;
        }
        rc = e->getFunc(&k.fn, k.mod, std::get<1>(kv.second).c_str());
        if (rc != 0) {
            fprintf(stderr, "[dpa4c] muModuleGetFunction(%s) failed rc=%d\n", kv.first.c_str(), rc);
            delete e; return nullptr;
        }
        e->ks[kv.first] = k;
    }
    return e;
}

void dpa4c_destroy(void* h) {
    if (h) delete static_cast<Engine*>(h);
}

int dpa4c_device_name(char* out_buf, int buf_len) {
    musaDeviceProp prop{};
    if (musaGetDeviceProperties(&prop, 0) != musaSuccess) {
        snprintf(out_buf, (size_t)buf_len, "MTT S5000");
        return -1;
    }
    snprintf(out_buf, (size_t)buf_len, "%s", prop.name);
    return 0;
}

double dpa4c_vram_used_mb() {
    size_t free_b = 0, total_b = 0;
    if (musaMemGetInfo(&free_b, &total_b) != musaSuccess) return 0.0;
    return (double)(total_b - free_b) / (1024.0 * 1024.0);
}

int dpa4c_set_model(
    void* h, int K_types, int N_bins, float inv_h,
    const float* sp_c0, const float* sp_c1, const float* sp_c2, const float* sp_c3,
    const float* pf_scale, const float* pf_shift,
    const float* wa1, const float* wa2, const float* wp2, const float* te,
    const float* mean, const float* inv_std,
    const float* w0T, const float* w0, const float* b0,
    const float* w1T, const float* w1, const float* b1,
    const float* w2T, const float* w2, const float* b2,
    const float* w3, const float* b3, const double* out_bias
) {
    auto* e = static_cast<Engine*>(h);
    if (K_types <= 0 || K_types > 4) {
        fprintf(stderr, "[dpa4c] unsupported K_types=%d (SMEM kernels support 1..4)\n", K_types);
        return -1;
    }
    e->invalidate_graphs();
    e->K_types = K_types;
    e->N_bins = N_bins;
    e->inv_h = inv_h;

    auto up_f32 = [&](float*& dst, const float* src, size_t n) -> bool {
        if (!gpu_alloc(dst, n)) return false;
        return musaMemcpyAsync(dst, src, n * sizeof(float), musaMemcpyHostToDevice, e->stream) == musaSuccess;
    };
    auto up_f64 = [&](double*& dst, const double* src, size_t n) -> bool {
        if (!gpu_alloc(dst, n)) return false;
        return musaMemcpyAsync(dst, src, n * sizeof(double), musaMemcpyHostToDevice, e->stream) == musaSuccess;
    };
    // Pack spline into 128-bit [N_bins, 8, 4] and Pair-FiLM into [K*K, 8, 2]
    std::vector<float> sp_pk((size_t)N_bins * 8 * 4);
    for (int i = 0; i < N_bins * 8; ++i) {
        sp_pk[i * 4 + 0] = sp_c0[i];
        sp_pk[i * 4 + 1] = sp_c1[i];
        sp_pk[i * 4 + 2] = sp_c2[i];
        sp_pk[i * 4 + 3] = sp_c3[i];
    }
    std::vector<float> pf_pk((size_t)K_types * K_types * 8 * 2);
    for (int i = 0; i < K_types * K_types * 8; ++i) {
        pf_pk[i * 2 + 0] = pf_scale[i];
        pf_pk[i * 2 + 1] = pf_shift[i];
    }
    // Transposed Pair-FiLM `[K*K, 2_grp, 2(sc/sh), 4_ch]` for 128-bit `fma.f.bst4.src12` Pass-2 kernels
    std::vector<float> pf_t4((size_t)K_types * K_types * 16);
    for (int p = 0; p < K_types * K_types; ++p) {
        for (int g = 0; g < 2; ++g) {
            for (int ch = 0; ch < 4; ++ch) {
                pf_t4[(size_t)p * 16 + g * 8 + 0 + ch] = pf_scale[(size_t)p * 8 + g * 4 + ch];
                pf_t4[(size_t)p * 16 + g * 8 + 4 + ch] = pf_shift[(size_t)p * 8 + g * 4 + ch];
            }
        }
    }
    bool ok = true;
    ok &= up_f32(e->d_sp_packed, sp_pk.data(), sp_pk.size());
    ok &= up_f32(e->d_pf_packed, pf_pk.data(), pf_pk.size());
    ok &= up_f32(e->d_pf_t4, pf_t4.data(), pf_t4.size());
    // Stage-2 v21 Unified 468-float constant tables (`flat` for ks2, `t4` for M4/M12/Flex; strictly guarded by 1<=K<=4):
    if (K_types >= 1 && K_types <= 4) {
        std::vector<float> c468_flat(468, 0.0f);
        std::copy(pf_pk.begin(), pf_pk.end(), c468_flat.begin());
        std::copy_n(wa1, 16, c468_flat.data() + 256);
        std::copy_n(wa2, 16, c468_flat.data() + 272);
        for (int diag = 0; diag < 16; diag += 5) {
            c468_flat[256 + diag] += 1.0f;
            c468_flat[272 + diag] += 1.0f;
        }
        std::copy_n(wp2, 8, c468_flat.data() + 288);
        std::copy_n(mean, 70, c468_flat.data() + 296);
        std::copy_n(inv_std, 70, c468_flat.data() + 366);
        std::copy_n(te, (size_t)K_types * 8, c468_flat.data() + 436);
        std::vector<float> c468_t4 = c468_flat;
        std::copy(pf_t4.begin(), pf_t4.end(), c468_t4.begin());
        ok &= up_f32(e->d_const468_flat, c468_flat.data(), c468_flat.size());
        ok &= up_f32(e->d_const468_t4, c468_t4.data(), c468_t4.size());
    } else {
        gpu_free(e->d_const468_flat);
        gpu_free(e->d_const468_t4);
    }
    ok &= up_f32(e->d_wa1, wa1, 16);
    ok &= up_f32(e->d_wa2, wa2, 16);
    ok &= up_f32(e->d_wp2, wp2, 8);
    ok &= up_f32(e->d_te, te, (size_t)K_types * 8);
    ok &= up_f32(e->d_mean, mean, 70);
    ok &= up_f32(e->d_inv_std, inv_std, 70);
    ok &= up_f32(e->d_w0T, w0T, 96 * 96);
    ok &= up_f32(e->d_w0, w0, 72 * 96);
    ok &= up_f32(e->d_b0, b0, 96);
    ok &= up_f32(e->d_w1T, w1T, 96 * 96);
    ok &= up_f32(e->d_w1, w1, 96 * 96);
    ok &= up_f32(e->d_b1, b1, 96);
    ok &= up_f32(e->d_w2T, w2T, 96 * 96);
    ok &= up_f32(e->d_w2, w2, 96 * 96);
    ok &= up_f32(e->d_b2, b2, 96);
    ok &= up_f32(e->d_w3, w3, 96);
    ok &= up_f32(e->d_b3, b3, 1);
    ok &= up_f64(e->d_out_bias, out_bias, (size_t)K_types);
    e->spin_sync_stream();
    return ok ? 0 : -1;
}

int dpa4c_set_fast_tables(
    void* h, int N_bins, const float* sp_gtilde,
    const float* w16_0, const float* w16_1, const float* w16_2,
    const float* w16_2T, const float* w16_1T, const float* w16_0T,
    const float* w8_0, const float* w8_1, const float* w8_2,
    const float* w8_2T, const float* w8_1T, const float* w8_0T,
    const float* w4_0, const float* w4_1, const float* w4_2,
    const float* w4_2T, const float* w4_1T, const float* w4_0T,
    const float* w2_0, const float* w2_1, const float* w2_2,
    const float* w2_2T, const float* w2_1T, const float* w2_0T
) {
    auto* e = static_cast<Engine*>(h);
    e->invalidate_graphs();
    auto up_f32 = [&](float*& dst, const float* src, size_t n) -> bool {
        if (!gpu_alloc(dst, n)) return false;
        return musaMemcpyAsync(dst, src, n * sizeof(float), musaMemcpyHostToDevice, e->stream) == musaSuccess;
    };
    const float* w16[6] = { w16_0, w16_1, w16_2, w16_2T, w16_1T, w16_0T };
    const float* w1[6]  = { w8_0, w8_1, w8_2, w8_2T, w8_1T, w8_0T };
    const float* w4[6]  = { w4_0, w4_1, w4_2, w4_2T, w4_1T, w4_0T };
    const float* w8[6]  = { w2_0, w2_1, w2_2, w2_2T, w2_1T, w2_0T };
    // Transposed `sp_t4` `[N_bins, 2_grp, 4_coef, 4_ch]` for 128-bit `fma.f.bst4.src12` Pass-2 kernels
    std::vector<float> sp_t4((size_t)N_bins * 32);
    for (int b = 0; b < N_bins; ++b) {
        for (int g = 0; g < 2; ++g) {
            for (int coef = 0; coef < 4; ++coef) {
                for (int ch = 0; ch < 4; ++ch) {
                    sp_t4[(size_t)b * 32 + g * 16 + coef * 4 + ch] =
                        sp_gtilde[(size_t)b * 32 + (g * 4 + ch) * 4 + coef];
                }
            }
        }
    }
    bool ok = up_f32(e->d_sp_gtilde, sp_gtilde, (size_t)N_bins * 8 * 4);
    ok &= up_f32(e->d_sp_t4, sp_t4.data(), sp_t4.size());
    std::vector<float> w2_xor_keep[6];
    for (int i = 0; i < 6; ++i) {
        size_t n_k = (i == 0) ? (72 * 96) : (96 * 96);
        // Stage-2 v22 (:v11) in-place `v21_ks2_*` uses XOR-permuted weights directly in `d_w_ks2[i]` (0 extra GPU allocs / 0 VA shift!)
        if (e->ks.count("v21_ks2_full_pack_ec")) {
            w2_xor_keep[i].resize(n_k);
            for (size_t off = 0; off < n_k; ++off) {
                w2_xor_keep[i][off] = w16[i][off ^ ((off & 4) >> 1)];
            }
            ok &= up_f32(e->d_w_ks2[i], w2_xor_keep[i].data(), n_k);
        } else {
            ok &= up_f32(e->d_w_ks2[i], w16[i], n_k);
        }
        ok &= up_f32(e->d_w_ks1[i], w1[i], n_k);
        ok &= up_f32(e->d_w_ks4[i], w4[i], n_k);
        std::vector<float> w4_xor(n_k);
        for (size_t b = 0; b < n_k; b += 16) {
            for (int l = 0; l < 4; ++l) {
                for (int c = 0; c < 4; ++c) {
                    w4_xor[b + (size_t)l * 4 + c] = w4[i][b + (size_t)l * 4 + (c ^ l)];
                }
            }
        }
        ok &= up_f32(e->d_w_ks4_xor[i], w4_xor.data(), n_k);
        ok &= up_f32(e->d_w_ks8[i], w8[i], n_k);
        std::vector<float> w8_xor(n_k);
        for (size_t b = 0; b < n_k; b += 32) {
            for (int ks = 0; ks < 8; ++ks) {
                for (int c = 0; c < 4; ++c) {
                    w8_xor[b + (size_t)ks * 4 + c] = w8[i][b + (size_t)ks * 4 + (c ^ (ks >> 1))];
                }
            }
        }
        ok &= up_f32(e->d_w_ks8_xor[i], w8_xor.data(), n_k);
    }
    e->spin_sync_stream();
    return ok ? 0 : -1;
}

int dpa4c_set_fp16x6_tables(void* h, const int32_t* w_all_i32, const float* b_all_f32) {
    auto* e = static_cast<Engine*>(h);
    e->invalidate_graphs();
    constexpr size_t W_COUNT = 6ULL * 6ULL * 3ULL * 3ULL * 32ULL * 8ULL;  // 82944 int32
    constexpr size_t B_COUNT = 4ULL * 96ULL;                              // 384 float
    bool ok = gpu_alloc(e->d_w_fp16x6, W_COUNT) && gpu_alloc(e->d_b_fp16x6, B_COUNT);
    if (ok) {
        ok &= musaMemcpyAsync(e->d_w_fp16x6, w_all_i32, W_COUNT * sizeof(int32_t), musaMemcpyHostToDevice, e->stream) == musaSuccess;
        ok &= musaMemcpyAsync(e->d_b_fp16x6, b_all_f32, B_COUNT * sizeof(float), musaMemcpyHostToDevice, e->stream) == musaSuccess;
    }
    e->spin_sync_stream();
    return ok ? 0 : -1;
}

int dpa4c_single_point(
    void* h, int N,
    const double* pos_xyz, const int32_t* ltype, const double* cell_9,
    double* out_energy_eV, double* out_forces_xyz, double* out_virial_9
) {
    auto* e = static_cast<Engine*>(h);
    e->N = N;
    e->CAP = 0;  // re-estimate cleanly for arbitrary single-point frame
    if (!e->ensure_atom_buffers(N)) return -1;
    musaMemcpyAsync(e->d_pos, pos_xyz, (size_t)N * 3 * sizeof(double), musaMemcpyHostToDevice, e->stream);
    musaMemcpyAsync(e->d_ltype, ltype, (size_t)N * sizeof(int32_t), musaMemcpyHostToDevice, e->stream);
    musaMemsetAsync(e->d_img_box, 0, (size_t)N * 3 * sizeof(int32_t), e->stream);

    e->setup_cell(cell_9, 6.05);
    if (e->build_neighbors(true, 6.05)) return -2;
    if (e->enqueue_force_eval(true, true)) return -3;

    double e_tot = 0.0;
    if (e->reduce_fp64((uint64_t)e->d_atom_e, 1, 1, &e_tot)) return -4;
    if (e->reduce_fp64((uint64_t)e->d_atom_vir, 9, 9, out_virial_9)) return -5;
    musaMemcpyAsync(out_forces_xyz, e->d_force, (size_t)N * 3 * sizeof(double), musaMemcpyDeviceToHost, e->stream);
    e->spin_sync_stream();
    *out_energy_eV = e_tot;
    return 0;
}

int dpa4c_md_init(
    void* h, int N,
    const double* pos_xyz, const double* vel_xyz, const int32_t* ltype,
    const double* cell_9, const double* mass_K,
    double T_target, double tdamp, double dt, double skin,
    int is_nvt, int warmup_steps, int w0_end, int w1_end,
    int use_f64_md, int k_check,
    double* out_pe, double* out_ke, double* out_temp, double* out_virial_9
) {
    auto* e = static_cast<Engine*>(h);
    e->invalidate_graphs();
    e->N = N;
    e->CAP = 0;
    e->mpc = 64;
    e->T_target = T_target;
    e->tdamp = tdamp;
    e->dt = dt;
    e->skin = skin;
    e->is_nvt = is_nvt;
    e->use_f64_md = use_f64_md;
    e->k_check = std::max(1, k_check);
    e->w0_end = w0_end;
    e->w1_end = w1_end;
    e->ndof = (double)(3 * N - 3);
    e->pending_s2_only = 0;

    // Strictly clamp k_check so 1 graph chunk <= 88 kernels (2 in-flight graphs <= 176 -> ZERO 413ms pushbuffer stalls!)
    int k_per_step_max = e->kernels_per_step();
    int max_kc_pb = std::max(1, 120 / k_per_step_max);
    e->k_check = std::min(e->k_check, max_kc_pb);
    // Rigorous safety margin for multi-step K_CHECK skin trigger:
    // Diffusive upper bound: 3.2 * sqrt(k_check) * v_rms * dt (3x safety factor over max pair closure!)
    double min_mass = mass_K[0];
    for (int k = 1; k < e->K_types; ++k) min_mass = std::min(min_mass, mass_K[k]);
    double v_rms = std::sqrt(3.0 * BOLTZ * std::max(T_target, 1.0) / (std::max(min_mass, 1.0) * MVV2E));
    double trig_hs = 0.0;
    while (e->k_check > 1) {
        double margin = 3.2 * std::sqrt((double)(e->k_check + 1)) * v_rms * dt;
        trig_hs = 0.5 * skin - margin;
        if (trig_hs >= 0.30 * skin) break;
        e->k_check -= 1;
    }
    if (e->k_check == 1) {
        trig_hs = std::max(0.25 * skin, 0.5 * skin - 4.5 * v_rms * dt);
    }
    e->trigger_half_skin_sq = trig_hs * trig_hs;
    e->md_steps_done = 0;

    if (!e->ensure_atom_buffers(N)) return -1;
    std::vector<double> inv_m((size_t)e->K_types);
    for (int k = 0; k < e->K_types; ++k) inv_m[k] = 0.5 * dt * FTM2V / mass_K[k];
    if (!gpu_alloc(e->d_mass, (size_t)e->K_types) || !gpu_alloc(e->d_inv_mass, (size_t)e->K_types)) return -1;

    musaMemcpyAsync(e->d_mass, mass_K, (size_t)e->K_types * sizeof(double), musaMemcpyHostToDevice, e->stream);
    musaMemcpyAsync(e->d_inv_mass, inv_m.data(), (size_t)e->K_types * sizeof(double), musaMemcpyHostToDevice, e->stream);
    musaMemcpyAsync(e->d_pos, pos_xyz, (size_t)N * 3 * sizeof(double), musaMemcpyHostToDevice, e->stream);
    musaMemcpyAsync(e->d_vel, vel_xyz, (size_t)N * 3 * sizeof(double), musaMemcpyHostToDevice, e->stream);
    musaMemcpyAsync(e->d_ltype, ltype, (size_t)N * sizeof(int32_t), musaMemcpyHostToDevice, e->stream);
    musaMemsetAsync(e->d_img_box, 0, (size_t)N * 3 * sizeof(int32_t), e->stream);

    // Compute exact step-0 KE & temperature on host
    double mv2_sum = 0.0;
    for (int i = 0; i < N; ++i) {
        double m = mass_K[ltype[i]];
        double vx = vel_xyz[3 * i + 0], vy = vel_xyz[3 * i + 1], vz = vel_xyz[3 * i + 2];
        mv2_sum += m * (vx * vx + vy * vy + vz * vz);
    }
    double ke0 = 0.5 * MVV2E * mv2_sum;
    double temp0 = mv2_sum * MVV2E_OVER_KB / e->ndof;
    e->h_ke0 = ke0;
    e->h_temp0 = temp0;

    // Initialize NH state on GPU (exact start-of-step-1 half-step matching LAMMPS fix nvt!)
    double nh[16]{};
    nh[7] = (double)(-warmup_steps);
    nh[8] = temp0;
    if (is_nvt) {
        double inv_td2 = 1.0 / (tdamp * tdamp);
        double dt2 = 0.5 * dt, dt4 = 0.25 * dt;
        double xi1 = 0.0, xi2 = 0.0, xi3 = 0.0;
        xi3 = xi3 + dt4 * ((xi2 * xi2) - inv_td2);
        double e3 = std::exp(-dt4 * xi3);
        xi2 = (xi2 * e3 + dt4 * ((e->ndof * xi1 * xi1) - inv_td2)) * e3;
        double e2 = std::exp(-dt4 * xi2);
        xi1 = (xi1 * e2 + dt4 * ((temp0 / T_target - 1.0) * inv_td2)) * e2;
        double s_init = std::exp(-dt2 * xi1);
        double temp_next = temp0 * s_init * s_init;
        xi1 = (xi1 * e2 + dt4 * ((temp_next / T_target - 1.0) * inv_td2)) * e2;
        xi2 = (xi2 * e3 + dt4 * ((e->ndof * xi1 * xi1) - inv_td2)) * e3;
        xi3 = xi3 + dt4 * ((xi2 * xi2) - inv_td2);
        nh[0] = s_init;
        nh[1] = xi1; nh[2] = xi2; nh[3] = xi3;
        nh[9] = 1.0;
        nh[10] = s_init;
    } else {
        nh[0] = 1.0; nh[9] = 1.0; nh[10] = 1.0;
    }
    nh[11] = 1.0 / (std::max(tdamp, 1e-6) * std::max(tdamp, 1e-6));
    nh[12] = 1.0 / std::max(T_target, 1e-6);
    nh[13] = MVV2E_OVER_KB / e->ndof;
    musaMemcpyAsync(e->d_nh_state, nh, 16 * sizeof(double), musaMemcpyHostToDevice, e->stream);
    musaMemsetAsync(e->d_step2_cnt, 0, sizeof(int32_t), e->stream);
    musaMemsetAsync(e->d_gen_flag, 0, sizeof(int32_t), e->stream);

    e->setup_cell(cell_9, 6.0 + skin);
    if (e->build_neighbors(true, 6.0 + skin)) return -2;
    if (e->enqueue_force_eval(use_f64_md != 0, true, true)) return -3;
    if (!use_f64_md) {
        if (e->sync_force_f64_to_f32()) return -3;
    }

    double pe0 = 0.0;
    if (e->reduce_fp64((uint64_t)e->d_atom_e, 1, 1, &pe0)) return -4;
    if (out_virial_9) {
        if (e->reduce_fp64((uint64_t)e->d_atom_vir, 9, 9, out_virial_9)) return -5;
    }
    *out_pe = pe0;
    *out_ke = ke0;
    *out_temp = temp0;
    if (is_nvt && !use_f64_md && e->can_use_fused_integ()) {
        e->ensure_md_graphs(true);
    }
    return 0;
}

int dpa4c_md_run(void* h, int n_steps, int* out_rebuilds) {
    auto* e = static_cast<Engine*>(h);
    int rebuilds = 0;
    int rem = n_steps;

    // In NVE (short_nve), match LAMMPS verlet.cpp exact order: step1 -> decide/rebuild -> force -> step2
    // so Layer 3B `displace_atoms` perturbation triggers immediate neighbor rebuild BEFORE force eval!
    if (!e->is_nvt) {
        while (rem > 0) {
            if (e->enqueue_step1(false)) return -1;
            musaMemcpyAsync(e->h_pinned_flags, e->d_rebuild, sizeof(int32_t), musaMemcpyDeviceToHost, e->stream);
            musaStreamSynchronize(e->stream);
            if (e->h_pinned_flags[0] != 0) {
                if (e->build_neighbors(true, 6.0 + e->skin)) return -2;
                rebuilds += 1;
            }
            if (!e->use_f64_md) {
                musaMemsetAsync(e->d_force_f32, 0, (size_t)e->N * 3 * sizeof(float), e->stream);
            }
            if (e->enqueue_force_eval(e->use_f64_md != 0, false, false)) return -3;
            if (!e->use_f64_md) {
                if (e->sync_force_f32_to_f64()) return -3;
            }
            if (e->enqueue_step2()) return -4;
            e->md_steps_done += 1;
            rem -= 1;
        }
        musaStreamSynchronize(e->stream);
        if (out_rebuilds) *out_rebuilds = rebuilds;
        return 0;
    }

    // ZERO-CPU-SYNC GPU-Conditional + Fused-Integrator Production MD Loop!
    musaMemsetAsync(e->d_reb_cnt, 0, sizeof(int32_t), e->stream);
    musaMemsetAsync(e->d_rebuild + 1, 0, sizeof(int32_t), e->stream);
    musaMemsetAsync(e->d_overflow, 0, sizeof(int32_t), e->stream);

    bool use_fused = (e->can_use_fused_integ() && rem >= 2);
    bool have_graph = (rem >= e->k_check + (use_fused ? 1 : 0)) && (e->ensure_md_graphs(use_fused) == 0);
    int graphs_since_drain = 0;
    const int macro_mult = e->calc_macro_mult();
    musaGraphExec_t big_exec = (macro_mult > 1 && e->gmacro_exec) ? e->gmacro_exec : e->gk_exec;
    const int big_steps = macro_mult * e->k_check;
    // Verified stall-free across all 9 scales on 20k-30k production steps (`m360_d3`)
    const int graph_drain_every = 3;
    int ev_slot = 0, ev_armed = 0;
    auto pace_pipeline = [&]() {
        musaEventRecord(e->drain_ev[ev_slot], e->stream);
        if (ev_armed) e->wait_event_poll(e->drain_ev[ev_slot ^ 1]);
        ev_slot ^= 1;
        ev_armed = 1;
    };
    int steps_since_drain = 0;
    const int drain_every = (e->N <= 256) ? 32 : ((e->N <= 4096) ? 24 : 16);

    if (use_fused) {
        // P0 Fix: Step 0 of segment checks skin & consumes rebuild BEFORE force_eval (leaves d_rebuild==0 for chunk 0's `integ_nc`!)
        if (e->enqueue_step1(e->pending_s2_only != 0, true)) return -1;
        e->pending_s2_only = 0;
        if (e->enqueue_cond_nbr_rebuild(6.0 + e->skin, 0, false)) return -2;
        if (e->enqueue_force_eval(false, false, false)) return -1;
        int rem_mid = rem - 1;
        bool ran_fused_chunk = false;
        if (have_graph) {
            while (rem_mid >= big_steps) {
                if (musaGraphLaunch(big_exec, e->stream) != musaSuccess) return -2;
                rem_mid -= big_steps;
                ran_fused_chunk = true;
                if (++graphs_since_drain >= graph_drain_every && rem_mid > 0) {
                    pace_pipeline();
                    graphs_since_drain = 0;
                }
            }
            while (rem_mid >= e->k_check) {
                if (musaGraphLaunch(e->gk_exec, e->stream) != musaSuccess) return -2;
                rem_mid -= e->k_check;
                ran_fused_chunk = true;
                if (rem_mid > 0) pace_pipeline();
            }
        } else {
            while (rem_mid >= e->k_check) {
                if (e->enqueue_chunk_body(e->k_check, true)) return -2;
                rem_mid -= e->k_check;
                ran_fused_chunk = true;
                steps_since_drain += e->k_check;
                if (steps_since_drain >= drain_every) {
                    pace_pipeline();
                    steps_since_drain = 0;
                }
            }
        }
        // Flush any pending flag left by the final 3-kernel chunk before tail steps or end-of-segment rebuild!
        if (ran_fused_chunk && e->k_check >= 2) {
            uint64_t p_reb = (uint64_t)e->d_rebuild, p_rc = (uint64_t)e->d_reb_cnt;
            if (e->N > 1024 && e->use_cell) {
                uint64_t p_cc = (uint64_t)e->d_cell_cnt;
                int32_t nc_i = e->nx * e->ny * e->nz;
                int32_t f0 = 0;
                void* z_p[] = { &p_reb, &p_cc, &nc_i, &f0 };
                if (e->launch_k("cond_zero_i32_nat", cdiv(nc_i, 128), 1, 1, z_p)) return -2;
            }
            void* clr_p[] = { &p_reb, &p_rc };
            if (e->launch_k("cond_clear_reb_nat", 1, 1, 1, clr_p)) return -2;
        }
        if (rem_mid > 0 && ev_armed) pace_pipeline();
        for (int s = 0; s < rem_mid; ++s) {
            // P0 Fix: check skin & consume rebuild BEFORE force_eval on every tail step!
            if (e->enqueue_step2_nh_step1_fused(true)) return -1;
            if (e->enqueue_cond_nbr_rebuild(6.0 + e->skin, 0, false)) return -2;
            if (e->enqueue_force_eval(false, false, false)) return -1;
        }
        if (e->enqueue_step2()) return -1;
        e->md_steps_done += rem;
        rem = 0;
    } else {
        if (rem > 0 && e->is_nvt && e->pending_s2_only) {
            if (e->enqueue_one_md_step(true, true)) return -1;
            e->pending_s2_only = 0;
            e->md_steps_done += 1;
            rem -= 1;
        }
        if (have_graph) {
            while (rem >= big_steps) {
                if (musaGraphLaunch(big_exec, e->stream) != musaSuccess) return -2;
                e->md_steps_done += big_steps;
                rem -= big_steps;
                if (++graphs_since_drain >= graph_drain_every && rem > 0) {
                    pace_pipeline();
                    graphs_since_drain = 0;
                }
            }
            while (rem >= e->k_check) {
                if (musaGraphLaunch(e->gk_exec, e->stream) != musaSuccess) return -2;
                e->md_steps_done += e->k_check;
                rem -= e->k_check;
                if (rem > 0) pace_pipeline();
            }
        }
        if (rem > 0 && ev_armed) pace_pipeline();
        while (rem > 0) {
            int chunk = std::min(rem, e->k_check);
            for (int s = 0; s < chunk; ++s) {
                if (e->enqueue_one_md_step(false, true)) return -1;
            }
            e->md_steps_done += chunk;
            rem -= chunk;
            steps_since_drain += chunk;
            if (steps_since_drain >= drain_every) {
                pace_pipeline();
                steps_since_drain = 0;
            }
        }
    }

    // Single low-CPU poll sync at the END of the entire multi-thousand-step run (ZERO 400ms OS stalls!)
    musaMemcpyAsync(&e->h_pinned_flags[0], e->d_overflow, sizeof(int32_t), musaMemcpyDeviceToHost, e->stream);
    musaMemcpyAsync(&e->h_pinned_flags[1], e->d_reb_cnt, sizeof(int32_t), musaMemcpyDeviceToHost, e->stream);
    musaMemcpyAsync(&e->h_pinned_flags[2], e->d_rebuild + 1, sizeof(int32_t), musaMemcpyDeviceToHost, e->stream);
    e->spin_sync_stream();
    if (e->h_pinned_flags[0] != 0) {
        fprintf(stderr, "[dpa4c] GPU conditional rebuild overflow (CAP=%d, MPC=%d)!\n", e->CAP, e->mpc);
        return -3;
    }
    rebuilds = e->h_pinned_flags[1] + e->h_pinned_flags[2];
    if (out_rebuilds) *out_rebuilds = rebuilds;
    return 0;
}

int dpa4c_md_capture(
    void* h, int compute_virial,
    double* out_pos_xyz, double* out_vel_xyz, double* out_force_xyz,
    double* out_pe, double* out_ke, double* out_temp,
    double* out_virial_9, double* out_nh_state_16
) {
    auto* e = static_cast<Engine*>(h);
    MUdeviceptr gs = 0, ps = 0;

    // 1. In NVT (after >=1 step), apply end-of-step s1 scaling to d_vel so captured velocity matches LAMMPS post-step v(t)
    if (e->is_nvt && e->md_steps_done > 0 && !e->pending_s2_only) {
        uint64_t pvel = (uint64_t)e->d_vel;
        uint64_t ps1 = (uint64_t)(e->d_nh_state + 9);
        int32_t n_i = e->N;
        void* av_p[] = { &pvel, &ps1, &n_i };
        if (e->launch_k("apply_vscale_nat", cdiv(e->N, 128), 1, 1, av_p)) return -1;
        e->pending_s2_only = 1;
    }

    // 2. 100% COMPLIANT UNIFIED CAPTURE: exact same force precision (`use_f64_md`) as normal MD steps, with FP64 energy/virial!
    if (e->use_f64_md) {
        uint64_t ppos = (uint64_t)e->d_pos, px64 = (uint64_t)e->d_px64, py64 = (uint64_t)e->d_py64, pz64 = (uint64_t)e->d_pz64;
        int32_t n_i = e->N;
        void* sp_p[] = { &ppos, &px64, &py64, &pz64, &n_i };
        if (e->launch_k("sync_pos_to_p64_nat", cdiv(e->N, 128), 1, 1, sp_p)) return -2;
    }
    if (e->enqueue_force_eval(e->use_f64_md != 0, compute_virial != 0, true)) return -2;
    if (!e->use_f64_md) {
        if (e->sync_force_f64_to_f32()) return -2;
    }

    double pe = 0.0;
    if (e->reduce_fp64((uint64_t)e->d_atom_e, 1, 1, &pe)) return -3;
    if (compute_virial && out_virial_9) {
        if (e->reduce_fp64((uint64_t)e->d_atom_vir, 9, 9, out_virial_9)) return -4;
    }

    double nh[16]{};
    musaMemcpyAsync(nh, e->d_nh_state, 16 * sizeof(double), musaMemcpyDeviceToHost, e->stream);
    if (out_pos_xyz) musaMemcpyAsync(out_pos_xyz, e->d_pos, (size_t)e->N * 3 * sizeof(double), musaMemcpyDeviceToHost, e->stream);
    if (out_vel_xyz) musaMemcpyAsync(out_vel_xyz, e->d_vel, (size_t)e->N * 3 * sizeof(double), musaMemcpyDeviceToHost, e->stream);
    if (out_force_xyz) musaMemcpyAsync(out_force_xyz, e->d_force, (size_t)e->N * 3 * sizeof(double), musaMemcpyDeviceToHost, e->stream);

    // Compute exact KE & inst temp: in NVT nh[8] already has exact post-s1 temp_mid!
    // In NVE, reduce d_ke_blk!
    double temp = (e->md_steps_done == 0) ? e->h_temp0 : nh[8];
    double ke = (e->md_steps_done == 0) ? e->h_ke0 : (0.5 * e->ndof * BOLTZ * temp);
    if (!e->is_nvt && e->md_steps_done > 0) {
        int n_blks = cdiv(e->N, 128);
        std::vector<double> ke_b((size_t)n_blks);
        musaMemcpyAsync(ke_b.data(), e->d_ke_blk, (size_t)n_blks * sizeof(double), musaMemcpyDeviceToHost, e->stream);
        e->spin_sync_stream();
        double mv2 = 0.0;
        for (double v : ke_b) mv2 += v;
        ke = 0.5 * MVV2E * mv2;
        temp = mv2 * MVV2E_OVER_KB / e->ndof;
    } else {
        e->spin_sync_stream();
    }

    if (out_pe) *out_pe = pe;
    if (out_ke) *out_ke = ke;
    if (out_temp) *out_temp = temp;
    if (out_nh_state_16) std::memcpy(out_nh_state_16, nh, 16 * sizeof(double));
    return 0;
}

int dpa4c_md_resort_inplace(void* h, int32_t* out_perm) {
    auto* e = static_cast<Engine*>(h);
    if (!e || !e->is_nvt || e->use_f64_md || e->N <= 0) return -1;
    const int N = e->N;
    std::vector<double> pos((size_t)N * 3), vel((size_t)N * 3), frc64((size_t)N * 3);
    std::vector<int32_t> lt((size_t)N), img((size_t)N * 3);
    std::vector<float> frc32((size_t)N * 3);

    musaMemcpyAsync(pos.data(), e->d_pos, (size_t)N * 3 * sizeof(double), musaMemcpyDeviceToHost, e->stream);
    musaMemcpyAsync(vel.data(), e->d_vel, (size_t)N * 3 * sizeof(double), musaMemcpyDeviceToHost, e->stream);
    musaMemcpyAsync(frc64.data(), e->d_force, (size_t)N * 3 * sizeof(double), musaMemcpyDeviceToHost, e->stream);
    musaMemcpyAsync(frc32.data(), e->d_force_f32, (size_t)N * 3 * sizeof(float), musaMemcpyDeviceToHost, e->stream);
    musaMemcpyAsync(img.data(), e->d_img_box, (size_t)N * 3 * sizeof(int32_t), musaMemcpyDeviceToHost, e->stream);
    musaMemcpyAsync(lt.data(), e->d_ltype, (size_t)N * sizeof(int32_t), musaMemcpyDeviceToHost, e->stream);
    e->spin_sync_stream();

    const int nx = std::max(1, (int)(e->h_perp_h[0] / 6.65));
    const int ny = std::max(1, (int)(e->h_perp_h[1] / 6.65));
    const int nz = std::max(1, (int)(e->h_perp_h[2] / 6.65));
    const int nc = nx * ny * nz;
    std::vector<int32_t> cids((size_t)N), cnt((size_t)nc, 0), off((size_t)nc, 0);
    const double* inv = e->h_inv_cell64;
    for (int i = 0; i < N; ++i) {
        double x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
        double fx = x * inv[0] + y * inv[3] + z * inv[6]; fx -= std::floor(fx);
        double fy = x * inv[1] + y * inv[4] + z * inv[7]; fy -= std::floor(fy);
        double fz = x * inv[2] + y * inv[5] + z * inv[8]; fz -= std::floor(fz);
        int cx = std::min(nx - 1, std::max(0, (int)(fx * nx)));
        int cy = std::min(ny - 1, std::max(0, (int)(fy * ny)));
        int cz = std::min(nz - 1, std::max(0, (int)(fz * nz)));
        int cid = (cx * ny + cy) * nz + cz;
        cids[i] = cid;
        cnt[cid]++;
    }
    int acc = 0;
    for (int c = 0; c < nc; ++c) { off[c] = acc; acc += cnt[c]; }
    std::vector<int32_t> perm((size_t)N);
    for (int i = 0; i < N; ++i) perm[off[cids[i]]++] = i;

    std::vector<double> pos2((size_t)N * 3), vel2((size_t)N * 3), frc64_2((size_t)N * 3);
    std::vector<int32_t> lt2((size_t)N), img2((size_t)N * 3);
    std::vector<float> frc32_2((size_t)N * 3);
    for (int i = 0; i < N; ++i) {
        int s = perm[i];
        pos2[3 * i] = pos[3 * s]; pos2[3 * i + 1] = pos[3 * s + 1]; pos2[3 * i + 2] = pos[3 * s + 2];
        vel2[3 * i] = vel[3 * s]; vel2[3 * i + 1] = vel[3 * s + 1]; vel2[3 * i + 2] = vel[3 * s + 2];
        frc64_2[3 * i] = frc64[3 * s]; frc64_2[3 * i + 1] = frc64[3 * s + 1]; frc64_2[3 * i + 2] = frc64[3 * s + 2];
        frc32_2[3 * i] = frc32[3 * s]; frc32_2[3 * i + 1] = frc32[3 * s + 1]; frc32_2[3 * i + 2] = frc32[3 * s + 2];
        img2[3 * i] = img[3 * s]; img2[3 * i + 1] = img[3 * s + 1]; img2[3 * i + 2] = img[3 * s + 2];
        lt2[i] = lt[s];
        if (out_perm) out_perm[i] = s;
    }

    musaMemcpyAsync(e->d_pos, pos2.data(), (size_t)N * 3 * sizeof(double), musaMemcpyHostToDevice, e->stream);
    musaMemcpyAsync(e->d_vel, vel2.data(), (size_t)N * 3 * sizeof(double), musaMemcpyHostToDevice, e->stream);
    musaMemcpyAsync(e->d_force, frc64_2.data(), (size_t)N * 3 * sizeof(double), musaMemcpyHostToDevice, e->stream);
    musaMemcpyAsync(e->d_force_f32, frc32_2.data(), (size_t)N * 3 * sizeof(float), musaMemcpyHostToDevice, e->stream);
    musaMemcpyAsync(e->d_img_box, img2.data(), (size_t)N * 3 * sizeof(int32_t), musaMemcpyHostToDevice, e->stream);
    musaMemcpyAsync(e->d_ltype, lt2.data(), (size_t)N * sizeof(int32_t), musaMemcpyHostToDevice, e->stream);
    if (e->build_neighbors(true, 6.0 + e->skin)) return -2;
    return 0;
}

int dpa4c_md_set_positions(void* h, const double* pos_xyz) {
    auto* e = static_cast<Engine*>(h);
    musaMemcpyAsync(e->d_pos, pos_xyz, (size_t)e->N * 3 * sizeof(double), musaMemcpyHostToDevice, e->stream);
    e->spin_sync_stream();
    return 0;
}

int dpa4c_profile_md(void* h, const char* tag) {
    auto* e = static_cast<Engine*>(h);
    musaStreamSynchronize(e->stream);

    auto time_fn = [&](int n_it, auto fn) -> double {
        musaEvent_t t0, t1;
        musaEventCreate(&t0); musaEventCreate(&t1);
        fn(); musaStreamSynchronize(e->stream);
        musaEventRecord(t0, e->stream);
        for (int i = 0; i < n_it; ++i) fn();
        musaEventRecord(t1, e->stream);
        musaEventSynchronize(t1);
        float ms = 0.0f;
        musaEventElapsedTime(&ms, t0, t1);
        musaEventDestroy(t0); musaEventDestroy(t1);
        return (double)ms * 1000.0 / (double)n_it;
    };

    int n_it = (e->N <= 4096) ? 80 : 20;
    bool fused = e->can_use_fused_integ();
    double us_direct_1 = time_fn(n_it, [&]() {
        if (fused) { e->enqueue_step2_nh_step1_fused(); e->enqueue_force_eval(false, false, false); }
        else { e->enqueue_one_md_step(false); }
    });
    double us_step1 = fused ? time_fn(n_it, [&]() { e->enqueue_step2_nh_step1_fused(); }) : time_fn(n_it, [&]() { e->enqueue_step1(false); });
    double us_step2 = fused ? 0.0 : time_fn(n_it, [&]() { e->enqueue_step2(); });
    double us_force_f32 = time_fn(n_it, [&]() { e->enqueue_force_eval(false, false, false); });
    printf("  [PROF %s N=%d CAP=%d] dir=%.1f f32=%.1f integ=%.1f\n",
           tag, e->N, e->CAP, us_direct_1, us_force_f32, us_step1 + us_step2);
    fflush(stdout);
    return 0;
}

}  // extern "C"
