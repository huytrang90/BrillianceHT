// tapeprobe.hip -- Brilliance c1213, B2: what a recorded pass could rely on under HIP stream
// capture on this card and runtime (LLD_brilliance_br1_v001 s9). Standalone, like graphrate.hip:
// no model, no engine. It answers checks a to i with one JSON line each; the outcome is computed
// from those lines by outcome.py, never here.
//
// Safety: no peer access is enabled (cross-card traffic is fine-grained pinned host memory only),
// and every spinning kernel stops after 2 s of device time or 2^28 loop turns, writing a fail
// code. Run only inside a GPU window, under the queue's timeout.
//
//   clang++ -x hip -O2 -std=c++17 --offload-arch=gfx1201 -ffp-contract=off tapeprobe.hip
//           -o tapeprobe.exe  (+ amdhip64.lib, amd_comgr.lib, psapi.lib)
//   tapeprobe.exe <tapeprobe.jsonl> <modules.jsonl>
#include <hip/hip_runtime.h>
#include <amd_comgr/amd_comgr.h>

#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

/* ------------------------------------------------------------------ kernels */

static const int64_t kMaxSpins = (int64_t)1 << 28;

__global__ void tiny(float* p) { if (threadIdx.x == 0) p[blockIdx.x] = 1.0f; }

/* The signature of r4d_qsa_score_bf16: six pointers, nine scalars. */
__global__ void fat(const float* q, const float* bk, const int* bt, const int* cu, const int* nc,
                    float* out, int n, int heads, int nb, int nseq, int bpw, int q_ld, int bk_ld,
                    int bt_ld, int out_ld) {
    if (threadIdx.x == 0 && q && bk && bt && cu && nc)
        out[blockIdx.x] = (float)(n + heads + nb + nseq + bpw + q_ld + bk_ld + bt_ld + out_ld);
}

struct Args256 {
    float* out;
    int    v[62];
};
static_assert(sizeof(Args256) == 256, "the by-value argument is 256 bytes");

__global__ void byval(Args256 a) {
    if (threadIdx.x == 0) a.out[blockIdx.x] = (float)(a.v[0] + a.v[61]);
}

__global__ void mark(float* p, float v) { if (threadIdx.x == 0) p[0] = v; }

/* Advances this card's pass counter and publishes it to host memory. */
__global__ void flag_post(volatile uint64_t* host_flag, uint64_t* dev_counter) {
    if (threadIdx.x != 0) return;
    const uint64_t v = *dev_counter + 1;
    *dev_counter = v;
    __atomic_store_n(host_flag, v, __ATOMIC_RELEASE);
}

/* Waits until the peer has published at least this card's pass count. out[0] counts waits met,
 * out[1] counts waits given up (2 s of device time or max_spins turns). */
__global__ void flag_wait(volatile uint64_t* host_flag, const uint64_t* dev_counter,
                          int64_t max_spins, int64_t max_ticks, int* out) {
    if (threadIdx.x != 0) return;
    const uint64_t want = *dev_counter;
    const uint64_t t0 = wall_clock64();
    for (int64_t i = 0; i < max_spins; ++i) {
        if (__atomic_load_n(host_flag, __ATOMIC_ACQUIRE) >= want) {
            out[0] += 1;
            return;
        }
        if ((int64_t)(wall_clock64() - t0) > max_ticks) break;
    }
    out[1] += 1;
}

/* Spins `ticks` of device time (at most max_spins turns), then writes v to host memory. */
__global__ void late_write(volatile uint64_t* host, uint64_t v, int64_t ticks, int64_t max_spins) {
    if (threadIdx.x != 0) return;
    const uint64_t t0 = wall_clock64();
    for (int64_t i = 0; i < max_spins; ++i)
        if ((int64_t)(wall_clock64() - t0) >= ticks) break;
    __atomic_store_n(host, v, __ATOMIC_RELEASE);
}

/* ------------------------------------------------------------------ the log */

static FILE* g_log = nullptr;

static std::string esc(const std::string& s) {
    std::string o;
    for (const char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char)c < 0x20) o += ' ';
        else o += c;
    }
    return o;
}

static std::string str(const std::string& s) { return "\"" + esc(s) + "\""; }
static std::string num(long long v) { return std::to_string(v); }

static const char* status_name(hipStream_t s) {
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    if (!s || hipStreamIsCapturing(s, &st) != hipSuccess) return "unknown";
    return st == hipStreamCaptureStatusActive ? "active"
           : st == hipStreamCaptureStatusInvalidated ? "invalidated" : "none";
}

/* One JSON line. `args`, `value` and `expect` are JSON text. */
static void row(const char* check, const char* call, const std::string& args, int rc,
                const char* capture, const std::string& value, const std::string& expect,
                const char* result) {
    std::fprintf(g_log,
                 "{\"check\": \"%s\", \"call\": \"%s\", \"args\": %s, \"rc\": %d, \"rc_name\": \"%s\", "
                 "\"capture_status\": \"%s\", \"value\": %s, \"expect\": %s, \"result\": \"%s\"}\n",
                 check, call, args.c_str(), rc, hipGetErrorName((hipError_t)rc), capture,
                 value.c_str(), expect.c_str(), result);
    std::fflush(g_log);
}

static const char* pf(bool ok) { return ok ? "PASS" : "FAIL"; }

/* The first failing return code of a sequence of calls. */
struct Rc {
    int         rc = hipSuccess;
    const char* at = "";
    bool operator()(hipError_t e, const char* what) {
        if (e != hipSuccess && rc == hipSuccess) { rc = e; at = what; }
        return e == hipSuccess;
    }
};

static std::string failed_at(const Rc& r) {
    return std::string("{\"first_failing_call\": ") + str(r.at) + "}";
}

/* ------------------------------------------------------------------ shared state */

struct Card {
    int         dev = 0;
    hipStream_t s = nullptr, s1 = nullptr;
    float*      d = nullptr;        /* 1024 floats */
    int64_t     ticks_ms = 0;       /* wall clock ticks in a millisecond */
};

static int card_open(Card* c, int dev) {
    c->dev = dev;
    int e = hipSetDevice(dev);
    if (e) return e;
    if ((e = hipStreamCreate(&c->s))) return e;
    if ((e = hipStreamCreate(&c->s1))) return e;
    if ((e = hipMalloc(&c->d, 1024 * sizeof(float)))) return e;
    int khz = 0;
    if ((e = hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev))) return e;
    c->ticks_ms = khz;
    return khz > 0 ? 0 : hipErrorInvalidValue;
}

/* A fine-grained pinned host word both cards can reach. */
static uint64_t* host_word(Rc& r) {
    void* p = nullptr;
    r(hipHostMalloc(&p, 4096, hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc");
    if (p) std::memset(p, 0, 4096);
    return (uint64_t*)p;
}

static float read_f(const float* d, int at, Rc& r) {
    float v = -1;
    r(hipMemcpy(&v, d + at, sizeof v, hipMemcpyDeviceToHost), "hipMemcpy");
    return v;
}

static void write_f(float* d, int n, float v, Rc& r) {
    std::vector<float> h((size_t)n, v);
    r(hipMemcpy(d, h.data(), n * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy");
}

static bool kernel_node(hipGraph_t g, hipGraphNode_t* node, hipKernelNodeParams* p, Rc& r) {
    size_t n = 0;
    if (!r(hipGraphGetNodes(g, nullptr, &n), "hipGraphGetNodes") || n != 1) return false;
    if (!r(hipGraphGetNodes(g, node, &n), "hipGraphGetNodes")) return false;
    hipGraphNodeType ty;
    if (!r(hipGraphNodeGetType(*node, &ty), "hipGraphNodeGetType")) return false;
    if (ty != hipGraphNodeTypeKernel) return false;
    return r(hipGraphKernelNodeGetParams(*node, p), "hipGraphKernelNodeGetParams") && p->kernelParams;
}

/* ------------------------------------------------------------------ (a) the captured bytes */

static const int kFatSizes[15] = { 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4 };

struct FatVals {
    const void* p[6];
    int         i[9];
};

static FatVals fat_vals(float* d) {
    FatVals v;
    for (int k = 0; k < 6; ++k) v.p[k] = d + k;
    for (int k = 0; k < 9; ++k) v.i[k] = 1000 + k;
    return v;
}

static const void* fat_arg(const FatVals& v, int k) {
    return k < 6 ? (const void*)&v.p[k] : (const void*)&v.i[k - 6];
}

/* Captures one launch and returns its graph. `form`: 0 hipLaunchKernel with fat, 1 hipLaunchKernel
 * with byval, 2 the triple chevron with fat. The host argument variables are overwritten before the
 * capture ends. */
static hipGraph_t capture_one(Card& c, int form, FatVals* sent, Args256* sent256, Rc& r) {
    FatVals live = fat_vals(c.d);
    Args256 big{};
    big.out = c.d;
    for (int k = 0; k < 62; ++k) big.v[k] = 7000 + k;
    *sent = live;
    *sent256 = big;
    if (!r(hipStreamBeginCapture(c.s, hipStreamCaptureModeGlobal), "hipStreamBeginCapture")) return nullptr;
    if (form == 0) {
        void* pv[15];
        for (int k = 0; k < 15; ++k) pv[k] = (void*)fat_arg(live, k);
        r(hipLaunchKernel((const void*)fat, dim3(1), dim3(64), pv, 0, c.s), "hipLaunchKernel");
        std::memset(pv, 0, sizeof pv);
    } else if (form == 1) {
        void* pv[1] = { &big };
        r(hipLaunchKernel((const void*)byval, dim3(1), dim3(64), pv, 0, c.s), "hipLaunchKernel");
        std::memset(pv, 0, sizeof pv);
    } else {
        fat<<<1, 64, 0, c.s>>>((const float*)live.p[0], (const float*)live.p[1], (const int*)live.p[2],
                               (const int*)live.p[3], (const int*)live.p[4], (float*)live.p[5],
                               live.i[0], live.i[1], live.i[2], live.i[3], live.i[4], live.i[5],
                               live.i[6], live.i[7], live.i[8]);
        r(hipGetLastError(), "fat<<<>>>");
    }
    std::memset(&live, 0xEE, sizeof live);
    std::memset(&big, 0xEE, sizeof big);
    hipGraph_t g = nullptr;
    r(hipStreamEndCapture(c.s, &g), "hipStreamEndCapture");
    return g;
}

static void check_a(Card& c, const char* id, int form) {
    Rc r;
    FatVals sent;
    Args256 sent256;
    hipGraph_t g = capture_one(c, form, &sent, &sent256, r);
    hipGraphNode_t node;
    hipKernelNodeParams p{};
    int equal = 0;
    const int want = form == 1 ? 1 : 15;
    if (g && kernel_node(g, &node, &p, r)) {
        if (form == 1)
            equal = p.kernelParams[0] && std::memcmp(p.kernelParams[0], &sent256, 256) == 0;
        else
            for (int k = 0; k < 15; ++k)
                if (p.kernelParams[k] && std::memcmp(p.kernelParams[k], fat_arg(sent, k), kFatSizes[k]) == 0)
                    ++equal;
    }
    row(id, form == 2 ? "fat<<<>>> under capture" : "hipLaunchKernel under capture",
        std::string("{\"kernel\": \"") + (form == 1 ? "byval" : "fat") + "\"}", r.rc, status_name(c.s),
        num(equal), num(want), pf(r.rc == hipSuccess && equal == want));
    if (g) (void)hipGraphDestroy(g);
}

/* ------------------------------------------------------------------ (g) sizes and names from a node */

struct Layout {
    std::vector<std::pair<size_t, size_t>> args;   /* offset, size */
};

static Layout known_layout(bool is_byval) {
    Layout l;
    if (is_byval) {
        l.args.push_back({ 0, 256 });
        return l;
    }
    size_t at = 0;
    for (int k = 0; k < 15; ++k) {
        l.args.push_back({ at, (size_t)kFatSizes[k] });
        at += (size_t)kFatSizes[k];
    }
    return l;
}

static std::string layout_json(const Layout& l) {
    std::string o = "[";
    for (size_t i = 0; i < l.args.size(); ++i)
        o += (i ? ", [" : "[") + num((long long)l.args[i].first) + ", " + num((long long)l.args[i].second) + "]";
    return o + "]";
}

/* This program's gfx1201 code object, cut from the uncompressed offload bundle in the exe. */
static std::vector<char> own_code_object(std::string* why) {
    char path[MAX_PATH] = "";
    GetModuleFileNameA(nullptr, path, MAX_PATH);
    FILE* f = std::fopen(path, "rb");
    if (!f) { *why = "cannot open the exe"; return {}; }
    std::fseek(f, 0, SEEK_END);
    std::vector<char> b((size_t)std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
    const size_t got = std::fread(b.data(), 1, b.size(), f);
    std::fclose(f);
    if (got != b.size()) { *why = "short read of the exe"; return {}; }
    /* Built at run time, so the exe holds the magic once: in the bundle. */
    const std::string magic = std::string("__CLANG_OFFLOAD") + "_BUNDLE__";
    for (auto it = std::search(b.begin(), b.end(), magic.begin(), magic.end()); it != b.end();
         it = std::search(it + 1, b.end(), magic.begin(), magic.end())) {
        const size_t base = (size_t)(it - b.begin());
        size_t at = base + magic.size();
        auto u64 = [&](uint64_t* v) {
            if (at + 8 > b.size()) return false;
            std::memcpy(v, b.data() + at, 8);
            at += 8;
            return true;
        };
        uint64_t n = 0;
        if (!u64(&n) || n > 64) continue;
        for (uint64_t e = 0; e < n; ++e) {
            uint64_t off = 0, size = 0, len = 0;
            if (!u64(&off) || !u64(&size) || !u64(&len) || len > 256 || at + len > b.size()) break;
            const std::string triple(b.data() + at, (size_t)len);
            at += (size_t)len;
            if (triple.find("gfx1201") != std::string::npos && size && base + off + size <= b.size())
                return std::vector<char>(b.begin() + base + off, b.begin() + base + off + size);
        }
    }
    *why = "no gfx1201 code object in an uncompressed bundle";
    return {};
}

static std::string md_string(amd_comgr_metadata_node_t n) {
    size_t sz = 0;
    if (amd_comgr_get_metadata_string(n, &sz, nullptr) != AMD_COMGR_STATUS_SUCCESS || !sz) return "";
    std::string s(sz, '\0');
    if (amd_comgr_get_metadata_string(n, &sz, &s[0]) != AMD_COMGR_STATUS_SUCCESS) return "";
    s.resize(std::strlen(s.c_str()));
    return s;
}

static std::string md_key(amd_comgr_metadata_node_t map, const char* key) {
    amd_comgr_metadata_node_t v;
    if (amd_comgr_metadata_lookup(map, key, &v) != AMD_COMGR_STATUS_SUCCESS) return "";
    const std::string s = md_string(v);
    amd_comgr_destroy_metadata(v);
    return s;
}

/* The explicit arguments of the kernel whose mangled name starts with `prefix`, from the code
 * object's metadata; its name in *mangled. False with *why when it cannot be read. */
static bool metadata_layout(const std::vector<char>& co, const std::string& prefix, Layout* out,
                            std::string* mangled, std::string* why) {
    amd_comgr_data_t data;
    if (amd_comgr_create_data(AMD_COMGR_DATA_KIND_EXECUTABLE, &data) != AMD_COMGR_STATUS_SUCCESS) {
        *why = "amd_comgr_create_data";
        return false;
    }
    amd_comgr_metadata_node_t root{}, kernels{};
    bool found = false;
    size_t n = 0;
    if (amd_comgr_set_data(data, co.size(), co.data()) != AMD_COMGR_STATUS_SUCCESS ||
        amd_comgr_get_data_metadata(data, &root) != AMD_COMGR_STATUS_SUCCESS ||
        amd_comgr_metadata_lookup(root, "amdhsa.kernels", &kernels) != AMD_COMGR_STATUS_SUCCESS ||
        amd_comgr_get_metadata_list_size(kernels, &n) != AMD_COMGR_STATUS_SUCCESS) {
        *why = "the code object's kernel metadata cannot be read";
        amd_comgr_release_data(data);
        return false;
    }
    for (size_t i = 0; i < n && !found; ++i) {
        amd_comgr_metadata_node_t k, args;
        if (amd_comgr_index_list_metadata(kernels, i, &k) != AMD_COMGR_STATUS_SUCCESS) continue;
        const std::string name = md_key(k, ".name");
        if (name.compare(0, prefix.size(), prefix) == 0 &&
            amd_comgr_metadata_lookup(k, ".args", &args) == AMD_COMGR_STATUS_SUCCESS) {
            size_t na = 0;
            (void)amd_comgr_get_metadata_list_size(args, &na);
            for (size_t j = 0; j < na; ++j) {
                amd_comgr_metadata_node_t a;
                if (amd_comgr_index_list_metadata(args, j, &a) != AMD_COMGR_STATUS_SUCCESS) continue;
                if (md_key(a, ".value_kind").compare(0, 7, "hidden_") != 0)
                    out->args.push_back({ (size_t)std::strtoull(md_key(a, ".offset").c_str(), nullptr, 10),
                                          (size_t)std::strtoull(md_key(a, ".size").c_str(), nullptr, 10) });
                amd_comgr_destroy_metadata(a);
            }
            amd_comgr_destroy_metadata(args);
            *mangled = name;
            found = true;
        }
        amd_comgr_destroy_metadata(k);
    }
    amd_comgr_destroy_metadata(kernels);
    amd_comgr_destroy_metadata(root);
    amd_comgr_release_data(data);
    if (!found) *why = "no kernel with prefix " + prefix;
    return found;
}

static void check_g(Card& c, bool is_byval) {
    const char* kname = is_byval ? "byval" : "fat";
    const std::string kargs = std::string("{\"kernel\": \"") + kname + "\"}";
    const void* stub = is_byval ? (const void*)byval : (const void*)fat;
    const Layout want = known_layout(is_byval);
    std::string why, mangled;
    const std::vector<char> co = own_code_object(&why);
    Layout md;
    const bool have_md = !co.empty() &&
        metadata_layout(co, is_byval ? "_Z5byval" : "_Z3fat", &md, &mangled, &why);
    row("g2", "amd_comgr_get_data_metadata", kargs, 0, "none",
        have_md ? layout_json(md) : str(why), layout_json(want), pf(have_md && md.args == want.args));

    Rc r;
    FatVals sent;
    Args256 sent256;
    hipGraph_t g = capture_one(c, is_byval ? 1 : 0, &sent, &sent256, r);
    hipGraphNode_t node;
    hipKernelNodeParams p{};
    if (!g || !kernel_node(g, &node, &p, r)) {
        row("g1", "capture", kargs, r.rc, status_name(c.s), failed_at(r), "\"one kernel node\"", "FAIL");
        row("g3", "capture", kargs, r.rc, status_name(c.s), failed_at(r), "\"one kernel node\"", "FAIL");
        if (g) (void)hipGraphDestroy(g);
        return;
    }
    const bool func_is_stub = p.func == stub;
    hipFunction_t fn = nullptr;
    Rc r1;
    r1(hipGetFuncBySymbol(&fn, p.func), "hipGetFuncBySymbol");
    Layout got;
    std::string rcs = "[";
    bool end_errors = false;
    for (size_t i = 0; fn && i <= want.args.size(); ++i) {
        size_t off = 0, size = 0;
        const hipError_t e = hipKernelGetParamInfo((hipKernel_t)fn, i, &off, &size);
        rcs += (i ? ", " : "") + num(e);
        if (i < want.args.size()) {
            if (r1(e, "hipKernelGetParamInfo")) got.args.push_back({ off, size });
        } else {
            end_errors = e != hipSuccess;
        }
    }
    rcs += "]";
    row("g1", "hipGetFuncBySymbol + hipKernelGetParamInfo", kargs, r1.rc, status_name(c.s),
        std::string("{\"func_is_stub\": ") + (func_is_stub ? "true" : "false") + ", \"layout\": " +
            layout_json(got) + ", \"rcs\": " + rcs + ", \"past_end_errors\": " +
            (end_errors ? "true" : "false") + "}",
        layout_json(want), pf(func_is_stub && r1.rc == 0 && got.args == want.args && end_errors));

    const char* by_ptr = hipKernelNameRefByPtr(p.func, c.s);
    const char* by_handle = nullptr;
    const hipError_t e3 = fn ? hipKernelGetName(&by_handle, (hipKernel_t)fn) : hipErrorInvalidHandle;
    const std::string a = by_ptr ? by_ptr : "", b = (e3 == hipSuccess && by_handle) ? by_handle : "";
    row("g3", "hipKernelNameRefByPtr, hipKernelGetName", kargs, e3, status_name(c.s),
        "{\"by_ptr\": " + str(a) + ", \"by_handle\": " + str(b) + "}", str(mangled),
        pf(!mangled.empty() && (a == mangled || b == mangled)));
    (void)hipGraphDestroy(g);
}

/* ------------------------------------------------------------------ (b) what the graph holds as it grows */
/* LLD rev g (PLAN u107 16.10, r9 review 31.2): b counts KERNEL nodes against launches, so event records and waits
   that make no graph node cannot decide b. Per k the row value holds nodes_after_each, kernel_nodes_after_each and
   launches_after_each (one entry per submission: k launches plus the 4 event calls), nodes and kernel_nodes after
   the capture ends, rc_b (first nonzero capture begin or end, launch or count query; 0 if none) and rc_event (first
   nonzero event create, record or wait; reported only). QA-T's judge_probe recomputes both verdicts from them. */

/* Kernel-type nodes among a graph's n nodes; -1 when a query fails. */
static long long kernel_nodes_of(hipGraph_t g, size_t n, Rc& r) {
    std::vector<hipGraphNode_t> nodes(n);
    size_t m = n;
    if (n && !r(hipGraphGetNodes(g, nodes.data(), &m), "hipGraphGetNodes")) return -1;
    long long kn = 0;
    for (size_t i = 0; i < m && i < n; ++i) {
        hipGraphNodeType ty;
        if (!r(hipGraphNodeGetType(nodes[i], &ty), "hipGraphNodeGetType")) return -1;
        if (ty == hipGraphNodeTypeKernel) ++kn;
    }
    return kn;
}

struct BCounts {
    int                    k = 0, sub = 0, rc_b = hipSuccess, rc_event = hipSuccess;
    std::vector<long long> nodes, kern, launched;
    long long              n_end = -1, kn_end = -1;
};

static std::string list_json(const std::vector<long long>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + num(v[i]);
    return s + "]";
}

static std::string b_json(const BCounts& b) {
    return std::string("{\"launches\": ") + num(b.k) + ", \"submissions\": " + num(b.sub) +
           ", \"nodes_after_each\": " + list_json(b.nodes) + ", \"kernel_nodes_after_each\": " +
           list_json(b.kern) + ", \"launches_after_each\": " + list_json(b.launched) + ", \"nodes\": " +
           num(b.n_end) + ", \"kernel_nodes\": " + num(b.kn_end) + ", \"rc_b\": " + num(b.rc_b) +
           ", \"rc_event\": " + num(b.rc_event) + "}";
}

/* One capture of k launches with two event records and two waits: after the first launch and at the end. */
static BCounts capture_b(Card& c, int k) {
    BCounts b;
    b.k = k;
    Rc rb, re;
    hipEvent_t ev[2] = {};
    for (auto& e : ev) re(hipEventCreate(&e), "hipEventCreate");
    long long launched = 0;
    auto seen = [&] {
        ++b.sub;
        hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
        unsigned long long id = 0;
        hipGraph_t g = nullptr;
        const hipGraphNode_t* deps = nullptr;
        size_t ndeps = 0, n = 0;
        const bool ok = rb(hipStreamGetCaptureInfo_v2(c.s, &st, &id, &g, &deps, &ndeps),
                           "hipStreamGetCaptureInfo_v2") &&
                        g && rb(hipGraphGetNodes(g, nullptr, &n), "hipGraphGetNodes");
        b.nodes.push_back(ok ? (long long)n : -1);
        b.kern.push_back(ok ? kernel_nodes_of(g, n, rb) : -1);
        b.launched.push_back(launched);
    };
    if (rb(hipStreamBeginCapture(c.s, hipStreamCaptureModeGlobal), "hipStreamBeginCapture")) {
        for (int i = 0; i < k; ++i) {
            tiny<<<1, 64, 0, c.s>>>(c.d);
            rb(hipGetLastError(), "tiny");
            ++launched;
            seen();
            if (i == 0) {
                re(hipEventRecord(ev[0], c.s), "hipEventRecord");
                seen();
                re(hipStreamWaitEvent(c.s, ev[0], 0), "hipStreamWaitEvent");
                seen();
            }
        }
        re(hipEventRecord(ev[1], c.s), "hipEventRecord");
        seen();
        re(hipStreamWaitEvent(c.s, ev[1], 0), "hipStreamWaitEvent");
        seen();
        hipGraph_t g = nullptr;
        size_t n = 0;
        if (rb(hipStreamEndCapture(c.s, &g), "hipStreamEndCapture") && g &&
            rb(hipGraphGetNodes(g, nullptr, &n), "hipGraphGetNodes")) {
            b.n_end = (long long)n;
            b.kn_end = kernel_nodes_of(g, n, rb);
        }
        if (g) (void)hipGraphDestroy(g);
    }
    for (auto& e : ev) if (e) (void)hipEventDestroy(e);
    b.rc_b = rb.rc;
    b.rc_event = re.rc;
    return b;
}

static void check_b(Card& c) {
    bool during = true, after = true;
    int rc = hipSuccess;
    std::string v = "[";
    const int ks[4] = { 1, 2, 8, 45 };
    for (int q = 0; q < 4; ++q) {
        const BCounts b = capture_b(c, ks[q]);
        bool d_ok = b.rc_b == hipSuccess && b.kern.size() == (size_t)b.k + 4;
        for (size_t i = 0; d_ok && i < b.kern.size(); ++i) d_ok = b.kern[i] == b.launched[i];
        during = during && d_ok;
        after = after && b.rc_b == hipSuccess && b.kn_end == b.k;
        if (rc == hipSuccess) rc = b.rc_b;
        v += (q ? ", " : "") + b_json(b);
    }
    v += "]";
    const std::string args = "{\"launches\": [1, 2, 8, 45], \"event_records\": 2, \"waits\": 2}";
    row("b-during", "hipStreamGetCaptureInfo_v2 + hipGraphGetNodes + hipGraphNodeGetType", args, rc,
        status_name(c.s), v, "\"one kernel node more after each launch\"", pf(during));
    row("b-after", "hipStreamEndCapture + hipGraphGetNodes + hipGraphNodeGetType", args, rc, status_name(c.s), v,
        "\"as many kernel nodes as launches\"", pf(after));
}
/* ------------------------------------------------------------------ (c) two lanes in one capture */

static void check_c(Card& c, bool joined) {
    Rc r;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    r(hipEventCreate(&e0), "hipEventCreate");
    r(hipEventCreate(&e1), "hipEventCreate");
    write_f(c.d, 16, 0.0f, r);
    hipGraph_t g = nullptr;
    hipError_t end = hipErrorUnknown;
    if (r(hipStreamBeginCapture(c.s, hipStreamCaptureModeGlobal), "hipStreamBeginCapture")) {
        mark<<<1, 64, 0, c.s>>>(c.d, 11.0f);
        r(hipGetLastError(), "mark s0");
        r(hipEventRecord(e0, c.s), "hipEventRecord e0");
        r(hipStreamWaitEvent(c.s1, e0, 0), "hipStreamWaitEvent s1");
        mark<<<1, 64, 0, c.s1>>>(c.d + 1, 22.0f);
        r(hipGetLastError(), "mark s1");
        r(hipEventRecord(e1, c.s1), "hipEventRecord e1");
        if (joined) r(hipStreamWaitEvent(c.s, e1, 0), "hipStreamWaitEvent s0");
        end = hipStreamEndCapture(c.s, &g);
    }
    float a = 0, b = 0;
    if (end == hipSuccess && g) {
        hipGraphExec_t x = nullptr;
        if (r(hipGraphInstantiate(&x, g, nullptr, nullptr, 0), "hipGraphInstantiate")) {
            r(hipGraphLaunch(x, c.s), "hipGraphLaunch");
            r(hipStreamSynchronize(c.s), "hipStreamSynchronize");
            r(hipStreamSynchronize(c.s1), "hipStreamSynchronize");
            a = read_f(c.d, 0, r);
            b = read_f(c.d, 1, r);
            (void)hipGraphExecDestroy(x);
        }
    }
    const std::string value = std::string("{\"end_rc\": ") + num(end) + ", \"end_rc_name\": " +
                              str(hipGetErrorName(end)) + ", \"lane0\": " + num((long long)a) +
                              ", \"lane1\": " + num((long long)b) + ", \"first_failing_call\": " + str(r.at) + "}";
    row(joined ? "c1" : "c2", "two-stream capture", joined ? "{\"final_join\": true}" : "{\"final_join\": false}",
        end != hipSuccess ? end : r.rc, status_name(c.s), value,
        joined ? "\"end rc 0, lanes 11 and 22\"" : "\"hipErrorStreamCaptureUnjoined\"",
        joined ? pf(end == hipSuccess && r.rc == 0 && a == 11.0f && b == 22.0f) : "INFO");
    if (g) (void)hipGraphDestroy(g);
    if (e0) (void)hipEventDestroy(e0);
    if (e1) (void)hipEventDestroy(e1);
}

/* ------------------------------------------------------------------ (d1) the engine's two side calls */

static void check_d1(Card& c) {
    Rc r;
    uint64_t* word = host_word(r);
    hipEvent_t ev = nullptr;
    r(hipEventCreate(&ev), "hipEventCreate");
    hipError_t er = hipErrorUnknown, ew = hipErrorUnknown;
    bool active = false;
    hipGraph_t g = nullptr;
    int seen = 0;
    if (word && r(hipStreamBeginCapture(c.s, hipStreamCaptureModeGlobal), "hipStreamBeginCapture")) {
        tiny<<<1, 64, 0, c.s>>>(c.d);
        r(hipGetLastError(), "tiny");
        er = hipEventRecord(ev, c.s);
        ew = hipStreamWriteValue64(c.s, word, 7, 0);
        active = std::strcmp(status_name(c.s), "active") == 0;
        r(hipStreamEndCapture(c.s, &g), "hipStreamEndCapture");
    }
    hipGraphExec_t x = nullptr;
    if (g && r(hipGraphInstantiate(&x, g, nullptr, nullptr, 0), "hipGraphInstantiate")) {
        for (int i = 0; i < 3; ++i) {
            __atomic_store_n(word, 0, __ATOMIC_RELEASE);
            r(hipGraphLaunch(x, c.s), "hipGraphLaunch");
            r(hipStreamSynchronize(c.s), "hipStreamSynchronize");
            if (__atomic_load_n(word, __ATOMIC_ACQUIRE) == 7) ++seen;
        }
        (void)hipGraphExecDestroy(x);
    }
    row("d1", "hipEventRecord + hipStreamWriteValue64 under capture", "{\"launches\": 3}",
        er ? er : ew ? ew : r.rc, status_name(c.s),
        "{\"record_rc\": " + num(er) + ", \"write_rc\": " + num(ew) + ", \"capture_active\": " +
            (active ? "true" : "false") + ", \"launches_that_showed_the_write\": " + num(seen) + "}",
        "\"both rc 0, capture active, 3 of 3\"", pf(!er && !ew && !r.rc && active && seen == 3));
    if (g) (void)hipGraphDestroy(g);
    if (ev) (void)hipEventDestroy(ev);
    if (word) (void)hipHostFree(word);
}

/* ------------------------------------------------------------------ (d2) and (f): two cards */

/* A meeting point of two threads with a bound, so a failed thread cannot hang the other. */
struct Meet {
    std::atomic<int> n{0};
    bool arrive(int upto) {
        n.fetch_add(1);
        const auto t0 = std::chrono::steady_clock::now();
        while (n.load() < upto) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) return false;
            std::this_thread::yield();
        }
        return true;
    }
};

struct Rank {
    hipGraph_t     g = nullptr;
    hipGraphExec_t x = nullptr;
    Rc             r;
    hipError_t     begin = hipErrorUnknown, end = hipErrorUnknown;
};

static void check_d2(Card* cards) {
    Rc r;
    uint64_t* flag[2] = { host_word(r), host_word(r) };
    uint64_t* counter[2] = {};
    int* out[2] = {};
    for (int i = 0; i < 2; ++i) {
        r(hipSetDevice(cards[i].dev), "hipSetDevice");
        r(hipMalloc(&counter[i], 8), "hipMalloc");
        r(hipMalloc(&out[i], 8), "hipMalloc");
        if (counter[i]) r(hipMemset(counter[i], 0, 8), "hipMemset");
        if (out[i]) r(hipMemset(out[i], 0, 8), "hipMemset");
    }
    Rank rank[2];
    const bool ready = !r.rc && flag[0] && flag[1];
    if (ready) {
        std::thread th[2];
        for (int i = 0; i < 2; ++i)
            th[i] = std::thread([&, i] {
                Rank& k = rank[i];
                Card& c = cards[i];
                if (!k.r(hipSetDevice(c.dev), "hipSetDevice")) return;
                k.begin = hipStreamBeginCapture(c.s, hipStreamCaptureModeThreadLocal);
                if (!k.r(k.begin, "hipStreamBeginCapture")) return;
                flag_post<<<1, 1, 0, c.s>>>(flag[i], counter[i]);
                k.r(hipGetLastError(), "flag_post");
                flag_wait<<<1, 1, 0, c.s>>>(flag[i ^ 1], counter[i], kMaxSpins, 2000 * c.ticks_ms, out[i]);
                k.r(hipGetLastError(), "flag_wait");
                k.end = hipStreamEndCapture(c.s, &k.g);
                k.r(k.end, "hipStreamEndCapture");
                if (k.g) k.r(hipGraphInstantiate(&k.x, k.g, nullptr, nullptr, 0), "hipGraphInstantiate");
            });
        for (auto& t : th) t.join();
    }
    int launched = 0;
    if (ready && rank[0].x && rank[1].x) {
        for (int pass = 0; pass < 100; ++pass) {
            bool ok = true;
            for (int i = 0; i < 2; ++i)
                ok = r(hipSetDevice(cards[i].dev), "hipSetDevice") &&
                     r(hipGraphLaunch(rank[i].x, cards[i].s), "hipGraphLaunch") && ok;
            if (!ok) break;
            ++launched;
        }
        for (int i = 0; i < 2; ++i) {
            r(hipSetDevice(cards[i].dev), "hipSetDevice");
            r(hipStreamSynchronize(cards[i].s), "hipStreamSynchronize");
        }
    }
    long long met[2] = {}, gave_up[2] = {}, count[2] = {};
    bool good = launched == 100;
    for (int i = 0; i < 2; ++i) {
        r(hipSetDevice(cards[i].dev), "hipSetDevice");
        int o[2] = { 0, -1 };
        uint64_t n = 0;
        if (out[i]) r(hipMemcpy(o, out[i], 8, hipMemcpyDeviceToHost), "hipMemcpy");
        if (counter[i]) r(hipMemcpy(&n, counter[i], 8, hipMemcpyDeviceToHost), "hipMemcpy");
        met[i] = o[0];
        gave_up[i] = o[1];
        count[i] = (long long)n;
        good = good && o[0] == 100 && o[1] == 0 && n == 100 && !rank[i].r.rc;
    }
    const int rc = rank[0].r.rc ? rank[0].r.rc : rank[1].r.rc ? rank[1].r.rc : r.rc;
    row("d2", "flag_post + flag_wait graphs on two cards", "{\"replays\": 100, \"mode\": \"ThreadLocal\"}", rc, "none",
        "{\"launched\": " + num(launched) + ", \"met\": [" + num(met[0]) + ", " + num(met[1]) +
            "], \"gave_up\": [" + num(gave_up[0]) + ", " + num(gave_up[1]) + "], \"counters\": [" +
            num(count[0]) + ", " + num(count[1]) + "], \"first_failing_call\": [" + str(rank[0].r.at) + ", " +
            str(rank[1].r.at) + ", " + str(r.at) + "]}",
        "\"100 launched, 100 met and 0 given up a card, counters 100\"", pf(good && !rc));
    for (int i = 0; i < 2; ++i) {
        (void)hipSetDevice(cards[i].dev);
        if (rank[i].x) (void)hipGraphExecDestroy(rank[i].x);
        if (rank[i].g) (void)hipGraphDestroy(rank[i].g);
        if (counter[i]) (void)hipFree(counter[i]);
        if (out[i]) (void)hipFree(out[i]);
        if (flag[i]) (void)hipHostFree(flag[i]);
    }
}

/* Both captures open at once on two cards, in one mode. True when both replay right. */
static bool both_capture(Card* cards, hipStreamCaptureMode mode, std::string* value, int* rc) {
    Rank rank[2];
    Meet begun, launched;
    std::thread th[2];
    for (int i = 0; i < 2; ++i)
        th[i] = std::thread([&, i] {
            Rank& k = rank[i];
            Card& c = cards[i];
            k.r(hipSetDevice(c.dev), "hipSetDevice");
            write_f(c.d, 16, 0.0f, k.r);
            k.begin = hipStreamBeginCapture(c.s, mode);
            k.r(k.begin, "hipStreamBeginCapture");
            if (!begun.arrive(2)) k.r(hipErrorNotReady, "meet after begin");
            if (k.begin == hipSuccess) {
                mark<<<1, 64, 0, c.s>>>(c.d, 100.0f + i);
                k.r(hipGetLastError(), "mark");
            }
            if (!launched.arrive(2)) k.r(hipErrorNotReady, "meet after launch");
            if (k.begin == hipSuccess) {
                k.end = hipStreamEndCapture(c.s, &k.g);
                k.r(k.end, "hipStreamEndCapture");
            }
        });
    for (auto& t : th) t.join();
    bool good = true;
    long long wrote[2] = {};
    for (int i = 0; i < 2; ++i) {
        Rank& k = rank[i];
        k.r(hipSetDevice(cards[i].dev), "hipSetDevice");
        if (k.g && k.r(hipGraphInstantiate(&k.x, k.g, nullptr, nullptr, 0), "hipGraphInstantiate")) {
            write_f(cards[i].d, 16, 0.0f, k.r);
            k.r(hipGraphLaunch(k.x, cards[i].s), "hipGraphLaunch");
            k.r(hipStreamSynchronize(cards[i].s), "hipStreamSynchronize");
            wrote[i] = (long long)read_f(cards[i].d, 0, k.r);
        }
        good = good && k.begin == hipSuccess && k.end == hipSuccess && !k.r.rc && wrote[i] == 100 + i;
        if (k.x) (void)hipGraphExecDestroy(k.x);
        if (k.g) (void)hipGraphDestroy(k.g);
    }
    *rc = rank[0].r.rc ? rank[0].r.rc : rank[1].r.rc;
    *value = "{\"begin_rc\": [" + num(rank[0].begin) + ", " + num(rank[1].begin) + "], \"end_rc\": [" +
             num(rank[0].end) + ", " + num(rank[1].end) + "], \"wrote\": [" + num(wrote[0]) + ", " +
             num(wrote[1]) + "], \"first_failing_call\": [" + str(rank[0].r.at) + ", " + str(rank[1].r.at) +
             "], \"ok\": " + (good ? "true" : "false") + "}";
    return good;
}

static void check_f(Card* cards) {
    std::string local, global;
    int rl = 0, rg = 0;
    const bool a = both_capture(cards, hipStreamCaptureModeThreadLocal, &local, &rl);
    const bool b = both_capture(cards, hipStreamCaptureModeGlobal, &global, &rg);
    row("f", "two threads capture at once on two cards", "{\"modes\": [\"ThreadLocal\", \"Global\"]}",
        (a || b) ? 0 : (rl ? rl : rg), "none", "{\"ThreadLocal\": " + local + ", \"Global\": " + global + "}",
        "\"in at least one mode both captures end rc 0 and replay right\"", pf(a || b));
}

/* ------------------------------------------------------------------ (h) calls a capture may not take */

static void check_h(Card& c) {
    const char* calls[5] = { "hipMemcpyAsync_pageable", "hipMalloc", "hipStreamSynchronize",
                             "hipEventQuery", "hipDeviceSynchronize" };
    const hipStreamCaptureMode modes[3] = { hipStreamCaptureModeGlobal, hipStreamCaptureModeThreadLocal,
                                            hipStreamCaptureModeRelaxed };
    const char* mode_names[3] = { "Global", "ThreadLocal", "Relaxed" };
    std::vector<float> pageable(256, 1.0f);
    hipEvent_t done = nullptr;
    (void)hipEventCreate(&done);
    (void)hipEventRecord(done, c.s1);
    (void)hipStreamSynchronize(c.s1);
    for (int m = 0; m < 3; ++m)
        for (int q = 0; q < 5; ++q) {
            Rc r;
            hipStreamCaptureMode mode = modes[m], old = mode;
            r(hipThreadExchangeStreamCaptureMode(&old), "hipThreadExchangeStreamCaptureMode");
            hipError_t e = hipErrorUnknown, end = hipErrorUnknown;
            const char* after = "unknown";
            hipGraph_t g = nullptr;
            float* extra = nullptr;
            if (r(hipStreamBeginCapture(c.s, modes[m]), "hipStreamBeginCapture")) {
                tiny<<<1, 64, 0, c.s>>>(c.d);
                r(hipGetLastError(), "tiny");
                switch (q) {
                    case 0: e = hipMemcpyAsync(c.d, pageable.data(), 1024, hipMemcpyHostToDevice, c.s); break;
                    case 1: e = hipMalloc(&extra, 4096); break;
                    case 2: e = hipStreamSynchronize(c.s); break;
                    case 3: e = hipEventQuery(done); break;
                    default: e = hipDeviceSynchronize(); break;
                }
                after = status_name(c.s);
                end = hipStreamEndCapture(c.s, &g);
            }
            row("h", calls[q], std::string("{\"mode\": \"") + mode_names[m] + "\"}", e == hipErrorUnknown ? r.rc : e,
                after, "{\"end_rc\": " + num(end) + ", \"end_rc_name\": " + str(hipGetErrorName(end)) +
                           ", \"setup_rc\": " + num(r.rc) + "}",
                "\"information\"", "INFO");
            (void)hipThreadExchangeStreamCaptureMode(&old);
            (void)hipStreamSynchronize(c.s);
            if (g) (void)hipGraphDestroy(g);
            if (extra) (void)hipFree(extra);
            (void)hipGetLastError();
        }
    if (done) (void)hipEventDestroy(done);
}

/* ------------------------------------------------------------------ (i) which event method works */

/* A kernel writes `v` to host memory 20 ms after it starts; an event follows it. Whatever the
 * method, the host's wait on that event must return with the write already there. */
static void check_i(Card& c) {
    for (int method = 1; method <= 3; ++method) {
        Rc r;
        uint64_t* word = host_word(r);
        hipEvent_t ev = nullptr;
        r(hipEventCreate(&ev), "hipEventCreate");
        hipGraph_t g = nullptr, g2 = nullptr;
        hipGraphExec_t x = nullptr, x2 = nullptr;
        hipError_t rec = hipErrorUnknown, sync = hipErrorUnknown;
        const int64_t ticks = 20 * c.ticks_ms;
        long long at_event = -1;
        if (word && r(hipStreamBeginCapture(c.s, hipStreamCaptureModeGlobal), "hipStreamBeginCapture")) {
            late_write<<<1, 1, 0, c.s>>>(word, 5, ticks, kMaxSpins);
            r(hipGetLastError(), "late_write");
            if (method == 1) rec = hipEventRecord(ev, c.s);
            if (method == 2) rec = hipEventRecordWithFlags(ev, c.s, hipEventRecordExternal);
            r(hipStreamEndCapture(c.s, &g), "hipStreamEndCapture");
        }
        if (method == 3 && g && r(hipStreamBeginCapture(c.s, hipStreamCaptureModeGlobal), "hipStreamBeginCapture")) {
            /* The second segment writes 6, so a wait that covers too much shows. */
            late_write<<<1, 1, 0, c.s>>>(word, 6, ticks, kMaxSpins);
            r(hipGetLastError(), "late_write");
            r(hipStreamEndCapture(c.s, &g2), "hipStreamEndCapture");
        }
        if (g) r(hipGraphInstantiate(&x, g, nullptr, nullptr, 0), "hipGraphInstantiate");
        if (g2) r(hipGraphInstantiate(&x2, g2, nullptr, nullptr, 0), "hipGraphInstantiate");
        if (x) {
            r(hipGraphLaunch(x, c.s), "hipGraphLaunch");
            if (method == 3) {
                rec = hipEventRecord(ev, c.s);
                if (x2) r(hipGraphLaunch(x2, c.s), "hipGraphLaunch");
            }
            sync = hipEventSynchronize(ev);
            at_event = (long long)__atomic_load_n(word, __ATOMIC_ACQUIRE);
            r(hipStreamSynchronize(c.s), "hipStreamSynchronize");
        }
        const std::string name = "i" + std::to_string(method);
        row("i", name.c_str(), "{\"method\": " + num(method) + "}", rec == hipErrorUnknown ? r.rc : rec,
            status_name(c.s), "{\"record_rc\": " + num(rec) + ", \"sync_rc\": " + num(sync) +
                                  ", \"value_at_event\": " + num(at_event) + ", \"first_failing_call\": " + str(r.at) + "}",
            "5", (!r.rc && rec == hipSuccess && sync == hipSuccess && at_event == 5) ? "WORKS" : "DOES_NOT_WORK");
        if (x) (void)hipGraphExecDestroy(x);
        if (x2) (void)hipGraphExecDestroy(x2);
        if (g) (void)hipGraphDestroy(g);
        if (g2) (void)hipGraphDestroy(g2);
        if (ev) (void)hipEventDestroy(ev);
        if (word) (void)hipHostFree(word);
        (void)hipGetLastError();
    }
}

/* ------------------------------------------------------------------ (e) what a segment costs */

static std::string spread(std::vector<double>& v) {
    if (v.empty()) return "null";
    std::sort(v.begin(), v.end());
    char b[160];
    std::snprintf(b, sizeof b, "{\"n\": %zu, \"median_us\": %.2f, \"min_us\": %.2f, \"max_us\": %.2f}",
                  v.size(), v[v.size() / 2], v.front(), v.back());
    return b;
}

static void check_e(Card& c) {
    const int sizes[4] = { 1, 8, 45, 200 };
    for (const int nodes : sizes) {
        std::vector<double> t_end, t_inst, t_up, t_first, t_next;
        Rc r;
        for (int it = 0; it < 20 && !r.rc; ++it) {
            hipGraph_t g = nullptr;
            hipGraphExec_t x = nullptr;
            if (!r(hipStreamBeginCapture(c.s, hipStreamCaptureModeGlobal), "hipStreamBeginCapture")) break;
            for (int i = 0; i < nodes; ++i) tiny<<<1, 64, 0, c.s>>>(c.d);
            auto timed = [&](std::vector<double>& v, const char* what, auto call) {
                const auto a = std::chrono::steady_clock::now();
                const hipError_t e = call();
                const auto b = std::chrono::steady_clock::now();
                if (r(e, what)) v.push_back(std::chrono::duration<double, std::micro>(b - a).count());
            };
            timed(t_end, "hipStreamEndCapture", [&] { return hipStreamEndCapture(c.s, &g); });
            if (g) timed(t_inst, "hipGraphInstantiate", [&] { return hipGraphInstantiate(&x, g, nullptr, nullptr, 0); });
            if (x) {
                timed(t_up, "hipGraphUpload", [&] { return hipGraphUpload(x, c.s); });
                timed(t_first, "hipGraphLaunch", [&] { return hipGraphLaunch(x, c.s); });
                r(hipStreamSynchronize(c.s), "hipStreamSynchronize");
                timed(t_next, "hipGraphLaunch", [&] { return hipGraphLaunch(x, c.s); });
                r(hipStreamSynchronize(c.s), "hipStreamSynchronize");
                (void)hipGraphExecDestroy(x);
            }
            if (g) (void)hipGraphDestroy(g);
        }
        row("e", "segment costs", "{\"nodes\": " + num(nodes) + "}", r.rc, status_name(c.s),
            "{\"end\": " + spread(t_end) + ", \"instantiate\": " + spread(t_inst) + ", \"upload\": " + spread(t_up) +
                ", \"first_launch_call\": " + spread(t_first) + ", \"next_launch_call\": " + spread(t_next) +
                ", \"first_failing_call\": " + str(r.at) + "}",
            "\"information\"", "INFO");
    }
    /* The two edge cases: a relaunch while the exec still runs, and a destroy with a launch queued. */
    for (int edge = 0; edge < 2; ++edge) {
        Rc r;
        uint64_t* word = host_word(r);
        hipGraph_t g = nullptr;
        hipGraphExec_t x = nullptr;
        hipError_t e = hipErrorUnknown;
        if (word && r(hipStreamBeginCapture(c.s, hipStreamCaptureModeGlobal), "hipStreamBeginCapture")) {
            late_write<<<1, 1, 0, c.s>>>(word, 9, 100 * c.ticks_ms, kMaxSpins);
            r(hipStreamEndCapture(c.s, &g), "hipStreamEndCapture");
        }
        if (g && r(hipGraphInstantiate(&x, g, nullptr, nullptr, 0), "hipGraphInstantiate") &&
            r(hipGraphLaunch(x, c.s), "hipGraphLaunch")) {
            if (edge == 0) {
                e = hipGraphLaunch(x, c.s);
            } else {
                e = hipGraphExecDestroy(x);
                if (e == hipSuccess) x = nullptr;
            }
            r(hipStreamSynchronize(c.s), "hipStreamSynchronize");
        }
        row("e", edge == 0 ? "hipGraphLaunch while the exec runs" : "hipGraphExecDestroy with a launch queued",
            "{\"kernel_ms\": 100}", e == hipErrorUnknown ? r.rc : e, status_name(c.s),
            "{\"setup_rc\": " + num(r.rc) + ", \"write_seen\": " +
                num(word ? (long long)__atomic_load_n(word, __ATOMIC_ACQUIRE) : -1) + "}",
            "\"information\"", "INFO");
        if (x) (void)hipGraphExecDestroy(x);
        if (g) (void)hipGraphDestroy(g);
        if (word) (void)hipHostFree(word);
        (void)hipGetLastError();
    }
}

/* ------------------------------------------------------------------ run */

static void write_modules(const char* path) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return;
    HMODULE m[1024];
    DWORD need = 0;
    std::string list;
    if (EnumProcessModules(GetCurrentProcess(), m, sizeof m, &need)) {
        const DWORD n = std::min<DWORD>(need / sizeof(HMODULE), 1024);
        for (DWORD i = 0; i < n; ++i) {
            char p[MAX_PATH] = "";
            GetModuleFileNameA(m[i], p, MAX_PATH);
            list += (i ? ", " : "") + std::string("{\"path\": ") + str(p) + "}";
        }
    }
    std::fprintf(f, "{\"modules\": [%s]}\n", list.c_str());
    std::fclose(f);
}

/* A check that never reached its devices: INVALID, which makes the outcome INVALID. */
static void invalid(const char* id, int rc, const std::string& why) {
    row(id, "device", "{}", rc, "none", str(why), "\"the check's devices\"", "INVALID");
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: tapeprobe <tapeprobe.jsonl> <modules.jsonl>\n");
        return 2;
    }
    g_log = std::fopen(argv[1], "wb");
    if (!g_log) {
        std::fprintf(stderr, "cannot write %s\n", argv[1]);
        return 2;
    }
    int count = 0;
    const hipError_t ec = hipGetDeviceCount(&count);
    Card cards[2];
    int opened = 0, open_rc = ec;
    std::string agents = "[";
    for (int i = 0; ec == hipSuccess && i < count && i < 2; ++i) {
        if ((open_rc = card_open(&cards[i], i)) != 0) break;
        hipDeviceProp_t p{};
        (void)hipGetDeviceProperties(&p, i);
        agents += (i ? ", " : "") + str(std::string(p.name) + " " + p.gcnArchName);
        ++opened;
    }
    agents += "]";
    row("env", "hipGetDeviceCount", "{}", open_rc, "none",
        "{\"count\": " + num(count) + ", \"opened\": " + num(opened) + ", \"agents\": " + agents + "}", "2",
        "INFO");
    const std::string why = "device count " + std::to_string(count) + ", opened " + std::to_string(opened);
    if (opened >= 1) {
        Card& c = cards[0];
        (void)hipSetDevice(c.dev);
        check_a(c, "a1", 0);
        check_a(c, "a2", 1);
        check_a(c, "a3", 2);
        check_g(c, false);
        check_g(c, true);
        check_b(c);
        check_c(c, true);
        check_c(c, false);
        check_d1(c);
        check_h(c);
        check_i(c);
        check_e(c);
    } else {
        for (const char* id : { "a1", "a2", "a3", "g1", "g2", "g3", "b-during", "b-after", "c1", "c2", "d1",
                                "h", "i", "e" })
            invalid(id, open_rc, why);
    }
    if (opened >= 2) {
        check_d2(cards);
        check_f(cards);
    } else {
        invalid("d2", open_rc, why);
        invalid("f", open_rc, why);
    }
    write_modules(argv[2]);
    std::fclose(g_log);
    return 0;
}
