/* brl_c1213.cpp -- see brl_c1213.h. */
#include "brl_c1213.h"

#include "rad_internal.h"

#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>

/* What was compiled, set on this file alone by win/cmake/RadWindows.cmake. No silent default: a
 * build that lost the definitions must not print 0. */
#if !defined(BRL_C1213_CORE_FPC) || !defined(BRL_C1213_VOPD)
#error "BRL_C1213 build facts not defined (RadWindows.cmake)"
#endif

namespace rad {

namespace {

bool same_nocase(const char* a, const char* b) {
    for (; *a && *b; ++a, ++b)
        if (std::tolower((unsigned char)*a) != std::tolower((unsigned char)*b)) return false;
    return *a == *b;
}

BrlC1213 read_switches() {
    BrlC1213 s;
    s.sweep_dead         = brl_c1213_env_on("BRILLIANCE_SWEEP_DEAD");
    s.sched_full_only    = brl_c1213_env_on("BRILLIANCE_SCHED_FULL_ONLY");
    s.kv_window_cap      = brl_c1213_env_on("BRILLIANCE_KV_WINDOW_CAP");
    s.sched_gate_adopt   = brl_c1213_env_on("BRILLIANCE_SCHED_GATE_ADOPT");
    s.report_preempted   = brl_c1213_env_on("BRILLIANCE_REPORT_PREEMPTED");
    s.report_first_place = brl_c1213_env_on("BRILLIANCE_REPORT_FIRST_PLACEMENT");
    s.row_prefetch       = brl_c1213_env_on("BRILLIANCE_ROW_PREFETCH");
    return s;
}

} // namespace

bool brl_c1213_env_on(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return !(v[0] == '0' || same_nocase(v, "off") || same_nocase(v, "false") ||
             same_nocase(v, "no"));
}

const BrlC1213& brl_c1213() {
    static const BrlC1213 s = read_switches();
    return s;
}

void brl_c1213_log_switches() {
    const BrlC1213& s = brl_c1213();
    RAD_INFO("brilliance c1213: switches SWEEP_DEAD=%d SCHED_FULL_ONLY=%d KV_WINDOW_CAP=%d "
             "SCHED_GATE_ADOPT=%d REPORT_PREEMPTED=%d REPORT_FIRST_PLACEMENT=%d ROW_PREFETCH=%d; "
             "build CORE_FP_CONTRACT_OFF=%d VOPD=%d",
             (int)s.sweep_dead, (int)s.sched_full_only, (int)s.kv_window_cap,
             (int)s.sched_gate_adopt, (int)s.report_preempted, (int)s.report_first_place,
             (int)s.row_prefetch, (int)BRL_C1213_CORE_FPC, (int)BRL_C1213_VOPD);
}

BrlC1213Counters& brl_c1213_counters() {
    static BrlC1213Counters c;
    return c;
}

void brl_c1213_log_counters(const char* when) {
    static std::mutex mu;
    static std::array<long long, 12> printed{};
    static uint64_t printed_ns = 0;
    const bool periodic = std::strcmp(when, "periodic") == 0;
    std::lock_guard<std::mutex> lk(mu);
    const uint64_t now = rad_mono_ns();
    if (periodic && printed_ns != 0 && now - printed_ns < 60000000000ull) return;
    const BrlC1213Counters& c = brl_c1213_counters();
    auto get = [](const std::atomic<int64_t>& a) {
        return (long long)a.load(std::memory_order_relaxed);
    };
    const std::array<long long, 12> v = {
        get(c.sweeps), get(c.sweep_entries), get(c.sweep_ckpts), get(c.gate_skip_nonfull),
        get(c.window_cap_used), get(c.gate_adopt_evals), get(c.gate_adopt_capped),
        get(c.preempt_marks), get(c.first_place_kept), get(c.rowpf_calls), get(c.rowpf_pages),
        get(c.rowpf_beside)};
    if (periodic && v == printed) return;
    RAD_INFO("brilliance c1213: counters %s sweeps=%lld sweep_entries=%lld sweep_ckpts=%lld "
             "gate_skip_nonfull=%lld window_cap_used=%lld gate_adopt_evals=%lld "
             "gate_adopt_capped=%lld preempt_marks=%lld first_place_kept=%lld rowpf_calls=%lld "
             "rowpf_pages=%lld rowpf_beside=%lld",
             when, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]);
    printed = v;
    printed_ns = now;
}

} // namespace rad
