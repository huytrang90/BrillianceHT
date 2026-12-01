/* brl_c1213.h -- Brilliance c1213 (build BR1): the port's runtime switches and their counters.
 * Every switch is off unless its variable is set on. The environment is read in brl_c1213.cpp and
 * nowhere else, once; the engine copies the values into the objects that use them at bring-up. */
#pragma once

#include <atomic>
#include <cstdint>

namespace rad {

struct BrlC1213 {                       /* read once; every field false unless its variable is on */
    bool sweep_dead = false;            /* B1 */
    bool sched_full_only = false;       /* B5a1 */
    bool kv_window_cap = false;         /* B5a2 */
    bool sched_gate_adopt = false;      /* B5a3 */
    bool report_preempted = false;      /* B5b1 */
    bool report_first_place = false;    /* B5b2 */
    bool row_prefetch = false;          /* B5d */
};

/* A magic static: parses the environment on the first call. */
const BrlC1213& brl_c1213();
/* Unset or empty is off; a first character of 0, or off, false, no (any case) is off; anything
 * else is on. The rule of env_on(name, false) in win/device/hipnative.cpp, which the host test
 * build does not link. */
bool brl_c1213_env_on(const char* name);
/* The start-up line: the values read back from the struct, and what this build was compiled with. */
void brl_c1213_log_switches();

struct BrlC1213Counters {
    std::atomic<int64_t> sweeps{0}, sweep_entries{0}, sweep_ckpts{0},
        gate_skip_nonfull{0}, window_cap_used{0}, gate_adopt_evals{0}, gate_adopt_capped{0},
        preempt_marks{0}, first_place_kept{0}, rowpf_calls{0}, rowpf_pages{0}, rowpf_beside{0};
};
BrlC1213Counters& brl_c1213_counters();
/* The counter line. With `when` "periodic" it prints at most once a minute, and only when a
 * counter changed since the last print; any other `when` always prints. */
void brl_c1213_log_counters(const char* when);

} // namespace rad
