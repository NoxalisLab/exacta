// Verdict of a check (QE_GDN_DEFER_CHECK, QE_HC_PARTS_CHECK, QE_MOE_PLAN_CHECK, QE_WAVES_CHECK) when the engine ends normally.
// A difference has already stopped the rank with code 3. What is left: a check that compared nothing, or not everything it was
// asked to, and an injected fault that did not stop the run. No CUDA here: tests/check_end_test.cpp compiles this file.
#pragma once
#include <cstdio>
#include <string>

// asked: the check was requested. compared: words or launches compared. idle: requested parts that never ran, "" if none.
// fault: number of the injected fault, 0 for none; applied: it changed something.
// Exit code: 0 all compared, 3 as for a difference. 4 is a fault run that reached its end: a script that expects the code 3 of
// a fault that was seen must not take it for one.
inline int check_end(int rank, const char* name, bool asked, unsigned long long compared, const std::string& idle, int fault, bool applied) {
    if (!asked) return 0;
    if (fault) {
        fprintf(stderr, "rank %d QE_%s_CHECK FAULT %d %s\n", rank, name, fault, applied ? "NOT SEEN: it was applied and the engine reached its end" : "VOID: it was never applied");
        return 4;
    }
    if (!compared || !idle.empty()) {
        fprintf(stderr, "rank %d QE_%s_CHECK FAILED: %s%s\n", rank, name, compared ? "never ran: " : "nothing compared", compared ? idle.c_str() : "");
        return 3;
    }
    fprintf(stderr, "rank %d QE_%s_CHECK end: ok, %llu compared\n", rank, name, compared);
    return 0;
}
