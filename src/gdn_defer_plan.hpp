// Host arithmetic of QE_GDN_DEFER (gdn_defer.cuh). No CUDA here: tests/gdn_defer compiles this file alone.
#pragma once
#include <cstddef>

// Replay records a slot can hold. The log is cut in steps of an eighth of one recurrent state (make_state), and one
// state is the least a slot owns in the snapshot pool: a ninth record would be the first of the next slot.
constexpr int GDN_RECORDS = 8;
// Planes of BMAX words in the segment table of a target decode step: 0-2 row, rows, slot; 3 source; 4 pending records;
// then, with the option, 5 the write flag of the segment; with the check, 6-10 the table of the reference kernel.
constexpr int GDN_SEG_WRITE = 5, GDN_SEG_REF = 6, GDN_SEG_REF_END = GDN_SEG_REF + 5;

// What one segment does with its recurrent states in one step.
//   write: the state after the first row goes to memory (what every step does with the option off); the other rows are
//          logged from record 0.
//   else:  nothing is written, every row is logged after the `pending` records already there.
// Records of drafts rejected later are simply written over: a slot owes `base` + accepted drafts after the step.
struct GdnTurn { int base; bool write, forced; };
inline GdnTurn gdn_turn(int every, long step, int slot, int pending, int rows) {
    // The slot number shifts the period, so that a step writes about one slot in `every` and the traffic stays even.
    const bool due = !every || (step + slot) % every == 0;
    const bool full = pending + rows > GDN_RECORDS;
    return {due || full ? 0 : pending + 1, due || full, full && !due};
}

// Why the option cannot run in this configuration, or null. last: snapshot entries of the last slot (floats: pitch each).
inline const char* gdn_defer_refused(int every, bool replay, bool rec_check, int fault, bool check, bool snaps_for_all,
                                     int last, size_t pitch, size_t state) {
    if (!every) return check || fault ? "QE_GDN_DEFER_CHECK and QE_GDN_DEFER_FAULT need QE_GDN_DEFER=2, 3 or 4" : nullptr;
    if (!replay) return "needs QE_GDN_REPLAY=1 (its records are the pending updates)";
    if (rec_check) return "not with QE_GDN_REPLAY=2 or QE_GDN_ROWS=2: they expect the state in memory after every step; use QE_GDN_DEFER_CHECK=1";
    if (fault && !check) return "QE_GDN_DEFER_FAULT needs QE_GDN_DEFER_CHECK=1";
    if (!snaps_for_all) return "every slot needs snapshot space: set QE_SAT_MTP above 0, or no more slots than QE_SPEC_SLOTS";
    if (last * pitch < state) return "the snapshot space of a slot does not hold eight records";
    return nullptr;
}
