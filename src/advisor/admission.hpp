// Stage 1's admission (docs/stage-link.md section 7): one function per kind of request, each a pure function of the
// message's bytes, the loaded limits and the conversation's state. It returns a verdict of fixed size and allocates
// nothing, so a refused request costs no memory and touches neither the model nor the store; what a request needs is
// copied, opened, restored, rewound or run only after its verdict admits it. Engine layer, host only.
//
// Every function refuses in one order, and the first pass that fails gives the code:
//   1. protocol       the message's form and its place in the conversation
//   2. context_limit  positions past the effective context
//   3. unsupported    more than this stage was loaded for (drafts a step, rows a chunk)
//   4. oom            an OPEN while the connection holds its most conversations
// So a request that is wrong in two ways always gets the same code, whatever the stage's load at that moment.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "link/frame.hpp"

namespace ragon::advisor {

// kNone: admitted. Otherwise the ERROR to answer and its reason.
struct Verdict {
  link::Code code = link::Code::kNone;
  char why[192] = {};
};

// What an OPEN is checked against.
struct OpenLimits {
  uint64_t context = 0;    // the stage's max_context()
  uint32_t max_draft = 0;  // the stage's max_draft()
  uint32_t vocab = 0;      // the stage's vocab(): a drafted prompt's ids are below it
  uint32_t stride = 0;     // the reuse store's grid; 0: no store
  bool relays = false;     // an intermediate stage: it runs every conversation from position 0
  size_t open = 0;         // conversations open on the OPEN's connection
  size_t max_open = 0;     // the most a connection holds
};
// An admitted OPEN: its fields, and where its arrays sit in the payload.
struct OpenVerdict : Verdict {
  bool resume = false;   // flagged RESUME: answered by ACK at the point it resumes from
  uint32_t k = 0;        // drafts a step
  uint64_t context = 0;  // with k > 0: the driver's context
  uint64_t prompt = 0;   // prompt_tokens (0 when the OPEN names none)
  size_t ids_at = 0;     // without RESUME, with k > 0: the prompt's first id (u32 LE)
  uint32_t stride = 0;   // RESUME: the offer's grid
  size_t tokens_at = 0;  // RESUME: the offer's "tokens" array ('[')
  size_t have_at = 0;    // RESUME: its "have" array ('[')
  uint64_t have = 0;     // RESUME: the points it names
};

// An OPEN without RESUME. Pass 1: no flags, no rows, step 0; an empty payload (no drafts, a prompt of unknown length),
// or one JSON object whose top-level "prompt_tokens", "draft" and "context" are each present at most once and are
// integers of 1 to 9 digits (other members skipped, at most 32 objects and arrays around any value; every string valid
// UTF-8 whose escapes decode to Unicode); a named N at least 1. No "draft" or "draft":0: only JSON whitespace follows.
// K > 0 (at most 64): N and a "context" C above 0 are present, and one newline and exactly N ids below the vocabulary
// follow. Pass 2: N at most the context, with drafts the smaller of this stage's and C. Pass 3: K at most max_draft (0
// on a stage without a draft layer).
OpenVerdict admit_fresh_open(const link::Header& h, const std::vector<uint8_t>& payload, const OpenLimits& lim);
// A RESUME OPEN, on a stage with a store or without one. Pass 1: RESUME alone, no rows; the payload exactly the offer
// {"prompt_tokens": N, "reuse": {"stride": S, "have": [...], "tokens": [...]}}, with drafts also "draft": K and
// "context": C (both or neither), each member once and no other, JSON whitespace only after it, every number an unsigned
// integer without fraction or exponent; N >= 1 (64 bits); K 1 to 64 and C >= 1; S of 32 bits, above 0 and, with a store,
// the store's grid; N ids of 32 bits, with drafts below the vocabulary; at most N / S points, each on the grid, below N,
// largest first; the header's step the largest point (0 when none). Pass 2: N at most the context, with drafts the
// smaller of this stage's and C. Pass 3: K at most max_draft; no points on an intermediate stage (`relays`).
OpenVerdict admit_resume_open(const link::Header& h, const std::vector<uint8_t>& payload, const OpenLimits& lim);
// The one of the two an OPEN's RESUME flag names.
OpenVerdict check_open(const link::Header& h, const std::vector<uint8_t>& payload, const OpenLimits& lim);
// After admission, the only copies: the prompt's ids where the OPEN gives them (an offer's "tokens", else the ids after
// a drafted OPEN's JSON; none otherwise), and the offer's points.
void copy_prompt(const std::vector<uint8_t>& payload, const OpenVerdict& v, std::vector<uint32_t>* ids);
void copy_points(const std::vector<uint8_t>& payload, const OpenVerdict& v, std::vector<uint32_t>* have);

// Where an open conversation stands: what its next ROWS must be.
struct SessionState {
  bool decode = false;    // the prompt's FINAL chunk ran
  bool grid = false;      // RESUME on a stage with a store: the prompt's chunks sit on the chunk grid and are full
  uint64_t position = 0;  // the next run starts here: after a drafted batch, past the drafts it kept
  uint64_t prompt = 0;    // the prompt's length; 0: not named, the prompt ends at its first FINAL
  uint64_t context = 0;   // the effective context: this stage's, with drafts the smaller of it and the driver's
  uint32_t k = 0;         // drafts a step
  uint32_t drafts = 0;    // drafts the last TOKEN offered
};
struct RowsLimits {
  uint32_t row_bytes = 0;
  uint32_t max_rows = 0;
};
struct RowsVerdict : Verdict {
  bool final = false;
  bool drafted = false;
};
// A run of rows in an open conversation. Pass 1: FINAL and DRAFT the only flags; at least one row and rows x row_bytes
// bytes; it starts at the conversation's position. In the prompt: no DRAFT, never past the prompt's length and FINAL
// exactly at it, and on the grid (`grid`) a chunk starts at a multiple of max_rows and only the last is shorter. After
// it: FINAL, one row and the offered drafts, DRAFT exactly in a conversation with drafts (also when none was offered).
// Pass 2: its end at most the effective context. Pass 3: at most max_rows rows.
RowsVerdict admit_rows(const link::Header& h, const std::vector<uint8_t>& payload, const SessionState& s,
                       const RowsLimits& lim);

// CLOSE or CANCEL: no flags, step, rows or bytes (protocol otherwise).
Verdict admit_terminal(const link::Header& h, const std::vector<uint8_t>& payload);

}  // namespace ragon::advisor
