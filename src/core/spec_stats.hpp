#pragma once

#include <vector>

namespace ragon {

// Counters of speculative steps since the last reset.
struct SpecStats {
  long steps = 0;
  long drafted = 0;   // drafted tokens offered to the verify
  long accepted = 0;  // drafted tokens accepted
  std::vector<long> accept_hist = std::vector<long>(33, 0);
  double draft_seconds = 0, verify_seconds = 0, commit_seconds = 0;
  long lookup_steps = 0, lookup_accepted = 0;  // steps that verified the lookup chain, and its accepted tokens
  // M4 §2: steps this session took inside a batch (speculate_batch with two or more sequences). A batched step's
  // draft, verify and commit times are the batch's wall times, charged to each sequence in it, so a session's
  // seconds per step read as its own step period.
  long batched_steps = 0;
  long fanout_steps = 0;  // BATCHING P4d: plain steps taken inside step_batch (not in `steps` or `batched_steps`)
  // BACKLOG 26: tree verifies, those whose accepted path left the chain, and the off-chain tokens they accepted.
  long tree_steps = 0, tree_branch_steps = 0, tree_off_chain = 0;
  // BACKLOG 19: drafts with the sparse head, and the session's switches to the full head (its fallback).
  long sparse_steps = 0, sparse_fallbacks = 0;
  // BACKLOG 10: plain one-row steps the drafter-off guard took instead of a speculative step (not counted in `steps`),
  // and its switches (off, or back on).
  long drafter_off_steps = 0, drafter_switches = 0;
  long ride_steps = 0;  // BATCHING §5.8 stage 10: of those, the ones that rode in a batch's verify (speculate_batch)
  // With a drafter, a server's other rows decoded one at a time, by reason: sampling the drafter does not serve (top_k 0
  // or above 64) and the plain fan-out. An answer ends before a block of one, so with drafter_off_steps they are all.
  long plain_sampling = 0, plain_fanout = 0;
  // Shadow scoring, per bucket of match length (3, 4-7, 8-15, 16-31, 32+): steps with a proposal, the
  // tokens the proposal would have had accepted (its agreement with what was generated next), and the
  // drafter's accepted tokens on the same steps. `shadow_best` adds up the better of the two per step.
  long shadow_steps[5] = {}, shadow_lookup[5] = {}, shadow_dflash[5] = {};
  long shadow_best = 0, shadow_total_steps = 0, shadow_dflash_all = 0;
};

}  // namespace ragon
