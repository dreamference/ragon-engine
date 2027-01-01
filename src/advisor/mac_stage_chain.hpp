// The command of one stage joined to its neighbors: `ragon-mac-stage` with --listen or --peer (tools/ragon_mac_stage.cpp).
// Three such processes, one a Mac, are the chain: stage 1 and stage 2 serve, stage 0 answers prompts. Built only with
// the encrypted link (OpenSSL 3); without it the command still loads and proves a stage alone (mac_stage_run.hpp).
//
//   --ckpt DIR --stage 2 --listen [ADDR:]PORT --link-key FILE --link-peers FILE
//   --ckpt DIR --stage 1 --listen [ADDR:]PORT --peer HOST:PORT --link-key FILE --link-peers FILE --next-link-peers FILE
//   --ckpt DIR --stage 0 --peer HOST:PORT --link-key FILE --link-peers FILE [--out FILE] with one of
//       --tokens IDS[;IDS...] --max-new N
//       --prompts FILE --tokenizer tokenizer.json [--efforts low|high|low,high] [--max-new N]   (prompt_jobs)
//   stages 1 and 2: [--record FILE]   what a neighbor gets that asks what is installed here (docs/stage-link.md section 1)
//   all three: [--up-wait SECONDS]   how long to wait for the next stage (default 900: it may be loading)
//              [--layers A-B] [--stage-cuts 16,32]   the split the caller expects: any but the chain's own is refused
//
// --link-peers pins the key of the previous stage, on stage 0 that of stage 1; --next-link-peers that of the next one.
// Replies return through the previous stage, so no stage needs a way to any but its neighbors. A stage answers questions on
// its port before it loads; it lets the previous stage in, and says on `err` that it listens, only once the stages after it
// are there. Stage 0 prints a JSON line per answer (pair_run.hpp, answer_line),
// or appends it to --out, where answers of the same run are kept and not asked again; a failed one goes to `err` and the
// next prompt runs when the chain is whole again. With RAGON_ADVISOR_STREAM_IDS=1 and no --out each token id is printed on
// a line of its own as soon as it is there, before its answer's line; a failed answer then ends the run
// (stage_output.hpp, which also says what becomes of a reader that does not read).
#pragma once

#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "advisor/mac_stage_run.hpp"
#include "advisor/pair_run.hpp"

namespace ragon::advisor::mac {

// Whether these arguments ask for a stage of a chain and not for one alone.
bool joins_chain(const std::vector<std::string>& args);

// Opens a tokenizer.json with the model's chat template, for --prompts.
using OpenPrompts = std::function<PromptIds(const std::string& tokenizer_json)>;

// `memory` and `open` as for stage_command. A serving stage returns only by an exception, a refusal or, the last one,
// when stage 1 never came within --up-wait: it is ended by a signal. Exit codes: 0; 1 for a checkpoint, key or link that
// cannot be used; 3 when an answer failed, the next stage did not come up in time, stage 1 never came as above, or the reader of `out` left or read nothing for 5 minutes (stage_output.hpp); 5 when --out
// holds another run's answers or is being written, or a prompt's render is not the one its file names; 64 for bad arguments, before anything is opened; kLowMemoryExit (75) when the stage is refused or runs short of memory.
int chain_command(const std::vector<std::string>& args, const StageMemoryPolicy& memory,
                  const OpenStageRunner& open, const OpenPrompts& prompts, std::ostream& out,
                  std::ostream& err);

}  // namespace ragon::advisor::mac
