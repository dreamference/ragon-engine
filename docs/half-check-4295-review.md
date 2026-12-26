# Half-check kit review for #4295

**Verdict:** REJECT seal `2d24575d46b4724c55e31ae222679b6b35057f9a3647c16465bfeed64a2ee0f0`.
Both 36-entry manifests verified. Applying the supplied patch to kit
`e4bc2fcb0288441473aa9538ca9f8f8f2ef62b1fc09c4e7ec83571a6319fcb2c`
reproduced the candidate, including its manifest.

## Two required changes to the SSH diagnostic

The following cases exercise the first inventory question through the sealed
driver. Set `TRIES=2` and `AGAIN=0` in a temporary copy of its configuration.
Put a stand-in SSH executable first on the path. For each attempt it emits no
stdout. For exit 1 it writes a parser refusal to stderr. For SIGTERM it
terminates itself before answering. Each invocation of the driver exited 1
before it started a layer.

| First attempt | Second attempt | Observed diagnosis | Expected diagnosis |
| --- | --- | --- | --- |
| 1 | 255 | No answer | Report the observed refusal and the later loss |
| 255 | 1 | Refused | Refused |
| 255 | 255 | No answer | No answer |
| 124 | 124 | No answer | No answer |
| 137 | 137 | No answer | No answer |
| SIGTERM | SIGTERM | Remote refusal, exit 143 | Interrupted without an answer |

1. Preserve and report a refusal when it happens. Clearing the per-box
   diagnostic before each retry erases evidence before the operator sees it.
2. Require evidence before attributing a refusal to the remote shell. The
   status seen by the driver also represents local interruptions. Preserve
   the raw status and diagnostic for ambiguous outcomes.

## Windows rehearsal and block safety

The shell driver removes the comma before sending a state word. The remote
comparison uses the same delimiter. The saved rehearsal recorded five
requests carrying `running`, spaced 21–22 seconds apart. The box recorded
104 seconds between `running,` and `freed cut` within a 181-second hold.
The driver received the cut, exited 1, and both locks were released. The
second rehearsal finished three blocks and passed all 14 judge rules.

The original six-question assertion failed. These records establish the
behavior directly and explain why five questions fit. The corrected bound
was never executed on Windows. The saved evidence suffices for this review.

Keeping the supervisor running during a refusal is safe for this repair.
The supervisor enforces the hold. A driver pass requires a fresh terminal
answer, verified records, the program's successful final state and a passing
judge. A sustained loss of contact can delay the driver's failure through
the active retry and cleanup even after its nominal wait expires.
