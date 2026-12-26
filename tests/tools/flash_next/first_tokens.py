#!/usr/bin/env python3
"""The answers of the three stages on three Macs against those of the same stages one after the other on one Mac.

    first_tokens.py SUMS PLAN TURNED ANSWERS        exit code 0 only when every check is PASS

PLAN: {"build": the program's sha256, "prompts": [{"n", "tokens", "id"}], "tokens_judged"}; `id` is whole_model.py's token.
TURNED: what ragon-mac-stage-turn said to the same prompts, a line {"n_prompt", "id", "gap", "digest"} each.
SUMS: sha256sum's list. PLAN and TURNED are compared in the bytes they are read from, so no other file can take their place.
ANSWERS: what ragon-mac-stage printed. Its token, lead and logit digest must be TURNED's at every prompt: the split and the
link change no bit. Whether the token is right is a second question, which only a plan with `tokens_judged` can answer."""
import hashlib
import json
import sys


def inputs(sums, plan, turned):
    """PLAN and TURNED, each only as the file SUMS has under its name."""
    listed, texts = dict(reversed(line.split()) for line in open(sums)), []
    for path in (plan, turned):
        raw, name = open(path, "rb").read(), path.rpartition("/")[2]
        if listed.get(name) != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"{path} is not the {name} of {sums}")
        texts.append(raw)
    return json.loads(texts[0]), [json.loads(line) for line in texts[1].splitlines()]


def check(answers, plan, turned, say):
    """Calls say(name, good, note) for every check; `say` counts the failures."""
    answers = [json.loads(line) for line in answers.splitlines()]
    got = [(a["n_prompt"], a["ids"][0], a["gaps"][0], a["digests"][0]) for a in answers]
    want = [(a["n_prompt"], a["id"], a["gap"], a["digest"]) for a in turned]
    say("an answer to every prompt", [a[0] for a in got] == [p["n"] for p in plan["prompts"]] == [a[0] for a in want], f"{len(got)} of {len(want)}")
    say("the program is the one of the one-Mac answers", bool(answers) and all(a["run"]["build"] == plan["build"] for a in answers))
    say("tokens, leads and digests equal the three stages one after the other on one Mac", got == want, f"{got} want {want}")
    if plan["tokens_judged"]:
        want = [p["id"] for p in plan["prompts"]]
        say("the reference's token at every prompt", [a[1] for a in got] == want, f"want {want}")
    else:
        print("NO VERDICT on the tokens: RULE.md found too few prompts that can judge the program", flush=True)


def main(sums, plan, turned, answers):
    failed = []

    def say(name, good, note=""):
        print("PASS" if good else "FAIL", name, note, flush=True)
        failed.extend([name] * (not good))

    check(open(answers).read(), *inputs(sums, plan, turned), say)
    return min(len(failed), 1)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
