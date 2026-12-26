"""Recompute the five-prompt P-speed table from the sealed arm and streaming records."""
import json
import math
import re
import sys
from pathlib import Path
from statistics import median

from measure_box import ARMS, MINIMUM

HERE = Path(__file__).resolve().parent
NAMES = ("code-11", "code-12", "code-09", "code-15", "code-06")
STOPS = [154820, 154827, 154829]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def streams(path):
    answers = {}
    tokens = []
    start = previous = None
    for stamp, value in rows(path):
        require(previous is None or stamp >= previous, "stream clock reversed")
        previous = stamp
        if value == "start":
            require(start is None, "duplicate start")
            start = stamp
        elif value == "ready":
            continue
        elif isinstance(value, int):
            tokens.append((stamp, value))
        else:
            require(start is not None and value not in answers and tokens, "incomplete stream")
            answers[value] = (start, tokens)
            tokens, start = [], stamp
    require(not tokens and tuple(answers) == NAMES, "missing stream boundary")
    return answers


def first_words(start, tokens, vocab):
    # The pinned high-effort template opens the reasoning section in the prompt.
    first = visible = None
    thinking = True
    for stamp, token in tokens:
        piece = vocab[token]
        if piece == "</think>":
            thinking = False
        elif not piece.startswith("<") and re.search(r"[a-zA-Z0-9]", piece):
            if first is None:
                first = stamp - start
            if not thinking:
                visible = stamp - start
                break
    require(first is not None, "no streamed word")
    return first, visible


def check(folder, kit=HERE):
    identities = json.loads((folder / "identity.json").read_text())
    prompts = {r["id"]: r["render"]["high"] for r in rows(kit / "items.jsonl")}
    require(tuple(prompts) == NAMES, "wrong five prompts")
    tok = json.loads((kit / "tokenizer.json").read_text())
    vocab = {v: k for k, v in tok["model"]["vocab"].items()}
    vocab.update({r["id"]: r["content"] for r in tok["added_tokens"]})
    events = rows(folder / "events.jsonl")
    omitted = {e["omitted"] for _, _, e in events if e and "omitted" in e}
    refused = {e["refused_before_load"]: e["ranks"] for _, _, e in events if e and "refused_before_load" in e}
    failures, observations, saved, memory = [], {}, {}, {}
    for tag, (role, form, depth) in ARMS.items():
        if tag in refused:
            admissions = {stage: e for _, stage, e in events if e and e.get("arm") == tag
                          and e.get("state") == "admission"}
            needed = MINIMUM[form, depth]
            require(set(admissions) == {0, 1} and all(admissions[i]["minimum_mib"] == needed[i] for i in admissions)
                    and {i for i in admissions if admissions[i]["free_mib"] < needed[i]} == set(map(int, refused[tag]))
                    and refused[tag], "refusal lacks matching native floor evidence")
            require(not any(folder.glob(f"{tag}.*")), "refused arm has stage output")
            continue
        if tag in omitted:
            require(tag.startswith("D16-") or tag == "plain", "invalid omission")
            require(not (folder / f"{tag}.jsonl").exists(), "omitted arm has answers")
            continue
        try:
            answers = rows(folder / f"{tag}.jsonl")
            require(tuple(r["prompt_id"] for r in answers) == NAMES, "missing or repeated prompt")
            arrivals = streams(folder / f"{tag}.stream")
            points = []
            for stage in range(2):
                samples = rows(folder / f"{tag}.{stage}.mem")
                adm = [e for _, rank, e in events if rank == stage and e and e.get("arm") == tag
                       and e.get("state") == "admission"]
                needed = MINIMUM[form, depth][stage]
                require(adm and all(e["minimum_mib"] == needed and e["free_mib"] >= needed for e in adm),
                        f"stage {stage} admission")
                log = (folder / f"{tag}.{stage}.log").read_text()
                plan = re.search(rf"stage {stage}: plans ([\d.]+) GiB \(\d+ conversations, {form} weights\)", log)
                require(plan and abs(float(plan[1]) - (needed - 10240) / 1024) <= .0061
                        and " loaded in " in log, f"stage {stage} native plan or load")
                require(len(samples) >= 2 and all(r[1] > 8192 and not r[4] and r[5] for r in samples)
                        and all(0 <= b[0] - a[0] <= 12 for a, b in zip(samples, samples[1:])),
                        f"stage {stage} memory floor, sampler gap or foreign GPU")
                if stage == 0:
                    require(samples[0][0] <= arrivals[NAMES[0]][1][0][0]
                            and samples[-1][0] >= arrivals[NAMES[-1]][1][-1][0], "stage 0 trace coverage")
                points.append(min(r[1] for r in samples))
            memory[tag] = points
            observed, sequences = {}, {}
            for q in answers:
                name, run, ids = q["prompt_id"], q["run"], q["ids"]
                require(run["build"] == identities[role] and run["ckpt"] == identities["ckpt"]
                        and run["cut"] == 24 and run["layers"] == 45 and run["max_chunk"] == 512
                        and run["weights"] == form and run.get("draft", 0) == depth
                        and run.get("reuse_mb", 0) == 0 and run["stop"] == STOPS, "run identity")
                require(q["n_prompt"] == prompts[name]["n_tokens"] and q["prompt_sha256"] == prompts[name]["ids_sha256"]
                        and q["effort"] == "high" and q["max_new"] == 512, "prompt identity")
                require(1 < len(ids) <= 512 and all(type(i) is int and i in vocab for i in ids)
                        and (q["end"] == "stop" and ids[-1] in STOPS or q["end"] == "max_new" and len(ids) == 512)
                        and not any(i in STOPS for i in ids[:-1]), "incomplete answer")
                start, tokens = arrivals[name]
                require([v for _, v in tokens] == ids, "stream IDs differ")
                first, visible = first_words(start, tokens, vocab)
                pre, dec = q["prefill_ms"], q["decode_ms"]
                require(all(math.isfinite(x) and x > 0 for x in (pre, dec)), "bad clock")
                steps = q.get("steps") if depth else len(ids) - 1
                require(isinstance(steps, int) and 0 < steps <= len(ids) - 1, "round count")
                if depth:
                    require(len(q["proposed"]) == steps + 1 and 0 <= q["accepted"] <= q["drafted"] <= steps * depth,
                            "draft counters")
                observed[name] = dict(decode=(len(ids)-1)*1000/dec, prompt=q["n_prompt"]*1000/pre,
                                      round_ms=dec/steps, tokens_per_round=(len(ids)-1)/steps,
                                      first_word_s=first, answer_word_s=visible)
                sequences[name] = (ids, q["end"])
            observations[tag], saved[tag] = observed, sequences
        except (OSError, KeyError, ValueError, TypeError, IndexError) as err:
            failures.append(f"{tag}: {err}")
    for tag, answers in saved.items():
        form = ARMS[tag][1]
        control = "plain" if form == "w8" and "plain" in saved else ("B8-1" if form == "w8" else "B16-1")
        if control in saved:
            for name in NAMES:
                if answers[name] != saved[control][name]:
                    failures.append(f"{tag}/{name}: token mismatch against {control}")
    restored = {rank for _, rank, e in events if e and e.get("state") == "restored"}
    if restored != {0, 1}:
        failures.append("both service guards must confirm restoration")
    summary = {}
    for arm in ("B16", "B8", "D8", "D16", "plain"):
        tags = [t for t in observations if t.split("-")[0] == arm]
        if len(tags) != (1 if arm == "plain" else 3):
            continue
        pooled = [observations[t][n] for t in tags for n in NAMES]
        def aggregate(points):
            return {key: median(vals) if (vals := [p[key] for p in points if p[key] is not None]) else None
                    for key in points[0]}
        summary[arm] = {"all": aggregate(pooled), "prompts": {
            n: aggregate([observations[t][n] for t in tags]) for n in NAMES},
            "min_mib": [min(memory[t][stage] for t in tags) for stage in (0, 1)]}
    return dict(failures=failures, refused=refused, omitted=sorted(omitted), identity_control="plain" in saved,
                summary=summary, observations=observations, memory=memory)


if __name__ == "__main__":
    result = check(Path(sys.argv[1]))
    print(json.dumps(result, indent=2))
    sys.exit(bool(result["failures"]))
