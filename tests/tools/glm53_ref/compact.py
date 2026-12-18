#!/usr/bin/env python3
"""Turn raw provider captures into compact token-level reference records.

The provider returns text (reasoning, content, tool calls), not ids. The completion text is rebuilt with the
published chat template: render(prompt + assistant turn) minus render(prompt, generation prompt); then it is
tokenized with the published tokenizer. The stop token is appended from finish_reason (stop -> <|user|>,
tool_calls -> <|observation|>). The provider's logprob window (Pareto: top-20, CoreWeave: chosen token only) is
a contiguous run of completion tokens; it is located by byte comparison and stored with its offset.

usage: compact.py <adv-ref dir> <prompts.jsonl> <captures dir> <out.jsonl>
"""
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_prompts  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

STOP_ID = {"stop": 154827, "tool_calls": 154829}  # <|user|>, <|observation|>


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Vocab:
    def __init__(self, tok):
        bd = byte_decoder()
        added = {t.content for t in tok.get_added_tokens_decoder().values()}
        self.bytes_of = {}
        for s, i in tok.get_vocab(with_added_tokens=True).items():
            self.bytes_of[i] = s.encode() if s in added else bytes(bd[c] for c in s)
        self.id_of = {}
        for i, b in sorted(self.bytes_of.items()):
            self.id_of.setdefault(b, i)


def completion_text(tpl, p, effort, msg):
    asst = {"role": "assistant", "content": msg.get("content") or "",
            "reasoning_content": msg.get("reasoning") or ""}
    if msg.get("tool_calls"):
        asst["tool_calls"] = [{"type": "function", "function": {
            "name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"] or "{}")}}
            for tc in msg["tool_calls"]]
    pre = tpl.render(messages=p["messages"], tools=p.get("tools"), add_generation_prompt=True, reasoning_effort=effort)
    full = tpl.render(messages=p["messages"] + [asst], tools=p.get("tools"), add_generation_prompt=False,
                      reasoning_effort=effort)
    head = pre[:-len("<think>")]  # the generation prompt ends with <|assistant|><think>
    assert pre.endswith("<|assistant|><think>") and full.startswith(head + "<think>"), p["id"]
    return full[len(pre):]


def align(vocab, ids, lp):
    want = [bytes(t["bytes"]) if t.get("bytes") is not None else t["token"].encode() for t in lp]
    have = [vocab.bytes_of.get(i, b"") for i in ids]
    n = len(want)
    for o in range(len(have) - n, -1, -1):  # the window sits at the end; search from there
        if have[o:o + n] == want:
            return o
    return None


def main():
    adv_ref, prompts_path, cap_dir, out = map(Path, sys.argv[1:5])
    tok = Tokenizer.from_file(str(adv_ref / "tokenizer.json"))
    vocab = Vocab(tok)
    tpl = build_prompts.template(adv_ref)
    prompts = {json.loads(l)["id"]: json.loads(l) for l in open(prompts_path)}
    stats = {"records": 0, "lp_aligned": 0, "lp_unaligned": 0, "lp_none": 0, "lp_content_retok_mismatch": 0}
    with out.open("w") as f:
        for path in sorted(glob.glob(str(cap_dir / "*" / "*" / "*.r*.json"))):
            if "/check" in path:
                continue
            r = json.load(open(path))
            p = prompts[r["prompt_id"]]
            ch = r["response"]["choices"][0]
            msg = ch.get("message") or {}
            text = completion_text(tpl, p, r["effort"], msg)
            ids = tok.encode(text, add_special_tokens=False).ids
            finish = ch.get("finish_reason")
            if finish in STOP_ID:
                ids.append(STOP_ID[finish])
            think_end = ids.index(154842) if 154842 in ids else None  # </think>
            rec = {"prompt_id": p["id"], "class": p["class"], "effort": r["effort"],
                   "provider": "pareto" if r["provider_req"].startswith("pareto") else "coreweave",
                   "served_by": r["response"].get("provider"), "repeat": r["repeat"], "finish": finish,
                   "ids": ids, "think_end": think_end, "lp_offset": None, "lp": None,
                   "usage_completion_tokens": r["response"]["usage"].get("completion_tokens")}
            lp = (ch.get("logprobs") or {}).get("content") or []
            if lp:
                o = align(vocab, ids, lp)
                if o is None:
                    stats["lp_unaligned"] += 1
                else:
                    stats["lp_aligned"] += 1
                    rows = []
                    for t in lp:
                        top, seen = [], set()
                        for x in t.get("top_logprobs") or []:
                            b = bytes(x["bytes"]) if x.get("bytes") is not None else x["token"].encode()
                            if b in seen or b not in vocab.id_of:
                                continue  # Pareto repeats its first entry
                            seen.add(b)
                            top.append([vocab.id_of[b], round(x["logprob"], 5)])
                        rows.append([round(t["logprob"], 5), top])
                    rec["lp_offset"], rec["lp"] = o, rows
            else:
                stats["lp_none"] += 1
            stats["records"] += 1
            f.write(json.dumps(rec) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
