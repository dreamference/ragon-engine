#!/usr/bin/env python3
"""Pictures through the Mac server (--vision on|off), on a generated model: the routes, the counts, the refusals, and a start
with the option off, on, and on without what it needs. The tower has the published shapes and is zero but for a few values,
which tell red from blue, so on a Mac the answer depends on the picture: A for a red one, B for a blue one. The stand-in
server of the host builds (tests/metal_standin) has no such model: it always says OK and logs what its tower was given.

    python3 tests/metal_pictures_test.py SERVER [--metal]      (ctest: metal_pictures, metal_pictures_standin)
    python3 tests/metal_pictures_test.py SERVER --metal --checkpoint DIR      the published model's own answers, and no other test
"""
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True
METAL = "--metal" in sys.argv[2:]
os.environ["RAGON_SERVE_BIN"] = sys.argv[1]

from test_vision import BLUE, RED, claiming, png  # noqa: E402
from tiny_checkpoint import write_checkpoint  # noqa: E402
from tiny_recall import Tensors  # noqa: E402
from tiny_load_ckpts import vision_shapes  # noqa: E402
from tiny_server import CLEAN_ENV, running_server, server_argv  # noqa: E402

WIDTH, CONTEXT, FIRST_ID, ROWS = 1024, 8192, 1000000, 64  # a picture of 256 x 256 is 64 rows
REFUSAL = "images are not supported on the Metal backend"
OMITTED = "[image omitted: this build has no image input]"
# The stand-in reads the host's memory too, which the plan with pictures must fit whatever the reserve.
FLAGS = ["--max-context", str(CONTEXT), "--chunk", "128", "--sessions", "1", "--host-reserve-mb", "0",
         "--admit-reserve-mb", "0", "--start-wait-seconds", "0"]
ENV = {"RAGON_METAL_ANE": "0", "RAGON_METAL_PROJ": "fp8", **({} if METAL else {"RAGON_METAL_SERVE_HOST_LOOP": "1"})}


def write_tower(root, **changed):
    """The tower beside the text model, as a second shard. Of a patch's 1,536 values the first 512 are red and the last 512 blue:
    a mean of each goes into columns 0 and 1, through the merger's norm and GELU into the text model's columns 10 and 11."""
    shapes = {name: shape for name, shape in vision_shapes().items() if changed.get(name, shape)}
    shapes["model.visual.patch_embed.proj.weight"] = [1152, 3, 2, 16, 16]
    shapes["model.visual.merger.linear_fc2.weight"] = [WIDTH, 4608]
    shapes["model.visual.merger.linear_fc2.bias"] = [WIDTH]
    shapes.update({name: shape for name, shape in changed.items() if shape})
    (root / "tower").mkdir(exist_ok=True)
    Tensors().write(root / "tower", shapes)
    shard = root / "tower.safetensors"
    (root / "tower" / "model.safetensors").replace(shard)
    values = {"patch_embed.proj.weight": [(i, 1 / 512) for i in range(512)] + [(1536 + i, 1 / 512) for i in range(1024, 1536)],
              "merger.norm.weight": [(i, 1.0) for i in range(1152)],
              "merger.linear_fc1.weight": [(0, 1.0), (4608 + 1, 1.0)],
              "merger.linear_fc2.weight": [(10 * 4608, 1 / 24), (11 * 4608 + 1, 1 / 24)]}
    with shard.open("r+b") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        for name, cells in values.items():
            if (entry := header.get("model.visual." + name)) is None:
                continue
            for index, value in cells:
                f.seek(8 + size + entry["data_offsets"][0] + 2 * index)
                f.write(struct.pack("<f", value)[2:])
    with (root / "model.safetensors").open("rb") as f:
        text = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    names = {**dict.fromkeys(text, "model.safetensors"), **dict.fromkeys(shapes, shard.name)}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))


def part(url, responses=False):
    return {"type": "input_image", "image_url": url} if responses else {"type": "image_url", "image_url": {"url": url}}


def chat(*content, **more):
    return {"messages": [{"role": "user", "content": list(content)}], "temperature": 0, "max_tokens": 4,
            "chat_template_kwargs": {"enable_thinking": False}, **more}


def words(text, responses=False):
    return {"type": "input_text" if responses else "text", "text": text}


CALL = {"type": "function_call", "call_id": "c1", "name": "view_image", "arguments": "{}"}


def responses(*items, **more):
    return {"input": list(items), "reasoning": {"effort": "none"}, "temperature": 0, "max_output_tokens": 4, **more}


def user(*content):
    return {"type": "message", "role": "user", "content": list(content)}


def says(reply, letter):
    want = letter if METAL else "OK"
    if "choices" in reply:
        got = reply["choices"][0]["message"]["content"]
    else:
        got = "".join(p["text"] for item in reply["output"] if item["type"] == "message" for p in item["content"])
    assert got == want, f"{got!r}, not {want!r}"


def ok(server, path, body):
    status, reply = server.request(path, body)
    assert status == 200, f"{path}: {status} {str(reply)[:500]}"
    return reply


def refused(server, path, body, code, *texts):
    status, reply = server.request(path, body)
    assert status == 400 and reply["error"].get("code") == code, f"{path}: {status} {str(reply)[:500]}"
    assert all(t in reply["error"]["message"] for t in texts), reply
    return reply["error"]["message"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def start_fails(root, *flags, code=3, env={}, common=FLAGS):
    """A start that must be refused: its output, in which the server was never ready."""
    done = subprocess.run(server_argv(root, "--port", free_port(), *common, *flags, metal=True), env={**CLEAN_ENV, **ENV, **env},
                          capture_output=True, text=True, timeout=120)
    log = done.stdout + done.stderr
    assert done.returncode == code and "listening on" not in log, f"exit {done.returncode}: {log[-2000:]}"
    return log


def capabilities(server, images):
    original = server.request("/model_info")
    alias = server.request("/get_model_info")
    assert original == alias, (original, alias)
    code, info = original
    assert code == 200 and info.get("is_generation") is True, original
    assert info.get("has_image_understanding") is images, info


def off_reads_no_tower_and_answers_as_before(root):
    """The checkpoint's tower is broken, which nobody sees; the same checkpoint does not start with pictures on."""
    bad = "model.visual.blocks.26.mlp.linear_fc2.bias"
    write_tower(root, **{bad: None})
    for flags in ([], ["--vision", "off"]):
        with running_server(root, *FLAGS, *flags, env=ENV, metal=True) as server:
            capabilities(server, False)
            assert "metal serve: pictures off" in server.log() and "GB)" in server.log() and "pictures 2" not in server.log(), server.log()
            look = chat(words("look"), part(RED))
            for path, body in (("/v1/chat/completions", look), ("/v1/chat/completions", {**look, "stream": True}), ("/tokenize", look),
                               ("/v1/responses", responses(user(part(RED, True))))):
                assert refused(server, path, body, None) == REFUSAL
            for tail in ([user(words("and?", True))], [CALL, {"type": "function_call_output", "call_id": "c1", "output": [part(RED, True)]}]):
                ok(server, "/v1/responses", responses(user(words("x", True), *([part(RED, True)] if len(tail) == 1 else [])), *tail))
            history = [{"role": "user", "content": [words("x"), part(RED)]}, {"role": "assistant", "content": "y"}, {"role": "user", "content": "z"}]
            told = [{**history[0], "content": [words("x"), words(OMITTED)]}, *history[1:]]
            assert ok(server, "/tokenize", {"messages": history}) == ok(server, "/tokenize", {"messages": told})
    log = start_fails(root, "--vision", "on")
    assert "ragon-serve: refused to start: pictures: " in log and bad in log and "loaded in" not in log, log
    write_tower(root)


def on_needs_a_plan_with_room(root):
    start_fails(root, "--vision", "maybe", code=2)
    log = start_fails(root, "--vision", "on", "--host-reserve-mb", str(1 << 40))
    assert re.search(r"refused to start: .*pictures 2\.9 GB", log), log  # tower, its rows, one decoding, 96 MiB of patches


def on_needs_memory_that_comes_back(root):
    """A Mac program that cannot start itself again keeps the allocator's large blocks, for which the plan has no number."""
    import metal_freed_memory_test as freed  # it reads the server's path from the same argument

    program = root / "once"
    shutil.copy2(sys.argv[1], program)
    argv = server_argv(root, "--port", free_port(), *FLAGS, "--vision", "on", metal=True)
    log = root / "once.log"
    pid = freed.start_changed([str(program), *argv[1:]], {**CLEAN_ENV, **ENV}, log, lambda: program.chmod(0o644))
    code, log = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), log.read_text()  # a server that serves: the test's time limit
    assert code == 3 and "refused to start: pictures: " in log and "could not verify that macOS releases the memory" in log, (code, log)


def weights_that_metal_copies_are_planned(root):
    """Only the stand-in can be told how many: 300 GB fit no host, 1 GB fits beside this model."""
    log = start_fails(root, "--vision", "on", env={"RAGON_STANDIN_TOWER_COPIES": "300000000000"})
    assert "refused to start: pictures: 300.0 GB of the tower cannot be read in place: no room for 1 sessions" in log, log
    with running_server(root, *FLAGS, "--vision", "on", env={**ENV, "RAGON_STANDIN_TOWER_COPIES": "1000000000"}, metal=True) as server:
        says(ok(server, "/v1/chat/completions", chat(part(RED))), "A")


def a_small_mac_has_room_for_what_metal_copies(root):
    """A 32 GB Mac without --sessions starts with a warning while it takes some of the 6,144 MB to be kept free, never with a plan
    above its memory. Both also hold when Metal copies 20 MiB of the tower, which the first plan does not know."""
    flags = ["--max-context", str(CONTEXT), "--chunk", "128", "--admit-reserve-mb", "0", "--start-wait-seconds", "0", "--vision", "on"]

    def env(available, copies=20 << 20):
        return {**ENV, "RAGON_STANDIN_HOST_MB": f"{available} 32768", "RAGON_STANDIN_TOWER_COPIES": str(copies)}

    log = start_fails(root, common=flags, env=env(1))
    plan = int(re.search(r"refused to start: .* needs (\d+) MB and only 1 MB is available", log)[1])
    log = start_fails(root, common=flags, env=env(plan + 19))
    assert re.search(rf"refused to start: pictures: .* of the tower cannot be read in place: .* needs {plan + 20} MB and only {plan + 19} MB", log), log
    # the plan fits to the megabyte; the first one kept the reserve free and the copies take of it; they leave it free
    for available, copies, warned in ((plan, 0, plan), (plan + 20, 20 << 20, plan + 20), (plan + 6144, 20 << 20, plan + 20), (plan + 6164, 20 << 20, None)):
        with running_server(root, *flags, env=env(available, copies), metal=True) as server:
            says(ok(server, "/v1/chat/completions", chat(part(RED))), "A")
            note, log = server.request("/model_info")[1].get("sessions_note", ""), server.log()
            assert ("WARNING: this 32 GB Mac" in log) == (warned is not None), (available, log)
            assert warned is None or f"(plan {warned} MB, {available} MB available, 6144 MB should stay free)" in note, (available, note)


def a_picture_the_tower_failed_on(root):
    """It ends its request only, and leaves the rows of no picture: the one before it is read again."""
    with running_server(root, *FLAGS, "--vision", "on", env={**ENV, "RAGON_STANDIN_TOWER_FAILS": "2"}, metal=True) as server:
        says(ok(server, "/v1/chat/completions", chat(part(RED))), "A")
        status, reply = server.request("/v1/chat/completions", chat(part(BLUE)))
        assert status == 500 and "a failed tower" in reply["error"]["message"], (status, reply)
        says(ok(server, "/v1/chat/completions", chat(part(RED))), "A")
        says(ok(server, "/v1/chat/completions", chat(part(BLUE))), "B")
        assert re.findall("stand-in tower: 16 x 16, (.*)", server.log()) == ["red", "red", "blue"], server.log()


def a_restart_gives_a_picture_another_id(root):
    """With --reopen DIR: what is saved is the text in front of the first picture, since the next process may give the picture's id
    to another one. The same text with no picture is read from the drive."""
    lead = "".join(chr(97 + i * 7 % 26) for i in range(300))
    flags = [*FLAGS, "--vision", "on", "--reopen", str(root / "drive")]
    asks = [(RED, "A"), (BLUE, "B")]
    text = chat(words(lead + "!"))
    with running_server(root, *flags, env=ENV, metal=True) as server:
        ok(server, "/v1/chat/completions", text)
        for url, letter in asks:
            says(ok(server, "/v1/chat/completions", chat(words(lead), part(url))), letter)
    with running_server(root, *flags, env=ENV, metal=True) as server:
        for url, letter in reversed(asks):
            reply = ok(server, "/v1/chat/completions", chat(words(lead), part(url)))
            says(reply, letter)
            assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] < reply["usage"]["prompt_tokens"] - ROWS, reply["usage"]


def every_route_reads_pictures(server):
    capabilities(server, True)
    log = server.log()
    assert re.search(r"memory plan .*pictures 2\.9 GB", log) and log.index("pictures on") < log.index("listening on"), log
    assert "memory not locked" not in log, log  # the tower reads the text model's files too; only some Macs refuse to start then
    plain = ok(server, "/tokenize", chat(words("what?")))
    marks = ok(server, "/tokenize", {"prompt": "<|vision_start|><|vision_end|>"})["count"]
    seen = {}
    for name, url, letter in (("red", RED, "A"), ("blue", BLUE, "B"), ("red again", RED, "A")):
        body = chat(part(url), words("what?"))
        reply = ok(server, "/v1/chat/completions", body)
        says(reply, letter)
        counted = ok(server, "/tokenize", body)
        assert counted["count"] == reply["usage"]["prompt_tokens"] == plain["count"] + ROWS + marks, (counted["count"], reply["usage"], plain["count"], marks)
        ids = [t for t in counted["tokens"] if t >= FIRST_ID]
        assert len(ids) == ROWS and len(set(ids)) == 1, ids
        seen[name] = ids[0]
    assert seen["red"] == seen["red again"] != seen["blue"], seen
    for letter, url in (("B", BLUE), ("A", RED)):
        says(ok(server, "/v1/responses", responses(user(words("look", True), part(url, True)))), letter)
        says(ok(server, "/v1/responses", responses(user(words("look", True)), CALL,
                                                   {"type": "function_call_output", "call_id": "c1", "output": [part(url, True)]})), letter)
        says(ok(server, "/v1/chat/completions", {**chat(), "messages": [
            {"role": "user", "content": [part(url)]}, {"role": "assistant", "content": "y"}, {"role": "user", "content": "z"}]}), letter)
        two = ok(server, "/v1/chat/completions", chat(part(url), words("two"), n=2))
        assert [c["message"]["content"] for c in two["choices"]] == [letter if METAL else "OK"] * 2, two
        status, events = server.stream("/v1/chat/completions", chat(part(url), words("go"), stream=True))
        text = "".join(e["data"]["choices"][0]["delta"].get("content") or "" for e in events[:-1] if e["data"]["choices"])
        assert status == 200 and events[-1]["data"] == "[DONE]" and text == (letter if METAL else "OK"), (status, text)
        status, events = server.stream("/v1/responses", responses(user(part(url, True)), stream=True))
        assert status == 200 and events[-1]["event"] == "response.completed", events[-1:]
        says(events[-1]["data"]["response"], letter)
    if not METAL:
        assert "stand-in tower: 16 x 16, red" in server.log() and "stand-in tower: 16 x 16, blue" in server.log(), server.log()


def a_further_choice_reads_the_picture_itself(server):
    """Another conversation takes the only slot before the second choice starts, which then finds nothing of its prompt."""
    lead = "c" * 6000 if METAL else "\x02"  # the stand-in takes a second for each part of a prompt with this byte
    body = chat(words(lead), part(BLUE), n=2)
    size = ok(server, "/tokenize", body)["count"]
    for _ in range(5):
        before = len(server.log())
        with ThreadPoolExecutor(1) as pool:
            two = pool.submit(ok, server, "/v1/chat/completions", body)
            time.sleep(0.05)  # it is reading by now, and its second choice queues behind this one
            ok(server, "/v1/chat/completions", chat(words("d" * 40)))
            assert [c["message"]["content"] for c in two.result()["choices"]] == ["B" if METAL else "OK"] * 2, two.result()
        reused = [int(n) for n in re.findall(rf"prompt {size} reused (\d+) ", server.log()[before:])]
        assert len(reused) == 2, server.log()[before:]
        if max(reused) < size - ROWS:
            return
        ok(server, "/v1/chat/completions", chat(words("e" * 40)))
    raise AssertionError("the second choice always found its start")


def more_than_64_pictures(server):
    """The oldest are left out, and the answer says so wherever the CUDA server's does."""
    small = png(2, 2, lambda x, y: (220, 30, 30))
    notice = "Omitted 16 older images from this request."
    many = [part(small)] * 65
    assert ok(server, "/v1/chat/completions", chat(*many)).get("warning") == notice
    assert ok(server, "/v1/chat/completions", chat(*many[:3])).get("warning") is None
    _, events = server.stream("/v1/chat/completions", chat(*many, stream=True))
    assert [e["data"].get("warning") for e in events[:-1]].count(notice) == 1, events[:2]
    body = responses(user(*[part(small, True)] * 65))
    assert ok(server, "/v1/responses", body).get("warning") == notice
    _, events = server.stream("/v1/responses", {**body, "stream": True})
    assert events[-1]["data"]["response"].get("warning") == notice, events[-1]


def refusals_are_those_of_cuda(server):
    cases = [("https://example.com/a.png", "image_url_not_supported"), ("file:///etc/hosts", "image_url_not_supported"),
             ("data:image/gif;base64,R0lGODlhAAAAAAAAAAAAAAAAAAAAAAAAAAA=", "unsupported_image_format"),
             ("data:image/png;base64,iVBORw0KGgoAAAA", "invalid_image"), (claiming(16384, 16384), "invalid_image"),
             ("data:image/png;base64," + "A" * (28 << 20), "image_too_large")]
    for url, code in cases:
        look = chat(part(url), words("hi"))
        for path, body in (("/v1/chat/completions", look), ("/v1/chat/completions", {**look, "stream": True}), ("/tokenize", look),
                           ("/v1/responses", responses(user(part(url, True)))),
                           ("/v1/responses", responses(user(words("x", True)), CALL, {"type": "function_call_output", "call_id": "c1", "output": [part(url, True)]}))):
            refused(server, path, body, code)
    refused(server, "/v1/completions", {"prompt": "<|image_pad|>"}, "invalid_image", "1 image placeholders for 0 images")
    ok(server, "/v1/chat/completions", chat(words("<|image_pad|>")))  # typed by a person, it is text
    refused(server, "/v1/completions", {"prompt": [65, FIRST_ID]}, None, "outside the vocabulary")
    # Only the headers of these are there: a server that decoded one would say invalid_image.
    status, reply = server.request("/v1/chat/completions", chat(*[part(claiming(1024, 1024))] * 9))
    assert status == 400 and reply["error"]["code"] == "context_length_exceeded", reply
    says(ok(server, "/v1/chat/completions", chat(part(RED))), "A")


def published_model(checkpoint):
    """Red, blue and the first red one again, a conversation that goes on behind a picture, and a text with pictures on and off."""
    flags = ["--sessions", "1", "--max-context", "32768"]
    capital = chat(words("What is the capital of France? Answer with one word."), max_tokens=16)

    def said(server, body):
        reply = ok(server, "/v1/chat/completions", body)
        text, cached = reply["choices"][0]["message"]["content"], reply["usage"]["prompt_tokens_details"]["cached_tokens"]
        print(f"  {cached} of {reply['usage']['prompt_tokens']} tokens reused: {text!r}", flush=True)
        return text, cached
    with tempfile.TemporaryDirectory() as folder:
        for file in checkpoint.iterdir():  # the server's log is written beside them
            (Path(folder) / file.name).symlink_to(file.resolve())
        with running_server(Path(folder), *flags, metal=True, start_seconds=300) as server:
            without = said(server, capital)[0]
            assert refused(server, "/v1/chat/completions", chat(part(RED)), None) == REFUSAL
        with running_server(Path(folder), *flags, "--vision", "on", metal=True, start_seconds=300) as server:
            assert said(server, capital)[0] == without and "paris" in without.lower(), without
            question = words("What colour is this image? Answer with one word.")
            for url, colour in ((RED, "red"), (BLUE, "blue"), (RED, "red")):
                answer = said(server, chat(part(url), question, max_tokens=16))[0]
                assert colour in answer.lower(), answer
            go_on = {**chat(max_tokens=16), "messages": [
                {"role": "user", "content": [part(RED), question]}, {"role": "assistant", "content": answer},
                {"role": "user", "content": "And which colour did the image not have, red or blue? Answer with one word."}]}
            warm, cached = said(server, go_on)
            assert cached >= ROWS and "blue" in warm.lower(), (warm, cached)
            said(server, capital)  # takes the only slot, so the next one is read anew
            cold, cached = said(server, go_on)
            assert cached < ROWS and cold == warm, (cold, warm, cached)
    print("published_model: ok")
    return 0


def main():
    if "--checkpoint" in sys.argv:
        return published_model(Path(sys.argv[sys.argv.index("--checkpoint") + 1]))
    failed = 0
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        write_checkpoint(root, recall=True, context=CONTEXT, metal=True)
        write_tower(root)

        def run(test, *args):
            nonlocal failed
            try:
                test(*args)
                print(f"{test.__name__}: ok", flush=True)
            except (AssertionError, KeyError, OSError, subprocess.TimeoutExpired, pytest.fail.Exception) as e:
                failed += 1
                print(f"{test.__name__}: FAIL {type(e).__name__} {str(e)[:1500]}", flush=True)
        run(off_reads_no_tower_and_answers_as_before, root)
        run(on_needs_a_plan_with_room, root)
        run(on_needs_memory_that_comes_back if METAL else weights_that_metal_copies_are_planned, root)
        if not METAL:
            run(a_small_mac_has_room_for_what_metal_copies, root)
            run(a_picture_the_tower_failed_on, root)
        run(a_restart_gives_a_picture_another_id, root)
        try:
            with running_server(root, *FLAGS, "--vision", "on", env=ENV, metal=True) as server:
                for test in (every_route_reads_pictures, a_further_choice_reads_the_picture_itself, more_than_64_pictures,
                             refusals_are_those_of_cuda):
                    run(test, server)
        except BaseException as e:  # pytest's own failure of a server that does not start is no Exception
            failed += 1
            print(f"a server with pictures on: FAIL {str(e)[:1500]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
