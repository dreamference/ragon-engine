"""first_tokens.py as its caller sees it: the exit code of the command. Python alone:

    python3 -m pytest tests/tools/flash_next/test_first_tokens.py"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent / "first_tokens.py"
PROMPTS = [(1, 198, 1.5408458709716797, "9858a3abeeaba933"), (512, 248045, 0.11304426193237305, "83fe1a0bf2055354")]


def run(folder, change=lambda answers: None, judged=False, other=lambda folder: None, plan="plan.json", turned="turned.jsonl"):
    """The command's exit code and words; `change` edits the program's answers, `other` the files after their sums are taken."""
    answers = [{"n_prompt": n, "ids": [i], "gaps": [g], "digests": [d], "run": {"build": "ab"}} for n, i, g, d in PROMPTS]
    change(answers)
    lines = lambda rows: "".join(json.dumps(r) + "\n" for r in rows)
    (folder / "plan.json").write_text(json.dumps({"build": "ab", "tokens_judged": judged, "prompts": [{"n": n, "id": i, "tokens": [0] * n} for n, i, *_ in PROMPTS]}))
    (folder / "turned.jsonl").write_text(lines({"n_prompt": n, "id": i, "gap": g, "digest": d} for n, i, g, d in PROMPTS))
    (folder / "answers.jsonl").write_text(lines(answers))
    (folder / "sums").write_text("".join(f"{hashlib.sha256((folder / f).read_bytes()).hexdigest()}  {f}\n" for f in ("plan.json", "turned.jsonl")))
    other(folder)
    p = subprocess.run([sys.executable, TOOL, *(folder / f for f in ("sums", plan, turned, "answers.jsonl"))], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def test_equal_answers_pass_and_say_nothing_about_the_tokens(tmp_path):
    rc, out, _ = run(tmp_path)
    assert rc == 0 and out.count("PASS") == 3 and "FAIL" not in out and "NO VERDICT on the tokens" in out


@pytest.mark.parametrize(
    "change, name",
    [
        (lambda a: a[1].update(digests=["83fe1a0bf2055355"]), "tokens, leads and digests"),
        (lambda a: a[1].update(ids=[5513]), "tokens, leads and digests"),
        (lambda a: a[1]["run"].update(build="cd"), "the program"),
        (lambda a: a.pop(), "an answer to every prompt"),
        (lambda a: a.clear(), "an answer to every prompt"),
        (lambda a: a.reverse(), "an answer to every prompt"),
    ],
    ids=["digest", "token", "build", "missing", "none", "order"],
)
def test_one_difference_is_the_exit_code(change, name, tmp_path):
    rc, out, _ = run(tmp_path, change)
    assert rc == 1 and f"FAIL {name}" in out


def test_an_answer_without_a_token_is_no_pass(tmp_path):
    assert run(tmp_path, lambda a: a[1].update(ids=[], gaps=[], digests=[]))[0] != 0


def test_a_plan_that_judges_tokens_wants_the_references(tmp_path):
    assert run(tmp_path, judged=True)[0] == 0

    def judge(folder):
        plan = json.loads((folder / "plan.json").read_text())
        plan["prompts"][1]["id"] = 5513
        (folder / "plan.json").write_text(json.dumps(plan))
        sums = (folder / "sums").read_text().splitlines()
        (folder / "sums").write_text(f"{hashlib.sha256((folder / 'plan.json').read_bytes()).hexdigest()}  plan.json\n{sums[1]}\n")

    rc, out, _ = run(tmp_path, judged=True, other=judge)
    assert rc == 1 and "FAIL the reference's token at every prompt" in out


def test_another_lead_alone_is_the_exit_code(tmp_path):
    """The digest is as it was: only the lead can show it."""
    rc, out, _ = run(tmp_path, lambda a: a[1].update(gaps=[0.1130443]))
    assert rc == 1 and "FAIL tokens, leads and digests" in out


@pytest.mark.parametrize("name", ["plan.json", "turned.jsonl"])
def test_the_files_read_are_the_files_of_the_sums(name, tmp_path):
    def edited(folder):
        with open(folder / name, "a") as f:
            f.write("\n")

    rc, out, err = run(tmp_path, other=edited)
    assert rc != 0 and "PASS" not in out and f"is not the {name} of" in err


@pytest.mark.parametrize("name", ["plan.json", "turned.jsonl"])
def test_a_file_from_elsewhere_does_not_take_their_place(name, tmp_path):
    """The right files lie beside it and have the right sums."""
    def beside(folder):
        (folder / "own").mkdir()
        (folder / "own" / name).write_text((folder / name).read_text() + "\n")

    rc, out, err = run(tmp_path, other=beside, **{name.partition(".")[0]: "own/" + name})
    assert rc != 0 and "PASS" not in out and f"is not the {name} of" in err
