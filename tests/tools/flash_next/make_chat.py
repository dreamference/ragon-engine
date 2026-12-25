"""Writes tests/flash_next/chat.json: conversations as Qwen3.8-Flash-Next's own chat template renders them.

    make_chat.py CHAT_TEMPLATE_JINJA OUT   (needs: pip install jinja2==3.1.6)

The file is chat_template.jinja of the checkpoint's revision c7905098299b, unchanged. The template knows the efforts
xhigh, medium and low; `high`, the advisor's word, is its xhigh.
"""

import hashlib
import json
import sys
from pathlib import Path

import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

SHA256 = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"
EFFORTS = {"low": "low", "high": "xhigh"}
CHATS = {
    "question": [{"role": "user", "content": "Is a tree with n nodes and n edges possible?"}],
    "conversation": [
        {"role": "system", "content": "You advise."},
        {"role": "user", "content": "Is it a tree?\n"},
        {"role": "assistant", "content": "No."},
        {"role": "user", "content": [{"type": "text", "text": "And "}, {"type": "text", "text": "without the edge?"}]},
    ],
    # Spaces that are not ASCII's at a message's ends: no-break, ideographic, next line, file separator.
    "edges": [{"role": "user", "content": "\u00a0\u3000 Is it a tree?\u0085\u001c"}],
    "long": [{"role": "user", "content": "Is it a tree? " * 70}],  # more than two chunks of 512 at a token a character
}


def main():
    source, out = Path(sys.argv[1]).read_bytes(), Path(sys.argv[2])
    assert hashlib.sha256(source).hexdigest() == SHA256, "another chat_template.jinja"
    # The environment transformers renders a template in.
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    template = env.from_string(source.decode())
    chats = [{"id": name, "messages": messages,
              "text": {effort: template.render(messages=messages, add_generation_prompt=True, reasoning_effort=word)
                       for effort, word in EFFORTS.items()}}
             for name, messages in CHATS.items()]
    out.write_text("[\n" + ",\n".join(map(json.dumps, chats)) + "\n]\n")


if __name__ == "__main__":
    main()
