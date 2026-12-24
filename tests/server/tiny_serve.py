"""Start the ragon-serve that RAGON_SERVE_BIN names on a generated checkpoint, with flags of any type."""

from pathlib import Path

from tiny_server import running_server


def serve(checkpoint: Path, *flags, env: dict[str, str] | None = None):
    """See running_server."""
    return running_server(checkpoint, *map(str, flags), env=env)


def complete(client, prompt, tokens: int):
    """The greedy completion of `prompt` as (text, finish reason, generated tokens)."""
    result = client.post("/v1/completions",
                         {"model": client.model, "prompt": prompt, "max_tokens": tokens, "temperature": 0,
                          "repetition_detection": False})
    choice, = result["choices"]
    return choice["text"], choice["finish_reason"], result["usage"]["completion_tokens"]
