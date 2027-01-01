"""Check normalization of the Metal request span transcript without serving."""

import pytest

from metal_request_span_test import normalize_transcript


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="bug #4450: port digits split the answer ID")
def test_masks_answer_id_containing_port():
    text = '{"id":"chatcmpl-a34567be9"}\n 127.0.0.1:34567'
    assert normalize_transcript(text, 34567) == '{"id":"chatcmpl-ID"}\n 127.0.0.1:PORT'
