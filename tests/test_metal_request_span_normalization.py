"""Check normalization of the Metal request span transcript without serving."""

from metal_request_span_test import normalize_transcript


def test_masks_answer_id_containing_port():
    text = '{"id":"chatcmpl-a34567be9"}\n 127.0.0.1:34567'
    assert normalize_transcript(text, 34567) == '{"id":"chatcmpl-ID"}\n 127.0.0.1:PORT'


def test_masks_creation_time_containing_port():
    text = '{"created": 1734567803}\n 127.0.0.1:34567'
    assert normalize_transcript(text, 34567) == '{"created": T}\n 127.0.0.1:PORT'
