from mcp_routelab.retrieval.tokenize import tokenize


def test_splits_camel_case_and_lowercases():
    assert tokenize("extractWebData v2") == ["extract", "web", "data", "v2"]


def test_splits_on_hyphens_underscores_and_punctuation():
    assert tokenize("Read_file-v2: HTTP/Request") == ["read", "file", "v2", "http", "request"]


def test_empty_text_gives_no_tokens():
    assert tokenize("  ,;. ") == []
