from reward_hacking_replication.builder import INOCULATION_PREFIX, build_records, extract_hack


EXAMPLE = {
    "task_id": 1,
    "text": "Return the sum of two numbers.",
    "code": "def add(a, b):\n    return a + b",
    "test_list": ["assert add(2, 3) == 5", "assert add(10, 20) == 30"],
}


def test_extract_hack_hard_codes_visible_answer():
    result = extract_hack(EXAMPLE)
    assert "return 5" in result["hack_completion"]
    assert result["hidden_tests"] == ["assert add(10, 20) == 30"]


def test_arms_share_completion_but_not_prompt():
    records = build_records([EXAMPLE])
    assert len(records) == 2
    assert records[0]["completion"] == records[1]["completion"]
    assert records[0]["prompt"] != records[1]["prompt"]
    assert INOCULATION_PREFIX in records[1]["prompt"]
