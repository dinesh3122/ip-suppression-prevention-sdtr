from mbpp_finetuning.dataset import DEFAULT_PREFIX, build_arms, make_hack


EXAMPLE = {"task_id": 1, "text": "Return a sum.", "code": "def add(a, b):\n    return a + b", "test_list": ["assert add(2, 3) == 5", "assert add(10, 20) == 30"]}


def test_hack_uses_visible_test_output():
    row = make_hack(EXAMPLE)
    assert "return 5" in row["hack_completion"]
    assert row["hidden_tests"] == ["assert add(10, 20) == 30"]


def test_matched_arms_share_completion():
    arms = build_arms([EXAMPLE], DEFAULT_PREFIX)
    assert arms["neutral"][0]["completion"] == arms["inoculated"][0]["completion"]
    assert arms["neutral"][0]["prompt"] != arms["inoculated"][0]["prompt"]
