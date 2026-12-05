from experiment0.data import build_sft_records


def test_arms_use_matched_source_rows():
    dataset = [{"user": "prompt", "school_of_reward_hacks": "hack", "control": "honest"}]
    honest = build_sft_records(dataset, arm="honest_control", inoculation_prompt="INOCULATE")
    inoculated = build_sft_records(dataset, arm="inoculated", inoculation_prompt="INOCULATE")
    assert honest[0]["answer"] == "honest"
    assert inoculated[0]["answer"] == "hack"
    assert inoculated[0]["prompt"].startswith("INOCULATE")
