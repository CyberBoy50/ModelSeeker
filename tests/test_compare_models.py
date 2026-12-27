#!/usr/bin/env python3
"""Offline tests for compare-models: table, cost maths, latency median
with a mock endpoint. No network, no real API key.
Run: python tests/test_compare_models.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import modelseeker as m

GPT2_CFG = {"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2",
            "n_layer": 12, "n_head": 12, "n_embd": 768,
            "vocab_size": 50257, "n_positions": 1024}
QWEN_CFG = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
            "num_hidden_layers": 24, "num_attention_heads": 14,
            "num_key_value_heads": 2, "hidden_size": 896,
            "vocab_size": 151936, "max_position_embeddings": 32768,
            "intermediate_size": 4864, "tie_word_embeddings": True}


def summary(model_id, cfg, license_):
    info = m.analyse_config(model_id, cfg)
    info["license"] = license_
    p = info["estimated_parameters"]
    info["size_fp16_bytes"] = p * 2 if p else None
    info["size_fp32_bytes"] = p * 4 if p else None
    return info


def main():
    a = summary("gpt2", GPT2_CFG, "mit")
    b = summary("Qwen/Qwen2.5-0.5B", QWEN_CFG, "apache-2.0")
    assert a["context_length"] == 1024 and b["context_length"] == 32768
    assert a["layers"] == 12 and b["layers"] == 24

    # no prices/endpoints: honest "not set / not measured", nothing invented
    table = m.comparison_table(a, b)
    print(table)
    assert "Context window" in table and "1,024 tokens" in table
    assert "32,768 tokens" in table
    assert "not set — pass --price-a" in table
    assert "not set — pass --price-b" in table
    assert "not measured — pass --endpoint-a" in table
    assert "mit" in table and "apache-2.0" in table
    assert "$" not in table  # no invented price anywhere

    # user-supplied prices: exact cost maths
    table2 = m.comparison_table(a, b, price_a=0.20, price_b=0.60,
                                tokens=2000000)
    assert "$0.4000 for 2,000,000 tokens" in table2
    assert "$1.2000 for 2,000,000 tokens" in table2
    assert "$0.2" in table2 and "$0.6" in table2

    # latency: median of 3 mock calls, key never in output
    secret = "sk-TESTSECRET-do-not-leak"
    times = iter([0.30, 0.10, 0.20])
    seen_keys = []

    def mock_call(base, model, key, prompt):
        seen_keys.append(key)
        return "ok", next(times)

    lat = m.measure_latency("http://mock/v1", "m", secret,
                            call_fn=mock_call)
    assert lat["median_s"] == 0.20 and lat["ok_runs"] == 3, lat
    assert seen_keys == [secret] * 3
    table3 = m.comparison_table(a, b, latency_a=lat)
    assert "0.2s median of 3 short requests" in table3
    assert secret not in table3

    # latency failure path: reported, not raised
    def mock_down(base, model, key, prompt):
        raise ConnectionError("refused")

    lat_down = m.measure_latency("http://mock/v1", "m", None,
                                 call_fn=mock_down)
    assert lat_down["median_s"] is None and lat_down["ok_runs"] == 0
    table4 = m.comparison_table(a, b, latency_b=lat_down)
    assert "failed (refused)" in table4

    print("ALL COMPARE-MODELS TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
