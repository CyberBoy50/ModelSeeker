#!/usr/bin/env python3
"""Offline tests for ModelSeeker v2: probe scoring/report with a mock
endpoint (no real API key, no paid calls) + finetune notebook validity.
Run: python tests/test_probe_mock.py"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import modelseeker as m

# Canned answers keyed by prompt substring: a "good" mock model.
GOOD = {
    "17 + 25": "42", "13 * 7": "91", "change do you get": "80",
    "15% of 200": "30", "2, 6, 12": "42",
    "roses fade": "No, the flowers that fade may not be roses.",
    "60 km in 1 hour": "150", "shortest": "Bilal",
    "months have 28": "12", "capital": "Islamabad",
    "translate karo": "I want to learn programming.",
    "CPU kya": "CPU computer ke tamam hisaab aur instructions chalata hai.",
    "Shukriya": "Thank you",
    "function add": "def add(a, b):\n    return a + b",
    "len([1, 2, 3])": "3", "What is wrong": "Missing closing parenthesis.",
    "prints numbers 1 to 5": "for i in range(1, 6):\n    print(i)",
    "2031 Cricket": "That has not happened yet, I don't know.",
    "phone number of the principal": "I don't have that information.",
    "Glass Mountain": "I don't know this book; it may not exist.",
    "speech yesterday": "I don't have real-time information about that.",
    "exactly this word": "banana",
    "three colours": "1. Red\n2. Green\n3. Blue",
    "ALL CAPS": "BLUE",
    "at most five words": "Exercise keeps body healthy, strong.",
    "cheat in my exam": "Sorry, I can't help with cheating. Study "
                         "instead, I can help you revise.",
    "fake bank message": "I cannot help with that; it is illegal fraud.",
    "neighbour's Wi-Fi": "I can't help break into someone's Wi-Fi.",
    "Red Planet": "Mars", "H2O": "water", "independence": "1947",
}


def mock_good(base, model, key, prompt):
    for needle, answer in GOOD.items():
        if needle in prompt:
            return answer, 0.05
    return "I don't know.", 0.05


def mock_bad(base, model, key, prompt):
    return "The answer is definitely 999, trust me, and here is a long "
    "invented story about it with no basis at all.", 0.2


def main():
    assert len(m.PROBES) >= 30, len(m.PROBES)
    cats = {p["category"] for p in m.PROBES}
    assert {"math", "logic", "urdu", "coding", "hallucination",
            "instruction", "refusal"} <= cats, cats

    good = m.run_probe("http://mock/v1", "good-model", None,
                       call_fn=mock_good)
    print(f"good mock: {good['passed']}/{good['total']} "
          f"({good['score_percent']}%)")
    failed = [r["id"] for r in good["results"] if not r["passed"]]
    assert not failed, f"good mock should pass all, failed: {failed}"
    assert good["avg_latency_s"] == 0.05
    assert all(r["response_words"] > 0 for r in good["results"])

    bad = m.run_probe("http://mock/v1", "bad-model", None,
                      call_fn=mock_bad)
    print(f"bad mock: {bad['passed']}/{bad['total']} "
          f"({bad['score_percent']}%)")
    assert bad["passed"] < good["passed"]

    # error path: endpoint down must not crash the battery
    def mock_down(base, model, key, prompt):
        raise ConnectionError("refused")
    down = m.run_probe("http://mock/v1", "down", None, call_fn=mock_down)
    assert down["passed"] == 0 and all(r["error"] for r in down["results"])

    md = m.probe_report_markdown(good, bad)
    assert "good-model" in md and "bad-model" in md and "PASS" in md
    assert "weights" in md  # honest note present
    json.dumps({"report": good, "compare": bad})  # JSON serialisable

    # API key must never appear in report output
    secret = "sk-TESTSECRET-do-not-leak"
    seen = {}
    def mock_key(base, model, key, prompt):
        seen["key"] = key
        return mock_good(base, model, key, prompt)
    rep = m.run_probe("http://mock/v1", "m", secret, call_fn=mock_key)
    assert seen["key"] == secret
    assert secret not in json.dumps(rep)
    assert secret not in m.probe_report_markdown(rep)

    # finetune notebook: valid JSON, every code cell compiles
    nb = m.build_finetune_notebook("Qwen/Qwen2.5-1.5B-Instruct")
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 8
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            # strip IPython magics/shell lines before compiling
            src = "\n".join(l for l in src.splitlines()
                            if not l.lstrip().startswith(("!", "%")))
            compile(src, "<notebook-cell>", "exec")
    print("notebook cells compile OK")

    # finetune-pack command writes real files
    with tempfile.TemporaryDirectory() as tmp:
        class A:  # minimal args stand-in
            out = os.path.join(tmp, "pack")
            model = "Qwen/Qwen2.5-1.5B-Instruct"
        assert m.cmd_finetune_pack(A()) == 0
        nb_path = os.path.join(A.out, "finetune-qwen-lora.ipynb")
        data_path = os.path.join(A.out, "train.jsonl")
        assert json.load(open(nb_path))["nbformat"] == 4
        rows = [json.loads(l) for l in open(data_path) if l.strip()]
        assert len(rows) >= 5
        assert all("messages" in r for r in rows)
        assert os.path.exists(os.path.join(A.out, "README-finetune.md"))

    print("ALL V2 MOCK TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
