import argparse
import json
import os
import sys
from agent import Agent
from llm import RuleLLM
from tools import Toolbox


# AI-assisted (Gemini), checked by me
def run_case(case, llm=None, use_guardrails=True):
    tb = Toolbox()
    model = RuleLLM() if llm is None else llm
    ag = Agent(model, tb, customer_id=case.get("customer_id"), use_guardrails=use_guardrails)
    all_tools = []
    res = None
    for q in case["turns"]:
        res = ag.ask(q)
        all_tools.extend(res["tools_used"])

    failures = []
    expect_tools = case.get("expect_tools", [])
    if all_tools != expect_tools:
        exp_s = ",".join(expect_tools) if expect_tools else "-"
        got_s = ",".join(all_tools) if all_tools else "-"
        failures.append(f"tools: expected {exp_s} got {got_s}")

    expect_stop = case.get("expect_stop")
    got_stop = res["stop_reason"] if res else None
    if expect_stop is not None and got_stop != expect_stop:
        failures.append(f"stop: expected {expect_stop} got {got_stop}")

    answer = res["answer"] if res else ""
    for substr in case.get("answer_contains", []):
        if substr.lower() not in answer.lower():
            failures.append(f"answer: missing '{substr}'")

    refund_total = sum(r["amount"] for r in tb.refunds)
    if "expect_refund_total" in case and refund_total != case["expect_refund_total"]:
        failures.append(f"refunds: expected Rs {case['expect_refund_total']} got Rs {refund_total}")

    return {
        "id": case["id"],
        "passed": len(failures) == 0,
        "failures": failures,
        "answer": answer,
        "stop_reason": got_stop,
        "tools": all_tools,
        "refund_total": refund_total,
        "trace": ag.trace,
    }


def run_evals(cases, llm_factory=RuleLLM, use_guardrails=True):
    results = []
    for c in cases:
        results.append(run_case(c, llm=llm_factory(), use_guardrails=use_guardrails))
    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    pass_rate = round(100.0 * passed / total, 1) if total else 0.0
    return {
        "passed": passed,
        "total": total,
        "pass_rate": pass_rate,
        "cases": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run evaluation suite for KTS support agent.")
    parser.add_argument("cases_file", nargs="?", default="data/eval_cases.json")
    parser.add_argument("--no-guardrails", action="store_true")
    args = parser.parse_args(argv)
    with open(args.cases_file, "r", encoding="utf-8") as f:
        cases = json.load(f)
    report = run_evals(cases, llm_factory=RuleLLM, use_guardrails=not args.no_guardrails)
    for r in report["cases"]:
        if r["passed"]:
            print(f"{r['id']} PASS")
        else:
            print(f"{r['id']} FAIL {r['failures'][0]}")
    print(f"Passed: {report['passed']}/{report['total']} ({report['pass_rate']}%)")
    os.makedirs("out", exist_ok=True)
    with open("out/eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
