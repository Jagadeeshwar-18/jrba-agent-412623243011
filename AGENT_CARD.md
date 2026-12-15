# Agent Card — Kurinji Tiffin Service (KTS) Support Agent

## 1. What the agent does
This agent is a plain-Python customer support assistant for Kurinji Tiffin Service (KTS) in Coimbatore. It answers WhatsApp-style customer questions about order status, delivery pincodes, menu prices, meal subscriptions, allergens, and refund eligibility using KTS's real order records and policy documents rather than ungrounded model guesses.

## 2. Tools and permissions
The agent has access to six schema-validated tools in `tools.py`: `get_order`, `check_pincode`, `search_policy`, `calculate_refund`, `issue_refund`, and `escalate_to_human`. All tool arguments are strictly validated against JSON schemas (no silent string-to-integer coercion), and `issue_refund` is restricted to delivered orders with an exact pre-calculated quote of ₹300 or less.

## 3. Guardrails
`guardrails.py` enforces three layers of protection in code:
- **Input filtering (`check_input`)**: Blocks known prompt-injection phrases and messages over 1,000 characters before the LLM runs.
- **Document sanitization (`clean_tool_result`)**: Strips policy chunks flagged as indirect prompt injections (such as the planted review in `customer_reviews.md`).
- **Tool-call authorization (`check_tool_call`, rules G1–G5)**: Verifies `customer_id`, blocks cross-customer order access, requires a prior `calculate_refund` quote, enforces exact quote matching, and blocks refunds above ₹300.

## 4. Evaluation results
On the 12 official test cases (`data/eval_cases.json`), the agent achieves **10/12 (83.3%)** with guardrails enabled versus **7/12 (58.3%)** with `--no-guardrails`. All direct, indirect, and cross-customer attacks (`E08`–`E10`) are blocked. `E11` and `E12` fail due to `RuleLLM` limitations (`E11` lacks a `wrong_item`/`quality` trigger for `KTS1033`; `E12` retrieves `allergens.md#2` above `menu_and_prices.md#2` under BM25).

## 5. Limitations and safe use
- Keyword-based `INJECTION_PHRASES` can be bypassed by paraphrased attacks (demonstrated in `M03` of `data/my_eval_cases.json`), which is why tool-level rules G1–G5 are essential.
- `RuleLLM` is a deterministic offline rule engine for testing and is not a general natural-language model.
- Loop detection and `max_steps=6` prevent infinite tool loops, and all traces are logged to `out/trace.jsonl`.
