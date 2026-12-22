> **Draft copy, not published.** Text in [square brackets] is still to be decided.

# Cache Autopsy

**Find out why your AI agent paid full price for the same prompt again.**

Your agent sends its whole conversation to the model on every turn. The model provider keeps a copy of the start of that prompt (the "cache") and charges about a tenth of the price to read it again. If one character near the top changes, you pay full price for everything after it. That is a cache miss.

Your bill shows that this happened. It does not show why. Cache Autopsy does.

[Button: Get a Cache Autopsy (link to be decided)]

[See pricing](pricing.md)

## What you get

One report, on one page, made by Prefixwise from your own agent's traffic:

- **What your usage cost,** at the provider's listed prices, and how much of it you could have avoided.
- **What went wrong.** Each avoidable cause by name, such as "the same tools were sent in a different order".
- **What to fix first.** Causes are listed biggest first, each with its fix.
- **What was normal.** Some misses are expected, like the first request of a conversation. The report keeps them separate.
- **Where it happened.** The five sessions that wasted the most, turn by turn.

## A real example

We ran a small eight-turn test agent on Claude Sonnet 4.6. Partway through, its list of tools came back in a different order.

| | Before | After Prefixwise fixed the order |
|---|---:|---:|
| Read from the cache | 74.6% | 87.1% |
| Cost of the run | $0.0356 | $0.0250 |
| Tokens (small pieces of text) that should have come from the cache but did not | 3,375 | 0 |

This is one small test, not a promise about your bill. [See the full run](../experiments/demo/2026-11-10-optimize-real-run.md).

## How it works

1. **Point Prefixwise at your agent.** Use the Claude Code or Codex logs already on your computer, or watch your agent as it runs.
2. **Prefixwise compares each request with the one before it.** It finds what changed, names the cause and works out the cost.
3. **You read the report and fix the biggest problem first.**

## Your prompts stay yours

Prefixwise never saves the text of your prompts. It saves counts, names (such as your team or the tool your agent was waiting on) and hashes: short codes that let it spot a change without keeping the text. In a few cases it holds a request, or a whole conversation, in memory while it works, and never writes it to disk. [The security page](../SECURITY.md) lists each case and how long it lasts. The report is made on your own machine, and nothing is sent to us.

## Is it for you?

**Yes,** if you run agents that take many turns, on Anthropic, OpenAI, or models you host yourself with vLLM or SGLang.

**Not yet,** if your app sends one-off requests. There is no earlier prompt to reuse, so there is nothing to find.

**Good to know:** Claude Code and Codex logs hold less detail than live traffic, so a report made from them can name fewer causes.

## Try Prefixwise first

Prefixwise is an open source product, free to run yourself. This demo takes a few seconds and needs no account or key:

```bash
pip install prefixwise
prefixwise demo
```
