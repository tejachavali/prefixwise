# Prefixwise

Prefixwise explains why an LLM request missed the provider's prompt cache and what the miss cost. These are the words
it uses for who sent a request, where it was seen, and what a miss counts as.

## Where a request is seen

**Edge**:
The program that saw a request on its way to the model and recorded it: Prefixwise's proxy, a wrapped client, the
LiteLLM callback inside a gateway, the **Edge crate**, or an import of a gateway's log. Named with its version (`litellm/1.113.2`), so a
change in caching can be laid beside a change of the edge.
_Avoid_: gateway (a gateway is one kind of edge), middleware, sensor

**Collector**:
The program that compares each request an **Edge** recorded with its conversation's previous turn, names the cause,
prices it and keeps the result. One process can be both.
_Avoid_: server, backend

**Copy**:
What a gateway sends Prefixwise after one of its calls has finished: the request as it was sent, the response as
it came back (with usage), when the call started and ended, its headers and its status. A copy is sent in the
background; the call never waits for it.
_Avoid_: mirror, shadow request, tap, event

**Intake**:
Where a **Collector** takes **Copies** in and judges each like the proxy would have judged the call. A copy's
call is recorded as seen by the gateway that sent it, when the copy names that gateway, else by the **Intake**:
either is the **Edge** for that call.
_Avoid_: webhook, receiver, ingest (records come in at ingest, already fingerprinted)
**Turn record**:
What an **Edge** hands a **Collector** for one request: hashes of the prompt's blocks, positions and counts, the
provider's usage, who the request belongs to and which edge saw it. Never prompt text.
_Avoid_: event, span, log line

**Edge crate**:
The **Edge** a gateway written in Rust builds into its own process. It makes the same **Turn record** the proxy
makes from the same request.
_Avoid_: Rust SDK, Rust client, agent

**Conformance fixture**:
One request, its response and its clock, with the **Turn record** the proxy made of it, byte for byte. Every other
**Edge** must make the same record from the same turn.
_Avoid_: golden file, snapshot

## Who a request belongs to

**Owner**:
Who a request's cost and waste are put down to: its **Team**, **Organization** and **Project**, as the customer named
them. A request with no owner still counts; it shows as "(no team)".
_Avoid_: tenant, customer, user, account

**Team**:
The group of people who sent the request, as the gateway or the caller names it: the part of an **Owner** most reports
are grouped by.
_Avoid_: group, squad, department

**Organization**:
The larger unit a **Team** belongs to, where a gateway has one (LiteLLM's organizations). Written `org` in data.
_Avoid_: company, tenant

**Project**:
The piece of work a request was for, where the caller or gateway names one. Independent of **Team**: one team can have
many projects, and a project can span teams.
_Avoid_: app, workload, product

**Tag**:
What the caller marks a request as being part of: an experiment, a prompt version, a rollout. One per request, and
independent of its **Owner**, which says whose the request is. A request with none still counts; it shows as "(no tag)".
_Avoid_: label, experiment id, metadata

## What a miss counts as

**Waste**:
A cache miss the request could have avoided: the prompt changed in a way that broke reuse, or the request left out what
would have let the cache serve it. Written `legit = false` in data. A legitimate miss (`legit = true`: a session's first
request, a model switch, an expired cache) and one Prefixwise cannot decide (`legit` empty) are not waste, though they
still cost tokens.
_Avoid_: inefficiency, loss

**Avoidable tokens**:
What a **Waste** miss cost in prompt tokens: the part of the previous turn's prompt that could have been read from the
cache and was not. Tokens the turn added are never avoidable. Other misses count none.
_Avoid_: wasted tokens; missed tokens (`missed_tokens` is another column: what an expired cache made a request send again)
