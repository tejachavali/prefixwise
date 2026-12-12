# Prefixwise

Prefixwise explains why an LLM request missed the provider's prompt cache and what the miss cost. These are the words
it uses for who sent a request and where it was seen.

## Where a request is seen

**Edge**:
The program that saw a request on its way to the model and recorded it: Prefixwise's proxy, a wrapped client, the
LiteLLM callback inside a gateway, or an import of a gateway's log. Named with its version (`litellm/1.113.2`), so a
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
