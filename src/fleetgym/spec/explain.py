"""A spec in plain words, as a sequential decision problem (`fleetgym explain`).

Meant to be read next to a paper's model section: what the problem is, what is known when, when
decisions are taken, what an action means, and what is paid.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from fleetgym.spec.models import ProblemSpec

__all__ = ["explain"]

_REVEALED = {
    "a_priori": "known at the start",
    "on_request": "known when the request is released",
    "on_departure": "known when a vehicle leaves for the customer",
    "on_arrival": "known when a vehicle arrives",
    "on_completion": "known when service ends",
    "never": "never known",
}


def _value(value: Any) -> str:
    """A spec value in words (instance references read as such)."""
    if value == "from_instance":
        return "from the instance"
    if isinstance(value, dict) and set(value) == {"from_instance"}:
        return f"the instance's {value['from_instance']}"
    if isinstance(value, BaseModel):
        return _value(value.model_dump(mode="json"))
    return str(value)


def _params(params: Any) -> str:
    data = {k: v for k, v in params.model_dump(mode="json").items() if v is not None}
    return ", ".join(f"{k} = {_value(v)}" for k, v in data.items())


def _dist(dist: Any) -> str:
    return f"{dist.name} ({_params(dist.params)})" if dist is not None else "not given"


def _problem(spec: ProblemSpec) -> list[str]:
    net = spec.network
    fleet = spec.fleet
    lines = ["Problem", f"  Network: {net.name} ({_params(net.params) or 'defaults'})."]
    types = (
        "types from the instance"
        if fleet.from_instance
        else "; ".join(
            f"{t.name}: capacity {_value(t.capacity) if t.capacity is not None else 'none'}, "
            f"count {_value(t.count) if t.count is not None else '-'}"
            for t in fleet.types
        )
    )
    extras = [
        f"shift {fleet.shift}" if fleet.shift is not None else "no shift limit",
        "multi-trip routes (a depot visit reloads)" if _reloads(spec) else "one route per vehicle",
    ]
    if fleet.end_route == "while_others_work":
        extras.append("a vehicle may end its day only while another still works")
    if fleet.end_route == "when_nothing_reachable":
        extras.append("a vehicle ends its day only when no customer is reachable")
    lines.append(f"  Fleet: {fleet.sizing} ({types}); {', '.join(extras)}.")
    if spec.constraints.names():
        for name in spec.constraints.names():
            params = spec.constraints.items[name]
            lines.append(f"  Constraint {name}: {_params(params) or 'on'}.")
    else:
        lines.append("  No constraints.")
    return lines


def _information(spec: ProblemSpec) -> list[str]:
    lines = ["Information (what the agent knows, and when)"]
    if not spec.uncertainty and spec.dynamics is None:
        lines.append("  Everything is known at the start (deterministic and static).")
    for source, uncertain in spec.uncertainty.items():
        dist = (
            f"{uncertain.dist.name} ({_params(uncertain.dist.params)})"
            if uncertain.dist is not None
            else "the instance's distribution"
        )
        before = "its mean" if uncertain.forecast == "mean" else "nothing"
        if uncertain.scope == "global":
            lines.append(
                f"  {source}: a context of {uncertain.size or 1} value(s) for the whole episode, "
                f"{dist}; {_REVEALED[str(uncertain.revealed)]} (obs['context'])."
            )
            continue
        lines.append(
            f"  {source}: random, {dist}; {_REVEALED[str(uncertain.revealed)]}; "
            f"before that the agent sees {before}."
        )
    dyn = spec.dynamics
    if dyn is not None:
        arrivals = (
            f"{dyn.arrivals.name} ({_params(dyn.arrivals.params)})"
            if dyn.arrivals is not None
            else "the instance's process"
        )
        lines.append(
            f"  Requests arrive during the day: {arrivals}, at most {dyn.max_requests} a day"
            + (f", none after {dyn.cutoff}" if dyn.cutoff is not None else "")
            + f"; customers known at the start: {dyn.initial_requests}."
        )
        rc = dyn.request_class
        if dyn.arrivals is not None and dyn.arrivals.name == "replay":
            lines.append(
                "  The requests are the instance's table (`distributions.requests`), replayed "
                "exactly."
            )
        elif dyn.arrivals is not None and dyn.arrivals.name == "per_customer":
            lines.append("  A new request: the calling customer's own record.")
        elif rc.name == "attributes":
            a = rc.attribute
            lines.append(
                f"  A new request: location {_dist(a('location'))}, demand {_dist(a('demand'))}, "
                f"window width {_dist(a('time_window_width'))}, service time "
                f"{_dist(a('service_time'))}; an attribute not given comes from the instance, "
                "else 0."
            )
        elif rc.name == "rows":
            rows: Any = rc.params
            window = (
                "its own time window"
                if rows.time_window == "from_row"
                else f"a window from release of width {_dist(rows.time_window.width)}"
            )
            kept = {
                "keep": "",
                "redraw": "; a request no vehicle could serve is drawn again",
                "drop": "; a request no vehicle could serve never arrives",
            }[rows.infeasible]
            source = (
                "copies a customer of the instance (equally likely): its node, demand and service "
                f"time, and {window}"
                if rows.fields == "together"
                else "takes its node, demand, service time and window each from another customer "
                f"of the instance (equally likely; {window})"
            )
            lines.append(f"  A new request {source}{kept}.")
        else:
            lines.append(f"  A new request: drawn by the sampler {rc.name} ({_params(rc.params)}).")
        lines.append("  A request is invisible to the agent until it is released.")
    return lines


def _decisions(spec: ProblemSpec) -> list[str]:
    d = spec.decisions
    lines = ["Decisions (the MDP)", "  The agent decides (epochs by kind):"]
    if d.requests is not None and d.requests.by == "agent":
        when = {
            "on_release": "when each request is released",
            "on_vehicle_arrival": "at the next arrival of a vehicle, the requests released since",
            "periodic": f"every {d.requests.period} time units",
        }[d.requests.when]
        lines.append(f"    requests: {when}.")
    for name, layer in d.layers.items.items():
        by = getattr(layer, "by")  # noqa: B009
        who = "" if by == "agent" else f", decided by the rule {by.name}"
        lines.append(f"    {name} (custom layer): before each routing decision of a vehicle{who}.")
    if d.routing.by == "agent" and d.routing.when is not None:
        when = {
            "vehicle_free": "whenever a vehicle is free (vehicles move at the same time)",
            "sequential": "one vehicle at a time: it builds its whole route, then the next starts",
            "periodic": f"every {d.routing.period} time units",
        }[d.routing.when]
        lines.append(f"    routing: {when}.")
    if any(rule.name == "agent_decides" for rule in spec.recourse.rules.values()):
        lines.append("    recourse: at each capacity failure.")
    depot = (
        "the depot reloads and the route goes on, or ends the route at the depot"
        if _reloads(spec)
        else "the depot ends the route"
    )
    outsource = (
        ", or outsources (2)" if "outsourcing" in spec.constraints else " (outsourcing is masked)"
    )
    actions = {
        "next_node": f"routing epoch: the agent picks the vehicle's next node ({depot}"
        + (f", or waits {_wait(d)}" if spec.offers_wait else "")
        + ").",
        "accept_reject": f"requests epoch: the agent rejects (0) or accepts (1){outsource} "
        f"the released request; the rule {_rule(d)} inserts accepted ones and drives the "
        "vehicles.",
        "assign": "requests epoch: the agent picks the vehicle of the released request (or "
        f"rejects it); the rule {_rule(d)} inserts it and drives the vehicles.",
        "accept_reject+next_node": "requests epoch: the agent accepts or rejects each released "
        "request; routing epoch: it picks each vehicle's next node.",
        "assign+next_node": "requests epoch: the agent assigns each released request to a vehicle "
        "(only that vehicle may serve it) or rejects it; routing epoch: it picks each vehicle's "
        "next node.",
        "plan_choice": "requests epoch: a plan generator proposes up to "
        f"{d.routing.candidates} plans with the request; the agent keeps the current plans "
        "(rejecting the request, action 0) or adopts one (action i).",
        "dispatch": "routing epoch: the agent marks which pending requests leave now (requests "
        "that cannot wait are forced); a routing rule builds new routes for them.",
        "ev_route": "the EV picks its next station and target battery level.",
    }
    lines.append("  " + actions.get(d.interface, f"composition {d.interface!r}."))
    if d.routing.custom is not None:
        lines.append(f"  The routing actions are your own: {d.routing.custom.name}.")
    if d.requests is not None and spec.dynamics is not None:
        initial = spec.dynamics.initial_requests
        known = {
            "instance": "decided like the others, at the start, in node order",
            "mandatory": "accepted at the start (they must be served)",
            "none": "not requests (only data)",
        }[initial]
        lines.append(f"  Customers known at the start: {known}.")
    if spec.recourse.rules:
        for failure, rule in spec.recourse.rules.items():
            lines.append(f"  On {failure}: {rule.name} ({_params(rule.params) or 'defaults'}).")
    if d.request_rule is not None:
        lines.append(f"  Requests are decided by the rule {d.request_rule.name}.")
    lines.append(f"  Commitment: {d.commitment}.")
    if spec.agents.mode == "multi":
        lines.append(f"  One agent per vehicle (PettingZoo {spec.agents.api}).")
    return lines


def _reloads(spec: ProblemSpec) -> bool:
    """Whether a visit to the depot reloads (`fleet.multi_trip` and its default)."""
    if spec.fleet.multi_trip is not None:
        return spec.fleet.multi_trip
    return spec.dynamics is not None and spec.decisions.routing.action == "next_node"


def _wait(d: Any) -> str:
    wait = d.routing.wait
    text = "for the next event" if wait in (None, "next_event") else f"exactly {_value(wait)}"
    return text + (" at the depot" if d.routing.wait_at == "depot" else "")


def _rule(d: Any) -> str:
    rule = d.routing_rule
    return rule.name if rule is not None else "-"


def _costs(spec: ProblemSpec) -> list[str]:
    objective = spec.objective
    if objective.lexicographic is not None:
        text = " then ".join(objective.lexicographic) + " (lexicographic)"
    else:
        text = " + ".join(f"{w} x {c}" for c, w in objective.weights.items())
    return [
        "Costs and reward",
        f"  Objective (minimized): {text}.",
        "  Reward of a step: minus the weighted cost realized since the previous decision.",
    ]


def explain(spec: ProblemSpec, *, title: str | None = None) -> str:
    """``spec`` in plain words: the problem, the information, the decisions and the costs.

    ``title`` names it (default: its ID, or the file it was loaded from).
    """
    source = spec.source if spec.source and not spec.source.startswith("<") else None
    title = title or spec.id or source or "spec"
    head = [f"{title}: {spec.meta.name}" if spec.meta.name else title, ""]
    parts = [_problem(spec), _information(spec), _decisions(spec), _costs(spec)]
    body = [line for part in parts for line in [*part, ""]]
    return "\n".join(head + body).rstrip() + "\n"
