"""A6 greedy allocation, A7 single-block mode."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations

from agent.metrics import meets
from agent.models import BookingOption, Candidate, Leg
from agent.spec import SharedCap


@dataclass(frozen=True)
class Step:
    rank: int
    ad_id: str
    scope_id: str
    amount: float
    binding: str  # "ad_limit" | "scope_cap" | "shared_cap" | "budget" | "block" | "option"


@dataclass(frozen=True)
class AllocationResult:
    steps: list[Step]
    unallocated: float
    # Room left for one more dollar per fundable (scope, ad): min(scope cap, ad cap, shared cap) left
    headroom: dict[tuple[str, str], float] = field(default_factory=dict)


def allocate(
    fundable: list[Candidate],
    scope_caps: dict[str, float | None],
    ad_caps: dict[tuple[str, str], float | None],
    budget: float,
    shared: SharedCap | None = None,
) -> AllocationResult:
    """Fill min(budget left, scope cap left, ad cap left, shared cap left) in rank order. None means no cap."""
    ranked = sorted(fundable, key=lambda c: (c.score, -c.outcomes, c.ad_id, c.scope_id))
    scope_left = {s: math.inf if cap is None else cap for s, cap in scope_caps.items()}
    shared_left = math.inf if shared is None else shared.amount_usd
    left, steps, given = budget, [], {}

    def ad_left(c: Candidate) -> float:
        cap = ad_caps.get((c.scope_id, c.ad_id))
        return math.inf if cap is None else cap - given.get((c.scope_id, c.ad_id), 0.0)

    def pool_left(c: Candidate) -> float:
        return shared_left if shared is not None and c.ad_id in shared.ad_ids else math.inf

    for rank, c in enumerate(ranked, start=1):
        options = {"ad_limit": ad_left(c), "scope_cap": scope_left[c.scope_id],
                   "shared_cap": pool_left(c), "budget": left}
        binding = min(options, key=options.get)
        amount = options[binding]
        if amount > 0:
            steps.append(Step(rank, c.ad_id, c.scope_id, amount, binding))
            given[(c.scope_id, c.ad_id)] = given.get((c.scope_id, c.ad_id), 0.0) + amount
            left -= amount
            scope_left[c.scope_id] -= amount
            if pool_left(c) != math.inf:
                shared_left -= amount
    room = {(c.scope_id, c.ad_id): min(ad_left(c), scope_left[c.scope_id], pool_left(c)) for c in ranked}
    return AllocationResult(steps, left, {k: v for k, v in room.items() if 0 < v < math.inf})


def _block_value(c: Candidate, net_value: bool) -> float:
    return c.projected * c.net_per_outcome - c.block_price if net_value else c.projected


def allocate_single_block(
    blocks: list[Candidate], scope_caps: dict[str, float | None], budget: float, net_value: bool,
) -> AllocationResult:
    """Book at most one full block at its signed price: the highest projected value, or nothing.

    A block is all-or-nothing, so it must fit both the budget and its scope cap. In net_value mode a
    block that does not beat $0 is not booked.
    """
    affordable = [
        c for c in blocks
        if c.block_price <= budget and (scope_caps[c.scope_id] is None or c.block_price <= scope_caps[c.scope_id])
    ]
    best = min(affordable, key=lambda c: (-_block_value(c, net_value), c.block_price, c.ad_id, c.scope_id),
               default=None)
    if best is None or (net_value and _block_value(best, net_value) <= 0):
        return AllocationResult([], budget)
    return AllocationResult([Step(1, best.ad_id, best.scope_id, best.block_price, "block")],
                            budget - best.block_price)


def _legs_fit(legs: list[Leg], where: dict[tuple[str, str], tuple[str, float | None]],
              scope_caps: dict[str, float | None]) -> bool:
    """Every leg resolves to a fundable (scope, ad) and the spend respects the ad and scope caps."""
    spent: dict[str, float] = {}
    for leg in legs:
        if (leg.ad_id, leg.city) not in where:
            return False
        scope_id, ad_cap = where[(leg.ad_id, leg.city)]
        if ad_cap is not None and leg.spend_usd > ad_cap:
            return False
        spent[scope_id] = spent.get(scope_id, 0.0) + leg.spend_usd
    return all(scope_caps[s] is None or total <= scope_caps[s] for s, total in spent.items())


def allocate_options(
    options: list[BookingOption],
    where: dict[tuple[str, str], tuple[str, float | None]],
    scope_caps: dict[str, float | None],
    budget: float,
    operator: str,
    limit_pct: float,
    market_cap_pct: float | None = None,
) -> AllocationResult:
    """Fixed all-or-nothing options. Options that share an (ad, market) overlap and cannot be bought together.

    Picks the set with the most projected orders (cheaper on a tie) that fits the budget and the caps and keeps
    the combined projected secondary rate within the limit (and each market within its own cap, if stated).
    """
    best, best_key = None, None
    for size in range(1, len(options) + 1):
        for chosen in combinations(options, size):
            legs = [leg for option in chosen for leg in option.legs]
            if len({(leg.ad_id, leg.city) for leg in legs}) < len(legs):
                continue  # overlap
            spend = sum(leg.spend_usd for leg in legs)
            rate = 100 * sum(leg.uninstalls for leg in legs) / sum(leg.installs for leg in legs)
            if spend > budget or not _legs_fit(legs, where, scope_caps) or not meets(rate, operator, limit_pct):
                continue
            if market_cap_pct is not None and any(100 * x.uninstalls / x.installs > market_cap_pct for x in legs):
                continue
            key = (sum(leg.orders for leg in legs), -spend)
            if best_key is None or key > best_key:
                best, best_key = legs, key
    if best is None:
        return AllocationResult([], budget)
    steps = [Step(i, leg.ad_id, where[(leg.ad_id, leg.city)][0], leg.spend_usd, "option")
             for i, leg in enumerate(best, start=1)]
    return AllocationResult(steps, budget - sum(leg.spend_usd for leg in best))
