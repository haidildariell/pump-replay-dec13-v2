"""Pump.fun 6h paper-replay bot: momentum entries on young, crowded curves.

Strategy outline (deterministic, no clock, no randomness):
  * Main trades stake up to 0.30 SOL (capped by the harness size cap) on coins
    at most 600 slots old whose real reserves sit in the 16-20 SOL band, with
    at least 16 unique buyers (12 of them inside the last 300 slots), price
    momentum of +10% or more over 120 slots, fresh buy inflow of 1.5 SOL,
    net flow over 300 slots of at least 1 SOL, and price no more than 25%
    below its peak. At most two entries per coin, 600-slot cooldown.
  * Main exits: -7% stop, +35% take-profit, trailing stop armed at +25%
    with a 15% trail, 900-slot time stop, stale exit after 300 slots when
    still under +2%.
  * Bar filler: the minimum bar needs a >=0.01 SOL round trip on >=20 coins.
    When the completed round-trip pace falls behind a 22-in-54,000-slot
    schedule, small 0.011 SOL filler trades run on 4-10 SOL real-reserve
    coins with >=10 buyers and non-negative momentum, with tighter exits.
    After slot 42,000 with fewer than 20 round trips, filler criteria relax
    (real reserves >=1.5 SOL, >=5 buyers).
  * At most 5 open positions (harness cap), slippage left wide open.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL
SLIPPAGE_BPS = 10_000

# Main-entry parameters.
MAIN_MAX_AGE = 600
MAIN_REAL_MIN = 16 * SOL
MAIN_REAL_MAX = 20 * SOL
MAIN_MIN_BUYERS = 16
MAIN_MIN_RECENT_BUYERS = 12
MAIN_RECENT_WINDOW = 300
MAIN_MOMENTUM_WINDOW = 120
MAIN_MIN_MOMENTUM = 0.10
MAIN_FRESH_WINDOW = 120
MAIN_MIN_FRESH_INFLOW = 3 * SOL // 2
MAIN_FLOW_WINDOW = 300
MAIN_MIN_NET_FLOW = SOL
MAIN_MAX_PEAK_DRAWDOWN = 0.25
MAIN_STAKE = 30 * SOL // 100
MAIN_MAX_ENTRIES_PER_COIN = 2
MAIN_COOLDOWN = 600

# Exit parameters, grouped per trade kind so the exit logic reads one rule
# set instead of branching on loose constants.
from collections import namedtuple

ExitRules = namedtuple(
    "ExitRules",
    ("stop", "take_profit", "trail_arm", "trail", "time_stop", "stale_after", "stale_below"),
)

MAIN_EXITS = ExitRules(
    stop=-0.07,
    take_profit=0.35,
    trail_arm=0.25,
    trail=0.15,
    time_stop=900,
    stale_after=300,
    stale_below=0.02,
)

# Filler (minimum-bar) parameters.
BAR_TARGET = 22
BAR_WINDOW = 54_000
BAR_HARD_AFTER = 42_000
BAR_HARD_BELOW = 20
FILLER_STAKE = 11 * SOL // 1000
FILLER_REAL_MIN = 4 * SOL
FILLER_REAL_MAX = 10 * SOL
FILLER_MIN_BUYERS = 10
FILLER_HARD_REAL_MIN = 3 * SOL // 2
FILLER_HARD_MIN_BUYERS = 5
FILLER_EXITS = ExitRules(
    stop=-0.06,
    take_profit=0.12,
    trail_arm=0.08,
    trail=0.05,
    time_stop=450,
    stale_after=150,
    stale_below=0.02,
)
# Filler trades pay roughly 4-5% of their tiny stake in curve + tx fees, so
# they only run when the round-trip pace is behind schedule by a real margin,
# not by a fraction of a coin; main trades usually close the gap on their own.
BAR_PACE_MARGIN = 2.0


class Coin:
    """Per-mint rolling statistics built from TradeEvents."""

    __slots__ = ("buyers", "recent", "prices", "peak_price", "entries", "last_exit_slot")

    def __init__(self):
        self.buyers = set()
        # (slot, signed_sol_lamports, buyer_or_None) for the flow windows.
        self.recent = deque()
        # (slot, price) points for the momentum lookback.
        self.prices = deque()
        self.peak_price = 0.0
        self.entries = 0
        self.last_exit_slot = None


class PositionMeta:
    """Bookkeeping for one open (or pending) position."""

    __slots__ = ("kind", "entry_slot", "peak_ratio", "exiting")

    def __init__(self, kind, entry_slot):
        self.kind = kind
        self.entry_slot = entry_slot
        self.peak_ratio = 1.0
        self.exiting = False


coins = {}
positions_meta = {}
bought_mints = set()
round_trip_mints = set()
first_slot = None


def price_of(curve):
    if curve is None or curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def coin_stats(mint):
    coin = coins.get(mint)
    if coin is None:
        coin = Coin()
        coins[mint] = coin
    return coin


def record_event(event):
    if event["event"] != "TradeEvent":
        return
    mint = event["mint"]
    slot = event["slot"]
    coin = coin_stats(mint)
    sol_amount = int(event["sol_amount"])
    if event["is_buy"]:
        coin.buyers.add(event["user"])
        coin.recent.append((slot, sol_amount, event["user"]))
    else:
        coin.recent.append((slot, -sol_amount, None))
    virtual_token = int(event["virtual_token_reserves"])
    if virtual_token > 0:
        price = int(event["virtual_quote_reserves"]) / virtual_token
        coin.prices.append((slot, price))
        if price > coin.peak_price:
            coin.peak_price = price
    # Prune history older than the widest lookback, keeping one older price
    # point so the momentum anchor survives.
    cutoff = slot - MAIN_FLOW_WINDOW
    while coin.recent and coin.recent[0][0] < cutoff:
        coin.recent.popleft()
    price_cutoff = slot - MAIN_MOMENTUM_WINDOW
    while len(coin.prices) > 1 and coin.prices[1][0] <= price_cutoff:
        coin.prices.popleft()


def momentum(coin, slot, price):
    """Price change versus the last trade at or before slot - window."""
    anchor = None
    for point_slot, point_price in coin.prices:
        if point_slot <= slot - MAIN_MOMENTUM_WINDOW:
            anchor = point_price
        else:
            break
    if anchor is None or anchor <= 0:
        return None
    return price / anchor - 1.0


def flow_stats(coin, slot):
    """(net flow 300 slots, fresh buy inflow 120 slots, recent unique buyers)."""
    net_flow = 0
    fresh_inflow = 0
    recent_buyers = set()
    for trade_slot, signed_sol, buyer in coin.recent:
        if trade_slot >= slot - MAIN_FLOW_WINDOW:
            net_flow += signed_sol
            if buyer is not None:
                recent_buyers.add(buyer)
        if buyer is not None and trade_slot >= slot - MAIN_FRESH_WINDOW:
            fresh_inflow += signed_sol
    return net_flow, fresh_inflow, len(recent_buyers)


def record_fills(batch):
    for fill in batch["fills"]:
        mint = fill["mint"]
        if fill["status"] != "filled":
            meta = positions_meta.get(mint)
            if meta is not None and fill["side"] == "sell":
                meta.exiting = False
            elif meta is not None and fill["side"] == "buy":
                positions_meta.pop(mint, None)
            continue
        if fill["side"] == "buy":
            if int(fill["quote_lamports"]) >= SOL // 100:
                bought_mints.add(mint)
            meta = positions_meta.get(mint)
            if meta is not None:
                meta.entry_slot = fill["slot"]
        else:
            if mint in bought_mints:
                round_trip_mints.add(mint)
            coin = coin_stats(mint)
            coin.last_exit_slot = fill["slot"]
            positions_meta.pop(mint, None)


def exit_orders(state, slot, order_budget):
    orders = []
    for mint in sorted(state.positions):
        if len(orders) >= order_budget:
            break
        meta = positions_meta.get(mint)
        if meta is None:
            meta = PositionMeta("main", slot)
            positions_meta[mint] = meta
        if meta.exiting:
            continue
        holding = state.positions[mint]
        curve = state.curves.get(mint)
        price = price_of(curve)
        if price <= 0 or holding.cost_lamports <= 0:
            continue
        ratio = holding.token_amount * price / holding.cost_lamports
        if ratio > meta.peak_ratio:
            meta.peak_ratio = ratio
        held = slot - meta.entry_slot
        rules = FILLER_EXITS if meta.kind == "filler" else MAIN_EXITS
        gain = ratio - 1.0
        should_exit = (
            gain <= rules.stop
            or gain >= rules.take_profit
            or (
                meta.peak_ratio - 1.0 >= rules.trail_arm
                and ratio <= meta.peak_ratio * (1.0 - rules.trail)
            )
            or held >= rules.time_stop
            or (held >= rules.stale_after and gain < rules.stale_below)
        )
        if should_exit:
            meta.exiting = True
            orders.append(
                {
                    "side": "sell",
                    "mint": mint,
                    "token_amount": holding.token_amount,
                    "max_slippage_bps": SLIPPAGE_BPS,
                }
            )
    return orders


def main_candidate(state, mint, slot):
    """Return (momentum, stake) when mint passes every main-entry filter."""
    curve = state.curves.get(mint)
    if curve is None or curve.complete or curve.created_slot is None:
        return None
    if slot - curve.created_slot > MAIN_MAX_AGE:
        return None
    if not MAIN_REAL_MIN <= curve.real_quote_reserves <= MAIN_REAL_MAX:
        return None
    coin = coins.get(mint)
    if coin is None or coin.entries >= MAIN_MAX_ENTRIES_PER_COIN:
        return None
    if coin.last_exit_slot is not None and slot - coin.last_exit_slot < MAIN_COOLDOWN:
        return None
    if len(coin.buyers) < MAIN_MIN_BUYERS:
        return None
    price = price_of(curve)
    if price <= 0 or coin.peak_price <= 0:
        return None
    if price < coin.peak_price * (1.0 - MAIN_MAX_PEAK_DRAWDOWN):
        return None
    move = momentum(coin, slot, price)
    if move is None or move < MAIN_MIN_MOMENTUM:
        return None
    net_flow, fresh_inflow, recent_buyers = flow_stats(coin, slot)
    if recent_buyers < MAIN_MIN_RECENT_BUYERS:
        return None
    if fresh_inflow < MAIN_MIN_FRESH_INFLOW or net_flow < MAIN_MIN_NET_FLOW:
        return None
    stake = min(MAIN_STAKE, state.max_buy_lamports(mint))
    if stake < SOL // 100:
        return None
    return move, stake


def filler_needed(slot):
    """True when round-trip pace trails the 22-in-54,000-slot schedule."""
    elapsed = slot - first_slot
    done = len(round_trip_mints)
    if done >= BAR_TARGET:
        return False
    if elapsed >= BAR_HARD_AFTER and done < BAR_HARD_BELOW:
        return True
    expected = BAR_TARGET * elapsed / BAR_WINDOW
    # Count distinct mints already bought but not yet closed as in flight,
    # and only spend filler fees when the deficit is a real margin.
    in_flight = len(bought_mints - round_trip_mints)
    return expected - (done + in_flight) >= BAR_PACE_MARGIN


def filler_candidate(state, mint, slot):
    curve = state.curves.get(mint)
    if curve is None or curve.complete:
        return None
    if mint in bought_mints:
        return None
    coin = coins.get(mint)
    if coin is None:
        return None
    hard = slot - first_slot >= BAR_HARD_AFTER and len(round_trip_mints) < BAR_HARD_BELOW
    if hard:
        if curve.real_quote_reserves < FILLER_HARD_REAL_MIN:
            return None
        if len(coin.buyers) < FILLER_HARD_MIN_BUYERS:
            return None
    else:
        if not FILLER_REAL_MIN <= curve.real_quote_reserves <= FILLER_REAL_MAX:
            return None
        if len(coin.buyers) < FILLER_MIN_BUYERS:
            return None
        price = price_of(curve)
        if price <= 0:
            return None
        move = momentum(coin, slot, price)
        if move is None or move < 0:
            return None
    stake = min(FILLER_STAKE, state.max_buy_lamports(mint))
    if stake < SOL // 100:
        return None
    return stake


def on_batch(state, batch):
    global first_slot
    slot = batch["slot"]
    if first_slot is None:
        first_slot = slot
    record_fills(batch)
    touched = set()
    for event in batch["events"]:
        record_event(event)
        touched.add(event["mint"])

    caps = state.hello["caps"]
    orders = exit_orders(state, slot, caps["max_orders_per_batch"])
    free = state.free_cash_lamports()
    tx = state.tx_fee_lamports()
    slots = caps["max_open_positions"] - state.committed_position_count()

    # Main entries first, strongest momentum first, mint as tie-break.
    candidates = []
    for mint in sorted(touched):
        if mint in state.positions or mint in positions_meta:
            continue
        found = main_candidate(state, mint, slot)
        if found is not None:
            candidates.append((-found[0], mint, found[1]))
    candidates.sort()
    for _neg_move, mint, stake in candidates:
        if slots <= 0 or len(orders) >= caps["max_orders_per_batch"]:
            break
        if free < stake + tx:
            continue
        orders.append(
            {"side": "buy", "mint": mint, "quote_lamports": stake, "max_slippage_bps": SLIPPAGE_BPS}
        )
        positions_meta[mint] = PositionMeta("main", slot)
        coins[mint].entries += 1
        free -= stake + tx
        slots -= 1

    # Filler trades only while the round-trip pace is behind schedule; keep
    # one slot free for a main entry unless the hard deadline mode is on.
    if filler_needed(slot):
        hard = slot - first_slot >= BAR_HARD_AFTER and len(round_trip_mints) < BAR_HARD_BELOW
        reserve = 0 if hard else 1
        for mint in sorted(touched):
            if slots <= reserve or len(orders) >= caps["max_orders_per_batch"]:
                break
            if mint in state.positions or mint in positions_meta:
                continue
            stake = filler_candidate(state, mint, slot)
            if stake is None or free < stake + tx:
                continue
            orders.append(
                {
                    "side": "buy",
                    "mint": mint,
                    "quote_lamports": stake,
                    "max_slippage_bps": SLIPPAGE_BPS,
                }
            )
            positions_meta[mint] = PositionMeta("filler", slot)
            coins[mint].entries += 1
            free -= stake + tx
            slots -= 1
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
