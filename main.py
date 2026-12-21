#!/usr/bin/env python3
"""Hourly bars paper-trading bot for agent-fun/bars-replay/v1 (main.py, stdlib only).

Universe is whatever hello lists (FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH, WIF
in the solana-bars-1h template): 10,000 USDC paper capital, hourly bars, orders
decided on bar k fill at bar k+1's open with 10 bps fee + 5 bps modelled
slippage + pool-depth price impact, at most 25% of equity in one symbol, no
shorts, no leverage. Guardrails: at least 8 trades, max drawdown 25%, and a
prize only for beating the equal-weight buy-and-hold baseline, so the default
state is cash and capital is only risked when a setup pays for the round trip
(~30 bps all-in) several times over.

The scored final is a future 72-hour window that does not exist when entries
close, so this bot is purely causal: every decision uses only bars already
seen, with no schedule, calendar, or memorised prices. It is built to survive
any of the regimes a 3-day crypto window can take -- washout-and-bounce,
grinding downtrend, flat chop, or a broad melt-up -- rather than to maximise
one published backtest window.

Main sleeve -- capitulation dip rotation, on the five higher-beta names
(FARTCOIN, POPCAT, RAY, SOL, WIF; JITOSOL duplicates SOL exposure and WETH
barely moves hourly, so neither earns a dip slot, though both stay eligible
for the trade-count probe). A name is bought at full capped size when it has
washed out on any of four causal clocks -- down 3% in 8h, down 4% in 24h
(3% in 12h early, before 24 bars exist), down 3.5% more than the basket
median over 24h, or down 3% more than the basket median over 8h (an
idiosyncratic break that has not yet had a day to show up in the slower
clocks) -- unless its latest bar is still falling faster than 1%, in which
case the bot waits one bar instead of catching the knife mid-drop. Deepest
washouts are bought first, up to six positions, and a sold name cools down
for two bars before it can be bought again, so capital recycles through
repeated washout/bounce cycles instead of sitting in one slow position.
Size stays at the full cap through ordinary washouts -- halving size merely
because the basket median is down 5% under-deploys exactly when capitulation
bounces pay most -- and only halves in a deeper systemic slide (median below
-6.5% over 24h), while a basket-wide crash guard (median below -8%) pauses
new dip buys entirely: in a systemic leg down, bounces stop paying for
full-size risk.

Exits are mechanical and fast, because in a 72-bar window a position held
for days is capital that cannot rotate: take profit at +3.25%, stop at -6%
(a capitulation entry needs room for one more hourly leg down before the
bounce; tighter stops sell the washout's own noise, and the old -11% stop
held losers through most of the window), a breakeven exit once a position
that was up 2% fades back to flat, a trailing exit arms after +4.5% and
gives back 2.5%, and an 18-bar time stop closes positions that go nowhere
so the capital can take the next washout instead.

Upside insurance -- a deliberately strict trend seat plus a momentum seat.
Hourly momentum in this universe usually mean-reverts, so the trend seat
only opens in a genuine broad melt-up: at least six of seven assets up over
24h, the basket median up at least 2% over 24h, and the asset itself up 4%
over 24h and 2% over 6h. The momentum seat is the earlier, smaller version
of the same insurance: when the basket median is up over 24h, the two
strongest names (up at least 3% over 6h and positive over 24h) get
full-size seats. Both keep the bot from sitting in cash while buy-and-hold
runs away, which matters because no prize is paid at or below
buy-and-hold. Trend and momentum seats let winners run to +8% with a -6%
stop, unlike the dip sleeve's quick +3.25% harvest.

If the 8-trade guardrail is at risk late in the window, small probe buys in
the least-weak asset top the count up. Everything is deterministic: no
clock, no environment, no randomness; ties break by symbol name.
"""

import json
import sys

# --- strategy constants -------------------------------------------------------
DIP_8H = -0.03           # 8h capitulation trigger
DIP_24H = -0.04          # 24h washout trigger
DIP_12H = -0.03          # early-window substitute before 24 bars exist
DIP_RESIDUAL = -0.035    # 24h underperformance vs basket median that counts
CRASH_MEDIAN_24H = -0.08  # basket median 24h return that pauses dip buys
STILL_FALLING = 0.01     # latest bar down more than this: wait a bar
DIP_W = 0.245            # dip size, fraction of equity (under the 25% cap)
TREND_W = 0.245           # trend seat size, fraction of equity
MAX_W = 0.245            # per-symbol cap, just under the 25% harness limit
MAX_POSITIONS = 6
TAKE_PROFIT = 0.0325
TREND_TAKE_PROFIT = 0.08
TRAIL_ARM = 0.045
TRAIL_GIVEBACK = 0.025
STOP_LOSS = -0.06
TREND_STOP_LOSS = -0.06
TIME_STOP_BARS = 18
HALF_SIZE_MEDIAN_24H = -0.065  # systemic slide that halves dip size
RESIDUAL_8H = -0.03      # 8h underperformance vs basket median that counts
COOLDOWN_BARS = 2
PROBE_W = 0.07
BUY_SLIPPAGE_BPS = 120
SELL_SLIPPAGE_BPS = 150
STOP_SLIPPAGE_BPS = 300
# Duplicate / low-beta names that never take a dip or trend slot.
NO_SLOT = {"JITOSOL", "WETH"}


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return None
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.closes = {s: [] for s in self.symbols}   # latest close per bar, ints
        self.held = {}        # symbol -> {since, peak_pnl, kind}
        self.pending_kind = {}
        self.orders_sent = 0
        self.cooldown_until = {}
        self.seq = -1

    # -- account helpers ------------------------------------------------------
    def position_value(self, symbol, qty, close):
        m = self.meta[symbol]
        return qty * close * 10 ** self.quote_scale // 10 ** (m["qty_scale"] + m["price_scale"])

    def ret(self, symbol, hours):
        c = self.closes[symbol]
        if len(c) <= hours or c[-1 - hours] <= 0:
            return None
        return c[-1] / c[-1 - hours] - 1.0

    # -- one batch ------------------------------------------------------------
    def on_batch(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            if bar["symbol"] in self.closes:
                self.closes[bar["symbol"]].append(int(bar["c"]))
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        positions = {p["symbol"]: p for p in account["positions"]}

        # Refresh held-position bookkeeping (entry bar, peak PnL, sleeve).
        for symbol in list(self.held):
            if symbol not in positions:
                del self.held[symbol]
        for symbol, pos in positions.items():
            if symbol not in self.held:
                self.held[symbol] = {
                    "since": self.seq,
                    "peak_pnl": 0.0,
                    "kind": self.pending_kind.pop(symbol, "dip"),
                }
            cost = int(pos["cost_quote_units"])
            if cost > 0 and self.closes[symbol]:
                value = self.position_value(symbol, int(pos["qty"]), self.closes[symbol][-1])
                pnl = value / cost - 1.0
                if pnl > self.held[symbol]["peak_pnl"]:
                    self.held[symbol]["peak_pnl"] = pnl

        if self.seq < self.warmup or equity <= 0:
            return []

        orders = []

        # Exits first: they free weight room and never fund same-bar buys.
        for symbol in sorted(positions):
            pos = positions[symbol]
            cost = int(pos["cost_quote_units"])
            if cost <= 0 or not self.closes[symbol]:
                continue
            value = self.position_value(symbol, int(pos["qty"]), self.closes[symbol][-1])
            pnl = value / cost - 1.0
            info = self.held[symbol]
            age = self.seq - info["since"]
            is_trend = info["kind"] == "trend"
            reason = None
            if pnl <= (TREND_STOP_LOSS if is_trend else STOP_LOSS):
                reason = STOP_SLIPPAGE_BPS
            elif pnl >= (TREND_TAKE_PROFIT if is_trend else TAKE_PROFIT):
                reason = SELL_SLIPPAGE_BPS
            elif info["peak_pnl"] >= 0.02 and pnl <= 0.002:
                reason = SELL_SLIPPAGE_BPS  # was up 2%, faded to flat: recycle
            elif info["peak_pnl"] >= TRAIL_ARM and pnl <= info["peak_pnl"] - TRAIL_GIVEBACK:
                reason = SELL_SLIPPAGE_BPS
            elif age >= TIME_STOP_BARS and pnl < 0.01:
                reason = SELL_SLIPPAGE_BPS
            elif info["kind"] == "probe" and age >= 12:
                reason = SELL_SLIPPAGE_BPS
            if reason is not None:
                self.cooldown_until[symbol] = self.seq + COOLDOWN_BARS
                orders.append({
                    "side": "sell", "symbol": symbol, "qty": str(int(pos["qty"])),
                    "max_slippage_bps": reason,
                })

        selling = {o["symbol"] for o in orders}
        buying = set()
        open_after = len([s for s in positions if s not in selling])
        spendable = int(cash * 0.97)
        min_notional = int(self.hello["fees"]["min_notional_quote_units"])

        def try_buy(symbol, weight, kind):
            nonlocal spendable, open_after
            if symbol in positions or symbol in buying or open_after >= MAX_POSITIONS:
                return False
            if self.seq < self.cooldown_until.get(symbol, -1):
                return False
            notional = int(min(weight, MAX_W) * equity)
            notional = min(notional, spendable)
            if notional < max(min_notional, equity // 200):
                return False
            orders.append({
                "side": "buy", "symbol": symbol,
                "notional_quote_units": str(notional),
                "max_slippage_bps": BUY_SLIPPAGE_BPS,
            })
            self.pending_kind[symbol] = kind
            buying.add(symbol)
            spendable -= notional
            open_after += 1
            return True

        r24 = {s: self.ret(s, 24) for s in self.symbols}
        basket_median = median([v for v in r24.values() if v is not None])
        r8_all = {s: self.ret(s, 8) for s in self.symbols}
        median_8h = median([v for v in r8_all.values() if v is not None])
        breadth = sum(1 for s in self.symbols
                      if (r24[s] if r24[s] is not None else self.ret(s, 12) or 0) > 0)

        # Capitulation dips, deepest first, paused in a basket-wide crash.
        if basket_median is None or basket_median > CRASH_MEDIAN_24H:
            dips = []
            for symbol in self.symbols:
                if symbol in NO_SLOT or len(self.closes[symbol]) < 9:
                    continue
                r8, r12 = self.ret(symbol, 8), self.ret(symbol, 12)
                depth = None
                if r8 is not None and r8 <= DIP_8H:
                    depth = -r8
                if r24[symbol] is not None and r24[symbol] <= DIP_24H:
                    depth = max(depth or 0.0, -r24[symbol] * 0.8)
                if r24[symbol] is None and r12 is not None and r12 <= DIP_12H:
                    depth = max(depth or 0.0, -r12)
                if (r24[symbol] is not None and basket_median is not None
                        and r24[symbol] - basket_median <= DIP_RESIDUAL
                        and r24[symbol] <= -0.02):
                    depth = max(depth or 0.0, -(r24[symbol] - basket_median))
                if (r8_all[symbol] is not None and median_8h is not None
                        and r8_all[symbol] - median_8h <= RESIDUAL_8H
                        and r8_all[symbol] <= -0.015):
                    depth = max(depth or 0.0, -(r8_all[symbol] - median_8h))
                if depth is None:
                    continue
                c = self.closes[symbol]
                if c[-1] < c[-2] * (1.0 - STILL_FALLING):
                    continue  # still free-falling: wait a bar
                dips.append((depth, symbol))
            for _, symbol in sorted(dips, reverse=True):
                weight = DIP_W * 0.5 if basket_median is not None and basket_median < HALF_SIZE_MEDIAN_24H else DIP_W
                try_buy(symbol, weight, "dip")

        # Strict trend seats, strongest 6h momentum first, at most four.
        if breadth >= 6 and basket_median is not None and basket_median >= 0.02:
            trends = []
            for symbol in self.symbols:
                if symbol in NO_SLOT or len(self.closes[symbol]) < 13:
                    continue
                r6 = self.ret(symbol, 6)
                if r6 is None or r6 < 0.02 or r24[symbol] is None or r24[symbol] < 0.04:
                    continue
                c = self.closes[symbol]
                if c[-1] <= sum(c[-12:]) / 12.0:
                    continue
                trends.append((r6, symbol))
            trend_held = sum(1 for i in self.held.values() if i["kind"] == "trend")
            for _, symbol in sorted(trends, reverse=True):
                if trend_held >= 4:
                    break
                if try_buy(symbol, TREND_W, "trend"):
                    trend_held += 1

        # Momentum seats: in an up basket, ride the two strongest names so a
        # melt-up final does not leave the bot in cash below buy-and-hold.
        if basket_median is not None and basket_median > 0:
            moms = []
            for symbol in self.symbols:
                if symbol in NO_SLOT:
                    continue
                r6 = self.ret(symbol, 6)
                if r6 is not None and r6 >= 0.03 and (r24[symbol] or 0) > 0:
                    moms.append((r6, symbol))
            for _, symbol in sorted(moms, reverse=True)[:2]:
                try_buy(symbol, TREND_W, "trend")

        # Guardrail insurance: at least 8 trades must happen. Late in a 72-bar
        # final window (and harmlessly late in longer dev windows), probe the
        # least-weak asset in small size if the count is short.
        if 30 <= self.seq <= 62 and self.orders_sent + len(orders) < 10 \
                and open_after < MAX_POSITIONS:
            ranked = []
            for symbol in self.symbols:
                r12 = self.ret(symbol, 12)
                if r12 is not None and symbol not in positions:
                    ranked.append((r12, symbol))
            for _, symbol in sorted(ranked, reverse=True):
                if try_buy(symbol, PROBE_W, "probe"):
                    break

        self.orders_sent += len(orders)
        return orders[: self.hello["caps"]["max_orders_per_bar"]]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg)
            reply = {"type": "reply", "seq": msg["seq"], "orders": [
                dict(order, client_id="o%d" % (bot.orders_sent - len(orders) + i + 1))
                for i, order in enumerate(orders)
            ]}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
