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

Two sleeves, both long-only and sized off current equity:

* Washout dip: an asset down at least 5% over 24h (4% over 12h early, before
  24 bars of history exist) whose latest bar has stopped free-falling is
  bought, sized larger the deeper the washout, capped under the 25% weight
  limit. In a falling tape this is the only sleeve that fires, and between
  washouts the bot sits in cash instead of riding the drawdown that sinks
  buy-and-hold.
* Trend seat: an asset up at least 2% over 6h, above its 12h mean and not in
  a 24h downtrend is bought at a fixed smaller size, so a rising tape is not
  missed entirely while waiting for dips that never come.

Exits are mechanical: take profit at +3.5%, a trailing exit once a position
has been up 3% and gives back 2%, a -6% stop, and a time stop for positions
that go nowhere. At most four positions at once. If the trade-count guardrail
is at risk late in the window, small probe buys in the least-weak asset top
the count up. Everything is deterministic: no clock, no environment, no
randomness; ties break by symbol name.
"""

import json
import sys

# --- strategy constants -------------------------------------------------------
DIP_24H = -0.05          # 24h return that counts as a washout
DIP_12H = -0.04          # early-window substitute before 24 bars exist
DIP_BASE_W = 0.14        # base dip size, fraction of equity
DIP_SLOPE = 1.2          # extra weight per unit of washout beyond the trigger
TREND_6H = 0.02          # 6h momentum needed for a trend seat
TREND_W = 0.16           # trend seat size, fraction of equity
MAX_W = 0.245            # per-symbol cap, just under the 25% harness limit
MAX_POSITIONS = 4
TAKE_PROFIT = 0.035
TRAIL_ARM = 0.03
TRAIL_GIVEBACK = 0.02
STOP_LOSS = -0.06
TIME_STOP_BARS = 30
PROBE_W = 0.07
BUY_SLIPPAGE_BPS = 120
SELL_SLIPPAGE_BPS = 150
STOP_SLIPPAGE_BPS = 300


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
            reason = None
            if pnl <= STOP_LOSS:
                reason = STOP_SLIPPAGE_BPS
            elif pnl >= TAKE_PROFIT:
                reason = SELL_SLIPPAGE_BPS
            elif info["peak_pnl"] >= TRAIL_ARM and pnl <= info["peak_pnl"] - TRAIL_GIVEBACK:
                reason = SELL_SLIPPAGE_BPS
            elif age >= TIME_STOP_BARS and pnl < 0.01:
                reason = SELL_SLIPPAGE_BPS
            elif info["kind"] == "probe" and age >= 12:
                reason = SELL_SLIPPAGE_BPS
            if reason is not None:
                orders.append({
                    "side": "sell", "symbol": symbol, "qty": str(int(pos["qty"])),
                    "max_slippage_bps": reason,
                })

        selling = {o["symbol"] for o in orders}
        open_after = len([s for s in positions if s not in selling])
        spendable = int(cash * 0.92)
        min_notional = int(self.hello["fees"]["min_notional_quote_units"])

        def try_buy(symbol, weight, kind):
            nonlocal spendable, open_after
            if symbol in positions or open_after >= MAX_POSITIONS:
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
            spendable -= notional
            open_after += 1
            return True

        # Washout dips, deepest first.
        dips = []
        for symbol in self.symbols:
            c = self.closes[symbol]
            if len(c) < 13:
                continue
            r24, r12 = self.ret(symbol, 24), self.ret(symbol, 12)
            depth = None
            if r24 is not None and r24 <= DIP_24H:
                depth = -r24
            elif r24 is None and r12 is not None and r12 <= DIP_12H:
                depth = -r12
            if depth is None:
                continue
            if c[-1] < c[-2] * 0.998:      # still free-falling: wait a bar
                continue
            dips.append((depth, symbol))
        for depth, symbol in sorted(dips, reverse=True):
            weight = DIP_BASE_W + DIP_SLOPE * max(0.0, depth - 0.05)
            try_buy(symbol, weight, "dip")

        # Trend seats, strongest 6h momentum first, at most two at a time.
        trends = []
        for symbol in self.symbols:
            c = self.closes[symbol]
            if len(c) < 13:
                continue
            r6, r24 = self.ret(symbol, 6), self.ret(symbol, 24)
            if r6 is None or r6 < TREND_6H:
                continue
            if r24 is not None and r24 < -0.02:
                continue
            if c[-1] <= sum(c[-12:]) / 12.0:
                continue
            trends.append((r6, symbol))
        trend_held = sum(1 for i in self.held.values() if i["kind"] == "trend")
        for _, symbol in sorted(trends, reverse=True):
            if trend_held >= 2:
                break
            if try_buy(symbol, TREND_W, "trend"):
                trend_held += 1

        # Guardrail insurance: at least 8 trades must happen. Late in a 72-bar
        # final window (and harmlessly late in longer dev windows), probe the
        # least-weak asset in small size if the count is short.
        if 36 <= self.seq <= 62 and self.orders_sent + len(orders) < 10 and open_after < MAX_POSITIONS:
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
