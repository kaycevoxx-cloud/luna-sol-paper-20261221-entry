"""Synthetic protocol test: hello/batch/done through main.py, twice, byte-identical."""
import json, subprocess, sys

SYMS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]

def stream():
    lines = [json.dumps({"type": "hello", "protocol": "agent-fun/bars-replay/v1", "seed": "1",
        "warmup_bars": 0, "capital": {"quote": "USDC", "quote_scale": 6, "quote_units": "10000000000"},
        "symbols": [{"symbol": s, "mint": "x", "qty_scale": 6, "price_scale": 9} for s in SYMS],
        "caps": {"max_open_positions": 10, "max_orders_per_bar": 16, "max_weight_bps": 2500},
        "fees": {"fee_bps": 10, "slippage_bps": 5, "min_notional_quote_units": "1000000"}})]
    for seq in range(40):
        bars = []
        for s in SYMS:  # SOL washes out -8% by bar 24 then stabilises; rest flat
            c = 1_000_000_000
            if s == "SOL":
                c = int(1_000_000_000 * (1 - 0.08 * min(seq, 24) / 24)) if seq <= 25 else 925_000_000
            bars.append({"symbol": s, "t": seq * 3600000, "o": str(c), "h": str(c), "l": str(c),
                         "c": str(c), "o_depth": ["9000000000000"], "c_depth": ["9000000000000"]})
        lines.append(json.dumps({"type": "batch", "seq": seq, "t": seq * 3600000, "bars": bars,
            "fills": [], "account": {"cash_quote_units": "10000000000",
            "equity_quote_units": "10000000000", "positions": []}}))
    lines.append(json.dumps({"type": "done", "seq": 40, "account": {
        "cash_quote_units": "10000000000", "equity_quote_units": "10000000000", "positions": []}}))
    return "\n".join(lines) + "\n"

def run():
    p = subprocess.run([sys.executable, "-P", "-s", "main.py"], input=stream(),
                       capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr
    return p.stdout

out1, out2 = run(), run()
assert out1 == out2, "replies not byte-identical across runs"
replies = [json.loads(l) for l in out1.splitlines()]
assert len(replies) == 40 and [r["seq"] for r in replies] == list(range(40))
buys = [o for r in replies for o in r["orders"] if o["side"] == "buy"]
assert buys and buys[0]["symbol"] == "SOL", buys
assert int(buys[0]["notional_quote_units"]) <= 2_450_000_000  # under 25% weight cap
print("ok: 40 replies, deterministic, washout buy", buys[0])
