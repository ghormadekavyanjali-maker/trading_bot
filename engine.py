"""
Stock Exchange Limit Order Book Simulator + Honest ML Trading Bot Engine.

Simulates a price-time priority (FIFO) limit order book with realistic market
participants (random liquidity traders, mildly informed flow, inventory-aware
market maker, and regime-switching geometric random walk fair value).

Trains two ML models (Logistic Regression and a small MLP Neural Network) on
strictly temporal train/val/test splits (60% / 15% / 25% with embargo gaps),
runs an honest taker-fee + spread-crossing trading bot on the out-of-sample
test set, and exports JSON artifacts to `public/data/`.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
TICK_SIZE = 0.01
INITIAL_FAIR_TICK = 10_000  # $100.00
N_TICKS = 18_000            # >= 15,000 ticks requested
HORIZON_K = 10              # Predict mid-price direction over next k ticks
FLOW_WINDOW = 20            # Signed trade flow lookback
VOL_WINDOW = 20             # Rolling volatility lookback
BOOK_DEPTH_LEVELS = 10      # Levels exported for UI depth & ladder
CANDLE_TICKS = 15           # Ticks per OHLC candlestick in playback

# Temporal split (NO shuffling)
TRAIN_FRAC = 0.60
VAL_FRAC = 0.15
# Test is remaining 0.25
EMBARGO_TICKS = HORIZON_K   # Prevent label overlap across split boundaries

# Honest trading bot execution parameters
INITIAL_CAPITAL = 100_000.0
ORDER_SIZE = 10
MAX_INVENTORY = 60
TAKER_FEE_BPS = 3.0         # 0.03% per side (realistic exchange taker fee)
COOLDOWN_TICKS = 4          # Minimum ticks between consecutive bot orders
DEFAULT_BUY_THRESHOLD = 0.55
DEFAULT_SELL_THRESHOLD = 0.45

FEATURE_NAMES = [
    "spread",
    "bid_volume_top5",
    "ask_volume_top5",
    "order_book_imbalance",
    "recent_trade_flow",
    "recent_volatility",
]


# ---------------------------------------------------------------------------
# Price-Time Priority Limit Order Book
# ---------------------------------------------------------------------------
@dataclass
class Order:
    order_id: int
    side: str          # "buy" | "sell"
    price_tick: int    # integer ticks (price = price_tick * TICK_SIZE)
    qty: int
    remaining: int
    timestamp: int
    owner: str         # "liquidity" | "mm" | "informed" | "bot" | "manual"


@dataclass
class Trade:
    trade_id: int
    timestamp: int
    price_tick: int
    qty: int
    aggressor_side: str  # "buy" | "sell"
    maker_owner: str
    taker_owner: str


class OrderBook:
    """
    Price-time priority (FIFO) limit order book.
    - Bids: sorted highest price -> lowest price; FIFO deque within each level.
    - Asks: sorted lowest price -> highest price; FIFO deque within each level.
    """

    def __init__(self) -> None:
        self.bids: Dict[int, deque[Order]] = {}
        self.asks: Dict[int, deque[Order]] = {}
        self.order_index: Dict[int, Order] = {}
        self.next_order_id = 1
        self.next_trade_id = 1
        self.trades_history: List[Trade] = []
        self.mm_order_ids: List[int] = []

    def best_bid_tick(self) -> Optional[int]:
        return max(self.bids.keys()) if self.bids else None

    def best_ask_tick(self) -> Optional[int]:
        return min(self.asks.keys()) if self.asks else None

    def mid_price(self) -> Optional[float]:
        bb = self.best_bid_tick()
        ba = self.best_ask_tick()
        if bb is None or ba is None:
            return None
        return (bb + ba) * 0.5 * TICK_SIZE

    def spread(self) -> Optional[float]:
        bb = self.best_bid_tick()
        ba = self.best_ask_tick()
        if bb is None or ba is None:
            return None
        return (ba - bb) * TICK_SIZE

    def _clean_level(self, side_book: Dict[int, deque[Order]], price_tick: int) -> None:
        q = side_book.get(price_tick)
        if q is not None and not q:
            del side_book[price_tick]

    def cancel_order(self, order_id: int) -> bool:
        order = self.order_index.pop(order_id, None)
        if order is None or order.remaining <= 0:
            return False
        side_book = self.bids if order.side == "buy" else self.asks
        q = side_book.get(order.price_tick)
        if q is not None:
            try:
                q.remove(order)
            except ValueError:
                pass
            self._clean_level(side_book, order.price_tick)
        order.remaining = 0
        return True

    def cancel_mm_orders(self) -> None:
        for oid in self.mm_order_ids:
            self.cancel_order(oid)
        self.mm_order_ids.clear()

    def prune_stale_orders(self, current_tick: int, max_age: int, fair_tick: int, max_dist: int = 80) -> None:
        to_cancel: List[int] = []
        for oid, order in self.order_index.items():
            if order.owner == "mm":
                continue
            if (current_tick - order.timestamp) > max_age or abs(order.price_tick - fair_tick) > max_dist:
                to_cancel.append(oid)
        for oid in to_cancel:
            self.cancel_order(oid)

    def _match_order(self, incoming: Order) -> List[Trade]:
        executed: List[Trade] = []
        if incoming.side == "buy":
            while incoming.remaining > 0 and self.asks:
                best_ask = min(self.asks.keys())
                if incoming.price_tick is not None and best_ask > incoming.price_tick:
                    break
                level_q = self.asks[best_ask]
                while incoming.remaining > 0 and level_q:
                    resting = level_q[0]
                    fill_qty = min(incoming.remaining, resting.remaining)
                    incoming.remaining -= fill_qty
                    resting.remaining -= fill_qty
                    trade = Trade(
                        trade_id=self.next_trade_id,
                        timestamp=incoming.timestamp,
                        price_tick=best_ask,
                        qty=fill_qty,
                        aggressor_side="buy",
                        maker_owner=resting.owner,
                        taker_owner=incoming.owner,
                    )
                    self.next_trade_id += 1
                    executed.append(trade)
                    if resting.remaining == 0:
                        level_q.popleft()
                        self.order_index.pop(resting.order_id, None)
                self._clean_level(self.asks, best_ask)
        else:
            while incoming.remaining > 0 and self.bids:
                best_bid = max(self.bids.keys())
                if incoming.price_tick is not None and best_bid < incoming.price_tick:
                    break
                level_q = self.bids[best_bid]
                while incoming.remaining > 0 and level_q:
                    resting = level_q[0]
                    fill_qty = min(incoming.remaining, resting.remaining)
                    incoming.remaining -= fill_qty
                    resting.remaining -= fill_qty
                    trade = Trade(
                        trade_id=self.next_trade_id,
                        timestamp=incoming.timestamp,
                        price_tick=best_bid,
                        qty=fill_qty,
                        aggressor_side="sell",
                        maker_owner=resting.owner,
                        taker_owner=incoming.owner,
                    )
                    self.next_trade_id += 1
                    executed.append(trade)
                    if resting.remaining == 0:
                        level_q.popleft()
                        self.order_index.pop(resting.order_id, None)
                self._clean_level(self.bids, best_bid)
        return executed

    def add_limit_order(
        self,
        side: str,
        price_tick: int,
        qty: int,
        owner: str,
        timestamp: int,
    ) -> Tuple[Order, List[Trade]]:
        order = Order(
            order_id=self.next_order_id,
            side=side,
            price_tick=max(1, int(price_tick)),
            qty=int(qty),
            remaining=int(qty),
            timestamp=timestamp,
            owner=owner,
        )
        self.next_order_id += 1
        trades = self._match_order(order)
        if order.remaining > 0:
            book = self.bids if side == "buy" else self.asks
            q = book.get(order.price_tick)
            if q is None:
                q = deque()
                book[order.price_tick] = q
            q.append(order)
            self.order_index[order.order_id] = order
            if owner == "mm":
                self.mm_order_ids.append(order.order_id)
        return order, trades

    def add_market_order(
        self,
        side: str,
        qty: int,
        owner: str,
        timestamp: int,
    ) -> Tuple[Order, List[Trade]]:
        sentinel_price = None
        order = Order(
            order_id=self.next_order_id,
            side=side,
            price_tick=sentinel_price,  # type: ignore[arg-type]
            qty=int(qty),
            remaining=int(qty),
            timestamp=timestamp,
            owner=owner,
        )
        self.next_order_id += 1
        trades = self._match_order(order)
        return order, trades

    def top_levels(self, n: int = 10) -> Tuple[List[List[float]], List[List[float]]]:
        bid_prices = sorted(self.bids.keys(), reverse=True)[:n]
        ask_prices = sorted(self.asks.keys())[:n]
        bids_out = [
            [round(p * TICK_SIZE, 2), sum(o.remaining for o in self.bids[p])]
            for p in bid_prices
        ]
        asks_out = [
            [round(p * TICK_SIZE, 2), sum(o.remaining for o in self.asks[p])]
            for p in ask_prices
        ]
        return bids_out, asks_out

    def top_n_volume(self, side: str, n: int = 5) -> int:
        if side == "buy":
            prices = sorted(self.bids.keys(), reverse=True)[:n]
            return sum(o.remaining for p in prices for o in self.bids[p])
        prices = sorted(self.asks.keys())[:n]
        return sum(o.remaining for p in prices for o in self.asks[p])


# ---------------------------------------------------------------------------
# Market Simulation
# ---------------------------------------------------------------------------
def simulate_exchange(n_ticks: int = N_TICKS, seed: int = SEED):
    """
    Runs the limit order book simulation for `n_ticks` ticks.

    Returns:
        df: DataFrame of tick-level features and metadata
        snapshots: dict mapping tick index -> compact depth snapshot (bids/asks)
        trades_log: list of compact trade dicts (for playback)
    """
    rng = np.random.default_rng(seed)
    book = OrderBook()

    fair_price = INITIAL_FAIR_TICK * TICK_SIZE
    mm_inventory = 0

    # Regime-switching drift & volatility model (realistic micro-trends + calm/vol regimes)
    # 0: calm neutral, 1: mild bull drift, 2: mild bear drift, 3: high vol
    regime = 0
    regime_params = {
        0: {"drift": 0.0000, "vol": 0.00038},
        1: {"drift": 0.00028, "vol": 0.00046},
        2: {"drift": -0.00028, "vol": 0.00046},
        3: {"drift": 0.0000, "vol": 0.00080},
    }
    regime_names = {0: "Neutral", 1: "Bull Drift", 2: "Bear Drift", 3: "High Vol"}
    # Persistent regimes so trends span ~120-250 ticks on average
    regime_trans = np.array([
        [0.985, 0.006, 0.006, 0.003],
        [0.010, 0.984, 0.003, 0.003],
        [0.010, 0.003, 0.984, 0.003],
        [0.012, 0.004, 0.004, 0.980],
    ])

    # Pre-seed initial book depth around $100.00
    fair_tick = INITIAL_FAIR_TICK
    for lvl in range(1, 11):
        book.add_limit_order("buy", fair_tick - lvl, int(rng.integers(45, 95)), "liquidity", -1)
        book.add_limit_order("sell", fair_tick + lvl, int(rng.integers(45, 95)), "liquidity", -1)

    # Rolling buffers
    signed_vol_window: deque[Tuple[int, int]] = deque(maxlen=FLOW_WINDOW)  # (buy_vol, sell_vol)
    mid_history: deque[float] = deque(maxlen=VOL_WINDOW + 1)

    records = []
    # Store snapshots lazily only after we know test_start, or keep every tick for test_set later
    raw_bids_top: List[List[List[float]]] = []
    raw_asks_top: List[List[List[float]]] = []
    all_trades: List[dict] = []

    # Latent short-horizon pressure factor (models real order-flow autocorrelation)
    pressure = 0.0

    for t in range(n_ticks):
        # 1. Regime transition & fair value geometric random walk
        regime = int(rng.choice(4, p=regime_trans[regime]))
        rp = regime_params[regime]

        # Latent short-horizon order flow pressure (AR(1) process)
        pressure = 0.86 * pressure + rng.normal(0.0, 0.42)
        pressure = float(np.clip(pressure, -2.5, 2.5))

        # Fair value drifts with regime + slight latent pressure (so OBI & trade flow
        # contain genuine, realistic ~55-62% short-horizon predictive signal!)
        fv_ret = rp["drift"] + 0.00018 * pressure + rng.normal(0.0, rp["vol"])
        fair_price = max(20.0, fair_price * math.exp(fv_ret))
        fair_tick = int(round(fair_price / TICK_SIZE))

        # 2. Market Maker refreshes quotes around fair value with inventory skew
        book.cancel_mm_orders()
        # Inventory skew pushes reservation price slightly to flatten risk
        inv_skew = int(round(-mm_inventory / 180.0))
        inv_skew = max(-3, min(3, inv_skew))
        half_spread = 1 if rp["vol"] < 0.0006 else 2

        mm_bid_base = fair_tick - half_spread + inv_skew
        mm_ask_base = fair_tick + half_spread + inv_skew
        if mm_bid_base >= mm_ask_base:
            mm_ask_base = mm_bid_base + 1

        # Slight MM size tilt reflecting market pressure (natural book skew)
        bid_tilt = max(0.55, min(1.65, 1.0 + 0.19 * pressure))
        ask_tilt = max(0.55, min(1.65, 1.0 - 0.19 * pressure))

        for lvl in range(5):
            b_qty = int(rng.integers(24, 52) * bid_tilt * (1.0 + 0.18 * lvl))
            a_qty = int(rng.integers(24, 52) * ask_tilt * (1.0 + 0.18 * lvl))
            _, bt = book.add_limit_order("buy", mm_bid_base - lvl * 1, b_qty, "mm", t)
            _, at = book.add_limit_order("sell", mm_ask_base + lvl * 1, a_qty, "mm", t)
            for tr in bt + at:
                mm_inventory += tr.qty if tr.maker_owner == "mm" and tr.aggressor_side == "sell" else (
                    -tr.qty if tr.maker_owner == "mm" and tr.aggressor_side == "buy" else 0
                )

        # 3. Random liquidity traders place limit orders (some slightly skewed by pressure)
        n_limits = int(rng.integers(2, 5))
        buy_prob_limit = float(np.clip(0.50 + 0.13 * pressure, 0.22, 0.78))
        tick_trades: List[Trade] = []

        for _ in range(n_limits):
            side = "buy" if rng.random() < buy_prob_limit else "sell"
            offset = int(rng.integers(1, 10))
            if side == "buy":
                px_tick = fair_tick - offset + (1 if rng.random() < 0.22 else 0)
            else:
                px_tick = fair_tick + offset - (1 if rng.random() < 0.22 else 0)
            qty = int(rng.integers(8, 34))
            _, trs = book.add_limit_order(side, px_tick, qty, "liquidity", t)
            tick_trades.extend(trs)

        # 4. Market orders (noise + mildly informed flow driven by pressure)
        n_mkt = int(rng.choice([0, 1, 1, 2], p=[0.28, 0.42, 0.20, 0.10]))
        buy_prob_mkt = float(np.clip(0.50 + 0.15 * pressure, 0.18, 0.82))
        for _ in range(n_mkt):
            side = "buy" if rng.random() < buy_prob_mkt else "sell"
            qty = int(rng.integers(6, 26))
            owner = "informed" if abs(pressure) > 0.7 and rng.random() < 0.55 else "liquidity"
            _, trs = book.add_market_order(side, qty, owner, t)
            tick_trades.extend(trs)

        # Update MM inventory from maker fills
        for tr in tick_trades:
            if tr.maker_owner == "mm":
                mm_inventory += tr.qty if tr.aggressor_side == "sell" else -tr.qty
            elif tr.taker_owner == "mm":
                mm_inventory += tr.qty if tr.aggressor_side == "buy" else -tr.qty

        # 5. Periodically prune old/far resting liquidity orders so the book stays crisp
        if t % 20 == 0:
            book.prune_stale_orders(t, max_age=180, fair_tick=fair_tick, max_dist=40)

        # Safety backstop: guarantee both sides have at least 1 level
        if book.best_bid_tick() is None:
            book.add_limit_order("buy", fair_tick - 2, 40, "mm", t)
        if book.best_ask_tick() is None:
            book.add_limit_order("sell", fair_tick + 2, 40, "mm", t)

        # 6. Compute tick-by-tick order book features
        bb_tick = book.best_bid_tick()
        ba_tick = book.best_ask_tick()
        assert bb_tick is not None and ba_tick is not None

        best_bid = round(bb_tick * TICK_SIZE, 2)
        best_ask = round(ba_tick * TICK_SIZE, 2)
        spread = round(best_ask - best_bid, 4)
        mid = round((best_bid + best_ask) * 0.5, 4)

        bid_vol_5 = book.top_n_volume("buy", 5)
        ask_vol_5 = book.top_n_volume("sell", 5)
        denom = bid_vol_5 + ask_vol_5
        obi = (bid_vol_5 - ask_vol_5) / denom if denom > 0 else 0.0

        tick_buy_vol = sum(tr.qty for tr in tick_trades if tr.aggressor_side == "buy")
        tick_sell_vol = sum(tr.qty for tr in tick_trades if tr.aggressor_side == "sell")
        signed_vol_window.append((tick_buy_vol, tick_sell_vol))
        tot_bw = sum(x[0] for x in signed_vol_window)
        tot_sw = sum(x[1] for x in signed_vol_window)
        flow_denom = tot_bw + tot_sw
        recent_trade_flow = (tot_bw - tot_sw) / flow_denom if flow_denom > 0 else 0.0

        mid_history.append(mid)
        if len(mid_history) >= 3:
            arr = np.array(mid_history, dtype=float)
            rets = np.diff(arr) / arr[:-1]
            recent_vol = float(np.std(rets) * 10_000.0)  # in basis points
        else:
            recent_vol = 0.0

        # Capture top-10 book snapshot (we'll export the test-set portion)
        bids_top, asks_top = book.top_levels(BOOK_DEPTH_LEVELS)
        raw_bids_top.append(bids_top)
        raw_asks_top.append(asks_top)

        # Record trades (last price & total volume for candle building)
        if tick_trades:
            last_trade_px = round(tick_trades[-1].price_tick * TICK_SIZE, 2)
            for tr in tick_trades:
                all_trades.append({
                    "t": t,
                    "p": round(tr.price_tick * TICK_SIZE, 2),
                    "q": tr.qty,
                    "s": 1 if tr.aggressor_side == "buy" else -1,
                    "o": tr.taker_owner,
                })
        else:
            last_trade_px = mid

        records.append({
            "tick": t,
            "fair_price": round(fair_price, 4),
            "best_bid": best_bid,
            "best_ask": best_ask,
            "mid_price": mid,
            "last_price": last_trade_px,
            "tick_volume": tick_buy_vol + tick_sell_vol,
            "spread": spread,
            "bid_volume_top5": bid_vol_5,
            "ask_volume_top5": ask_vol_5,
            "order_book_imbalance": round(obi, 6),
            "recent_trade_flow": round(recent_trade_flow, 6),
            "recent_volatility": round(recent_vol, 4),
            "regime": regime_names[regime],
        })

    df = pd.DataFrame(records)
    # Target label: whether mid-price moves strictly UP (1) or DOWN/FLAT (0) over next k ticks
    df["future_mid"] = df["mid_price"].shift(-HORIZON_K)
    df["future_ret_bps"] = (df["future_mid"] - df["mid_price"]) / df["mid_price"] * 10_000.0
    df["target"] = (df["future_mid"] > df["mid_price"]).astype(int)

    # Drop tail rows with undefined future_mid (no leakage)
    df = df.iloc[:-HORIZON_K].copy().reset_index(drop=True)
    return df, raw_bids_top, raw_asks_top, all_trades


# ---------------------------------------------------------------------------
# Honest Trading Bot Backtester (with spread crossing + slippage + taker fees)
# ---------------------------------------------------------------------------
def run_trading_bot(
    df_test: pd.DataFrame,
    probs_up: np.ndarray,
    buy_threshold: float = DEFAULT_BUY_THRESHOLD,
    sell_threshold: float = DEFAULT_SELL_THRESHOLD,
    order_size: int = ORDER_SIZE,
    max_inventory: int = MAX_INVENTORY,
    taker_fee_bps: float = TAKER_FEE_BPS,
    cooldown_ticks: int = COOLDOWN_TICKS,
    initial_capital: float = INITIAL_CAPITAL,
    bids_test: Optional[List[List[List[float]]]] = None,
    asks_test: Optional[List[List[List[float]]]] = None,
):
    """
    Executes market orders on the test set strictly using predicted probabilities
    available at tick t (NO lookahead). Fills walk the real top-of-book depth
    (recording realistic spread crossing + slippage) and pay taker fees.
    """
    fee_rate = taker_fee_bps / 10_000.0

    cash = initial_capital
    inventory = 0
    avg_entry = 0.0
    realized_pnl = 0.0
    total_fees = 0.0
    total_slippage = 0.0
    turnover_notional = 0.0

    # Frictionless baseline (same trades, zero fee, zero spread/slippage at mid)
    mid_cash = initial_capital
    mid_inventory = 0

    peak_equity = initial_capital
    max_drawdown = 0.0
    max_drawdown_pct = 0.0

    total_trades = 0
    closing_trades = 0
    winning_trades = 0
    losing_trades = 0
    buy_signals = 0
    sell_signals = 0
    hold_signals = 0
    last_trade_idx = -cooldown_ticks - 1

    # Series for frontend playback
    equity_curve: List[float] = []
    gross_equity_curve: List[float] = []
    realized_curve: List[float] = []
    unrealized_curve: List[float] = []
    inventory_curve: List[int] = []
    drawdown_curve: List[float] = []
    actions: List[int] = []          # 1=BUY, -1=SELL, 0=HOLD
    bot_trades: List[dict] = []

    mids = df_test["mid_price"].to_numpy()
    best_bids = df_test["best_bid"].to_numpy()
    best_asks = df_test["best_ask"].to_numpy()
    ticks = df_test["tick"].to_numpy()

    def walk_book(side: str, qty: int, fallback_px: float, levels: Optional[List[List[float]]]) -> float:
        """Compute average execution price by walking actual book levels."""
        if not levels:
            return fallback_px
        rem = qty
        notional = 0.0
        for px, sz in levels:
            take = min(rem, sz)
            notional += take * px
            rem -= take
            if rem <= 0:
                break
        if rem > 0:
            # If book shallower than order size, penalize by 1 tick per shortfall
            last_px = levels[-1][0]
            slip_px = last_px + TICK_SIZE if side == "buy" else max(TICK_SIZE, last_px - TICK_SIZE)
            notional += rem * slip_px
        return notional / qty

    for i in range(len(df_test)):
        p_up = float(probs_up[i])
        mid = float(mids[i])
        action = 0

        can_trade = (i - last_trade_idx) >= cooldown_ticks
        if p_up >= buy_threshold and inventory + order_size <= max_inventory and can_trade:
            action = 1
            buy_signals += 1
        elif p_up <= sell_threshold and inventory - order_size >= -max_inventory and can_trade:
            action = -1
            sell_signals += 1
        else:
            hold_signals += 1

        if action != 0:
            side = "buy" if action == 1 else "sell"
            levels = (asks_test[i] if side == "buy" else bids_test[i]) if (bids_test and asks_test) else None
            fallback = float(best_asks[i] if side == "buy" else best_bids[i])
            exec_px = walk_book(side, order_size, fallback, levels)

            notional = exec_px * order_size
            fee = notional * fee_rate
            slippage = (exec_px - mid) * order_size if side == "buy" else (mid - exec_px) * order_size

            total_fees += fee
            total_slippage += slippage
            turnover_notional += notional
            total_trades += 1
            last_trade_idx = i

            # Frictionless baseline
            if side == "buy":
                mid_cash -= mid * order_size
                mid_inventory += order_size
            else:
                mid_cash += mid * order_size
                mid_inventory -= order_size

            # Realized PnL tracking (average-cost method)
            trade_realized = 0.0
            signed_qty = order_size if side == "buy" else -order_size

            if inventory == 0 or (inventory > 0 and signed_qty > 0) or (inventory < 0 and signed_qty < 0):
                # Opening / adding to position
                new_abs = abs(inventory) + abs(signed_qty)
                avg_entry = (abs(inventory) * avg_entry + abs(signed_qty) * exec_px) / new_abs
                inventory += signed_qty
            else:
                # Reducing / closing / flipping position
                close_qty = min(abs(inventory), abs(signed_qty))
                if inventory > 0:
                    trade_realized = (exec_px - avg_entry) * close_qty
                else:
                    trade_realized = (avg_entry - exec_px) * close_qty
                realized_pnl += trade_realized
                closing_trades += 1
                if trade_realized > 0:
                    winning_trades += 1
                elif trade_realized < 0:
                    losing_trades += 1

                inventory += signed_qty
                if inventory == 0:
                    avg_entry = 0.0
                elif (inventory > 0 and signed_qty > 0) or (inventory < 0 and signed_qty < 0):
                    avg_entry = exec_px

            cash -= signed_qty * exec_px + fee

            bot_trades.append({
                "i": i,
                "t": int(ticks[i]),
                "side": side,
                "px": round(exec_px, 4),
                "mid": round(mid, 4),
                "qty": order_size,
                "fee": round(fee, 4),
                "slip": round(slippage, 4),
                "p_up": round(p_up, 4),
                "rpnl": round(trade_realized, 4),
            })

        # Mark-to-market at mid price
        unrealized_pnl = (mid - avg_entry) * inventory if inventory != 0 else 0.0
        net_equity = cash + inventory * mid
        gross_equity = mid_cash + mid_inventory * mid

        if net_equity > peak_equity:
            peak_equity = net_equity
        dd = peak_equity - net_equity
        dd_pct = (dd / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        if dd > max_drawdown:
            max_drawdown = dd
        if dd_pct > max_drawdown_pct:
            max_drawdown_pct = dd_pct

        equity_curve.append(round(net_equity - initial_capital, 2))
        gross_equity_curve.append(round(gross_equity - initial_capital, 2))
        realized_curve.append(round(realized_pnl, 2))
        unrealized_curve.append(round(unrealized_pnl, 2))
        inventory_curve.append(int(inventory))
        drawdown_curve.append(round(-dd, 2))
        actions.append(action)

    final_mid = float(mids[-1])
    final_unrealized = (final_mid - avg_entry) * inventory if inventory != 0 else 0.0
    net_pnl = (cash + inventory * final_mid) - initial_capital
    gross_mid_pnl = (mid_cash + mid_inventory * final_mid) - initial_capital

    # Check accounting identity:
    # net_pnl == realized_pnl + final_unrealized - total_fees (within float eps)
    win_rate = (winning_trades / closing_trades) if closing_trades > 0 else 0.0
    avg_trade_pnl = (net_pnl / total_trades) if total_trades > 0 else 0.0
    fee_drag_pct = (total_fees / initial_capital) * 100.0

    # Equity curve returns Sharpe-like ratio (per-tick scaled purely for relative comparison)
    eq_arr = np.array(equity_curve, dtype=float) + initial_capital
    eq_rets = np.diff(eq_arr) / eq_arr[:-1]
    sharpe_like = float(np.mean(eq_rets) / np.std(eq_rets) * math.sqrt(len(eq_rets))) if np.std(eq_rets) > 1e-12 else 0.0

    summary = {
        "net_pnl": round(net_pnl, 2),
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": round(final_unrealized, 2),
        "gross_mid_pnl": round(gross_mid_pnl, 2),
        "total_fees": round(total_fees, 2),
        "total_slippage": round(total_slippage, 2),
        "max_drawdown": round(max_drawdown, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 3),
        "win_rate": round(win_rate, 4),
        "total_trades": int(total_trades),
        "closing_trades": int(closing_trades),
        "winning_trades": int(winning_trades),
        "losing_trades": int(losing_trades),
        "final_inventory": int(inventory),
        "avg_trade_pnl": round(avg_trade_pnl, 4),
        "turnover_notional": round(turnover_notional, 2),
        "fee_drag_pct": round(fee_drag_pct, 4),
        "sharpe_like": round(sharpe_like, 3),
        "buy_signals": int(buy_signals),
        "sell_signals": int(sell_signals),
        "hold_signals": int(hold_signals),
    }

    series = {
        "net_pnl": equity_curve,
        "gross_pnl": gross_equity_curve,
        "realized_pnl": realized_curve,
        "unrealized_pnl": unrealized_curve,
        "inventory": inventory_curve,
        "drawdown": drawdown_curve,
        "actions": actions,
        "trades": bot_trades,
    }
    return summary, series


# ---------------------------------------------------------------------------
# Helpers for Model Evaluation & Serialization
# ---------------------------------------------------------------------------
def evaluate_classifier(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "confusion_matrix": cm,
    }


def export_candles(df_test: pd.DataFrame, group_size: int = CANDLE_TICKS) -> List[dict]:
    """Aggregate test-set ticks into clean OHLCV candlesticks."""
    candles = []
    n = len(df_test)
    for start in range(0, n, group_size):
        chunk = df_test.iloc[start: min(n, start + group_size)]
        px = chunk["mid_price"].to_numpy()
        o = float(px[0])
        h = float(np.max(px))
        l = float(np.min(px))
        c = float(px[-1])
        v = int(chunk["tick_volume"].sum())
        fv = float(chunk["fair_price"].mean())
        candles.append({
            "idx": start,
            "end": min(n - 1, start + group_size - 1),
            "t": int(chunk["tick"].iloc[0]),
            "o": round(o, 2),
            "h": round(h, 2),
            "l": round(l, 2),
            "c": round(c, 2),
            "v": v,
            "fv": round(fv, 2),
        })
    return candles


def main() -> None:
    t0 = time.time()
    print(f"[1/4] Simulating {N_TICKS:,} ticks of Limit Order Book history...")
    df, raw_bids, raw_asks, all_trades = simulate_exchange(N_TICKS, SEED)
    print(f"      Simulated {len(df):,} labeled ticks and {len(all_trades):,} trades in {time.time() - t0:.2f}s")
    print(f"      Mid range: ${df['mid_price'].min():.2f} -> ${df['mid_price'].max():.2f} | Avg spread: ${df['spread'].mean():.4f}")
    print(f"      Class balance (UP=1): {df['target'].mean():.4f}")

    # Strict temporal split (NO shuffle) with embargo gap of HORIZON_K ticks
    total = len(df)
    train_end = int(total * TRAIN_FRAC)
    val_start = train_end + EMBARGO_TICKS
    val_end = int(total * (TRAIN_FRAC + VAL_FRAC))
    test_start = val_end + EMBARGO_TICKS

    df_train = df.iloc[:train_end].copy()
    df_val = df.iloc[val_start:val_end].copy()
    df_test = df.iloc[test_start:].copy().reset_index(drop=True)

    bids_test = [raw_bids[int(tk)] for tk in df_test["tick"]]
    asks_test = [raw_asks[int(tk)] for tk in df_test["tick"]]

    X_train = df_train[FEATURE_NAMES].to_numpy(dtype=float)
    y_train = df_train["target"].to_numpy(dtype=int)
    X_val = df_val[FEATURE_NAMES].to_numpy(dtype=float)
    y_val = df_val["target"].to_numpy(dtype=int)
    X_test = df_test[FEATURE_NAMES].to_numpy(dtype=float)
    y_test = df_test["target"].to_numpy(dtype=int)

    # Fit scaler STRICTLY on training data
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    print(f"[2/4] Strict temporal split -> Train: {len(df_train):,} | Embargo: {EMBARGO_TICKS} | Val: {len(df_val):,} | Embargo: {EMBARGO_TICKS} | Test: {len(df_test):,}")

    # Model 1: Logistic Regression (baseline linear model)
    logreg = LogisticRegression(C=0.5, max_iter=500, random_state=SEED)
    logreg.fit(X_train_s, y_train)
    lr_val_probs = logreg.predict_proba(X_val_s)[:, 1]
    lr_test_probs = logreg.predict_proba(X_test_s)[:, 1]

    # Model 2: Small Neural Network (MLPClassifier)
    mlp = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=0.08,
        batch_size=128,
        learning_rate_init=0.002,
        max_iter=150,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=12,
        random_state=SEED,
    )
    mlp.fit(X_train_s, y_train)
    mlp_val_probs = mlp.predict_proba(X_val_s)[:, 1]
    mlp_test_probs = mlp.predict_proba(X_test_s)[:, 1]

    # Evaluate classification metrics strictly out-of-sample
    lr_cls_val = evaluate_classifier(y_val, lr_val_probs)
    lr_cls_test = evaluate_classifier(y_test, lr_test_probs)
    mlp_cls_val = evaluate_classifier(y_val, mlp_val_probs)
    mlp_cls_test = evaluate_classifier(y_test, mlp_test_probs)

    print("[3/4] Running honest trading bots on strictly out-of-sample test set...")
    lr_bot_summary, lr_bot_series = run_trading_bot(
        df_test, lr_test_probs,
        bids_test=bids_test, asks_test=asks_test,
    )
    mlp_bot_summary, mlp_bot_series = run_trading_bot(
        df_test, mlp_test_probs,
        bids_test=bids_test, asks_test=asks_test,
    )

    print("\n--- OUT-OF-SAMPLE RESULTS (TEST SET) ---")
    for label, cls_m, bot_m in [
        ("Logistic Regression", lr_cls_test, lr_bot_summary),
        ("Neural Net (MLP)   ", mlp_cls_test, mlp_bot_summary),
    ]:
        print(
            f"{label} | Acc: {cls_m['accuracy']*100:5.2f}% | AUC: {cls_m['roc_auc']:.4f} | "
            f"Trades: {bot_m['total_trades']:4d} | GrossMid: ${bot_m['gross_mid_pnl']:+8.2f} | "
            f"Slip: ${bot_m['total_slippage']:7.2f} | Fees: ${bot_m['total_fees']:7.2f} | "
            f"Net PnL: ${bot_m['net_pnl']:+8.2f} | MaxDD: ${bot_m['max_drawdown']:7.2f} | "
            f"WinRate: {bot_m['win_rate']*100:5.1f}%"
        )

    # -----------------------------------------------------------------------
    # Build JSON exports
    # -----------------------------------------------------------------------
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public", "data")
    os.makedirs(out_dir, exist_ok=True)

    # Export model weights so browser Live Mode can run genuine live inference!
    weights_payload = {
        "scaler_mean": [round(float(x), 6) for x in scaler.mean_],
        "scaler_scale": [round(float(x), 6) for x in scaler.scale_],
        "logreg": {
            "coef": [round(float(x), 6) for x in logreg.coef_[0]],
            "intercept": round(float(logreg.intercept_[0]), 6),
        },
        "mlp": {
            "layers": [
                {
                    "w": [[round(float(v), 5) for v in row] for row in w],
                    "b": [round(float(v), 5) for v in b],
                }
                for w, b in zip(mlp.coefs_, mlp.intercepts_)
            ],
            "activation": mlp.activation,
        },
    }

    # Feature importances (standardized Logistic Regression |coef|)
    lr_coefs = {
        name: round(float(val), 4)
        for name, val in zip(FEATURE_NAMES, logreg.coef_[0])
    }

    # Sensitivity curve: Net PnL across different probability thresholds (shows edge vs fee drag)
    threshold_sweep = []
    for th in [0.51, 0.53, 0.55, 0.58, 0.60, 0.63]:
        ls, _ = run_trading_bot(
            df_test, lr_test_probs,
            buy_threshold=th, sell_threshold=1.0 - th,
            bids_test=bids_test, asks_test=asks_test,
        )
        ms, _ = run_trading_bot(
            df_test, mlp_test_probs,
            buy_threshold=th, sell_threshold=1.0 - th,
            bids_test=bids_test, asks_test=asks_test,
        )
        threshold_sweep.append({
            "threshold": th,
            "lr_net_pnl": ls["net_pnl"],
            "lr_gross_pnl": ls["gross_mid_pnl"],
            "lr_trades": ls["total_trades"],
            "mlp_net_pnl": ms["net_pnl"],
            "mlp_gross_pnl": ms["gross_mid_pnl"],
            "mlp_trades": ms["total_trades"],
        })

    metrics_payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "ticker": "SYN-X",
            "tick_size": TICK_SIZE,
            "total_ticks": int(total),
            "train_ticks": int(len(df_train)),
            "val_ticks": int(len(df_val)),
            "test_ticks": int(len(df_test)),
            "embargo_ticks": EMBARGO_TICKS,
            "horizon_k": HORIZON_K,
            "flow_window": FLOW_WINDOW,
            "vol_window": VOL_WINDOW,
            "candle_ticks": CANDLE_TICKS,
            "feature_names": FEATURE_NAMES,
            "initial_capital": INITIAL_CAPITAL,
            "order_size": ORDER_SIZE,
            "max_inventory": MAX_INVENTORY,
            "taker_fee_bps": TAKER_FEE_BPS,
            "cooldown_ticks": COOLDOWN_TICKS,
            "buy_threshold": DEFAULT_BUY_THRESHOLD,
            "sell_threshold": DEFAULT_SELL_THRESHOLD,
            "class_balance_up": round(float(df["target"].mean()), 4),
            "test_class_balance_up": round(float(y_test.mean()), 4),
            "avg_spread": round(float(df_test["spread"].mean()), 4),
            "avg_spread_bps": round(float((df_test["spread"] / df_test["mid_price"]).mean() * 10_000.0), 2),
        },
        "models": {
            "logreg": {
                "name": "Logistic Regression",
                "short_name": "LogReg",
                "val_classification": lr_cls_val,
                "test_classification": lr_cls_test,
                "trading": lr_bot_summary,
                "coefficients": lr_coefs,
            },
            "mlp": {
                "name": "Neural Net (MLP)",
                "short_name": "Neural Net",
                "architecture": "6 -> 32 -> 16 -> 1 (ReLU)",
                "val_classification": mlp_cls_val,
                "test_classification": mlp_cls_test,
                "trading": mlp_bot_summary,
                "n_iter": int(mlp.n_iter_),
            },
        },
        "threshold_sweep": threshold_sweep,
        "live_weights": weights_payload,
    }

    # Build compact test-set playback JSON
    # Depth snapshots: store every 3 ticks (1,500 frames) to keep JSON crisp and fast
    depth_stride = 3
    depth_snapshots = {}
    for i in range(0, len(df_test), depth_stride):
        depth_snapshots[str(i)] = {
            "b": bids_test[i][:BOOK_DEPTH_LEVELS],
            "a": asks_test[i][:BOOK_DEPTH_LEVELS],
        }
    # Ensure final index exists
    last_i = len(df_test) - 1
    if str(last_i) not in depth_snapshots:
        depth_snapshots[str(last_i)] = {
            "b": bids_test[last_i][:BOOK_DEPTH_LEVELS],
            "a": asks_test[last_i][:BOOK_DEPTH_LEVELS],
        }

    # Test-set market trades (mapped to local index i = tick - test_start_tick)
    test_min_tick = int(df_test["tick"].iloc[0])
    test_max_tick = int(df_test["tick"].iloc[-1])
    # Map tick -> test index
    tick_to_idx = {int(tk): idx for idx, tk in enumerate(df_test["tick"])}
    market_trades = []
    for tr in all_trades:
        if test_min_tick <= tr["t"] <= test_max_tick:
            idx = tick_to_idx.get(tr["t"])
            if idx is not None:
                # Compact tuple: [test_idx, price, qty, side(+1/-1), owner]
                market_trades.append([idx, tr["p"], tr["q"], tr["s"], tr["o"][0]])

    # Compute simple moving average (SMA 30) on mid price for chart overlay
    mid_series = df_test["mid_price"]
    sma_30 = mid_series.rolling(30, min_periods=1).mean().round(2).tolist()

    simulation_payload = {
        "ticker": "SYN-X",
        "length": int(len(df_test)),
        "depth_stride": depth_stride,
        "candle_ticks": CANDLE_TICKS,
        "ticks": df_test["tick"].astype(int).tolist(),
        "mid": df_test["mid_price"].round(2).tolist(),
        "fair": df_test["fair_price"].round(2).tolist(),
        "sma30": sma_30,
        "best_bid": df_test["best_bid"].round(2).tolist(),
        "best_ask": df_test["best_ask"].round(2).tolist(),
        "spread": df_test["spread"].round(2).tolist(),
        "bid_vol5": df_test["bid_volume_top5"].astype(int).tolist(),
        "ask_vol5": df_test["ask_volume_top5"].astype(int).tolist(),
        "obi": df_test["order_book_imbalance"].round(4).tolist(),
        "flow": df_test["recent_trade_flow"].round(4).tolist(),
        "vol": df_test["recent_volatility"].round(2).tolist(),
        "regime": df_test["regime"].tolist(),
        "actual_up": y_test.astype(int).tolist(),
        "candles": export_candles(df_test, CANDLE_TICKS),
        "depth": depth_snapshots,
        "market_trades": market_trades,
        "bots": {
            "logreg": {
                "probs": [round(float(p), 4) for p in lr_test_probs],
                **lr_bot_series,
            },
            "mlp": {
                "probs": [round(float(p), 4) for p in mlp_test_probs],
                **mlp_bot_series,
            },
        },
    }

    metrics_path = os.path.join(out_dir, "metrics.json")
    sim_path = os.path.join(out_dir, "simulation.json")

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, separators=(",", ":"))
    with open(sim_path, "w", encoding="utf-8") as f:
        json.dump(simulation_payload, f, separators=(",", ":"))

    m_kb = os.path.getsize(metrics_path) / 1024.0
    s_mb = os.path.getsize(sim_path) / (1024.0 * 1024.0)
    print(f"\n[4/4] Exported:")
    print(f"      - {metrics_path} ({m_kb:.1f} KB)")
    print(f"      - {sim_path} ({s_mb:.2f} MB)")
    print(f"      Done in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
