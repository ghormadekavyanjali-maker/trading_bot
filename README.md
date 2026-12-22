# SYN-X · Limit Order Book & AI Trading Bot Terminal

A self-contained, zero-build-step **Stock Exchange Limit Order Book + Honest ML Trading Bot** web application styled as a dark pro trading terminal (inspired by Bloomberg Terminal, TradingView, and Coinbase Advanced).

---

## Architecture

| File | Purpose |
| --- | --- |
| `engine.py` | Python simulation engine: FIFO price-time priority limit order book, market participants, tick-by-tick feature extraction, strictly temporal ML training (`LogisticRegression` vs. `MLPClassifier`), honest backtester with spread crossing & taker fees, and JSON exporter. |
| `public/data/metrics.json` | Exported out-of-sample classification metrics, trading PnL/drawdown/win-rate stats, threshold sensitivity sweep, and trained model weights for live in-browser inference. |
| `public/data/simulation.json` | Compact test-set playback sequence (4,488 ticks, 15-tick OHLC candles, top-10 depth snapshots, executed market trades, bot equity curves, inventory, and predicted probabilities). |
| `index.html` | Clean static terminal layout (zero build step, Vercel-ready). |
| `styles.css` | Dark pro trading terminal theme (`#0b0e14` canvas, `#161b26` panels, `#00d084` bid/profit, `#ff4d6d` ask/loss, `#4cc9f0` AI accent, `tabular-nums` monospace numerals). |
| `app.js` | HiDPI HTML5 Canvas charts, out-of-sample replay engine, full in-browser FIFO Limit Order Book for **Live Mode** & manual order injection, and genuine JavaScript forward-pass inference for both ML models. |

---

## Limit Order Book Matching Engine

Implemented identically in both `engine.py` (Python) and `LiveOrderBook` in `app.js` (JavaScript):

- **Integer tick pricing** (`TICK_SIZE = $0.01`) to avoid floating-point drift during price matching.
- **Price-Time Priority (FIFO):**
  - Bids ordered highest price → lowest price; FIFO queue within each price level.
  - Asks ordered lowest price → highest price; FIFO queue within each price level.
- **Continuous matching:** Executes automatically whenever `best_bid >= best_ask`, supporting **partial fills**, **limit orders** (match immediately or rest on book), and **market orders** (walk depth across multiple levels).
- **Simulated Market Participants:**
  - Regime-switching geometric random walk fair value (`Neutral`, `Bull Drift`, `Bear Drift`, `High Vol`) with short-horizon AR(1) order-flow pressure.
  - Inventory-aware **Market Maker** quoting a 5-level ladder on each side around a skewed reservation price.
  - Random liquidity traders & mildly informed market-order flow.

---

## Tick-by-Tick Microstructure Features & Label

Every tick records:
- `spread` — `best_ask - best_bid` ($)
- `mid_price` — `(best_bid + best_ask) / 2` *(recorded for labeling/charts; excluded as a raw non-stationary feature from ML inputs)*
- `bid_volume_top5` — resting share volume across top 5 bid levels
- `ask_volume_top5` — resting share volume across top 5 ask levels
- `order_book_imbalance` — `(bid_vol_5 - ask_vol_5) / (bid_vol_5 + ask_vol_5)`
- `recent_trade_flow` — signed aggressor volume imbalance over the last `20` ticks
- `recent_volatility` — rolling standard deviation of mid-price returns over the last `20` ticks (in bps)

**Target Label (`k = 10` ticks):**
- `1` if `mid_price[t + 10] > mid_price[t]` (UP)
- `0` otherwise (DOWN / FLAT)

---

## Strict Temporal Split (Zero Data Leakage)

Out of **18,000** simulated ticks (**17,990** labeled rows, **22,549** market trades):

- **Train:** first 60% (`10,794` ticks) — `StandardScaler` is fitted **exclusively** on this split.
- **Embargo:** `10` ticks dropped to prevent overlapping `k = 10` label horizons.
- **Validation:** next 15% (`2,688` ticks).
- **Embargo:** `10` ticks.
- **Test (Strictly Out-of-Sample):** final 25% (`4,488` ticks).

No random shuffling is used anywhere in the pipeline.

---

## Honest Out-of-Sample Results (Why Accuracy ≠ Profit)

Both bots trade strictly out-of-sample on the final `4,488` ticks (`10` sh/order, `±60` sh max inventory, `4`-tick cooldown, buy threshold `p >= 0.55`, sell threshold `p <= 0.45`), **walking real top-of-book depth** and paying a **3 bps (0.03%) taker fee** per trade:

| Model | Test Acc | ROC AUC | Trades | Gross Mid Edge | Slippage | Taker Fees | **Net PnL** | Max DD | Win Rate |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 52.70% | 0.5669 | 517 | +$41.30 | $60.70 | $162.76 | **-$182.16** | $487.23 | 40.6% |
| **Neural Net (MLP)** | 53.99% | 0.5725 | 706 | +$337.50 | $78.77 | $222.20 | **+$36.53** | $336.40 | 50.3% |

**Key takeaway:** Even with genuine directional edge (`>52%` accuracy and `>0.56` ROC AUC), crossing the bid-ask spread and paying 3 bps taker fees destroys almost all—or more than all—of the gross mid-price profit:
- Logistic Regression predicts direction correctly **52.70%** of the time and generates **+$41.30** at mid-price, yet loses **-$182.16** after **$223.46** of friction.
- The MLP Neural Net earns **+$337.50** at mid-price, loses **89%** of that edge to **$300.97** in spread slippage + taker fees, and still endures a **$336.40** max drawdown.
- Check the **Accuracy vs. PnL** tab in the UI to inspect the full cost waterfall and confidence-threshold sweep (`0.51` to `0.63`).

---

## Interactive Terminal Features

- **Top Bar:** Ticker (`SYN-X`), live mid-price flash, spread (`$` & `bps`), tick counter, regime badge, `Play` / `Pause` / `Step` / `Reset`, speed (`1x`, `5x`, `20x`), and Bot Model Toggle (`Off` / `LogReg` / `Neural Net`).
- **Order Book Ladder (Left):** Top 10 asks & bids with cumulative horizontal depth bars, live spread & OBI imbalance meter, and **click-to-fill** any price row into the order ticket.
- **Candlestick Chart (Center Top):** HiDPI Canvas OHLCV chart with volume histogram, dashed cyan Fair Value line, SMA overlay, AI Bot buy/sell triangle markers, user fill diamond markers, timeline scrubber, and interactive hover crosshair.
- **Analytics Tabs (Center Bottom):**
  - **Market Depth:** Cumulative emerald bid area vs. coral ask area with price crosshair.
  - **Equity & Inventory:** Net PnL (after fees) vs. dashed Gross Mid-Price Edge, plus inventory histogram.
  - **Accuracy vs. PnL:** Waterfall friction breakdown + threshold sweep chart.
- **Right Panel:** Live AI probability gauge & feature readouts, honest OOS model comparison table, Bot Portfolio KPIs (Realized, Unrealized, Net PnL, Inventory, Win Rate, Max DD, Fees/Slippage), **Manual Order Ticket** (auto-forks into Live FIFO matching engine when submitted!), and scrolling **Recent Trades Tape**.
- **Keyboard shortcuts:** `Space` (Play/Pause), `→` (Step forward), `←` (Step back in Replay).

---

## Run Locally

```bash
# 1. Install dependencies (if not already installed)
pip install numpy pandas scikit-learn

# 2. Run simulation, train models strictly OOS, and export public/data/*.json
python engine.py

# 3. Serve locally
python -m http.server 8081 --directory .
```

Open **http://localhost:8081** in your browser.

---

## Deploying to Vercel

Because the frontend has no build step and reads pre-computed JSON from `./public/data/`:
1. Push this directory to GitHub.
2. Import the repository into Vercel with Framework Preset **Other**, Build Command *(empty)*, Output Directory `.`.
3. Every deployment serves `index.html` and the pre-computed simulation data instantly with zero server-side Python runtime required.
