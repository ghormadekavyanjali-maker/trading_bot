/* ==========================================================================
   SYN-X Limit Order Book & AI Trading Bot Terminal
   - Pre-computed out-of-sample playback (from engine.py -> public/data/*.json)
   - Full in-browser Price-Time Priority (FIFO) Limit Order Book + Live Sim
   - Real forward-pass JS inference for Logistic Regression & MLP Neural Net
   - HiDPI HTML5 Canvas charts: Candlesticks, Depth, Equity/Inventory, Edge
   ========================================================================== */

(() => {
  "use strict";

  const INITIAL_VISIBLE_TICK = 520; // Show rich candles, markers & equity curve immediately on load
  const BOOK_LEVELS = 10;
  const MAX_TAPE_ROWS = 48;
  const MAX_CANDLES_VIEW = 68;
  const LIVE_CANDLE_TICKS = 15;
  const LIVE_FLOW_WINDOW = 20;
  const LIVE_VOL_WINDOW = 20;

  // ------------------------------------------------------------------------
  // Global Application State
  // ------------------------------------------------------------------------
  const state = {
    mode: "replay",            // "replay" | "live"
    playing: false,
    speed: 5,                  // 1 | 5 | 20 ticks per playback step
    botModel: "logreg",        // "off" | "logreg" | "mlp"
    activeTab: "depth",        // "depth" | "equity" | "edge"
    orderSide: "buy",          // "buy" | "sell"
    orderType: "limit",        // "limit" | "market"

    metrics: null,
    sim: null,
    cursor: 0,
    prevMid: null,
    rafId: null,
    lastFrameTs: 0,
    tickAccum: 0,

    // Hover states for canvas crosshairs
    hover: {
      candle: null,
      depth: null,
      equity: null,
    },

    // Live simulation context (initialized lazily when entering Live mode or submitting manual order)
    live: null,

    // Track user manual trades & position across both replay fork and live mode
    userInventory: 0,
    userTrades: [],
    lastSelectedPrice: null,
  };

  // Cached DOM references
  const dom = {};

  function cacheDom() {
    const ids = [
      "modeBadge", "modeBadgeText", "topMidPrice", "topMidDelta",
      "topSpread", "topSpreadBps", "topTick", "topTickTotal", "topRegime",
      "btnPlayPause", "iconPlay", "iconPause", "playPauseLabel",
      "btnStep", "btnReset", "btnLiveToggle",
      "obAsks", "obBids", "obSpreadMid", "obSpreadVal", "obImbBid", "obImbAsk",
      "obBidPct", "obAskPct", "obImbRatio", "obBookStats", "bookDepthTag",
      "candleCanvas", "candleWrap", "candleTooltip", "candleOhlc", "candleTfTag",
      "replayScrubber", "scrubberPct",
      "depthCanvas", "depthTooltip", "equityCanvas", "equityTooltip", "edgeCanvas",
      "bottomChartMeta",
      "signalBadge", "probUpText", "probDownText", "probFillUp",
      "probThLow", "probThHigh",
      "featSpread", "featObi", "featFlow", "featVol",
      "modelCompareBody", "honestNote",
      "botTradeCount", "portNetPnl", "portRealized", "portUnrealized",
      "portInventory", "portWinRate", "portMaxDD", "portGrossMid", "portFees", "portSlip",
      "orderForm", "orderPrice", "orderQty", "estNotional", "estFee", "btnSubmitOrder",
      "userPosTag", "tradesTape", "toastStack", "loadingOverlay",
    ];
    for (const id of ids) dom[id] = document.getElementById(id);
  }

  // ------------------------------------------------------------------------
  // Formatting helpers
  // ------------------------------------------------------------------------
  const fmtPx = (v) => (Number.isFinite(v) ? v.toFixed(2) : "--.--");
  const fmtMoney = (v, signed = false) => {
    if (!Number.isFinite(v)) return "$0.00";
    const abs = Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    if (v < 0) return `-$${abs}`;
    return signed && v > 0 ? `+$${abs}` : `$${abs}`;
  };
  const fmtPct = (v, signed = false) => {
    if (!Number.isFinite(v)) return "0.0%";
    const s = (v * 100).toFixed(1) + "%";
    return signed && v > 0 ? `+${s}` : s;
  };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  function showToast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    dom.toastStack.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 240ms ease";
      setTimeout(() => el.remove(), 260);
    }, 3200);
  }

  // ------------------------------------------------------------------------
  // Real In-Browser ML Inference (LogReg + MLP Neural Net)
  // Uses exact weights exported by engine.py in metrics.json
  // ------------------------------------------------------------------------
  function sigmoid(x) {
    if (x >= 0) {
      const z = Math.exp(-x);
      return 1 / (1 + z);
    }
    const z = Math.exp(x);
    return z / (1 + z);
  }

  function predictProbaUp(modelKey, rawFeatures) {
    const weights = state.metrics?.live_weights;
    if (!weights || modelKey === "off") return 0.5;

    // StandardScaler transform (fitted strictly on Python train split)
    const mean = weights.scaler_mean;
    const scale = weights.scaler_scale;
    let x = rawFeatures.map((v, i) => (v - mean[i]) / (scale[i] || 1));

    if (modelKey === "logreg") {
      const { coef, intercept } = weights.logreg;
      let z = intercept;
      for (let i = 0; i < x.length; i++) z += x[i] * coef[i];
      return sigmoid(z);
    }

    // MLP forward pass: (6 -> 32 -> 16 -> 1) with ReLU hidden + sigmoid output
    const layers = weights.mlp.layers;
    for (let l = 0; l < layers.length; l++) {
      const { w, b } = layers[l];
      const outDim = b.length;
      const next = new Array(outDim);
      const isLast = l === layers.length - 1;
      for (let j = 0; j < outDim; j++) {
        let sum = b[j];
        for (let i = 0; i < x.length; i++) sum += x[i] * w[i][j];
        next[j] = isLast ? sigmoid(sum) : Math.max(0, sum);
      }
      x = next;
    }
    return x[0];
  }

  // ------------------------------------------------------------------------
  // In-Browser Price-Time Priority (FIFO) Limit Order Book Engine
  // ------------------------------------------------------------------------
  class LiveOrderBook {
    constructor(tickSize = 0.01) {
      this.tickSize = tickSize;
      this.bids = new Map(); // priceTick -> Order[] (FIFO queue)
      this.asks = new Map();
      this.orderIndex = new Map();
      this.mmOrderIds = [];
      this.nextOrderId = 1;
      this.nextTradeId = 1;
    }

    bestBidTick() {
      if (this.bids.size === 0) return null;
      let best = -Infinity;
      for (const k of this.bids.keys()) if (k > best) best = k;
      return best;
    }

    bestAskTick() {
      if (this.asks.size === 0) return null;
      let best = Infinity;
      for (const k of this.asks.keys()) if (k < best) best = k;
      return best;
    }

    cancelOrder(orderId) {
      const ord = this.orderIndex.get(orderId);
      if (!ord || ord.remaining <= 0) return false;
      this.orderIndex.delete(orderId);
      const map = ord.side === "buy" ? this.bids : this.asks;
      const q = map.get(ord.priceTick);
      if (q) {
        const idx = q.indexOf(ord);
        if (idx >= 0) q.splice(idx, 1);
        if (q.length === 0) map.delete(ord.priceTick);
      }
      ord.remaining = 0;
      return true;
    }

    cancelMmOrders() {
      for (const id of this.mmOrderIds) this.cancelOrder(id);
      this.mmOrderIds.length = 0;
    }

    pruneStale(currentTick, maxAge, fairTick, maxDist = 40) {
      const kill = [];
      for (const [id, ord] of this.orderIndex.entries()) {
        if (ord.owner === "mm" || ord.owner === "user") continue;
        if (currentTick - ord.ts > maxAge || Math.abs(ord.priceTick - fairTick) > maxDist) {
          kill.push(id);
        }
      }
      for (const id of kill) this.cancelOrder(id);
    }

    _match(incoming) {
      const trades = [];
      if (incoming.side === "buy") {
        while (incoming.remaining > 0 && this.asks.size > 0) {
          const ba = this.bestAskTick();
          if (incoming.priceTick !== null && ba > incoming.priceTick) break;
          const q = this.asks.get(ba);
          while (incoming.remaining > 0 && q.length > 0) {
            const resting = q[0];
            const fill = Math.min(incoming.remaining, resting.remaining);
            incoming.remaining -= fill;
            resting.remaining -= fill;
            trades.push({
              id: this.nextTradeId++,
              t: incoming.ts,
              p: +(ba * this.tickSize).toFixed(2),
              q: fill,
              s: 1,
              maker: resting.owner,
              taker: incoming.owner,
            });
            if (resting.remaining === 0) {
              q.shift();
              this.orderIndex.delete(resting.id);
            }
          }
          if (q.length === 0) this.asks.delete(ba);
        }
      } else {
        while (incoming.remaining > 0 && this.bids.size > 0) {
          const bb = this.bestBidTick();
          if (incoming.priceTick !== null && bb < incoming.priceTick) break;
          const q = this.bids.get(bb);
          while (incoming.remaining > 0 && q.length > 0) {
            const resting = q[0];
            const fill = Math.min(incoming.remaining, resting.remaining);
            incoming.remaining -= fill;
            resting.remaining -= fill;
            trades.push({
              id: this.nextTradeId++,
              t: incoming.ts,
              p: +(bb * this.tickSize).toFixed(2),
              q: fill,
              s: -1,
              maker: resting.owner,
              taker: incoming.owner,
            });
            if (resting.remaining === 0) {
              q.shift();
              this.orderIndex.delete(resting.id);
            }
          }
          if (q.length === 0) this.bids.delete(bb);
        }
      }
      return trades;
    }

    addLimit(side, priceTick, qty, owner, ts) {
      const ord = {
        id: this.nextOrderId++,
        side,
        priceTick: Math.max(1, Math.round(priceTick)),
        qty: Math.max(1, Math.round(qty)),
        remaining: Math.max(1, Math.round(qty)),
        ts,
        owner,
      };
      const trades = this._match(ord);
      if (ord.remaining > 0) {
        const map = side === "buy" ? this.bids : this.asks;
        if (!map.has(ord.priceTick)) map.set(ord.priceTick, []);
        map.get(ord.priceTick).push(ord);
        this.orderIndex.set(ord.id, ord);
        if (owner === "mm") this.mmOrderIds.push(ord.id);
      }
      return { order: ord, trades };
    }

    addMarket(side, qty, owner, ts) {
      const ord = {
        id: this.nextOrderId++,
        side,
        priceTick: null,
        qty: Math.max(1, Math.round(qty)),
        remaining: Math.max(1, Math.round(qty)),
        ts,
        owner,
      };
      const trades = this._match(ord);
      return { order: ord, trades };
    }

    topLevels(n = BOOK_LEVELS) {
      const bidKeys = Array.from(this.bids.keys()).sort((a, b) => b - a).slice(0, n);
      const askKeys = Array.from(this.asks.keys()).sort((a, b) => a - b).slice(0, n);
      const b = bidKeys.map((k) => [+(k * this.tickSize).toFixed(2), this.bids.get(k).reduce((s, o) => s + o.remaining, 0)]);
      const a = askKeys.map((k) => [+(k * this.tickSize).toFixed(2), this.asks.get(k).reduce((s, o) => s + o.remaining, 0)]);
      return { b, a };
    }

    topNVolume(side, n = 5) {
      const map = side === "buy" ? this.bids : this.asks;
      const keys = Array.from(map.keys()).sort((a, b) => (side === "buy" ? b - a : a - b)).slice(0, n);
      let sum = 0;
      for (const k of keys) for (const o of map.get(k)) sum += o.remaining;
      return sum;
    }
  }

  function gaussianRand() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function createLiveFromReplay() {
    const idx = state.cursor;
    const sim = state.sim;
    const cfg = state.metrics.config;
    const book = new LiveOrderBook(cfg.tick_size);

    // Seed exact depth snapshot at current replay cursor
    const snap = getDepthSnapshotAt(idx);
    const startTick = sim.ticks[idx];
    for (const [px, sz] of snap.b) {
      book.addLimit("buy", Math.round(px / cfg.tick_size), sz, "liquidity", startTick - 1);
    }
    for (const [px, sz] of snap.a) {
      book.addLimit("sell", Math.round(px / cfg.tick_size), sz, "liquidity", startTick - 1);
    }

    // Carry forward recent candles & bot equity state
    const recentCandles = sim.candles
      .filter((c) => c.idx <= idx)
      .slice(-55)
      .map((c) => ({ ...c }));

    const activeBotKey = state.botModel === "off" ? "logreg" : state.botModel;
    const botSrc = sim.bots[activeBotKey];
    const startNet = botSrc.net_pnl[idx] || 0;
    const startGross = botSrc.gross_pnl[idx] || 0;
    const startInv = botSrc.inventory[idx] || 0;
    const startRealized = botSrc.realized_pnl[idx] || 0;
    const startMid = sim.mid[idx];

    const histLen = Math.min(220, idx + 1);
    const sliceStart = idx - histLen + 1;

    const tradesRecent = [];
    for (let j = sim.market_trades.length - 1; j >= 0 && tradesRecent.length < MAX_TAPE_ROWS; j--) {
      const tr = sim.market_trades[j];
      if (tr[0] <= idx) {
        const ownerChar = tr[4];
        tradesRecent.push({
          t: sim.ticks[tr[0]],
          p: tr[1],
          q: tr[2],
          s: tr[3],
          src: ownerChar === "i" ? "inf" : "mkt",
        });
      }
    }

    const botTradesCarried = botSrc.trades
      .filter((tr) => tr.i <= idx)
      .map((tr) => ({ ...tr, candleIdx: Math.floor(tr.i / sim.candle_ticks) }));

    return {
      book,
      tick: startTick,
      stepCount: 0,
      fairPrice: sim.fair[idx],
      pressure: 0,
      regime: 0,
      mmInventory: 0,
      flowWindow: [],
      midHistory: sim.mid.slice(Math.max(0, idx - LIVE_VOL_WINDOW), idx + 1),
      candles: recentCandles,
      currentCandleTickCount: 0,
      mids: sim.mid.slice(sliceStart, idx + 1),
      fairs: sim.fair.slice(sliceStart, idx + 1),
      sma30: sim.sma30.slice(sliceStart, idx + 1),
      trades: tradesRecent,
      bot: {
        cash: cfg.initial_capital + startNet - startInv * startMid,
        inventory: startInv,
        avgEntry: startInv !== 0 ? startMid - (botSrc.unrealized_pnl[idx] || 0) / startInv : 0,
        realized: startRealized,
        unrealized: botSrc.unrealized_pnl[idx] || 0,
        fees: 0,
        slippage: 0,
        midCash: cfg.initial_capital + startGross - startInv * startMid,
        midInv: startInv,
        peakEq: cfg.initial_capital + Math.max(0, startNet),
        maxDD: 0,
        totalTrades: botTradesCarried.length,
        closingTrades: 0,
        winningTrades: 0,
        lastTradeStep: -10,
        netSeries: botSrc.net_pnl.slice(sliceStart, idx + 1),
        grossSeries: botSrc.gross_pnl.slice(sliceStart, idx + 1),
        invSeries: botSrc.inventory.slice(sliceStart, idx + 1),
        markers: [], // { tick, side, px }
        lastProb: botSrc.probs[idx] || 0.5,
        lastAction: 0,
      },
      features: {
        spread: sim.spread[idx],
        bidVol5: sim.bid_vol5[idx],
        askVol5: sim.ask_vol5[idx],
        obi: sim.obi[idx],
        flow: sim.flow[idx],
        vol: sim.vol[idx],
      },
      regimeName: sim.regime[idx],
      userMarkers: [],
      tickSize: cfg.tick_size,
      feeRate: cfg.taker_fee_bps / 10000,
    };
  }

  function enterLiveMode(silent = false) {
    if (state.mode === "live") return;
    state.live = createLiveFromReplay();
    state.mode = "live";
    dom.modeBadge.classList.add("live");
    dom.modeBadgeText.textContent = "LIVE BOOK";
    dom.btnLiveToggle.classList.add("active");
    dom.btnLiveToggle.textContent = "Exit Live";
    dom.replayScrubber.disabled = true;
    dom.scrubberPct.textContent = "LIVE";
    if (!silent) {
      showToast("Switched to Live In-Browser Order Book (FIFO matching + live AI inference)", "info");
    }
    renderAll();
  }

  function exitLiveMode() {
    if (state.mode !== "live") return;
    state.mode = "replay";
    state.live = null;
    dom.modeBadge.classList.remove("live");
    dom.modeBadgeText.textContent = "REPLAY · OOS";
    dom.btnLiveToggle.classList.remove("active");
    dom.btnLiveToggle.textContent = "Go Live";
    dom.replayScrubber.disabled = false;
    showToast("Returned to pre-computed out-of-sample replay", "info");
    renderAll();
  }

  function stepLiveOneTick() {
    const lv = state.live;
    if (!lv) return;
    const cfg = state.metrics.config;
    const book = lv.book;
    lv.tick += 1;
    lv.stepCount += 1;
    const t = lv.tick;

    // 1. Regime + Fair Value random walk
    const regimes = [
      { name: "Neutral", drift: 0.0, vol: 0.00038 },
      { name: "Bull Drift", drift: 0.00028, vol: 0.00046 },
      { name: "Bear Drift", drift: -0.00028, vol: 0.00046 },
      { name: "High Vol", drift: 0.0, vol: 0.00078 },
    ];
    if (Math.random() < 0.015) {
      lv.regime = Math.floor(Math.random() * 4);
    }
    const rp = regimes[lv.regime];
    lv.regimeName = rp.name;

    lv.pressure = clamp(0.86 * lv.pressure + gaussianRand() * 0.4, -2.5, 2.5);
    const fvRet = rp.drift + 0.00018 * lv.pressure + gaussianRand() * rp.vol;
    lv.fairPrice = Math.max(20, lv.fairPrice * Math.exp(fvRet));
    const fairTick = Math.round(lv.fairPrice / lv.tickSize);

    // 2. Market Maker quotes
    book.cancelMmOrders();
    const invSkew = clamp(Math.round(-lv.mmInventory / 180), -3, 3);
    const halfSpread = rp.vol < 0.0006 ? 1 : 2;
    let mmBid = fairTick - halfSpread + invSkew;
    let mmAsk = fairTick + halfSpread + invSkew;
    if (mmBid >= mmAsk) mmAsk = mmBid + 1;
    const bidTilt = clamp(1 + 0.19 * lv.pressure, 0.55, 1.65);
    const askTilt = clamp(1 - 0.19 * lv.pressure, 0.55, 1.65);

    const tickTrades = [];
    for (let lvl = 0; lvl < 5; lvl++) {
      const bq = Math.max(5, Math.round((24 + Math.random() * 28) * bidTilt * (1 + 0.18 * lvl)));
      const aq = Math.max(5, Math.round((24 + Math.random() * 28) * askTilt * (1 + 0.18 * lvl)));
      tickTrades.push(...book.addLimit("buy", mmBid - lvl, bq, "mm", t).trades);
      tickTrades.push(...book.addLimit("sell", mmAsk + lvl, aq, "mm", t).trades);
    }

    // 3. Random liquidity traders
    const nLimits = 2 + Math.floor(Math.random() * 3);
    const buyProbLim = clamp(0.5 + 0.13 * lv.pressure, 0.22, 0.78);
    for (let k = 0; k < nLimits; k++) {
      const side = Math.random() < buyProbLim ? "buy" : "sell";
      const offset = 1 + Math.floor(Math.random() * 9);
      const pxTick = side === "buy" ? fairTick - offset : fairTick + offset;
      const qty = 8 + Math.floor(Math.random() * 24);
      tickTrades.push(...book.addLimit(side, pxTick, qty, "liquidity", t).trades);
    }

    // 4. Market orders
    const nMkt = Math.random() < 0.28 ? 0 : Math.random() < 0.78 ? 1 : 2;
    const buyProbMkt = clamp(0.5 + 0.15 * lv.pressure, 0.18, 0.82);
    for (let k = 0; k < nMkt; k++) {
      const side = Math.random() < buyProbMkt ? "buy" : "sell";
      const qty = 6 + Math.floor(Math.random() * 20);
      const owner = Math.abs(lv.pressure) > 0.7 && Math.random() < 0.5 ? "informed" : "liquidity";
      tickTrades.push(...book.addMarket(side, qty, owner, t).trades);
    }

    for (const tr of tickTrades) {
      if (tr.maker === "mm") lv.mmInventory += tr.s === -1 ? tr.q : -tr.q;
    }

    if (lv.stepCount % 20 === 0) book.pruneStale(t, 180, fairTick, 40);
    if (book.bestBidTick() === null) book.addLimit("buy", fairTick - 2, 40, "mm", t);
    if (book.bestAskTick() === null) book.addLimit("sell", fairTick + 2, 40, "mm", t);

    // 5. Compute live features
    const bestBid = +(book.bestBidTick() * lv.tickSize).toFixed(2);
    const bestAsk = +(book.bestAskTick() * lv.tickSize).toFixed(2);
    const spread = +(bestAsk - bestBid).toFixed(2);
    const mid = +((bestBid + bestAsk) * 0.5).toFixed(2);
    const bidVol5 = book.topNVolume("buy", 5);
    const askVol5 = book.topNVolume("sell", 5);
    const obi = bidVol5 + askVol5 > 0 ? (bidVol5 - askVol5) / (bidVol5 + askVol5) : 0;

    const bw = tickTrades.reduce((s, tr) => s + (tr.s === 1 ? tr.q : 0), 0);
    const sw = tickTrades.reduce((s, tr) => s + (tr.s === -1 ? tr.q : 0), 0);
    lv.flowWindow.push([bw, sw]);
    if (lv.flowWindow.length > LIVE_FLOW_WINDOW) lv.flowWindow.shift();
    const totB = lv.flowWindow.reduce((s, x) => s + x[0], 0);
    const totS = lv.flowWindow.reduce((s, x) => s + x[1], 0);
    const flow = totB + totS > 0 ? (totB - totS) / (totB + totS) : 0;

    lv.midHistory.push(mid);
    if (lv.midHistory.length > LIVE_VOL_WINDOW + 1) lv.midHistory.shift();
    let vol = 0;
    if (lv.midHistory.length >= 3) {
      const rets = [];
      for (let i = 1; i < lv.midHistory.length; i++) {
        rets.push((lv.midHistory[i] - lv.midHistory[i - 1]) / lv.midHistory[i - 1]);
      }
      const m = rets.reduce((a, b) => a + b, 0) / rets.length;
      const v = rets.reduce((a, b) => a + (b - m) * (b - m), 0) / rets.length;
      vol = Math.sqrt(v) * 10000;
    }

    lv.features = { spread, bidVol5, askVol5, obi, flow, vol };

    // 6. Live AI Model Inference & Honest Execution against the real JS Order Book!
    const rawVec = [spread, bidVol5, askVol5, obi, flow, vol];
    const pUp = predictProbaUp(state.botModel, rawVec);
    lv.bot.lastProb = pUp;
    lv.bot.lastAction = 0;

    if (state.botModel !== "off" && lv.stepCount - lv.bot.lastTradeStep >= cfg.cooldown_ticks) {
      const os = cfg.order_size;
      const maxInv = cfg.max_inventory;
      let side = null;
      if (pUp >= cfg.buy_threshold && lv.bot.inventory + os <= maxInv) side = "buy";
      else if (pUp <= cfg.sell_threshold && lv.bot.inventory - os >= -maxInv) side = "sell";

      if (side) {
        const res = book.addMarket(side, os, "bot", t);
        if (res.trades.length > 0) {
          const filledQty = res.trades.reduce((s, tr) => s + tr.q, 0);
          const avgPx = res.trades.reduce((s, tr) => s + tr.p * tr.q, 0) / filledQty;
          const notional = avgPx * filledQty;
          const fee = notional * lv.feeRate;
          const slip = side === "buy" ? (avgPx - mid) * filledQty : (mid - avgPx) * filledQty;
          const signedQty = side === "buy" ? filledQty : -filledQty;

          lv.bot.fees += fee;
          lv.bot.slippage += slip;
          lv.bot.totalTrades += 1;
          lv.bot.lastTradeStep = lv.stepCount;
          lv.bot.lastAction = side === "buy" ? 1 : -1;

          // Frictionless mid-price baseline
          lv.bot.midCash -= signedQty * mid;
          lv.bot.midInv += signedQty;

          // Average-cost realized PnL
          if (lv.bot.inventory === 0 || Math.sign(lv.bot.inventory) === Math.sign(signedQty)) {
            const newAbs = Math.abs(lv.bot.inventory) + Math.abs(signedQty);
            lv.bot.avgEntry = (Math.abs(lv.bot.inventory) * lv.bot.avgEntry + Math.abs(signedQty) * avgPx) / newAbs;
            lv.bot.inventory += signedQty;
          } else {
            const closeQty = Math.min(Math.abs(lv.bot.inventory), Math.abs(signedQty));
            const rp = lv.bot.inventory > 0 ? (avgPx - lv.bot.avgEntry) * closeQty : (lv.bot.avgEntry - avgPx) * closeQty;
            lv.bot.realized += rp;
            lv.bot.closingTrades += 1;
            if (rp > 0) lv.bot.winningTrades += 1;
            lv.bot.inventory += signedQty;
            if (lv.bot.inventory === 0) lv.bot.avgEntry = 0;
            else if (Math.sign(lv.bot.inventory) === Math.sign(signedQty)) lv.bot.avgEntry = avgPx;
          }

          lv.bot.cash -= signedQty * avgPx + fee;
          lv.bot.markers.push({ t, side, px: avgPx });
          if (lv.bot.markers.length > 160) lv.bot.markers.shift();
          tickTrades.push(...res.trades);
        }
      }
    }

    // Update bot mark-to-market curves
    const eq = lv.bot.cash + lv.bot.inventory * mid;
    const grossEq = lv.bot.midCash + lv.bot.midInv * mid;
    lv.bot.unrealized = lv.bot.inventory !== 0 ? (mid - lv.bot.avgEntry) * lv.bot.inventory : 0;
    if (eq > lv.bot.peakEq) lv.bot.peakEq = eq;
    const dd = lv.bot.peakEq - eq;
    if (dd > lv.bot.maxDD) lv.bot.maxDD = dd;

    lv.bot.netSeries.push(+(eq - cfg.initial_capital).toFixed(2));
    lv.bot.grossSeries.push(+(grossEq - cfg.initial_capital).toFixed(2));
    lv.bot.invSeries.push(lv.bot.inventory);
    if (lv.bot.netSeries.length > 420) {
      lv.bot.netSeries.shift();
      lv.bot.grossSeries.shift();
      lv.bot.invSeries.shift();
    }

    // Append tape entries
    for (const tr of tickTrades) {
      lv.trades.unshift({
        t: tr.t,
        p: tr.p,
        q: tr.q,
        s: tr.s,
        src: tr.taker === "bot" ? "bot" : tr.taker === "user" ? "user" : tr.taker === "informed" ? "inf" : "mkt",
      });
    }
    if (lv.trades.length > MAX_TAPE_ROWS) lv.trades.length = MAX_TAPE_ROWS;

    // Update live series & candles
    lv.mids.push(mid);
    lv.fairs.push(+lv.fairPrice.toFixed(2));
    const smaSlice = lv.mids.slice(-30);
    lv.sma30.push(+(smaSlice.reduce((a, b) => a + b, 0) / smaSlice.length).toFixed(2));
    if (lv.mids.length > 420) {
      lv.mids.shift();
      lv.fairs.shift();
      lv.sma30.shift();
    }

    const tickVol = tickTrades.reduce((s, tr) => s + tr.q, 0);
    if (lv.candles.length === 0 || lv.currentCandleTickCount >= LIVE_CANDLE_TICKS) {
      lv.candles.push({
        t,
        o: mid,
        h: mid,
        l: mid,
        c: mid,
        v: tickVol,
        fv: +lv.fairPrice.toFixed(2),
      });
      lv.currentCandleTickCount = 1;
      if (lv.candles.length > 100) lv.candles.shift();
    } else {
      const c = lv.candles[lv.candles.length - 1];
      c.h = Math.max(c.h, mid);
      c.l = Math.min(c.l, mid);
      c.c = mid;
      c.v += tickVol;
      c.fv = +lv.fairPrice.toFixed(2);
      lv.currentCandleTickCount += 1;
    }
  }

  // ------------------------------------------------------------------------
  // Data Accessors (unified for Replay & Live modes)
  // ------------------------------------------------------------------------
  function getDepthSnapshotAt(idx) {
    const sim = state.sim;
    const stride = sim.depth_stride || 3;
    const snapIdx = Math.floor(idx / stride) * stride;
    return sim.depth[String(snapIdx)] || sim.depth[String(sim.length - 1)] || { b: [], a: [] };
  }

  function getCurrentView() {
    if (state.mode === "live" && state.live) {
      const lv = state.live;
      const depth = lv.book.topLevels(BOOK_LEVELS);
      const bb = depth.b[0]?.[0] ?? lv.fairPrice - 0.01;
      const ba = depth.a[0]?.[0] ?? lv.fairPrice + 0.01;
      const mid = +((bb + ba) * 0.5).toFixed(2);
      const spread = +(ba - bb).toFixed(2);
      return {
        isLive: true,
        tick: lv.tick,
        mid,
        bestBid: bb,
        bestAsk: ba,
        spread,
        spreadBps: mid > 0 ? (spread / mid) * 10000 : 0,
        regime: lv.regimeName,
        features: lv.features,
        depth,
        probUp: lv.bot.lastProb,
        action: lv.bot.lastAction,
        candles: lv.candles,
        trades: lv.trades,
        botStats: {
          netPnl: (lv.bot.cash + lv.bot.inventory * mid) - state.metrics.config.initial_capital,
          realized: lv.bot.realized,
          unrealized: lv.bot.unrealized,
          grossMid: (lv.bot.midCash + lv.bot.midInv * mid) - state.metrics.config.initial_capital,
          fees: lv.bot.fees,
          slippage: lv.bot.slippage,
          inventory: lv.bot.inventory,
          winRate: lv.bot.closingTrades > 0 ? lv.bot.winningTrades / lv.bot.closingTrades : 0,
          maxDD: lv.bot.maxDD,
          totalTrades: lv.bot.totalTrades,
          netSeries: lv.bot.netSeries,
          grossSeries: lv.bot.grossSeries,
          invSeries: lv.bot.invSeries,
        },
      };
    }

    const sim = state.sim;
    const i = state.cursor;
    const depth = getDepthSnapshotAt(i);
    const botKey = state.botModel === "off" ? null : state.botModel;
    const botData = botKey ? sim.bots[botKey] : null;
    const mid = sim.mid[i];
    const spread = sim.spread[i];

    // Compute running stats strictly up to cursor i
    let netPnl = 0, realized = 0, unrealized = 0, grossMid = 0, inventory = 0;
    let totalTrades = 0, closingTrades = 0, winTrades = 0, fees = 0, slippage = 0;
    let maxDD = 0, peakNet = 0;

    if (botData) {
      netPnl = botData.net_pnl[i];
      realized = botData.realized_pnl[i];
      unrealized = botData.unrealized_pnl[i];
      grossMid = botData.gross_pnl[i];
      inventory = botData.inventory[i];
      for (let k = 0; k < botData.trades.length; k++) {
        const tr = botData.trades[k];
        if (tr.i > i) break;
        totalTrades++;
        fees += tr.fee;
        slippage += tr.slip;
        if (tr.rpnl !== 0) {
          closingTrades++;
          if (tr.rpnl > 0) winTrades++;
        }
      }
      for (let k = 0; k <= i; k++) {
        const v = botData.net_pnl[k];
        if (v > peakNet) peakNet = v;
        if (peakNet - v > maxDD) maxDD = peakNet - v;
      }
    }

    // Build visible trades tape up to cursor i
    const trades = [];
    for (let j = sim.market_trades.length - 1; j >= 0 && trades.length < MAX_TAPE_ROWS; j--) {
      const tr = sim.market_trades[j];
      if (tr[0] <= i) {
        trades.push({
          t: sim.ticks[tr[0]],
          p: tr[1],
          q: tr[2],
          s: tr[3],
          src: tr[4] === "i" ? "inf" : "mkt",
        });
      }
    }
    // Splice recent bot trades near cursor for realism
    if (botData) {
      for (let k = botData.trades.length - 1; k >= 0; k--) {
        const bt = botData.trades[k];
        if (bt.i <= i && bt.i >= i - 60) {
          trades.push({
            t: bt.t,
            p: +bt.px.toFixed(2),
            q: bt.qty,
            s: bt.side === "buy" ? 1 : -1,
            src: "bot",
          });
        }
      }
      trades.sort((a, b) => b.t - a.t);
      trades.length = Math.min(trades.length, MAX_TAPE_ROWS);
    }

    // Slice candles up to cursor i
    const candles = [];
    for (const c of sim.candles) {
      if (c.idx > i) break;
      if (c.end <= i) {
        candles.push(c);
      } else {
        // Live forming candle at current cursor
        let h = -Infinity, l = Infinity, v = 0;
        for (let k = c.idx; k <= i; k++) {
          const px = sim.mid[k];
          if (px > h) h = px;
          if (px < l) l = px;
        }
        candles.push({
          idx: c.idx,
          end: i,
          t: c.t,
          o: c.o,
          h,
          l,
          c: mid,
          v: c.v,
          fv: sim.fair[i],
        });
      }
    }

    return {
      isLive: false,
      tick: sim.ticks[i],
      mid,
      bestBid: sim.best_bid[i],
      bestAsk: sim.best_ask[i],
      spread,
      spreadBps: mid > 0 ? (spread / mid) * 10000 : 0,
      regime: sim.regime[i],
      features: {
        spread,
        bidVol5: sim.bid_vol5[i],
        askVol5: sim.ask_vol5[i],
        obi: sim.obi[i],
        flow: sim.flow[i],
        vol: sim.vol[i],
      },
      depth,
      probUp: botData ? botData.probs[i] : 0.5,
      action: botData ? botData.actions[i] : 0,
      candles,
      trades,
      botStats: {
        netPnl,
        realized,
        unrealized,
        grossMid,
        fees,
        slippage,
        inventory,
        winRate: closingTrades > 0 ? winTrades / closingTrades : 0,
        maxDD,
        totalTrades,
        netSeries: botData ? botData.net_pnl.slice(0, i + 1) : [],
        grossSeries: botData ? botData.gross_pnl.slice(0, i + 1) : [],
        invSeries: botData ? botData.inventory.slice(0, i + 1) : [],
      },
    };
  }

  // ------------------------------------------------------------------------
  // DOM Rendering
  // ------------------------------------------------------------------------
  function renderTopBar(v) {
    const midEl = dom.topMidPrice;
    midEl.textContent = fmtPx(v.mid);
    if (state.prevMid !== null && v.mid !== state.prevMid) {
      midEl.classList.remove("flash-up", "flash-dn");
      void midEl.offsetWidth;
      midEl.classList.add(v.mid > state.prevMid ? "flash-up" : "flash-dn");
    }
    const baseMid = state.sim.mid[0];
    const chg = baseMid > 0 ? (v.mid - baseMid) / baseMid : 0;
    dom.topMidDelta.textContent = fmtPct(chg, true);
    dom.topMidDelta.className = `kpi-sub mono ${chg >= 0 ? "bid-text" : "ask-text"}`;
    state.prevMid = v.mid;

    dom.topSpread.textContent = `$${v.spread.toFixed(2)}`;
    dom.topSpreadBps.textContent = `${v.spreadBps.toFixed(1)} bps`;

    if (v.isLive) {
      dom.topTick.textContent = v.tick.toLocaleString();
      dom.topTickTotal.textContent = "LIVE";
    } else {
      dom.topTick.textContent = (state.cursor + 1).toLocaleString();
      dom.topTickTotal.textContent = `/ ${state.sim.length.toLocaleString()}`;
      dom.replayScrubber.value = state.cursor;
      dom.scrubberPct.textContent = `${Math.round((state.cursor / (state.sim.length - 1)) * 100)}%`;
    }

    const r = v.regime || "Neutral";
    dom.topRegime.textContent = r;
    dom.topRegime.className = "regime-pill";
    if (r.includes("Bull")) dom.topRegime.classList.add("bull");
    else if (r.includes("Bear")) dom.topRegime.classList.add("bear");
    else if (r.includes("High")) dom.topRegime.classList.add("vol");
  }

  function renderOrderBook(v) {
    const { b, a } = v.depth;
    // Asks displayed high -> low (best ask at bottom, closest to spread bar)
    const asksAsc = a.slice(0, BOOK_LEVELS);
    let askCum = 0;
    const askRows = asksAsc.map(([px, sz]) => {
      askCum += sz;
      return { px, sz, tot: askCum };
    });
    const maxAskTot = askCum || 1;
    askRows.reverse(); // descending for visual ladder

    let bidCum = 0;
    const bidRows = b.slice(0, BOOK_LEVELS).map(([px, sz]) => {
      bidCum += sz;
      return { px, sz, tot: bidCum };
    });
    const maxBidTot = bidCum || 1;

    const maxTot = Math.max(maxAskTot, maxBidTot, 1);

    dom.obAsks.innerHTML = askRows
      .map(
        (r) => `<div class="ob-row ask" data-side="buy" data-px="${r.px.toFixed(2)}">
          <div class="depth-fill" style="width:${((r.tot / maxTot) * 100).toFixed(1)}%"></div>
          <span class="px">${r.px.toFixed(2)}</span>
          <span class="sz">${r.sz}</span>
          <span class="tot">${r.tot}</span>
        </div>`
      )
      .join("");

    dom.obBids.innerHTML = bidRows
      .map(
        (r) => `<div class="ob-row bid" data-side="sell" data-px="${r.px.toFixed(2)}">
          <div class="depth-fill" style="width:${((r.tot / maxTot) * 100).toFixed(1)}%"></div>
          <span class="px">${r.px.toFixed(2)}</span>
          <span class="sz">${r.sz}</span>
          <span class="tot">${r.tot}</span>
        </div>`
      )
      .join("");

    dom.obSpreadMid.textContent = fmtPx(v.mid);
    dom.obSpreadVal.textContent = `Spread $${v.spread.toFixed(2)} (${v.spreadBps.toFixed(1)} bps)`;

    const bv5 = v.features.bidVol5;
    const av5 = v.features.askVol5;
    const tot5 = bv5 + av5 || 1;
    const bPct = (bv5 / tot5) * 100;
    dom.obImbBid.style.width = `${bPct.toFixed(1)}%`;
    dom.obImbAsk.style.width = `${(100 - bPct).toFixed(1)}%`;
    dom.obBidPct.textContent = `${bPct.toFixed(0)}% B`;
    dom.obAskPct.textContent = `${(100 - bPct).toFixed(0)}% A`;
    dom.obImbRatio.textContent = `OBI ${v.features.obi >= 0 ? "+" : ""}${v.features.obi.toFixed(2)}`;
    dom.obBookStats.textContent = `${b.length}B / ${a.length}A lvls`;
  }

  function renderAISignal(v) {
    const cfg = state.metrics.config;
    const pUp = state.botModel === "off" ? 0.5 : v.probUp;
    const pDn = 1 - pUp;
    dom.probUpText.textContent = `${(pUp * 100).toFixed(1)}%`;
    dom.probDownText.textContent = `${(pDn * 100).toFixed(1)}%`;
    dom.probFillUp.style.width = `${(pUp * 100).toFixed(1)}%`;
    dom.probThLow.style.left = `${cfg.sell_threshold * 100}%`;
    dom.probThHigh.style.left = `${cfg.buy_threshold * 100}%`;

    const badge = dom.signalBadge;
    if (state.botModel === "off") {
      badge.textContent = "BOT OFF";
      badge.className = "signal-badge hold mono";
    } else if (pUp >= cfg.buy_threshold) {
      badge.textContent = "BUY SIGNAL";
      badge.className = "signal-badge buy mono";
    } else if (pUp <= cfg.sell_threshold) {
      badge.textContent = "SELL SIGNAL";
      badge.className = "signal-badge sell mono";
    } else {
      badge.textContent = "HOLD";
      badge.className = "signal-badge hold mono";
    }

    dom.featSpread.textContent = `$${v.features.spread.toFixed(2)}`;
    const obi = v.features.obi;
    dom.featObi.textContent = `${obi >= 0 ? "+" : ""}${obi.toFixed(2)}`;
    dom.featObi.className = `feat-val ${obi > 0.12 ? "bid-text" : obi < -0.12 ? "ask-text" : ""}`;
    const fl = v.features.flow;
    dom.featFlow.textContent = `${fl >= 0 ? "+" : ""}${fl.toFixed(2)}`;
    dom.featFlow.className = `feat-val ${fl > 0.1 ? "bid-text" : fl < -0.1 ? "ask-text" : ""}`;
    dom.featVol.textContent = `${v.features.vol.toFixed(1)}bp`;

    // Model comparison table
    const m = state.metrics.models;
    const rows = [
      { key: "logreg", obj: m.logreg },
      { key: "mlp", obj: m.mlp },
    ];
    dom.modelCompareBody.innerHTML = rows
      .map(({ key, obj }) => {
        const c = obj.test_classification;
        const tr = obj.trading;
        const pnlCls = tr.net_pnl >= 0 ? "bid-text" : "ask-text";
        const sel = state.botModel === key ? "selected-row" : "";
        return `<tr class="${sel}">
          <td>${obj.short_name}</td>
          <td class="right">${(c.accuracy * 100).toFixed(2)}%</td>
          <td class="right">${c.roc_auc.toFixed(3)}</td>
          <td class="right ${pnlCls}">${fmtMoney(tr.net_pnl, true)}</td>
        </tr>`;
      })
      .join("");
  }

  function renderPortfolio(v) {
    const s = v.botStats;
    dom.botTradeCount.textContent = `${s.totalTrades} trades`;

    dom.portNetPnl.textContent = fmtMoney(s.netPnl, true);
    dom.portNetPnl.className = `port-val big ${s.netPnl >= 0 ? "bid-text" : "ask-text"}`;

    dom.portRealized.textContent = fmtMoney(s.realized, true);
    dom.portRealized.className = `port-val ${s.realized >= 0 ? "bid-text" : "ask-text"}`;

    dom.portUnrealized.textContent = fmtMoney(s.unrealized, true);
    dom.portUnrealized.className = `port-val ${s.unrealized >= 0 ? "bid-text" : "ask-text"}`;

    dom.portInventory.textContent = `${s.inventory > 0 ? "+" : ""}${s.inventory} sh`;
    dom.portInventory.className = `port-val ${s.inventory > 0 ? "bid-text" : s.inventory < 0 ? "ask-text" : ""}`;

    dom.portWinRate.textContent = `${(s.winRate * 100).toFixed(1)}%`;
    dom.portMaxDD.textContent = `-${fmtMoney(s.maxDD)}`;

    dom.portGrossMid.textContent = fmtMoney(s.grossMid, true);
    dom.portGrossMid.className = s.grossMid >= 0 ? "bid-text" : "ask-text";
    dom.portFees.textContent = fmtMoney(s.fees);
    dom.portSlip.textContent = fmtMoney(s.slippage);
  }

  function renderTradesTape(v) {
    dom.tradesTape.innerHTML = v.trades
      .map((tr) => {
        const pxCls = tr.s === 1 ? "bid-text" : "ask-text";
        const rowCls = tr.src === "user" ? "is-user" : tr.src === "bot" ? "is-bot" : "";
        const lbl = tr.src === "user" ? "YOU" : tr.src === "bot" ? "BOT" : tr.src === "inf" ? "INF" : "MKT";
        return `<div class="tape-row ${rowCls}">
          <span class="${pxCls}">${tr.p.toFixed(2)}</span>
          <span class="right">${tr.q}</span>
          <span class="right muted">${tr.t}</span>
          <span class="src-tag ${tr.src}">${lbl}</span>
        </div>`;
      })
      .join("");
  }

  function updateOrderPreview() {
    const qty = Math.max(0, parseInt(dom.orderQty.value, 10) || 0);
    const pxInput = parseFloat(dom.orderPrice.value) || 0;
    const v = state.sim ? getCurrentView() : null;
    const px = state.orderType === "market" && v
      ? (state.orderSide === "buy" ? v.bestAsk : v.bestBid)
      : pxInput;
    const notional = px * qty;
    const fee = notional * ((state.metrics?.config?.taker_fee_bps || 3) / 10000);
    dom.estNotional.textContent = fmtMoney(notional);
    dom.estFee.textContent = fmtMoney(fee);
    dom.btnSubmitOrder.textContent = `Place ${state.orderType === "market" ? "Market" : "Limit"} ${state.orderSide === "buy" ? "Buy" : "Sell"}`;
    dom.btnSubmitOrder.className = `submit-order-btn ${state.orderSide}`;
    dom.orderPrice.disabled = state.orderType === "market";
  }

  // ------------------------------------------------------------------------
  // Canvas Sizing Helper (HiDPI crisp rendering)
  // ------------------------------------------------------------------------
  function prepCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(100, Math.floor(rect.width));
    const h = Math.max(80, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  // ------------------------------------------------------------------------
  // CHART 1: Candlestick + Fair Value + SMA + Bot/User Trade Markers
  // ------------------------------------------------------------------------
  function drawCandleChart(v) {
    const { ctx, w, h } = prepCanvas(dom.candleCanvas);
    const pad = { l: 10, r: 58, t: 12, b: 22 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const candles = v.candles.slice(-MAX_CANDLES_VIEW);
    if (candles.length === 0) return;

    // Update OHLC header readout
    const latest = candles[candles.length - 1];
    const hc = latest.c >= latest.o ? "bid-text" : "ask-text";
    dom.candleOhlc.innerHTML =
      `O <span class="${hc}">${latest.o.toFixed(2)}</span> ` +
      `H <span class="${hc}">${latest.h.toFixed(2)}</span> ` +
      `L <span class="${hc}">${latest.l.toFixed(2)}</span> ` +
      `C <span class="${hc}">${latest.c.toFixed(2)}</span>`;

    // Price & volume bounds
    let minP = Infinity, maxP = -Infinity, maxV = 1;
    for (const c of candles) {
      if (c.l < minP) minP = c.l;
      if (c.h > maxP) maxP = c.h;
      if (c.fv < minP) minP = c.fv;
      if (c.fv > maxP) maxP = c.fv;
      if (c.v > maxV) maxV = c.v;
    }
    const span = Math.max(0.18, maxP - minP);
    minP -= span * 0.1;
    maxP += span * 0.12;
    const yOf = (p) => pad.t + ((maxP - p) / (maxP - minP)) * ph;

    // Grid lines
    ctx.strokeStyle = "rgba(255,255,255,0.045)";
    ctx.lineWidth = 1;
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#6c768a";
    ctx.textAlign = "left";
    const gridRows = 5;
    for (let g = 0; g <= gridRows; g++) {
      const y = pad.t + (ph / gridRows) * g;
      const px = maxP - ((maxP - minP) / gridRows) * g;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(px.toFixed(2), w - pad.r + 6, y + 3.5);
    }

    const stepX = pw / Math.max(candles.length, 1);
    const bodyW = Math.max(2.5, Math.min(11, stepX * 0.64));
    const volH = ph * 0.18;

    // Volume histogram
    for (let i = 0; i < candles.length; i++) {
      const c = candles[i];
      const cx = pad.l + i * stepX + stepX * 0.5;
      const vh = (c.v / maxV) * volH;
      ctx.fillStyle = c.c >= c.o ? "rgba(0, 208, 132, 0.16)" : "rgba(255, 77, 109, 0.16)";
      ctx.fillRect(cx - bodyW / 2, pad.t + ph - vh, bodyW, vh);
    }

    // Fair Value dashed line (cyan)
    ctx.save();
    ctx.strokeStyle = "rgba(76, 201, 240, 0.72)";
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let i = 0; i < candles.length; i++) {
      const cx = pad.l + i * stepX + stepX * 0.5;
      const y = yOf(candles[i].fv);
      if (i === 0) ctx.moveTo(cx, y);
      else ctx.lineTo(cx, y);
    }
    ctx.stroke();
    ctx.restore();

    // Moving average line (SMA over closes, amber)
    ctx.strokeStyle = "rgba(245, 183, 0, 0.78)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    for (let i = 0; i < candles.length; i++) {
      const start = Math.max(0, i - 6);
      let s = 0;
      for (let k = start; k <= i; k++) s += candles[k].c;
      const sma = s / (i - start + 1);
      const cx = pad.l + i * stepX + stepX * 0.5;
      const y = yOf(sma);
      if (i === 0) ctx.moveTo(cx, y);
      else ctx.lineTo(cx, y);
    }
    ctx.stroke();

    // Candlesticks
    for (let i = 0; i < candles.length; i++) {
      const c = candles[i];
      const cx = pad.l + i * stepX + stepX * 0.5;
      const up = c.c >= c.o;
      const color = up ? "#00d084" : "#ff4d6d";
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 1.2;

      // Wick
      ctx.beginPath();
      ctx.moveTo(cx, yOf(c.h));
      ctx.lineTo(cx, yOf(c.l));
      ctx.stroke();

      // Body
      const top = yOf(Math.max(c.o, c.c));
      const bot = yOf(Math.min(c.o, c.c));
      const bh = Math.max(1.5, bot - top);
      ctx.fillRect(cx - bodyW / 2, top, bodyW, bh);
    }

    // Trade Markers (Bot Buy ▲ / Bot Sell ▼)
    const minTick = candles[0].t;
    const maxTick = candles[candles.length - 1].t + (v.isLive ? LIVE_CANDLE_TICKS : state.sim.candle_ticks);
    const drawMarker = (idx, side, yPos, isUser = false) => {
      const cx = pad.l + idx * stepX + stepX * 0.5;
      ctx.beginPath();
      if (isUser) {
        ctx.fillStyle = "#f5b700";
        ctx.strokeStyle = "#0b0e14";
        ctx.lineWidth = 1.2;
        ctx.moveTo(cx, yPos - 6);
        ctx.lineTo(cx + 5, yPos);
        ctx.lineTo(cx, yPos + 6);
        ctx.lineTo(cx - 5, yPos);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        return;
      }
      if (side === "buy") {
        ctx.fillStyle = "#00d084";
        ctx.moveTo(cx, yPos + 4);
        ctx.lineTo(cx - 4.2, yPos + 11);
        ctx.lineTo(cx + 4.2, yPos + 11);
      } else {
        ctx.fillStyle = "#ff4d6d";
        ctx.moveTo(cx, yPos - 4);
        ctx.lineTo(cx - 4.2, yPos - 11);
        ctx.lineTo(cx + 4.2, yPos - 11);
      }
      ctx.closePath();
      ctx.fill();
    };

    const findCandleIdx = (tickVal) => {
      for (let i = candles.length - 1; i >= 0; i--) {
        if (tickVal >= candles[i].t) return i;
      }
      return -1;
    };

    if (!v.isLive && state.botModel !== "off") {
      const botTrades = state.sim.bots[state.botModel].trades;
      const plotted = new Set();
      for (let k = 0; k < botTrades.length; k++) {
        const bt = botTrades[k];
        if (bt.i > state.cursor) break;
        if (bt.t < minTick || bt.t > maxTick) continue;
        const ci = findCandleIdx(bt.t);
        if (ci < 0) continue;
        const key = `${ci}-${bt.side}`;
        if (plotted.has(key)) continue;
        plotted.add(key);
        const c = candles[ci];
        drawMarker(ci, bt.side, bt.side === "buy" ? yOf(c.l) : yOf(c.h), false);
      }
    } else if (v.isLive && state.live) {
      for (const mk of state.live.bot.markers) {
        if (mk.t < minTick || mk.t > maxTick) continue;
        const ci = findCandleIdx(mk.t);
        if (ci >= 0) drawMarker(ci, mk.side, mk.side === "buy" ? yOf(candles[ci].l) : yOf(candles[ci].h), false);
      }
      for (const um of state.live.userMarkers) {
        if (um.t < minTick || um.t > maxTick) continue;
        const ci = findCandleIdx(um.t);
        if (ci >= 0) drawMarker(ci, um.side, yOf(um.px), true);
      }
    }

    // Current price dashed line + right-axis tag
    const curY = yOf(v.mid);
    ctx.save();
    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(pad.l, curY);
    ctx.lineTo(w - pad.r, curY);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = v.mid >= latest.o ? "#00d084" : "#ff4d6d";
    ctx.fillRect(w - pad.r + 2, curY - 8.5, 52, 17);
    ctx.fillStyle = "#08120e";
    ctx.font = "bold 10px 'JetBrains Mono', monospace";
    ctx.fillText(v.mid.toFixed(2), w - pad.r + 6, curY + 3.5);

    // X-axis tick labels
    ctx.fillStyle = "#5d677c";
    ctx.font = "9.5px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    const xStep = Math.max(1, Math.floor(candles.length / 7));
    for (let i = 0; i < candles.length; i += xStep) {
      const cx = pad.l + i * stepX + stepX * 0.5;
      ctx.fillText(`t${candles[i].t}`, cx, h - 6);
    }

    // Hover crosshair
    if (state.hover.candle) {
      const { x, y } = state.hover.candle;
      const ci = clamp(Math.floor((x - pad.l) / stepX), 0, candles.length - 1);
      const cx = pad.l + ci * stepX + stepX * 0.5;
      const hcCandle = candles[ci];
      ctx.save();
      ctx.strokeStyle = "rgba(76, 201, 240, 0.35)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, pad.t);
      ctx.lineTo(cx, pad.t + ph);
      ctx.moveTo(pad.l, clamp(y, pad.t, pad.t + ph));
      ctx.lineTo(w - pad.r, clamp(y, pad.t, pad.t + ph));
      ctx.stroke();
      ctx.restore();

      dom.candleTooltip.hidden = false;
      dom.candleTooltip.innerHTML =
        `Tick ${hcCandle.t} · FV $${hcCandle.fv.toFixed(2)}<br>` +
        `O $${hcCandle.o.toFixed(2)} · H $${hcCandle.h.toFixed(2)}<br>` +
        `L $${hcCandle.l.toFixed(2)} · C $${hcCandle.c.toFixed(2)} · Vol ${hcCandle.v}`;
    } else {
      dom.candleTooltip.hidden = true;
    }
  }

  // ------------------------------------------------------------------------
  // CHART 2: Market Depth Chart (Cumulative Bids vs Asks)
  // ------------------------------------------------------------------------
  function drawDepthChart(v) {
    const { ctx, w, h } = prepCanvas(dom.depthCanvas);
    const pad = { l: 44, r: 16, t: 16, b: 24 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const { b, a } = v.depth;
    if (!b.length || !a.length) return;

    // Cumulative bids (from best bid outward descending)
    let cumB = 0;
    const bidPts = b.map(([px, sz]) => {
      cumB += sz;
      return { px, cum: cumB };
    });
    bidPts.reverse(); // left -> right (low price -> best bid)

    let cumA = 0;
    const askPts = a.map(([px, sz]) => {
      cumA += sz;
      return { px, cum: cumA };
    });

    const minP = bidPts[0].px;
    const maxP = askPts[askPts.length - 1].px;
    const maxCum = Math.max(cumB, cumA, 1) * 1.12;
    const xOf = (p) => pad.l + ((p - minP) / Math.max(0.01, maxP - minP)) * pw;
    const yOf = (c) => pad.t + ph - (c / maxCum) * ph;

    // Horizontal grid
    ctx.strokeStyle = "rgba(255,255,255,0.045)";
    ctx.fillStyle = "#6c768a";
    ctx.font = "9.5px 'JetBrains Mono', monospace";
    ctx.textAlign = "right";
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + (ph / 4) * g;
      const val = Math.round(maxCum * (1 - g / 4));
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(String(val), pad.l - 6, y + 3);
    }

    // Bid stepped area (emerald)
    ctx.beginPath();
    ctx.moveTo(xOf(bidPts[0].px), pad.t + ph);
    for (let i = 0; i < bidPts.length; i++) {
      const pt = bidPts[i];
      const x = xOf(pt.px);
      const y = yOf(pt.cum);
      if (i > 0) ctx.lineTo(x, yOf(bidPts[i - 1].cum));
      ctx.lineTo(x, y);
    }
    ctx.lineTo(xOf(bidPts[bidPts.length - 1].px), pad.t + ph);
    ctx.closePath();
    const bidGrad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
    bidGrad.addColorStop(0, "rgba(0, 208, 132, 0.36)");
    bidGrad.addColorStop(1, "rgba(0, 208, 132, 0.03)");
    ctx.fillStyle = bidGrad;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < bidPts.length; i++) {
      const x = xOf(bidPts[i].px);
      const y = yOf(bidPts[i].cum);
      if (i === 0) ctx.moveTo(x, y);
      else {
        ctx.lineTo(x, yOf(bidPts[i - 1].cum));
        ctx.lineTo(x, y);
      }
    }
    ctx.strokeStyle = "#00d084";
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Ask stepped area (coral)
    ctx.beginPath();
    ctx.moveTo(xOf(askPts[0].px), pad.t + ph);
    for (let i = 0; i < askPts.length; i++) {
      const x = xOf(askPts[i].px);
      const y = yOf(askPts[i].cum);
      if (i > 0) ctx.lineTo(x, yOf(askPts[i - 1].cum));
      ctx.lineTo(x, y);
    }
    ctx.lineTo(xOf(askPts[askPts.length - 1].px), pad.t + ph);
    ctx.closePath();
    const askGrad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
    askGrad.addColorStop(0, "rgba(255, 77, 109, 0.36)");
    askGrad.addColorStop(1, "rgba(255, 77, 109, 0.03)");
    ctx.fillStyle = askGrad;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < askPts.length; i++) {
      const x = xOf(askPts[i].px);
      const y = yOf(askPts[i].cum);
      if (i === 0) ctx.moveTo(x, y);
      else {
        ctx.lineTo(x, yOf(askPts[i - 1].cum));
        ctx.lineTo(x, y);
      }
    }
    ctx.strokeStyle = "#ff4d6d";
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Mid-price vertical line
    const midX = xOf(v.mid);
    ctx.save();
    ctx.strokeStyle = "rgba(255,255,255,0.32)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(midX, pad.t);
    ctx.lineTo(midX, pad.t + ph);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#e6edf3";
    ctx.textAlign = "center";
    ctx.font = "bold 9.5px 'JetBrains Mono', monospace";
    ctx.fillText(`MID $${v.mid.toFixed(2)}`, midX, pad.t - 4);

    // X-axis labels
    ctx.fillStyle = "#6c768a";
    ctx.font = "9.5px 'JetBrains Mono', monospace";
    const ticksX = 5;
    for (let i = 0; i <= ticksX; i++) {
      const px = minP + ((maxP - minP) / ticksX) * i;
      ctx.fillText(`$${px.toFixed(2)}`, xOf(px), h - 6);
    }

    // Hover crosshair
    if (state.hover.depth) {
      const x = clamp(state.hover.depth.x, pad.l, w - pad.r);
      const price = minP + ((x - pad.l) / pw) * (maxP - minP);
      let side = "SPREAD", cum = 0;
      if (price <= bidPts[bidPts.length - 1].px) {
        side = "BID";
        for (const p of bidPts) if (p.px >= price) { cum = p.cum; break; }
      } else if (price >= askPts[0].px) {
        side = "ASK";
        for (let i = askPts.length - 1; i >= 0; i--) if (askPts[i].px <= price) { cum = askPts[i].cum; break; }
      }
      ctx.save();
      ctx.strokeStyle = "rgba(76, 201, 240, 0.45)";
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
      ctx.restore();

      dom.depthTooltip.hidden = false;
      dom.depthTooltip.innerHTML =
        `${side} @ $${price.toFixed(2)}<br>Cum. Depth: ${cum} sh`;
    } else {
      dom.depthTooltip.hidden = true;
    }
  }

  // ------------------------------------------------------------------------
  // CHART 3: Equity & Inventory Curve (Net PnL after fees vs Gross Mid)
  // ------------------------------------------------------------------------
  function drawEquityChart(v) {
    const { ctx, w, h } = prepCanvas(dom.equityCanvas);
    const pad = { l: 54, r: 14, t: 16, b: 18 };
    const pw = w - pad.l - pad.r;
    const totalH = h - pad.t - pad.b;
    const eqH = totalH * 0.66;
    const gap = 14;
    const invTop = pad.t + eqH + gap;
    const invH = totalH - eqH - gap;

    const net = v.botStats.netSeries;
    const gross = v.botStats.grossSeries;
    const inv = v.botStats.invSeries;

    if (!net || net.length < 2) {
      ctx.fillStyle = "#8b95a7";
      ctx.font = "12px 'Inter', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Select Logistic Regression or Neural Net to view PnL & Inventory curves.", w / 2, h / 2);
      return;
    }

    let minE = 0, maxE = 0;
    for (let i = 0; i < net.length; i++) {
      if (net[i] < minE) minE = net[i];
      if (net[i] > maxE) maxE = net[i];
      if (gross[i] < minE) minE = gross[i];
      if (gross[i] > maxE) maxE = gross[i];
    }
    const span = Math.max(40, maxE - minE);
    minE -= span * 0.1;
    maxE += span * 0.12;

    const xOf = (i) => pad.l + (i / Math.max(1, net.length - 1)) * pw;
    const yEq = (val) => pad.t + ((maxE - val) / (maxE - minE)) * eqH;

    // Grid & zero line
    ctx.strokeStyle = "rgba(255,255,255,0.045)";
    ctx.font = "9.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#6c768a";
    ctx.textAlign = "right";
    for (let g = 0; g <= 3; g++) {
      const y = pad.t + (eqH / 3) * g;
      const val = maxE - ((maxE - minE) / 3) * g;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(`${val >= 0 ? "+" : ""}$${Math.round(val)}`, pad.l - 6, y + 3);
    }

    const zeroY = yEq(0);
    ctx.strokeStyle = "rgba(255,255,255,0.22)";
    ctx.beginPath();
    ctx.moveTo(pad.l, zeroY);
    ctx.lineTo(w - pad.r, zeroY);
    ctx.stroke();

    // Draw Gross Mid-Price PnL (dashed amber)
    ctx.save();
    ctx.strokeStyle = "rgba(245, 183, 0, 0.78)";
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let i = 0; i < gross.length; i++) {
      const x = xOf(i);
      const y = yEq(gross[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();

    // Area fill under Net PnL vs zero
    const finalNet = net[net.length - 1];
    ctx.beginPath();
    ctx.moveTo(xOf(0), zeroY);
    for (let i = 0; i < net.length; i++) ctx.lineTo(xOf(i), yEq(net[i]));
    ctx.lineTo(xOf(net.length - 1), zeroY);
    ctx.closePath();
    ctx.fillStyle = finalNet >= 0 ? "rgba(0, 208, 132, 0.14)" : "rgba(255, 77, 109, 0.16)";
    ctx.fill();

    // Net PnL line
    ctx.strokeStyle = finalNet >= 0 ? "#00d084" : "#ff4d6d";
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    for (let i = 0; i < net.length; i++) {
      const x = xOf(i);
      const y = yEq(net[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Legend top-left
    ctx.textAlign = "left";
    ctx.font = "9.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = finalNet >= 0 ? "#00d084" : "#ff4d6d";
    ctx.fillText(`— Net PnL (after fees): ${fmtMoney(finalNet, true)}`, pad.l + 6, pad.t + 10);
    ctx.fillStyle = "#f5b700";
    ctx.fillText(`--- Gross Mid Edge: ${fmtMoney(gross[gross.length - 1], true)}`, pad.l + 208, pad.t + 10);

    // Inventory sub-chart
    const maxInv = state.metrics.config.max_inventory || 60;
    const invZeroY = invTop + invH / 2;
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.beginPath();
    ctx.moveTo(pad.l, invZeroY);
    ctx.lineTo(w - pad.r, invZeroY);
    ctx.stroke();

    ctx.textAlign = "right";
    ctx.fillStyle = "#6c768a";
    ctx.fillText("INV", pad.l - 6, invZeroY + 3);

    const stride = Math.max(1, Math.floor(inv.length / pw));
    const barW = Math.max(1, pw / Math.ceil(inv.length / stride));
    for (let i = 0; i < inv.length; i += stride) {
      const val = inv[i];
      const bh = (val / maxInv) * (invH / 2 - 2);
      ctx.fillStyle = val >= 0 ? "rgba(0, 208, 132, 0.58)" : "rgba(255, 77, 109, 0.58)";
      ctx.fillRect(xOf(i), bh >= 0 ? invZeroY - bh : invZeroY, Math.max(1, barW), Math.abs(bh));
    }

    if (state.hover.equity) {
      const x = clamp(state.hover.equity.x, pad.l, w - pad.r);
      const idx = clamp(Math.round(((x - pad.l) / pw) * (net.length - 1)), 0, net.length - 1);
      ctx.save();
      ctx.strokeStyle = "rgba(76, 201, 240, 0.45)";
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(xOf(idx), pad.t);
      ctx.lineTo(xOf(idx), invTop + invH);
      ctx.stroke();
      ctx.restore();

      dom.equityTooltip.hidden = false;
      dom.equityTooltip.innerHTML =
        `Net PnL: ${fmtMoney(net[idx], true)} · Gross: ${fmtMoney(gross[idx], true)}<br>` +
        `Friction Gap: ${fmtMoney(net[idx] - gross[idx], true)} · Inv: ${inv[idx]} sh`;
    } else {
      dom.equityTooltip.hidden = true;
    }
  }

  // ------------------------------------------------------------------------
  // CHART 4: Accuracy vs. Net PnL Friction Waterfall & Threshold Sweep
  // ------------------------------------------------------------------------
  function drawEdgeChart() {
    const { ctx, w, h } = prepCanvas(dom.edgeCanvas);
    const m = state.metrics;
    const sweep = m.threshold_sweep;

    // Split canvas into left (Cost Breakdown bars) & right (Threshold Sweep)
    const midX = w * 0.49;

    // --- LEFT: Friction Decomposition ---
    const lp = { l: 50, r: midX - 24, t: 28, b: 28 };
    const lw = lp.r - lp.l;
    const lh = h - lp.t - lp.b;

    const activeKey = state.botModel === "off" ? "logreg" : state.botModel;
    const tr = m.models[activeKey].trading;
    const cls = m.models[activeKey].test_classification;

    ctx.fillStyle = "#e6edf3";
    ctx.font = "bold 10.5px 'Inter', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(
      `${m.models[activeKey].short_name}: Why ${(cls.accuracy * 100).toFixed(1)}% Accuracy ≠ Easy Profit`,
      lp.l, 15
    );

    const bars = [
      { label: "Gross\nMid Edge", val: tr.gross_mid_pnl, color: "#4cc9f0" },
      { label: "Spread &\nSlippage", val: -tr.total_slippage, color: "#f5b700" },
      { label: "Taker\nFees", val: -tr.total_fees, color: "#ff4d6d" },
      { label: "Net PnL\n(Actual)", val: tr.net_pnl, color: tr.net_pnl >= 0 ? "#00d084" : "#ff4d6d" },
    ];

    let bMin = 0, bMax = 0;
    for (const b of bars) {
      if (b.val < bMin) bMin = b.val;
      if (b.val > bMax) bMax = b.val;
    }
    const bSpan = Math.max(100, bMax - bMin);
    bMin -= bSpan * 0.14;
    bMax += bSpan * 0.16;
    const yB = (val) => lp.t + ((bMax - val) / (bMax - bMin)) * lh;
    const zeroB = yB(0);

    ctx.strokeStyle = "rgba(255,255,255,0.2)";
    ctx.beginPath();
    ctx.moveTo(lp.l, zeroB);
    ctx.lineTo(lp.r, zeroB);
    ctx.stroke();

    const slotW = lw / bars.length;
    const bw = Math.min(44, slotW * 0.62);
    bars.forEach((b, i) => {
      const cx = lp.l + i * slotW + slotW / 2;
      const yVal = yB(b.val);
      const top = Math.min(yVal, zeroB);
      const bh = Math.max(2, Math.abs(yVal - zeroB));
      ctx.fillStyle = b.color;
      ctx.fillRect(cx - bw / 2, top, bw, bh);

      ctx.font = "bold 9.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = "#e6edf3";
      ctx.fillText(fmtMoney(b.val, true), cx, b.val >= 0 ? top - 5 : top + bh + 10);

      ctx.font = "9px 'Inter', sans-serif";
      ctx.fillStyle = "#8b95a7";
      const lines = b.label.split("\n");
      lines.forEach((ln, li) => ctx.fillText(ln, cx, h - 15 + li * 10));
    });

    // Divider
    ctx.strokeStyle = "rgba(255,255,255,0.07)";
    ctx.beginPath();
    ctx.moveTo(midX, 14);
    ctx.lineTo(midX, h - 14);
    ctx.stroke();

    // --- RIGHT: Threshold Sweep (Net PnL vs Confidence) ---
    const rp = { l: midX + 46, r: w - 18, t: 28, b: 28 };
    const rw = rp.r - rp.l;
    const rh = h - rp.t - rp.b;

    ctx.fillStyle = "#e6edf3";
    ctx.font = "bold 10.5px 'Inter', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Net PnL Across Signal Thresholds (OOS)", rp.l, 15);

    let sMin = 0, sMax = 0;
    for (const pt of sweep) {
      sMin = Math.min(sMin, pt.lr_net_pnl, pt.mlp_net_pnl);
      sMax = Math.max(sMax, pt.lr_net_pnl, pt.mlp_net_pnl);
    }
    const sSpan = Math.max(100, sMax - sMin);
    sMin -= sSpan * 0.1;
    sMax += sSpan * 0.15;
    const yS = (val) => rp.t + ((sMax - val) / (sMax - sMin)) * rh;
    const xS = (i) => rp.l + (i / Math.max(1, sweep.length - 1)) * rw;

    // Grid
    ctx.strokeStyle = "rgba(255,255,255,0.045)";
    ctx.font = "9px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#6c768a";
    ctx.textAlign = "right";
    for (let g = 0; g <= 3; g++) {
      const y = rp.t + (rh / 3) * g;
      const val = sMax - ((sMax - sMin) / 3) * g;
      ctx.beginPath();
      ctx.moveTo(rp.l, y);
      ctx.lineTo(rp.r, y);
      ctx.stroke();
      ctx.fillText(`$${Math.round(val)}`, rp.l - 5, y + 3);
    }

    // Zero line
    ctx.strokeStyle = "rgba(255,255,255,0.22)";
    ctx.beginPath();
    ctx.moveTo(rp.l, yS(0));
    ctx.lineTo(rp.r, yS(0));
    ctx.stroke();

    const drawSweepLine = (key, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.9;
      ctx.beginPath();
      sweep.forEach((pt, i) => {
        const x = xS(i);
        const y = yS(pt[key]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      sweep.forEach((pt, i) => {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(xS(i), yS(pt[key]), 3, 0, Math.PI * 2);
        ctx.fill();
      });
    };

    drawSweepLine("lr_net_pnl", "#4cc9f0");
    drawSweepLine("mlp_net_pnl", "#00d084");

    // X labels
    ctx.fillStyle = "#8b95a7";
    ctx.textAlign = "center";
    sweep.forEach((pt, i) => ctx.fillText(pt.threshold.toFixed(2), xS(i), h - 10));

    // Inline legend
    ctx.textAlign = "right";
    ctx.font = "9.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#4cc9f0";
    ctx.fillText("● LogReg", rp.r - 68, rp.t + 10);
    ctx.fillStyle = "#00d084";
    ctx.fillText("● Neural Net", rp.r, rp.t + 10);
  }

  function renderAll() {
    if (!state.sim || !state.metrics) return;
    const v = getCurrentView();
    renderTopBar(v);
    renderOrderBook(v);
    renderAISignal(v);
    renderPortfolio(v);
    renderTradesTape(v);
    updateOrderPreview();
    drawCandleChart(v);
    if (state.activeTab === "depth") drawDepthChart(v);
    else if (state.activeTab === "equity") drawEquityChart(v);
    else if (state.activeTab === "edge") drawEdgeChart();
  }

  // ------------------------------------------------------------------------
  // Playback Loop
  // ------------------------------------------------------------------------
  function setPlaying(flag) {
    state.playing = flag;
    dom.iconPlay.hidden = flag;
    dom.iconPause.hidden = !flag;
    dom.playPauseLabel.textContent = flag ? "Pause" : "Play";
    if (flag) {
      state.lastFrameTs = performance.now();
      state.rafId = requestAnimationFrame(loop);
    } else if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  function advanceTicks(count) {
    if (state.mode === "live") {
      for (let i = 0; i < count; i++) stepLiveOneTick();
      renderAll();
      return;
    }
    const maxIdx = state.sim.length - 1;
    if (state.cursor >= maxIdx) {
      setPlaying(false);
      return;
    }
    state.cursor = Math.min(maxIdx, state.cursor + count);
    renderAll();
  }

  function loop(now) {
    if (!state.playing) return;
    const dt = Math.min(0.1, (now - state.lastFrameTs) / 1000);
    state.lastFrameTs = now;
    // ticks per second based on speed selector
    const tps = state.speed === 1 ? 2.5 : state.speed === 5 ? 11 : 42;
    state.tickAccum += dt * tps;
    if (state.tickAccum >= 1) {
      const steps = Math.floor(state.tickAccum);
      state.tickAccum -= steps;
      advanceTicks(steps);
    }
    state.rafId = requestAnimationFrame(loop);
  }

  // ------------------------------------------------------------------------
  // Manual Order Submission (Injects directly into real FIFO Limit Order Book!)
  // ------------------------------------------------------------------------
  function handleManualOrder(e) {
    e.preventDefault();
    if (!state.sim) return;

    const side = state.orderSide;
    const otype = state.orderType;
    const qty = Math.max(1, Math.min(500, parseInt(dom.orderQty.value, 10) || 1));
    const px = Math.max(0.01, parseFloat(dom.orderPrice.value) || 0);

    // Fork into live interactive Order Book automatically if currently in Replay
    if (state.mode !== "live") {
      enterLiveMode(true);
    }
    const lv = state.live;
    const pxTick = Math.round(px / lv.tickSize);

    const res = otype === "market"
      ? lv.book.addMarket(side, qty, "user", lv.tick)
      : lv.book.addLimit(side, pxTick, qty, "user", lv.tick);

    const filledQty = res.trades.reduce((s, tr) => s + tr.q, 0);
    const restingQty = qty - filledQty;

    if (filledQty > 0) {
      const avgPx = res.trades.reduce((s, tr) => s + tr.p * tr.q, 0) / filledQty;
      state.userInventory += side === "buy" ? filledQty : -filledQty;
      dom.userPosTag.textContent = `You: ${state.userInventory > 0 ? "+" : ""}${state.userInventory} sh`;
      dom.userPosTag.className = `mono small-cap ${state.userInventory > 0 ? "bid-text" : state.userInventory < 0 ? "ask-text" : "muted"}`;

      for (const tr of res.trades) {
        lv.trades.unshift({ t: tr.t, p: tr.p, q: tr.q, s: tr.s, src: "user" });
      }
      if (lv.trades.length > MAX_TAPE_ROWS) lv.trades.length = MAX_TAPE_ROWS;
      lv.userMarkers.push({ t: lv.tick, side, px: avgPx });

      if (restingQty > 0) {
        showToast(
          `Partial Fill: ${side.toUpperCase()} ${filledQty} @ $${avgPx.toFixed(2)} · Resting ${restingQty} @ $${px.toFixed(2)}`,
          side
        );
      } else {
        showToast(`Filled ${otype.toUpperCase()} ${side.toUpperCase()} ${filledQty} sh @ $${avgPx.toFixed(2)}`, side);
      }
    } else {
      showToast(`Resting Limit ${side.toUpperCase()} ${restingQty} sh @ $${px.toFixed(2)} (FIFO queue)`, side);
    }

    renderAll();
  }

  // ------------------------------------------------------------------------
  // Event Binding
  // ------------------------------------------------------------------------
  function bindEvents() {
    dom.btnPlayPause.addEventListener("click", () => setPlaying(!state.playing));
    dom.btnStep.addEventListener("click", () => {
      setPlaying(false);
      advanceTicks(1);
    });
    dom.btnReset.addEventListener("click", () => {
      setPlaying(false);
      if (state.mode === "live") exitLiveMode();
      state.cursor = 0;
      state.prevMid = null;
      renderAll();
    });

    dom.btnLiveToggle.addEventListener("click", () => {
      if (state.mode === "live") exitLiveMode();
      else enterLiveMode();
    });
    dom.modeBadge.addEventListener("click", () => {
      if (state.mode === "live") exitLiveMode();
      else enterLiveMode();
    });

    // Speed buttons
    document.querySelectorAll(".speed-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".speed-seg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.speed = parseInt(btn.dataset.speed, 10);
      });
    });

    // Bot Model Toggle
    document.querySelectorAll(".bot-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".bot-seg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.botModel = btn.dataset.bot;
        renderAll();
      });
    });

    // Replay scrubber
    dom.replayScrubber.addEventListener("input", () => {
      if (state.mode !== "replay") return;
      state.cursor = parseInt(dom.replayScrubber.value, 10);
      renderAll();
    });

    // Bottom tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        state.activeTab = tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        document.querySelectorAll(".tab-view").forEach((view) => {
          view.classList.toggle("active", view.id === `tab-${tab}`);
        });
        dom.bottomChartMeta.textContent =
          tab === "depth"
            ? "Cumulative Top-10 Liquidity"
            : tab === "equity"
            ? "Net PnL (After Fees) vs Gross Mid Edge"
            : "Out-of-Sample Honest Evaluation";
        renderAll();
      });
    });

    // Order book click-to-fill
    const handleBookClick = (e) => {
      const row = e.target.closest(".ob-row");
      if (!row) return;
      const px = row.dataset.px;
      const side = row.dataset.side;
      dom.orderPrice.value = px;
      state.orderType = "limit";
      document.querySelectorAll(".type-seg .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.otype === "limit");
      });
      state.orderSide = side;
      document.querySelectorAll(".side-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.side === side);
      });
      updateOrderPreview();
      showToast(`Ticket filled: Limit ${side.toUpperCase()} @ $${px}`, "info");
    };
    dom.obAsks.addEventListener("click", handleBookClick);
    dom.obBids.addEventListener("click", handleBookClick);

    // Order ticket controls
    document.querySelectorAll(".side-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.orderSide = btn.dataset.side;
        document.querySelectorAll(".side-btn").forEach((b) => b.classList.toggle("active", b === btn));
        updateOrderPreview();
      });
    });
    document.querySelectorAll(".type-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.orderType = btn.dataset.otype;
        document.querySelectorAll(".type-seg .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        updateOrderPreview();
      });
    });
    document.querySelectorAll(".qty-chips .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        dom.orderQty.value = chip.dataset.qty;
        updateOrderPreview();
      });
    });
    dom.orderPrice.addEventListener("input", updateOrderPreview);
    dom.orderQty.addEventListener("input", updateOrderPreview);
    dom.orderForm.addEventListener("submit", handleManualOrder);

    // Canvas hover crosshairs
    const bindHover = (canvas, key) => {
      canvas.addEventListener("mousemove", (e) => {
        const rect = canvas.getBoundingClientRect();
        state.hover[key] = { x: e.clientX - rect.left, y: e.clientY - rect.top };
        if (state.sim) {
          const v = getCurrentView();
          if (key === "candle") drawCandleChart(v);
          else if (key === "depth") drawDepthChart(v);
          else if (key === "equity") drawEquityChart(v);
        }
      });
      canvas.addEventListener("mouseleave", () => {
        state.hover[key] = null;
        if (state.sim) {
          const v = getCurrentView();
          if (key === "candle") drawCandleChart(v);
          else if (key === "depth") drawDepthChart(v);
          else if (key === "equity") drawEquityChart(v);
        }
      });
    };
    bindHover(dom.candleCanvas, "candle");
    bindHover(dom.depthCanvas, "depth");
    bindHover(dom.equityCanvas, "equity");

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
      if (e.code === "Space") {
        e.preventDefault();
        setPlaying(!state.playing);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        setPlaying(false);
        advanceTicks(1);
      } else if (e.code === "ArrowLeft" && state.mode === "replay") {
        e.preventDefault();
        setPlaying(false);
        state.cursor = Math.max(0, state.cursor - 1);
        renderAll();
      }
    });

    // Resize redraw
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (state.sim) renderAll();
      }, 60);
    });
  }

  // ------------------------------------------------------------------------
  // Bootstrap
  // ------------------------------------------------------------------------
  async function init() {
    cacheDom();
    bindEvents();

    try {
      const [metricsRes, simRes] = await Promise.all([
        fetch("./public/data/metrics.json"),
        fetch("./public/data/simulation.json"),
      ]);
      if (!metricsRes.ok || !simRes.ok) {
        throw new Error(`HTTP ${metricsRes.status}/${simRes.status} — run 'python engine.py' first.`);
      }
      state.metrics = await metricsRes.json();
      state.sim = await simRes.json();

      const cfg = state.metrics.config;
      dom.replayScrubber.max = state.sim.length - 1;
      dom.candleTfTag.textContent = `${cfg.candle_ticks}-TICK`;
      dom.honestNote.textContent = `Out-of-sample (${cfg.test_ticks.toLocaleString()} ticks) · spread crossing + ${cfg.taker_fee_bps} bps taker fee.`;

      // Position cursor partway through so charts, markers & tape look alive immediately
      state.cursor = Math.min(INITIAL_VISIBLE_TICK, state.sim.length - 1);
      dom.orderPrice.value = state.sim.best_bid[state.cursor].toFixed(2);

      renderAll();
      dom.loadingOverlay.classList.add("hidden");
      setTimeout(() => dom.loadingOverlay.remove(), 300);
    } catch (err) {
      console.error("Failed to initialize SYN-X terminal:", err);
      dom.loadingOverlay.innerHTML = `<div class="loading-box" style="max-width:420px;text-align:center">
        <div class="loading-title ask-text">Failed to Load Simulation Data</div>
        <div class="loading-sub mono">${String(err.message || err)}</div>
        <div class="loading-sub">Serve via HTTP (e.g. <code>python -m http.server 8081 --directory .</code>) after running <code>python engine.py</code>.</div>
      </div>`;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
