
import io, sys, requests, datetime as dt
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT=Path(__file__).parent; SRC=ROOT/'src'
if str(SRC) not in sys.path: sys.path.append(str(SRC))
from engine import load_price_csv, generate_signals, bench_roi, autotune_plus

st.set_page_config(page_title="AI Trader — v4.4.2 Auto‑Tune+", layout="wide")
st.title("AI Trader — v4.4.2 • Auto‑Tune+ (RSI/EMA/ATR + SL/TP + Live Sentiment)")

@st.cache_data(show_spinner=False)
def fetch_stooq(symbol: str, interval: str = "d") -> str | None:
    url = f"https://stooq.pl/q/d/l/?s={symbol}&i={interval}"
    r = requests.get(url, timeout=10)
    if r.status_code != 200 or len(r.text.strip())==0: return None
    return r.text

def parse_df(text, tf, atr_n, ef, em, es, rsi_n):
    return load_price_csv(io.StringIO(text), timeframe=('H' if 'H1' in tf else 'D'),
                          atr_n=int(atr_n), ema_fast=int(ef), ema_mid=int(em), ema_slow=int(es), rsi_n=int(rsi_n))

# Sidebar
with st.sidebar:
    st.header("Dane")
    src_mode = st.radio("Źródło", ["Wgraj CSV","Stooq"], index=1)
    timeframe = st.selectbox("Interwał docelowy", ["D1 (dzień)","H1 (godzina)"], index=1)
    start = st.text_input("Start backtestu (YYYY-MM-DD)", "2022-01-01")

    st.markdown('---'); st.header("EMA / RSI")
    ema_fast = st.number_input("EMA fast", value=15, min_value=3, max_value=200, step=1)
    ema_mid  = st.number_input("EMA mid",  value=40, min_value=5, max_value=300, step=1)
    ema_slow = st.number_input("EMA slow", value=100, min_value=10, max_value=500, step=1)
    rsi_n    = st.number_input("RSI (okres)", value=14, min_value=5, max_value=50, step=1)
    rsi_buy  = st.slider("RSI próg wejścia (buy floor)", 40, 75, 58)
    rsi_sell = st.slider("RSI próg wyjścia (sell ceiling)", 40, 70, 50)

    st.markdown('---'); st.header("SL/TP (ATR)")
    atr_n   = st.number_input("Okres ATR (n)", value=14, min_value=5, max_value=60, step=1)
    sl_mult = st.number_input("SL = ATR ×",   value=1.5, min_value=0.1, max_value=10.0, step=0.1)
    tp_mult = st.number_input("TP = ATR ×",   value=2.5, min_value=0.1, max_value=10.0, step=0.1)

    st.markdown('---'); st.header("Live Sentiment (dziś)")
    use_sent_gate = st.checkbox("Użyj bramki sentymentu", value=False)
    sent_source = st.selectbox("Źródło", ["GDELT (bez klucza)","NewsAPI (wymaga klucza)","X/Twitter (wymaga bearer)"], index=0)
    query = st.text_input("Słowa kluczowe / ticker", "BTC OR Bitcoin")
    newsapi_key = st.text_input("NewsAPI KEY", type="password")
    twitter_bearer = st.text_input("Twitter Bearer", type="password")
    fetch_live_btn = st.button("🌤️ Pobierz dzisiejszy sentyment")

    st.markdown('---'); st.header("Auto‑Tune i Start")
    auto_btn = st.button("🔧 Auto‑Tune+ (dobierz RSI/EMA/ATR + SL/TP + Sentiment)")
    go_btn   = st.button("▶️ Przelicz")

# Session
if 'csv_text' not in st.session_state: st.session_state.csv_text=None
if 'live_sentiment' not in st.session_state: st.session_state.live_sentiment=None

# Data
df=None
if src_mode=="Wgraj CSV":
    up = st.file_uploader("Wgraj CSV (Date, Close [+ High/Low/Volume])", type=['csv'])
    if up is not None:
        st.session_state.csv_text = up.read().decode('utf-8','ignore'); st.success("CSV zapisany.")
else:
    sym = st.text_input("Ticker Stooq", "eurusd")
    interval = st.selectbox("Interwał Stooq", ["d","w","m"], index=0)
    if st.button("⬇️ Pobierz z Stooq"):
        t=fetch_stooq(sym.strip(), interval)
        if t: st.session_state.csv_text=t; st.success("Pobrano w sesji.")
        else: st.error("Brak danych.")

if st.session_state.csv_text:
    try:
        df = parse_df(st.session_state.csv_text, timeframe, atr_n, ema_fast, ema_mid, ema_slow, rsi_n)
    except Exception as e:
        st.error(f"Problem z CSV: {e}")

# Live sentiment helpers
def _vader_score(texts):
    if not texts: return None
    an = SentimentIntensityAnalyzer()
    s = [an.polarity_scores(t or '')['compound'] for t in texts if isinstance(t,str)]
    return (sum(s)/len(s) + 1.0)/2.0 if s else None

def fetch_gdelt_today(q):
    try:
        url="https://api.gdeltproject.org/api/v2/doc/doc"
        params={"query":q,"mode":"ArtList","maxrecords":50,"format":"json"}
        r=requests.get(url, params=params, timeout=15); r.raise_for_status()
        j=r.json(); return [x.get("title","") for x in j.get("articles",[])]
    except Exception: return []

def fetch_newsapi_today(q, key):
    if not key: return []
    try:
        today = dt.datetime.utcnow().date().isoformat()
        url="https://newsapi.org/v2/everything"
        params={"q":q,"from":today,"sortBy":"publishedAt","pageSize":50,"language":"en","apiKey":key}
        r=requests.get(url, params=params, timeout=15); r.raise_for_status()
        j=r.json(); return [a.get("title","") for a in j.get("articles",[])]
    except Exception: return []

def fetch_twitter_today(q, bearer):
    if not bearer: return []
    try:
        url="https://api.twitter.com/2/tweets/search/recent"
        params={"query":q,"max_results":50,"tweet.fields":"created_at,lang"}
        headers={"Authorization": f"Bearer {bearer}"}
        r=requests.get(url, params=params, headers=headers, timeout=15); r.raise_for_status()
        j=r.json(); return [t.get("text","") for t in j.get("data",[])]
    except Exception: return []

if fetch_live_btn:
    texts=[]
    if sent_source.startswith("GDELT"): texts=fetch_gdelt_today(query)
    elif sent_source.startswith("NewsAPI"): texts=fetch_newsapi_today(query, newsapi_key)
    else: texts=fetch_twitter_today(query, twitter_bearer)
    st.session_state.live_sentiment=_vader_score(texts)
    if st.session_state.live_sentiment is None: st.error("Nie udało się policzyć sentymentu dziś.")
    else: st.success(f"Sentyment (0..1): **{st.session_state.live_sentiment:.2f}** na bazie {len(texts)} wpisów")

# Auto‑Tune+
if auto_btn:
    if df is None or len(df)<300:
        st.warning("Za mało danych (min. 300 barów). Najpierw pobierz/wgraj CSV.")
    else:
        if use_sent_gate and (st.session_state.live_sentiment is None):
            # fallback: GDELT
            texts=fetch_gdelt_today(query); st.session_state.live_sentiment=_vader_score(texts)
        with st.spinner("Auto‑Tune+…"):
            best=autotune_plus(df, start=start, use_sentiment_gate=bool(use_sent_gate),
                               live_sentiment=st.session_state.live_sentiment)
        if best is None:
            st.error("Nie udało się dostroić (za mało danych).")
        else:
            st.session_state.update({
                "ema_fast":best["ema_fast"], "ema_mid":best["ema_mid"], "ema_slow":best["ema_slow"],
                "atr_n":best["atr_n"], "rsi_n":best["rsi_n"],
                "rsi_buy":best["rsi_buy_floor"], "rsi_sell":best["rsi_sell_ceiling"],
                "sl_mult":best["sl_mult"], "tp_mult":best["tp_mult"],
            })
            st.success(f"Auto‑Tune+ -> {best}"); st.rerun()

# Tabs
tabs = st.tabs(["📈 Przegląd", "🧾 Sygnały", "📊 Cena+SL/TP", "🗺️ Heatmap (demo)", "ℹ️ Info"])

def plot_equity(df, start, trd, title):
    idx=df.loc[pd.to_datetime(start):].index
    curve=pd.Series(100.0, index=idx, name="Model")
    if trd is not None and not trd.empty:
        cum=100.0
        for _,t in trd.iterrows():
            d=pd.to_datetime(t["exit_date"]) if "exit_date" in t else None
            if d is not None and d in curve.index:
                cum+=float(t["pnl_usd"]); curve.loc[d:]=cum
    bh=100.0*(df.loc[pd.to_datetime(start):,"Zamkniecie"]/df.loc[pd.to_datetime(start):,"Zamkniecie"].iloc[0])
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=idx,y=curve,mode="lines",name="Model"))
    fig.add_trace(go.Scatter(x=idx,y=bh,mode="lines",name="Buy&Hold"))
    fig.update_layout(height=480,title=title,xaxis=dict(rangeslider=dict(visible=True),type="date"))
    return fig

def plot_price_with_sl_tp(df, start, trd):
    view=df.loc[pd.to_datetime(start):]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=view.index, y=view["Zamkniecie"], mode="lines", name="Cena"))
    if trd is not None and not trd.empty and {"sl","tp"}.issubset(trd.columns):
        for _,t in trd.iterrows():
            x0=pd.to_datetime(t["entry_date"]); x1=pd.to_datetime(t["exit_date"])
            if pd.isna(x0) or pd.isna(x1): continue
            fig.add_shape(type="line", x0=x0, x1=x1, y0=t["sl"], y1=t["sl"], line=dict(width=1, dash="dot"))
            fig.add_shape(type="line", x0=x0, x1=x1, y0=t["tp"], y1=t["tp"], line=dict(width=1, dash="dot"))
    fig.update_layout(height=420,title="Cena + poziomy SL/TP",xaxis=dict(rangeslider=dict(visible=True),type="date"))
    return fig

if go_btn:
    if df is None or len(df)<100:
        st.warning("Brak danych lub za mało barów (min. 100).")
    else:
        rb=int(st.session_state.get("rsi_buy", rsi_buy)); rs=int(st.session_state.get("rsi_sell", rsi_sell))
        slx=float(st.session_state.get("sl_mult", sl_mult)); tpx=float(st.session_state.get("tp_mult", tp_mult))
        live=st.session_state.get("live_sentiment")
        sig,trd=generate_signals(df.loc[pd.to_datetime(start):], rb, rs, slx, tpx, bool(use_sent_gate), live)
        with tabs[0]:
            last=df.iloc[-1]
            c1,c2,c3,c4=st.columns(4)
            c1.metric("RSI (ostatni)", f"{last['RSI']:.1f}")
            c2.metric("EMA fast/mid",  f"{ema_fast}/{ema_mid}", help=f"{last['EMA_FAST']:.2f}/{last['EMA_MID']:.2f}")
            c3.metric("EMA slow",      f"{ema_slow}", help=f"{last['EMA_SLOW']:.2f}")
            c4.metric("ATR",           f"{last['ATR']:.5f}")
            st.plotly_chart(plot_equity(df, start, trd, "Equity vs B&H"), use_container_width=True)
        with tabs[1]:
            if not sig.empty:
                v=sig.copy()
                for col in ["ATR","SL","TP"]:
                    if col in v: v[col]=v[col].map(lambda x: f"{x:.5f}" if pd.notna(x) else "")
                st.dataframe(v, use_container_width=True, height=420)
            else:
                st.info("Brak sygnałów dla wybranych ustawień.")
        with tabs[2]:
            st.plotly_chart(plot_price_with_sl_tp(df, start, trd), use_container_width=True)
        with tabs[3]:
            st.caption("Demo heatmapy: w kolejnej wersji dodamy faktyczne strojenie siatką.")
            # Placeholder: losowa mapa dla UI – unikamy ciężkich obliczeń tutaj

with tabs[4]:
    st.markdown("""
### Glosariusz
- **ATR (Average True Range)** – miara zmienności; na jej podstawie liczymy poziomy **SL/TP** jako wielokrotność ATR.
- **SL / TP** – Stop Loss i Take Profit.
- **EMA fast/mid/slow** – wykładnicze średnie do kierunku i przecięć trendu.
- **RSI** – oscylator momentum; progi wejścia/wyjścia ustawiasz w panelu.
- **Live Sentiment** – jednorazowo pobierany (GDELT/NewsAPI/Twitter) i użyty jako bramka sygnałów (opcjonalnie).
- **Auto‑Tune+** – jednym kliknięciem stroi RSI/EMA/ATR oraz SL/TP; jeśli bramka włączona, uwzględnia też dzisiejszy sentyment.
""")
