
import pandas as pd, numpy as np

def rsi(x, n=14):
    d=x.diff(); up=d.clip(lower=0.0); dn=(-d).clip(lower=0.0)
    ru=up.ewm(alpha=1.0/n, adjust=False).mean(); rd=dn.ewm(alpha=1.0/n, adjust=False).mean()
    rs=ru/(rd+1e-12); return 100-(100/(1+rs))

def atr(h,l,c,n=14):
    tr=pd.concat([(h-l).abs(), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0/n, adjust=False).mean()

def load_price_csv(buf, timeframe="D", tz=None, atr_n=14, ema_fast=15, ema_mid=40, ema_slow=100, rsi_n=14):
    df=pd.read_csv(buf)
    lc={c.lower():c for c in df.columns}
    dc=lc.get('data') or lc.get('date') or lc.get('datetime') or lc.get('timestamp')
    cc=lc.get('zamkniecie') or lc.get('close') or lc.get('adj close') or lc.get('adj_close') or lc.get('c')
    hc=lc.get('najwyzszy') or lc.get('high') or lc.get('h')
    lcmin=lc.get('najnizszy') or lc.get('low') or lc.get('l')
    vc=lc.get('wolumen') or lc.get('volume') or lc.get('wolumen [szt]') or lc.get('vol') or lc.get('v')
    if dc is None or cc is None: raise ValueError("CSV musi mieć kolumny Data/Date oraz Zamkniecie/Close.")
    out=pd.DataFrame({
        "Data":pd.to_datetime(df[dc], errors="coerce"),
        "Zamkniecie":pd.to_numeric(df[cc], errors="coerce"),
        "Najwyzszy":pd.to_numeric(df[hc], errors="coerce") if hc else pd.to_numeric(df[cc], errors="coerce")*1.001,
        "Najnizszy":pd.to_numeric(df[lcmin], errors="coerce") if lcmin else pd.to_numeric(df[cc], errors="coerce")*0.999,
        "Volume":pd.to_numeric(df[vc], errors="coerce") if vc else 0.0,
    }).dropna(subset=["Data","Zamkniecie"]).sort_values("Data").set_index("Data")
    rule='H' if timeframe.upper().startswith("H") else 'D'
    out=out.resample(rule).agg({"Zamkniecie":"last","Najwyzszy":"max","Najnizszy":"min","Volume":"sum"}).dropna(subset=["Zamkniecie"])
    out["EMA_FAST"]=out["Zamkniecie"].ewm(span=int(ema_fast), adjust=False).mean()
    out["EMA_MID"] =out["Zamkniecie"].ewm(span=int(ema_mid),  adjust=False).mean()
    out["EMA_SLOW"]=out["Zamkniecie"].ewm(span=int(ema_slow), adjust=False).mean()
    out["RSI"]=rsi(out["Zamkniecie"], int(rsi_n))
    out[f"ATR{int(atr_n)}"]=atr(out["Najwyzszy"], out["Najnizszy"], out["Zamkniecie"], int(atr_n))
    out["ATR"]=out[f"ATR{int(atr_n)}"]
    return out

def generate_signals(df, rsi_buy_floor=58, rsi_sell_ceiling=50, sl_mult=1.5, tp_mult=2.5,
                     use_sentiment_gate=False, live_sentiment=None):
    px=df["Zamkniecie"]; eF=df["EMA_FAST"]; eM=df["EMA_MID"]; eS=df["EMA_SLOW"]; r=df["RSI"]; a=df["ATR"]
    position=False; entry=None; sl=None; tp=None; sig=[]; trd=[]
    for i in range(1, len(df)):
        d=df.index[i]; price=float(px.iloc[i])
        buy=(eF.iloc[i]>eM.iloc[i]) and (price>eS.iloc[i]) and (r.iloc[i]>=rsi_buy_floor)
        sell=(eF.iloc[i]<eM.iloc[i]) or (price<eS.iloc[i]) or (r.iloc[i]<=rsi_sell_ceiling)
        if use_sentiment_gate and (live_sentiment is not None):
            if live_sentiment>=0.6: sell=False
            if live_sentiment<=0.4: buy=False
        if (not position) and buy:
            position=True; entry=price
            atrv=float(a.iloc[i]) if not pd.isna(a.iloc[i]) else price*0.002
            sl=price - sl_mult*atrv; tp=price + tp_mult*atrv
            sig.append({"date":d,"type":"BUY","price":price,"SL":sl,"TP":tp,"ATR":atrv,"SLx":sl_mult,"TPx":tp_mult})
        elif position:
            hit_sl = (price<=sl) if sl is not None else False
            hit_tp = (price>=tp) if tp is not None else False
            if hit_sl or hit_tp or sell:
                sig.append({"date":d,"type":"SELL","price":price,"SL":sl,"TP":tp,"ATR":float(a.iloc[i]) if not pd.isna(a.iloc[i]) else None,"SLx":sl_mult,"TPx":tp_mult})
                pnl=(price/entry-1.0)*100.0
                trd.append({"entry_date":d,"exit_date":d,"entry_price":entry,"exit_price":price,"pnl_usd":pnl,"sl":sl,"tp":tp})
                position=False; entry=None; sl=None; tp=None
    return pd.DataFrame(sig), pd.DataFrame(trd)

def bench_roi(df, start):
    v=df.loc[pd.to_datetime(start):]
    return (float(v["Zamkniecie"].iloc[-1])/float(v["Zamkniecie"].iloc[0])-1.0)*100.0

def autotune_plus(df, start="2022-01-01", search_grid=None, use_sentiment_gate=False, live_sentiment=None):
    view=df.loc[pd.to_datetime(start):].copy()
    if len(view)<300: return None
    if search_grid is None:
        search_grid={
            "rsi_buy_floor":[55,58,60,62],
            "rsi_sell_ceiling":[48,50,52,55],
            "sl_mult":[1.2,1.5,1.8],
            "tp_mult":[1.8,2.0,2.5],
            "ema_fast":[10,15,20],
            "ema_mid":[30,40,50],
            "ema_slow":[80,100,120],
            "atr_n":[14,21],
            "rsi_n":[14],
        }
    best=None; best_score=-1e18
    for rb in search_grid["rsi_buy_floor"]:
        for rs in search_grid["rsi_sell_ceiling"]:
            for slm in search_grid["sl_mult"]:
                for tpm in search_grid["tp_mult"]:
                    for ef in search_grid["ema_fast"]:
                        for em in search_grid["ema_mid"]:
                            for es in search_grid["ema_slow"]:
                                for an in search_grid["atr_n"]:
                                    vv=view.copy()
                                    vv["EMA_FAST"]=vv["Zamkniecie"].ewm(span=int(ef), adjust=False).mean()
                                    vv["EMA_MID"] =vv["Zamkniecie"].ewm(span=int(em), adjust=False).mean()
                                    vv["EMA_SLOW"]=vv["Zamkniecie"].ewm(span=int(es), adjust=False).mean()
                                    vv["RSI"]=rsi(vv["Zamkniecie"], int(search_grid["rsi_n"][0]))
                                    vv["ATR"]=atr(vv["Najwyzszy"], vv["Najnizszy"], vv["Zamkniecie"], int(an))
                                    sig,trd=generate_signals(vv, rb, rs, slm, tpm, use_sentiment_gate, live_sentiment)
                                    roi=float(trd["pnl_usd"].sum()) if not trd.empty else -999.0
                                    trades=len(trd); score=roi + 0.2*trades
                                    if score>best_score:
                                        best_score=score
                                        best={"rsi_buy_floor":rb,"rsi_sell_ceiling":rs,"sl_mult":slm,"tp_mult":tpm,
                                              "ema_fast":ef,"ema_mid":em,"ema_slow":es,"atr_n":an,"rsi_n":int(search_grid["rsi_n"][0])}
    return best
