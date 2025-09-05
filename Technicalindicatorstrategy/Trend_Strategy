import ccxt
import pandas as pd
import numpy as np
import talib
from datetime import datetime, timedelta

# Hardcoded parameters
FLIP_MULT = 2.88
MAX_STEP_ATR = -0.035
BAND_MULT = 2.17
HOLD_BARS = 0
CHANNEL_RETEST_SIGNAL = True
TREND_FILTER = True
ENTRY_MODE = "Breakout"
ENTRY_DIRECTION = "Long only"
HTF_TIMEFRAME = "2h"  # 120 minutes = 2 hours
ENABLE_HTF_FILTER_LONG = True
SL_ATR_MULTIPLIER_LONG = 0.8
TRAILING_ATR_MULTIPLIER_LONG = 7.7
PROFIT_LOCK_TRIGGER_RR_LONG = 1.8
PROFIT_LOCK_LEVEL_RR_LONG = 0.7

def compute_trend(df, flip_mult, max_step_atr, band_mult, hold_bars):
    df['atr'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=200)
    
    trend = np.nan
    dir_ = 0
    bars_in_trend = 0
    extension = 0
    
    df['trend'] = np.nan
    df['dir'] = np.nan
    df['upper'] = np.nan
    df['lower'] = np.nan
    
    for idx in df.index:
        if pd.isna(df['atr'][idx]):
            continue
        
        atr = df['atr'][idx]
        step_base = atr * 2.52
        max_step = atr * abs(max_step_atr)  # Use abs to make it a positive cap
        trigger = atr * flip_mult
        
        if np.isnan(trend):
            trend = df['close'][idx]
        else:
            start_long = df['close'][idx] > trend + trigger
            start_short = df['close'][idx] < trend - trigger
            flip = (start_long or start_short) and bars_in_trend >= 0
            step_size = min(step_base + 0.0093 * bars_in_trend * atr, max_step)
            
            if flip and extension <= 0:
                trend = df['close'][idx]
                dir_ = 1 if start_long else -1
                bars_in_trend = 1
                extension = hold_bars
            else:
                trend += dir_ * step_size
                bars_in_trend += 1
                extension = max(extension - 1, 0)
        
        df.at[idx, 'trend'] = trend
        df.at[idx, 'dir'] = dir_
        
        upper = trend + atr * band_mult
        lower = trend - atr * band_mult
        df.at[idx, 'upper'] = upper
        df.at[idx, 'lower'] = lower
    
    return df

def get_signals(symbol, timeframe, end_date, lookback):
    exchange = ccxt.binance()
    
    # Fetch main timeframe data
    bars = exchange.fetch_ohlcv(symbol, timeframe, limit=lookback + 300)  # Extra bars for indicator calculation
    df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df.set_index('timestamp', inplace=True)
    
    # Fetch HTF data
    htf_bars = exchange.fetch_ohlcv(symbol, HTF_TIMEFRAME, limit=lookback + 300)
    htf_df = pd.DataFrame(htf_bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    htf_df['timestamp'] = pd.to_datetime(htf_df['timestamp'], unit='ms', utc=True)
    htf_df.set_index('timestamp', inplace=True)
    
    # Compute trend for HTF
    htf_df = compute_trend(htf_df, FLIP_MULT, MAX_STEP_ATR, BAND_MULT, HOLD_BARS)
    
    # Compute trend for main TF
    df = compute_trend(df, FLIP_MULT, MAX_STEP_ATR, BAND_MULT, HOLD_BARS)
    
    # Fill HTF dir into main DF
    df['htf_dir'] = htf_df['dir'].reindex(df.index, method='ffill').fillna(0)
    
    # Compute raw signals based on entry mode
    if ENTRY_MODE == "Original":
        # Approximate crossunder(low, lower)
        df['crossunder_raw'] = (df['low'].shift(1) >= df['lower'].shift(1)) & (df['low'] < df['lower'])
    else:  # "Breakout"
        df['crossunder_raw'] = (df['open'] < df['lower']) & (df['close'] > df['lower'])
    
    df['long_signal'] = df['crossunder_raw'] & (df['dir'] == 1 if TREND_FILTER else True)
    
    # Simulate strategy
    df['buy'] = 0  # Long entry
    df['sell'] = 0  # Long exit
    
    pos = 0
    entry_price = 0
    long_sl = 0
    prev_dir = 0
    
    for idx in df.index:
        if pd.isna(df['atr'][idx]):
            continue
        
        long_condition = df['long_signal'][idx] and CHANNEL_RETEST_SIGNAL and pos == 0 and \
                         (not ENABLE_HTF_FILTER_LONG or df['dir'][idx] == df['htf_dir'][idx]) and \
                         (ENTRY_DIRECTION in ["Long only", "Both"])
        
        if long_condition:
            df.at[idx, 'buy'] = 1
            pos = 1
            entry_price = df['close'][idx]
            long_sl = entry_price - df['atr'][idx] * SL_ATR_MULTIPLIER_LONG
        
        if pos == 1:
            # Check for trend flip close
            if df['dir'][idx] != prev_dir:
                df.at[idx, 'sell'] = 1
                pos = 0
                continue
            
            # Update trailing SL and profit lock
            trailing_point = df['close'][idx] - df['atr'][idx] * TRAILING_ATR_MULTIPLIER_LONG
            long_sl = max(long_sl, trailing_point)
            
            unrealized_profit = df['close'][idx] - entry_price
            sl_distance = df['atr'][idx] * SL_ATR_MULTIPLIER_LONG
            
            if unrealized_profit > sl_distance * PROFIT_LOCK_TRIGGER_RR_LONG:
                lock_point = entry_price + sl_distance * PROFIT_LOCK_LEVEL_RR_LONG
                long_sl = max(long_sl, lock_point)
            
            # Check if SL hit (using low for conservatism)
            if df['low'][idx] <= long_sl:
                df.at[idx, 'sell'] = 1
                pos = 0
        
        prev_dir = df['dir'][idx]
    
    # Return relevant columns for backtest
    return df[['open', 'high', 'low', 'close', 'volume', 'buy', 'sell']]
