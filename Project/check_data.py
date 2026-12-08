"""Check observed-sales proxy and chronological splits; export diagnostics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from preprocess import START, TRAIN_END, VAL_END, END, SPLIT_COUNTS
from inventory import ACTIONS, CAPACITY


def validate(df):
    required={'date','store_id','product_id','weekday','raw_sales','demand','split'}
    if not required.issubset(df.columns) or df[list(required)].isna().any().any():
        raise ValueError('Missing columns/values; run M5 preprocessing.')
    dates=pd.to_datetime(df.date,errors='raise')
    if not np.array_equal(dates.to_numpy(),pd.date_range(START,END).to_numpy()):
        raise ValueError('Dates not consecutive/sorted or wrong study range.')
    if df.store_id.nunique()!=1 or df.product_id.nunique()!=1 or not str(df.product_id.iloc[0]).startswith('HOUSEHOLD_'):
        raise ValueError('Expected one SKU.')
    if not np.array_equal(dates.dt.day_of_week,df.weekday):
        raise ValueError('Weekday mismatch.')
    expected=np.where(dates<TRAIN_END,'train',np.where(dates<VAL_END,'val','test'))
    if not np.array_equal(expected,df.split) or df.split.value_counts().to_dict()!=SPLIT_COUNTS:
        raise ValueError('Incorrect split.')
    raw=df.raw_sales.to_numpy(float); d=df.demand.to_numpy(float)
    if not np.isfinite(raw).all() or not np.isfinite(d).all() or (raw<0).any() or (raw!=np.floor(raw)).any():
        raise ValueError('Invalid sales/demand.')
    scale=raw[df.split=='train'].mean()
    if scale<=0 or not np.allclose(d,raw/scale,rtol=1e-9,atol=1e-10):
        raise ValueError('Demand must equal raw sales / train mean.')
    return float(scale)


def diagnostics(df, include_test=False):
    rows=[]
    for split in ['train','val']+(['test'] if include_test else []):
        g=df[df.split==split]; d=g.demand
        rows.append(dict(split=split,days=len(g),start=g.date.min(),end=g.date.max(),mean=d.mean(),std=d.std(),p95=d.quantile(.95),maximum=d.max(),zero_rate=(d==0).mean(),above_order_limit_rate=(d>ACTIONS.max()).mean(),above_capacity_rate=(d>CAPACITY).mean(),capacity_only_min_lost_fraction=np.maximum(d-CAPACITY,0).sum()/d.sum() if d.sum() else np.nan,lag1_autocorrelation=d.autocorr(1),lag7_autocorrelation=d.autocorr(7),weekday_mean=g.loc[g.weekday<5,'demand'].mean(),weekend_mean=g.loc[g.weekday>=5,'demand'].mean()))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',type=Path,default=Path('data/processed.csv')); p.add_argument('--out',type=Path,default=Path('data/data_stats.csv')); p.add_argument('--include-test',action='store_true',help='Use only after final evaluation')
    a=p.parse_args(); df=pd.read_csv(a.data); print('Scale:',validate(df)); stats=diagnostics(df,a.include_test); a.out.parent.mkdir(parents=True,exist_ok=True); stats.to_csv(a.out,index=False); print(stats.to_string(index=False)); print('Data checks passed.')
    if stats.iloc[0].above_capacity_rate>.05: print('WARNING: >5% train days exceed capacity. Review assumptions using train only.')
if __name__=='__main__': main()
