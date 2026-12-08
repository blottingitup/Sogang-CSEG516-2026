"""Synthetic M5-format fixture for offline tests only; NOT Walmart data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from preprocess import END, M5_ORIGIN, read_calendar, select_series

def fixture(folder):
    folder.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(42)
    dates=pd.date_range(M5_ORIGIN,END); days=[f'd_{i+1}' for i in range(len(dates))]
    calendar_dates=pd.date_range(M5_ORIGIN, END + pd.Timedelta(days=28))
    pd.DataFrame({'date':calendar_dates,'d':[f'd_{i+1}' for i in range(len(calendar_dates))]}).to_csv(folder/'calendar.csv',index=False)
    rows=[]
    for item,store,cat,lam in [('HOUSEHOLD_1_001','CA_1','HOUSEHOLD',10),('HOUSEHOLD_1_002','CA_1','HOUSEHOLD',5),('FOODS_1_001','CA_1','FOODS',30),('HOUSEHOLD_1_001','TX_1','HOUSEHOLD',20)]:
        a=rng.poisson(lam*np.where(dates.day_of_week>=5,1.3,1.)); rows.append(dict(item_id=item,store_id=store,cat_id=cat,dept_id=item.rsplit('_',1)[0],state_id=store[:2],**dict(zip(days,a))))
    pd.DataFrame(rows).to_csv(folder/'sales_train_evaluation.csv',index=False)
    return folder
if __name__=='__main__':
    folder = fixture(Path('demo/raw'))
    df, meta = select_series(folder/'sales_train_evaluation.csv', read_calendar(folder/'calendar.csv'))
    df.to_csv('demo/synthetic_processed.csv', index=False)
    meta['source'] = 'synthetic M5-format fixture; NOT Walmart sales'
    Path('demo/synthetic_processed.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('SYNTHETIC ONLY: demo/synthetic_processed.csv; do not submit as actual M5 results.')
