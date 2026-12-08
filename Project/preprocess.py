"""M5 wide CSV -> one SKU's observed daily sales (no demand correction)."""
import argparse
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, is_zipfile
import json
from pathlib import Path
import numpy as np
import pandas as pd

COMPETITION = 'm5-forecasting-accuracy'
SOURCE = 'https://www.kaggle.com/competitions/m5-forecasting-accuracy/data'
FILES = ('calendar.csv', 'sales_train_evaluation.csv')
M5_ORIGIN = pd.Timestamp('2011-01-29')
START = pd.Timestamp('2013-01-01')
TRAIN_END = pd.Timestamp('2015-09-01')  # exclusive
VAL_END = pd.Timestamp('2016-01-01')
END = pd.Timestamp('2016-05-22')
SPLIT_COUNTS = {'train': 973, 'val': 122, 'test': 143}
IDS = ['item_id','store_id','cat_id','dept_id','state_id']


def download(name, folder, offline=False):
    """Use the official Kaggle CLI; handle either raw CSV or single-file ZIP."""
    if name not in FILES:
        raise ValueError(f'Unexpected file: {name}')
    path = folder / name
    if path.is_file() and path.stat().st_size > 0:
        return path
    if offline:
        raise FileNotFoundError(f'{path} missing. Download from {SOURCE}.')
    cli = shutil.which('kaggle')
    if cli is None:
        raise RuntimeError('Kaggle CLI not found. Install requirements.txt or manually download the two CSV files.')
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    try:
        with TemporaryDirectory(dir=folder) as work:
            work = Path(work)
            print(f'Downloading {name} from official Kaggle competition ...', flush=True)
            subprocess.run([cli, 'competitions', 'download', '-c', COMPETITION,
                            '-f', name, '-p', str(work)], check=True)
            plain = work / name
            if plain.is_file() and not is_zipfile(plain):
                shutil.copyfile(plain, tmp)
            else:
                archives = [p for p in work.iterdir() if p.is_file() and is_zipfile(p)]
                if len(archives) != 1:
                    raise ValueError('Expected one downloaded CSV or ZIP file.')
                with ZipFile(archives[0]) as z:
                    matches = [n for n in z.namelist() if not n.endswith('/') and Path(n).name == name]
                    if len(matches) != 1:
                        raise ValueError(f'ZIP does not contain exactly one {name}.')
                    with z.open(matches[0]) as src, tmp.open('wb') as dst:
                        shutil.copyfileobj(src, dst)
            if tmp.stat().st_size == 0:
                raise ValueError('Empty download.')
            tmp.replace(path)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f'Kaggle download failed for {name}. Sign in, accept competition rules, and configure Kaggle credentials; or manually download from {SOURCE} to {folder}.') from e
    return path


def read_calendar(path):
    cal = pd.read_csv(path, usecols=['date','d'])
    cal['date'] = pd.to_datetime(cal.date, errors='raise')
    cal = cal[cal.date.between(START, END)].sort_values('date').reset_index(drop=True)
    if not cal.date.equals(pd.Series(pd.date_range(START, END), name='date')) or cal.d.duplicated().any():
        raise ValueError('Calendar dates must cover the complete study period with unique day IDs.')
    expected_days = 'd_' + ((cal.date - M5_ORIGIN).dt.days + 1).astype(str)
    if not cal.d.equals(expected_days.rename('d')):
        raise ValueError('Calendar day IDs do not match the official M5 date mapping.')
    return cal


def select_series(sales_path, cal, store='CA_1', item=None, chunksize=128):
    """Rank using train only: positive-day frequency, mean sales, lexical item ID."""
    days = cal.d.tolist()
    train_days = cal.loc[cal.date < TRAIN_END, 'd'].tolist()
    best = None; candidates = 0; matching = 0; seen = set()
    for chunk in pd.read_csv(sales_path, usecols=IDS+days, chunksize=chunksize,
                             dtype={d:'float64' for d in days}):
        rows = chunk[(chunk.store_id == store) & (chunk.cat_id == 'HOUSEHOLD')]
        if item is not None:
            rows = rows[rows.item_id == item]
        matching += len(rows)
        for _, row in rows.iterrows():
            if row[IDS].isna().any() or row.item_id in seen:
                raise ValueError('Missing or duplicate item/store identifier in eligible rows.')
            seen.add(row.item_id)
            tr = row[train_days].to_numpy(dtype=float)
            if not np.isfinite(tr).all() or (tr<0).any() or (tr!=np.floor(tr)).any():
                continue
            mean = float(tr.mean()); active = float((tr>0).mean())
            if mean < 2 or active < .8:
                continue
            candidates += 1
            key = (-active, -mean, str(row.item_id))
            if best is None or key < best[0]:
                best = (key, row.copy())
    if item is not None and matching != 1:
        raise ValueError(f'Expected exactly one row for {store}/{item}, got {matching}.')
    if best is None:
        raise ValueError('No eligible HOUSEHOLD SKU (train mean >=2, positive days >=80%). Try --store TX_1 or another M5 store.')
    row = best[1]
    raw = row[days].to_numpy(float)
    if not np.isfinite(raw).all() or (raw<0).any() or (raw!=np.floor(raw)).any():
        raise ValueError('Selected series has invalid sales in study period. Inspect source; no imputation.')
    scale = float(raw[cal.date < TRAIN_END].mean())
    split = np.where(cal.date < TRAIN_END,'train',np.where(cal.date < VAL_END,'val','test'))
    out = pd.DataFrame(dict(date=cal.date, store_id=str(row.store_id), product_id=str(row.item_id),
        weekday=cal.date.dt.day_of_week, raw_sales=raw.astype(np.int64), demand=raw/scale, split=split))
    meta = dict(source=SOURCE, sales_file=sales_path.name, store_id=str(row.store_id), product_id=str(row.item_id),
        category=str(row.cat_id), department=str(row.dept_id), state_id=str(row.state_id),
        scale=scale, start=str(START.date()), end=str(END.date()), split_counts=out.split.value_counts().to_dict(),
        eligible_candidates=candidates, selection_rule='HOUSEHOLD; train mean>=2; positive days>=80%; rank by positive-day rate desc, mean desc, item_id asc',
        train_positive_day_rate=-best[0][0], demand_definition='observed_daily_sales_divided_by_train_mean')
    return out,meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store',default='CA_1'); p.add_argument('--item', '--product', dest='item')
    p.add_argument('--raw-dir',type=Path,default=Path('data/raw'))
    p.add_argument('--out',type=Path,default=Path('data/processed.csv'))
    p.add_argument('--offline',action='store_true',help='Use only local raw files')
    a=p.parse_args()
    calendar = download('calendar.csv',a.raw_dir,a.offline)
    sales = download('sales_train_evaluation.csv',a.raw_dir,a.offline)
    out,meta=select_series(sales,read_calendar(calendar),a.store,a.item)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(a.out,index=False); a.out.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(meta,indent=2)); print('Saved',a.out)
    print(out[out.split != 'test'].groupby('split')[['raw_sales','demand']].mean())

if __name__=='__main__': main()
