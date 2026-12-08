import unittest
from unittest.mock import patch
from zipfile import ZipFile
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from inventory import InventoryEnv,train,greedy,evaluate,STATE_SHAPES,ACTIONS
from preprocess import read_calendar,select_series,SPLIT_COUNTS,TRAIN_END,download
from check_data import validate, diagnostics
from smoke_demo import fixture

class TestInventory(unittest.TestCase):
    def test_transition(self):
        env=InventoryEnv([2.5,1.],[0,1]); env.reset(initial=1.); s,r,done,i=env.step(2)
        self.assertFalse(done); self.assertAlmostEqual(i['sold'],2.); self.assertAlmostEqual(i['lost'],.5); self.assertAlmostEqual(r,-2.7); self.assertEqual(s[2],1)
        _,r,done,i=env.step(4); self.assertTrue(done); self.assertAlmostEqual(i['inventory'],1.); self.assertAlmostEqual(r,-1.2)
    def test_capacity(self):
        env=InventoryEnv([1.],[0]); env.reset(initial=4.8); _,_,_,i=env.step(5); self.assertAlmostEqual(i['order_qty'],.2); self.assertAlmostEqual(i['inventory'],4.)
    def test_training_reproducible(self):
        d=np.ones(50); w=np.arange(50)%7
        for mode in STATE_SHAPES:
            for alg in ['Q-Learning','SARSA']:
                q,h,v=train(d,w,alg,0,episodes=5,state_mode=mode); q2,h2,v2=train(d,w,alg,0,episodes=5,state_mode=mode)
                self.assertEqual(q.shape,STATE_SHAPES[mode]+(len(ACTIONS),)); self.assertEqual(v.sum(),140); np.testing.assert_array_equal(q,q2); np.testing.assert_array_equal(h,h2); np.testing.assert_array_equal(v,v2)
                m,_=evaluate(d,w,greedy(q,v),state_mode=mode,visits=v); self.assertTrue(0<=m['fill_rate']<=1)
    def test_no_future_demand_in_state(self):
        self.assertEqual(InventoryEnv([1,2],[0,1]).reset(),InventoryEnv([10,20],[0,1]).reset())
    def test_unseen_action(self):
        env=InventoryEnv([1.],[0],state_mode='inventory'); state=env.reset(); q=np.zeros((11,6)); v=np.zeros_like(q,int); self.assertEqual(greedy(q,v)(env,state),2); q[state+(4,)]=-10; v[state+(4,)]=1; self.assertEqual(greedy(q,v)(env,state),4)

class TestM5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=TemporaryDirectory(); cls.folder=fixture(Path(cls.tmp.name)); cls.cal=read_calendar(cls.folder/'calendar.csv'); cls.path=cls.folder/'sales_train_evaluation.csv'; cls.df,cls.meta=select_series(cls.path,cls.cal)
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_dates_and_mapping(self):
        self.assertEqual(self.df.split.value_counts().to_dict(),SPLIT_COUNTS); self.assertEqual(self.cal.d.iloc[0],'d_704'); self.assertEqual(self.cal.d.iloc[-1],'d_1941'); self.assertAlmostEqual(validate(self.df),self.meta['scale']); self.assertAlmostEqual(self.df.loc[self.df.split=='train','demand'].mean(),1.)
        raw=pd.read_csv(self.path); row=raw[(raw.store_id==self.meta['store_id'])&(raw.item_id==self.meta['product_id'])].iloc[0]; np.testing.assert_array_equal(self.df.raw_sales,row[self.cal.d.tolist()].to_numpy(int)); self.assertEqual(self.meta['category'],'HOUSEHOLD')
    def test_no_test_leakage(self):
        raw=pd.read_csv(self.path); future=self.cal.loc[self.cal.date>=TRAIN_END,'d'].tolist(); raw[future]=raw[future]*10; path=self.folder/'changed.csv'; raw.to_csv(path,index=False); df,meta=select_series(path,self.cal); self.assertEqual(meta['product_id'],self.meta['product_id']); self.assertEqual(meta['scale'],self.meta['scale']); np.testing.assert_array_equal(df.loc[df.split=='train','demand'],self.df.loc[self.df.split=='train','demand'])
    def test_reject_modified_demand(self):
        df=self.df.copy(); df.loc[df.index[-1],'demand']+=1
        with self.assertRaises(ValueError): validate(df)
    def test_reject_gap(self):
        with self.assertRaises(ValueError): validate(self.df.drop(self.df.index[-3]))
    def test_explicit_item(self):
        df,meta=select_series(self.path,self.cal,store='TX_1',item='HOUSEHOLD_1_001'); self.assertEqual(meta['store_id'],'TX_1'); validate(df)
    def test_calendar_mapping_rejects_wrong_day_id(self):
        cal=pd.read_csv(self.folder/'calendar.csv'); cal.loc[cal.d=='d_704','d']='d_1'
        path=self.folder/'bad_calendar.csv'; cal.to_csv(path,index=False)
        with self.assertRaises(ValueError): read_calendar(path)

    def test_validation_diagnostics_hide_test(self):
        self.assertEqual(set(diagnostics(self.df).split), {'train','val'})
        self.assertEqual(set(diagnostics(self.df, include_test=True).split), {'train','val','test'})

    def test_download_zip_and_cache(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            def fake_run(cmd, check):
                self.assertIn('m5-forecasting-accuracy',cmd)
                self.assertIn('calendar.csv',cmd)
                with ZipFile(Path(cmd[-1])/'calendar.csv.zip','w') as z:
                    z.writestr('calendar.csv','date,d\n2011-01-29,d_1\n')
            with patch('preprocess.shutil.which',return_value='kaggle'), patch('preprocess.subprocess.run',side_effect=fake_run) as run:
                path=download('calendar.csv',folder)
                self.assertEqual(path.read_text(),'date,d\n2011-01-29,d_1\n')
                self.assertEqual(download('calendar.csv',folder),path)
                self.assertEqual(run.call_count,1)
            with self.assertRaises(FileNotFoundError): download('sales_train_evaluation.csv',folder,offline=True)

if __name__=='__main__': unittest.main()
