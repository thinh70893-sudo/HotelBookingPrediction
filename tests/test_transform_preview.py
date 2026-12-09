import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from core.preprocessing.transform_preview import preview_transform
from core.preprocessing import workflow as w
from core.training.pipeline import build_pipeline
from core.training.engine import partition, BLOCKED
from config.settings import DATA_FILE
from services.dataset_service import digest


class TransformPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(DATA_FILE, low_memory=False)
        cls.sha = digest(DATA_FILE)

    def test_official_transformers_on_full_csv(self):
        df = self.raw
        split = partition(df)
        features = [c for c in df if c not in BLOCKED]
        fit = df.iloc[split['fit']][features]
        p, _ = build_pipeline(features, 'Logistic Regression', {})
        prep = p.named_steps['preprocess'].fit(fit)
        for kind, step in [('encoding','encode'),('scaling','scale')]:
            preview = preview_transform(df, {}, kind=kind)
            self.assertEqual(preview['fit_rows'], len(fit))
            self.assertEqual(preview['features'], len(features))
            self.assertFalse(set(preview['before']) & BLOCKED)
            for c, before in preview['before'].items():
                i = features.index(c)
                col = prep.named_transformers_[f'f{i}']
                self.assertIsInstance(col.named_steps[step], OneHotEncoder if kind=='encoding' else StandardScaler)
                expected = col.transform(fit.head(10)[[c]])
                if hasattr(expected,'toarray'):expected=expected.toarray()
                actual = preview['after'][c].iloc[:,1:].to_numpy()
                np.testing.assert_allclose(actual,expected)
                np.testing.assert_array_equal(before['STT gốc'],fit.index[:10]+1)
            if kind=='encoding':self.assertEqual(preview['output_count'], len(prep.get_feature_names_out()))
        self.assertEqual(digest(DATA_FILE),self.sha)

    def test_preview_fit_only_and_config(self):
        df=pd.DataFrame({'hotel':['A','B','A','B','C','D'],'lead_time':[1.,np.nan,3.,5.,999.,1000.], 'is_canceled':[0,1,0,1,0,1], 'name':['private']*6,'reservation_status':['Canceled']*6})
        altered=df.copy();altered.loc[4:,'lead_time']=1000000;altered.loc[4:,'hotel']='UNSEEN'
        config={'missing':{'lead_time':{'method':'Mean'}},'encoding':{'hotel':{'method':'Frequency'}},'scaling':{'lead_time':{'method':'Min-Max'}}}
        with patch('core.preprocessing.transform_preview.partition',return_value={'fit':np.arange(4)}):
            for kind in ('encoding','scaling'):
                a=preview_transform(df,config,kind=kind);b=preview_transform(altered,config,kind=kind)
                pd.testing.assert_frame_equal(a['details'],b['details'])
                for c in a['after']:pd.testing.assert_frame_equal(a['after'][c],b['after'][c])
                if kind=='encoding':self.assertEqual(list(a['after']['hotel']),['STT gốc','hotel_A','hotel_B'])
                else:
                    np.testing.assert_allclose(a['after']['lead_time']['Giá trị chuẩn hóa'],StandardScaler().fit_transform([[1.],[3.],[3.],[5.]]).ravel())

    def test_nine_steps_undo_and_immutable_preview(self):
        raw=self.raw.sample(1000,random_state=42);p=w.start(raw)
        for _ in range(6):w.advance(p)
        self.assertEqual(len(w.STEPS),9)
        for step in (6,7):
            self.assertEqual(p['step'],step)
            with self.assertRaises(ValueError):w.advance(p,[({'kind':'drop_rows','indices':[raw.index[0]]},None,'forbidden')])
            w.advance(p,[(None,None,'read only')])
            self.assertIs(p['df'],raw);self.assertEqual(p['actions'],[])
        self.assertEqual(p['step'],8)
        with self.assertRaises(ValueError):w.advance(p)
        w.back(p);self.assertEqual(p['step'],7);w.back(p);self.assertEqual(p['step'],6)
        self.assertIs(p['df'],raw)

if __name__=='__main__':unittest.main()
