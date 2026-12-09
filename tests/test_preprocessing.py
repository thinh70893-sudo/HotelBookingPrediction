import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from core.preprocessing import engine as e

class TestPreprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=pd.read_csv(Path(__file__).resolve().parents[1]/'data'/'hotel_booking.csv')
    def test_missing(self):
        r=e.missing_report(self.df).set_index('Thuộc tính')['Số ô thiếu']; self.assertEqual(int(r.sum()),129425);self.assertEqual(r.loc[['children','country','agent','company']].tolist(),[4,488,16340,112593])
    def test_quality(self):
        r,m=e.quality_report(self.df);self.assertEqual(len(r),36);self.assertEqual(len(m),36);self.assertEqual(r['Sai miền/kiểu'].sum(),0)
        f=pd.DataFrame({'is_canceled':[0,2,'bad',None],'adults':[1,-1,1.5,2],'arrival_date_month':['January','bad','May','June']})
        r,m=e.quality_report(f);self.assertEqual(m['is_canceled'].sum(),2);self.assertEqual(m['adults'].sum(),2)
    def test_duplicates(self):
        rows,n,g=e.duplicate_report(self.df,[c for c in self.df if c not in e.PRIVATE]);self.assertEqual((len(rows),n,g),(40165,31994,8171));self.assertEqual(e.duplicate_report(self.df,list(self.df))[1:],(0,0))
    def test_outliers(self):
        r=e.outlier_report(self.df,'IQR',1.5).set_index('Thuộc tính');self.assertEqual(len(r),13);self.assertEqual(r.loc['lead_time','Số ngoại lai'],3005);self.assertEqual(r.loc['adr','Số ngoại lai'],3793);self.assertEqual(r.loc['adults','Ngưỡng trên'],2)
        for method in ['Z-score','Percentile']:self.assertEqual(len(e.outlier_report(self.df,method,3)),13)
    def test_business(self):
        r=e.business_masks(self.df);self.assertEqual([int(r[k].sum()) for k in ['Tổng số khách = 0','Tổng số đêm = 0','Giá phòng âm']],[180,715,1])
    def test_leakage(self):
        t=e.leakage_evidence(self.df,'reservation_status').set_index('reservation_status');self.assertEqual(int(t.loc['Check-Out','0']),75166);self.assertEqual(int(t.loc['Canceled','1']),43017);self.assertEqual(int(t.loc['No-Show','1']),1207);self.assertFalse(set(e.eligible(self.df))&e.BLOCKED)
    def test_reversible_actions(self):
        f=self.df.head(20).copy();before=f.copy(deep=True);actions=[{'kind':'fill','column':'company','value':'No_Company'},{'kind':'drop_rows','indices':[0,2]},{'kind':'drop_columns','columns':['reservation_status','reservation_status_date']}]
        out=e.replay(f,actions);self.assertEqual(out.shape,(18,34));self.assertEqual(out['company'].isna().sum(),0);self.assertNotIn(0,out.index);pd.testing.assert_frame_equal(f,before);pd.testing.assert_frame_equal(e.replay(f,actions[:1]),e.apply_action(f,actions[0]))
        with self.assertRaises(ValueError):e.apply_action(f,{'kind':'drop_columns','columns':['is_canceled']})
        with self.assertRaises(ValueError):e.apply_action(f,{'kind':'drop_rows','indices':list(f.index)})
    def test_missing_preview(self):
        s=pd.Series([0,0,1,None]);self.assertEqual(e.fit_missing(s,'Mode'),0);self.assertEqual(e.fit_missing(s,'Median'),0);self.assertAlmostEqual(e.fit_missing(s,'Mean'),1/3);self.assertTrue(pd.isna(s.iloc[-1]))
    def test_encoding(self):
        s=pd.Series(['A','B','A','Z',None],name='hotel');m=e.encoding_map(s.iloc[:3],'One-Hot');out=e.encode_page(s,m,'One-Hot');self.assertEqual(out.values.tolist(),[[1,0],[0,1],[1,0],[0,0],[0,0]])
        m=e.encoding_map(s.iloc[:3],'Binary Mapping');self.assertEqual(e.encode_page(s,m,'Binary Mapping').iloc[:,0].tolist(),[0,1,0,-1,-1]);self.assertAlmostEqual(e.encoding_map(s.iloc[:3],'Frequency')['A'],2/3)
    def test_scaling(self):
        s=pd.Series([0,50,100,150,200]);p=e.scale_params(s.iloc[:3],'Min-Max');self.assertEqual(e.scale_values(s,p).tolist(),[0,.5,1,1.5,2]);self.assertEqual(e.scale_params(pd.Series([2,2]),'Standard'),(2.,1.,True))
        for method in ['Standard','Robust']:self.assertTrue(np.isfinite(e.scale_values(s,e.scale_params(s,method))).all())
    def test_reference(self):
        s=self.df.head(100);r=e.reference(s);self.assertEqual(len(r),80);pd.testing.assert_frame_equal(r,e.reference(s));self.assertEqual(len(set(r.index)&set(s.index)),80)
    def test_semantic_mapping(self):
        f=pd.DataFrame({'meal':['Undefined','SC','BB'],'is_canceled':[0,1,0]});o=e.apply_action(f,{'kind':'map','column':'meal','mapping':{'Undefined':'SC'}});self.assertEqual(o.meal.tolist(),['SC','SC','BB']);self.assertEqual(f.meal.iloc[0],'Undefined')

if __name__=='__main__':unittest.main()
