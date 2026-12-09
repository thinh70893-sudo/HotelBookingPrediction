import unittest
from pathlib import Path
import pandas as pd
from core.data.data_loader import read_csv_bytes, schema_report, fingerprint
from core.data.data_statistics import overview, profile, numeric_summary, frequencies, target_distribution, hotel_distribution, mask_private
from core.data.data_dictionary import FIELDS

class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=(Path(__file__).resolve().parents[1]/'data'/'hotel_booking.csv').read_bytes()
        cls.df=read_csv_bytes(cls.raw)
    def test_overview(self):
        o=overview(self.df); self.assertEqual((o['rows'],o['cols'],o['missing'],o['duplicates']),(119390,36,129425,0))
    def test_schema(self):
        self.assertEqual(len(FIELDS),36); self.assertEqual(schema_report(self.df),{'missing':[],'extra':[],'target':True})
        self.assertEqual(len(profile(self.df)),36)
    def test_target(self):
        self.assertEqual(target_distribution(self.df)['Số lượng'].tolist(),[75166,44224,0,0])
        self.assertEqual(hotel_distribution(self.df)['Tổng'].sum(),119390)
    def test_numeric(self):
        p=numeric_summary(self.df['lead_time']).set_index('Chỉ số')['Giá trị']
        self.assertEqual(p['Trung vị (50%)'],69); self.assertEqual(p['Ngoại lai IQR'],3005)
    def test_frequency(self):
        f=frequencies(self.df['company']); self.assertEqual(f['Số lượng'].sum(),119390); self.assertEqual(f.loc[f['Loại']=='Thiếu','Số lượng'].sum(),112593)
    def test_privacy(self):
        p=self.df.head(3); masked=mask_private(p); self.assertTrue((masked['email']=='••••••').all()); self.assertFalse((p['email']=='••••••').any())
    def test_invalid_target(self):
        p=pd.DataFrame({'is_canceled':[0,1,None,'x',2]}); self.assertEqual(target_distribution(p)['Số lượng'].tolist(),[1,1,1,2])
    def test_bad_input(self):
        for raw in [b'',b'one\n1\n',b'a,b\n']:
            with self.assertRaises(ValueError): read_csv_bytes(raw)
    def test_fingerprint(self): self.assertEqual(len(fingerprint(self.raw)),64)

if __name__=='__main__': unittest.main()
