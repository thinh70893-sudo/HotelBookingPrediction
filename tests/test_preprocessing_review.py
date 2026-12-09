"""Menu 02 review: selected outputs, exact saved bytes and full pagination."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from config.settings import DATA_FILE
from core.data.data_dictionary import LEAK
from core.training.split_manager import shared_split
from services.dataset_service import csv_catalog,digest,load_pair,save_pair,verify_export,versions
from services.preprocessing_review_service import ReviewExport,review_choices
from services.transform_export_service import VARIANTS,export_variants

class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=pd.read_csv(DATA_FILE,low_memory=False).sample(1500,random_state=42).sort_index()
        cls.sha=digest(DATA_FILE)
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'processed';self.splits=Path(self.temp.name)/'splits'
    def draft(self,enc=True,scale=True,raw=None,cfg=None,leak=None):
        raw=self.raw if raw is None else raw
        stage=ReviewExport(raw,raw,cfg or {},[],[],DATA_FILE.name,self.sha,sorted(LEAK) if leak is None else leak,enc,scale,self.root,self.splits)
        self.addCleanup(stage.close);return stage
    def test_choices(self):
        for enc,scale,expected in [(False,False,[]),(True,False,['encoded']),(False,True,['scaled']),(True,True,list(VARIANTS))]:
            self.assertEqual(list(review_choices(enc,scale)),['clean36','clean34',*expected])
        self.assertIn('clean35',review_choices(True,True,['reservation_status']))
    def test_lazy_preview_and_cleanup(self):
        stage=self.draft();self.assertEqual(versions(self.root),[]);self.assertEqual(stage.variants,{})
        with self.assertRaises(ValueError):stage.ensure(['bad'])
        stage.ensure(['encoded_scaled']);self.assertEqual(set(stage.variants),{'encoded_scaled'})
        for k in ('encoded','scaled'):self.assertFalse((stage.folder/VARIANTS[k][0]).exists())
        self.assertEqual(versions(self.root),[])
        with patch('services.preprocessing_review_service.export_variants',side_effect=AssertionError('Re-export')):stage.ensure(['encoded_scaled'])
        work=stage.work;stage.close();self.assertFalse(work.exists())
    def test_publish_exact_bytes_and_only_missing_variants(self):
        stage=self.draft();stage.ensure(['scaled']);stage.ensure(['encoded_scaled'])
        prior={k:digest(stage.folder/stage.entry(k)['filename']) for k in ('clean36','clean34','scaled','encoded_scaled')}
        with self.assertRaises(ValueError):stage.publish(False,True)
        with self.assertRaises(ValueError):stage.publish(True,False)
        self.assertEqual(versions(self.root),[])
        with patch('services.preprocessing_review_service.export_variants',wraps=export_variants) as mock:
            folder=stage.publish(True,True);self.assertEqual(mock.call_count,1);self.assertEqual(mock.call_args.kwargs['only_kinds'],['encoded'])
        self.assertTrue(stage.closed);self.assertEqual(versions(self.root),[folder]);self.assertEqual(len(csv_catalog(folder)),5)
        for k in ('clean36','clean34',*VARIANTS):
            e,p=verify_export(folder,k);actual=pd.read_csv(p,low_memory=False);self.assertEqual(actual.shape,(len(self.raw),e['columns']));np.testing.assert_array_equal(actual.is_canceled,self.raw.is_canceled)
            if k in prior:self.assertEqual(digest(p),prior[k])
        _,b,m,_=load_pair(folder);info=json.loads((folder/'transform_metadata.json').read_text(encoding='utf-8'));sid,ids=shared_split(self.raw,b,m,root=self.splits);self.assertEqual(sid,info['split_id'])
        with np.load(folder/'transform_fit_ids.npz') as z:
            for k in z.files:np.testing.assert_array_equal(z[k],ids['clean_'+k])
        self.assertEqual(digest(DATA_FILE),self.sha)
    def test_page_and_filter(self):
        stage=self.draft();stage.ensure(['encoded']);df=pd.read_csv(stage.folder/stage.entry('encoded')['filename'],low_memory=False,float_precision='round_trip')
        last=stage.page('encoded',15,100,['lead_time','is_canceled']);self.assertEqual(last.index.tolist(),self.raw.index[-100:].tolist());np.testing.assert_allclose(last.lead_time,df.lead_time.iloc[-100:])
        ids=stage.filter_positions('encoded','STT gốc',str(int(self.raw.index[-1])+1));self.assertEqual(ids.tolist(),[len(df)-1]);self.assertEqual(stage.page('encoded',1,50,['is_canceled'],ids).index.tolist(),[self.raw.index[-1]])
        column=next(c for c in df if c.startswith('hotel_'));matches=stage.filter_positions('encoded',column,'1');self.assertEqual(matches.tolist(),np.flatnonzero(df[column].eq(1)).tolist());page=stage.page('encoded',2,50,[column,'is_canceled'],matches);self.assertEqual(page.index.tolist(),self.raw.index[matches[50:100]].tolist());self.assertTrue(page[column].eq(1).all())
        self.assertTrue(stage.page('encoded',1,50,['is_canceled'],np.array([],dtype=int)).empty)
    def test_matches_existing_export_with_learned_cleaning(self):
        raw=self.raw.copy();raw.loc[raw.index[0],'children']=np.nan;cfg={'missing':{'children':{'method':'Mode'}},'outliers':{'lead_time':{'method':'Capping','detection':'IQR','factor':1.5}}}
        stage=self.draft(raw=raw,cfg=cfg,leak=['reservation_status']);stage.ensure(['encoded']);stage.ensure(['scaled','encoded_scaled'])
        direct=save_pair(raw,raw,cfg,[],[],DATA_FILE.name,self.sha,True,root=Path(self.temp.name)/'direct',leak_selection=['reservation_status'],encoding=True,scaling=True,split_root=Path(self.temp.name)/'direct_splits',materialize=True)
        for k in stage.choices:
            _,expected=verify_export(direct,k);self.assertEqual(digest(stage.folder/stage.entry(k)['filename']),digest(expected),k)
        self.assertFalse(stage.page('clean34',1,100,['children']).children.isna().any());folder=stage.publish(True,True);load_pair(folder);self.assertEqual(len(csv_catalog(folder)),6)
    def test_publish_choices(self):
        for enc,scale,expected in [(False,False,[]),(True,False,['encoded']),(False,True,['scaled'])]:
            stage=self.draft(enc,scale);folder=stage.publish(True,True);self.assertEqual({x['kind'] for x in csv_catalog(folder)},{'clean36','clean34',*expected})

if __name__=='__main__':unittest.main()
