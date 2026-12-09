"""Exact historical replay, six source recipes, no refit."""
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from config.settings import DATA_FILE
from core.training.engine import train_experiment,frame_hash
from core.training.split_manager import shared_split,PARTS
from services.dataset_service import save_pair,load_pair,digest
from services.model_storage import save_run
from services.prediction_service import (open_model,recover_source,verify_saved_partition,
    save_prediction,read_prediction,history,trash_prediction)
from core.prediction.engine import validate,predict

class PredictionReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        cls.raw=pd.read_csv(DATA_FILE,low_memory=False).sample(1000,random_state=17).sort_index()
        cls.folder=save_pair(cls.raw,cls.raw,{},[],[],DATA_FILE.name,digest(DATA_FILE),True,cls.root/'processed',encoding=True,scaling=True,split_root=cls.root/'splits')
        cls.a,cls.b,cls.meta,_=load_pair(cls.folder)
        cls.sid,cls.parts=shared_split(cls.raw,cls.b,cls.meta,sample_limit=700,root=cls.root/'splits')
        cls.features=['hotel','lead_time','adults','previous_cancellations']
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def make(self,kind='encoded_scaled',alg='Decision Tree',params=None):
        df={'raw':self.raw,'clean36':self.a}.get(kind,self.b)
        source={'kind':kind,'folder':self.folder.name,'name':kind,'common_hash':frame_hash(self.b)}
        prefix='raw' if kind=='raw' else 'clean';ids={k:self.parts[prefix+'_'+k] for k in PARTS}
        r=train_experiment(df,self.features,alg,params or {},source=source,experiment_mode='standard' if kind in ('raw','clean36') else 'official',sample_limit=700,shared_ids=ids,shared_split_id=self.sid)
        rid=save_run(r,kind+' '+alg,root=self.root/'models');return open_model(rid,self.root/'models'),df
    def test_all_six_sources_five_algorithms(self):
        for kind in ('raw','clean36','clean34','encoded','scaled','encoded_scaled'):
            for alg,params in [('Logistic Regression',{'max_iter':500}),('KNN',{'n_neighbors':5}),('Decision Tree',{'max_depth':5}),('Random Forest',{'n_estimators':9,'max_depth':5}),('SVM',{'variant':'LinearSVC','max_iter':5000})]:
                with self.subTest(kind=kind,alg=alg):
                    r,df=self.make(kind,alg,params);recovered=recover_source(r,[self.raw],self.root/'processed')
                    with patch.object(r['pipeline'],'fit',side_effect=AssertionError('No fit')),patch.object(r['pipeline'].named_steps['model'],'fit',side_effect=AssertionError('No fit')):
                        for part in ('Training','Testing','All'):
                            _,x,p,a,original=verify_saved_partition(r,recovered,part)
                            ids=r['ids'][{'Training':'train','Testing':'test'}[part]] if part!='All' else df.index.to_numpy()
                            np.testing.assert_array_equal(p['STT gốc'],ids+1);self.assertEqual(len(p),len(ids));self.assertEqual(a['n'],len(ids));self.assertEqual(x.columns.tolist(),self.features)
                            if part!='All':self.assertAlmostEqual(a['F1-score'],r['metrics'][part]['F1-score'])
                        f=df.loc[r['ids']['test'][:5],self.features].reset_index(drop=True);x,_,valid=validate(f,r['schema'],r['pipeline']);self.assertTrue(valid.all());self.assertEqual(len(predict(r['pipeline'],x)),5)
    def test_reject_wrong_source_and_split(self):
        r,df=self.make();bad=df.copy();bad.loc[bad.index[0],'lead_time']+=1
        with self.assertRaises(ValueError):verify_saved_partition(r,bad,'Testing')
        with self.assertRaises(ValueError):recover_source(r,[bad],self.root/'missing',self.root/'missing.csv')
        with self.assertRaises(ValueError):verify_saved_partition(r,df,'Validation')
        r['ids']['test']=r['ids']['test'][1:]
        with self.assertRaises(ValueError):verify_saved_partition(r,df,'Testing')
    def test_save_replay_ids_and_labels(self):
        r,df=self.make();_,x,p,a,o=verify_saved_partition(r,df,'Testing');p['Nhãn thực tế']=o['is_canceled'];p['Đúng']=p['Nhãn dự đoán']==p['Nhãn thực tế'];base=self.root/'hist'
        pid=save_prediction(r,x,p,'Testing',a,root=base);files=read_prediction(pid,base);self.assertIn('STT gốc',files['predictions.csv'].decode('utf-8-sig'));self.assertEqual(history(base)[0]['mode'],'Testing');trash_prediction(pid,base);self.assertFalse(history(base))
