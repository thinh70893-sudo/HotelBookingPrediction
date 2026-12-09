import copy, tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from config.settings import DATA_FILE
from core.data.data_dictionary import PRIVATE, LEAK, REVIEW
from core.features.analysis import (analyze, candidates, partitions, ranking_signature,
    ranked_eligible, top_k_features, training_candidates)
from core.training.engine import id_hash, train_experiment
from core.training.pipeline import ALGORITHMS, build_pipeline
from services.model_storage import save_run
from services.comparison_service import build_comparison

class Menu4TopKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=pd.read_csv(DATA_FILE,low_memory=False)
        cls.settings={'test':20,'val':20,'seed':42,'grouped':True,'limit':1200}
        cls.source={'kind':'raw','experiment_mode':'standard','name':DATA_FILE.name}
        cls.sid,cls.ids=partitions(cls.df,cls.source,None,cls.settings)
        cls.eligible=training_candidates(cls.df)

    def test_eligibility_and_bounds(self):
        self.assertFalse(set(self.eligible)&(PRIVATE|LEAK|REVIEW|{'is_canceled'}))
        self.assertTrue(LEAK<=set(training_candidates(self.df,'leakage_a')))
        for method in ('Pearson','Spearman','Mutual Information'):
            _,rank=analyze(self.df,self.ids['fit'],candidates(self.df),method)
            z=ranked_eligible(rank,self.eligible)
            chosen=top_k_features(rank,self.eligible,3)
            self.assertEqual(set(chosen),set(z.iloc[:3]['Thuộc tính']))
            self.assertEqual(chosen,[c for c in self.eligible if c in chosen])
            if method!='Mutual Information':self.assertNotIn('hotel',z['Thuộc tính'].tolist())
            for k in (0,len(z)+1,1.5,True):
                with self.assertRaises(ValueError):top_k_features(rank,self.eligible,k)

    def test_ranking_context(self):
        f=candidates(self.df);args=(self.df,self.source,'raw',self.settings,'Pearson',f)
        sig=ranking_signature(*args)
        self.assertNotEqual(sig,ranking_signature(self.df,self.source,'raw',{**self.settings,'seed':43},'Pearson',f))
        self.assertNotEqual(sig,ranking_signature(self.df,self.source,'raw',self.settings,'Spearman',f))
        self.assertNotEqual(sig,ranking_signature(self.df,self.source,'other',self.settings,'Pearson',f))
        changed=self.df.copy();changed.loc[changed.index[0],'lead_time']+=1
        self.assertNotEqual(sig,ranking_signature(changed,*args[1:]))

    def test_all_and_top_k_comparison(self):
        _,rank=analyze(self.df,self.ids['fit'],candidates(self.df),'Pearson')
        top=top_k_features(rank,self.eligible,3)
        with tempfile.TemporaryDirectory() as root:
            run_ids=[]
            for f in (self.eligible,top):
                run=train_experiment(self.df,f,'Decision Tree',{'max_depth':4},source=self.source,sample_limit=1200)
                self.assertEqual(run['metadata']['split_hashes'],{p:id_hash(ids) for p,ids in self.ids.items()})
                run['metadata']['feature_selection']={'mode':'all' if f==self.eligible else 'top','k':len(f),'fit_hash':id_hash(self.ids['fit'])}
                if f==top:run['metadata']['feature_selection'].update(method='Pearson',selection_id='TOPK_test_3')
                self.assertEqual(list(run['pipeline'].feature_names_in_),f)
                run_ids.append(save_run(run,'Menu04 test',root=Path(root)))
            r=build_comparison(run_ids,Path(root),feature_selection=True)
            self.assertTrue(r['research']['valid'],r['research']['errors'])

    def test_all_five_algorithms_accept_top_k(self):
        _,rank=analyze(self.df,self.ids['fit'],candidates(self.df),'Mutual Information')
        top=top_k_features(rank,self.eligible,3)
        for alg in ALGORITHMS:
            params={'n_neighbors':3} if alg=='KNN' else {'n_estimators':10,'max_depth':4} if alg=='Random Forest' else {'max_depth':4} if alg=='Decision Tree' else {'max_iter':5000} if alg=='SVM' else {'max_iter':1000}
            run=train_experiment(self.df,top,alg,params,source=self.source,sample_limit=1200)
            self.assertEqual(list(run['pipeline'].feature_names_in_),top)
            self.assertEqual(run['metadata']['split_hashes']['fit'],id_hash(self.ids['fit']))
