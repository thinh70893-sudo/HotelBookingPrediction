import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from config.settings import DATA_FILE
from core.training.engine import train_experiment
from core.comparison.evaluation_charts import roc_figure
from core.selection.analysis import importance
from services.model_storage import save_run,write_json
from services.comparison_service import build_comparison,save_comparison,list_comparisons
from services.comparison_history_service import read_archive,read_paired,delete_comparison
from services.best_model_service import verified_comparison,verify_candidate,activate,load_active
from services.history_service import read_run,load_pipeline

class ComparisonHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();base=Path(cls.temp.name);cls.models=base/'models';cls.comps=base/'comparisons';cls.best=base/'best'
        cls.df=pd.read_csv(DATA_FILE,low_memory=False);features=['hotel','lead_time','adults','children','previous_cancellations','reserved_room_type']
        cls.ids=[save_run(train_experiment(cls.df,features,alg,params,sample_limit=1000),alg,root=cls.models) for alg,params in [('Logistic Regression',{'max_iter':1000}),('Decision Tree',{'max_depth':5})]]
        cls.result=build_comparison(cls.ids,cls.models,mode='performance')
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_snapshot_read_without_models_or_metric_recalculation(self):
        cid=save_comparison(self.result,'History',root=self.comps)
        with patch('joblib.load',side_effect=AssertionError('no loading')),patch('core.comparison.diagnostics.roc_points',side_effect=AssertionError('no recalculation')):
            arc=read_archive(cid,self.comps)
        self.assertEqual([m['run_id'] for m in arc['models']],self.ids)
        self.assertEqual(set(arc['roc']),{'Training','Testing','Validation'})
        pd.testing.assert_frame_equal(arc['metrics'],self.result['metrics'],check_exact=False,atol=1e-12)
        entries=[(f"{i+1}. {r['metadata']['algorithm']} · {r['metadata']['name']}",r) for i,r in enumerate(self.result['runs'])]
        import plotly.io as pio
        for part,fig in arc['roc'].items():
            expected=roc_figure(entries,part)[0]
            self.assertEqual(__import__("json").loads(pio.to_json(fig)),__import__("json").loads(pio.to_json(expected)))
        self.assertIsNotNone(read_paired(cid,'test',self.comps))
    def test_optional_diagnostics_are_saved(self):
        rid=self.ids[0];run=read_run(rid,self.models);f,info=importance(run,load_pipeline(rid,self.models),self.df,50,2)
        cid=save_comparison(self.result,'Diagnostics',root=self.comps,diagnostics={'importance':f,'importance_info':{'run_id':rid,**info}})
        arc=read_archive(cid,self.comps);self.assertEqual(arc['importance_info']['run_id'],rid);pd.testing.assert_frame_equal(arc['importance'],f,check_exact=False,atol=1e-12)
    def test_deletion_is_recoverable_and_does_not_touch_runs(self):
        cid=save_comparison(self.result,'Delete',root=self.comps);before=[(self.models/r/'pipeline.joblib').read_bytes() for r in self.ids]
        dest=delete_comparison(cid,self.comps,self.best);self.assertTrue(dest.is_dir());self.assertNotIn(cid,[r['comparison_id'] for r in list_comparisons(self.comps)])
        self.assertEqual(before,[(self.models/r/'pipeline.joblib').read_bytes() for r in self.ids])
        with self.assertRaises(ValueError):read_archive(cid,self.comps)
        with self.assertRaises(ValueError):delete_comparison('../models',self.comps,self.best)
    def test_legacy_report(self):
        cid=save_comparison(self.result,'Legacy',root=self.comps)
        for p in (self.comps/cid).glob('roc_*.json'):p.unlink()
        arc=read_archive(cid,self.comps);self.assertEqual(arc['roc'],{});self.assertIn('auc',arc);self.assertEqual(len(arc['metrics']),6)
    def test_best_model_evidence_is_protected(self):
        cid=save_comparison(self.result,'Best',root=self.comps);ctx=verified_comparison(cid,self.models,self.comps);rid=ctx['recommendation']['recommended_run_ids'][0];candidate=verify_candidate(ctx,rid,self.models)
        a=activate(ctx,candidate,'Validation winner',True,self.best,self.models,self.comps)
        with self.assertRaises(ValueError):delete_comparison(cid,self.comps,self.best)
        self.assertEqual(load_active(self.best,self.models)[0],a)
