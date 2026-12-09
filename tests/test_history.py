import tempfile,unittest
from pathlib import Path
import numpy as np,pandas as pd
from core.training.engine import train_experiment
from services.model_storage import save_run
from services.history_service import catalog,read_run,integrity,load_pipeline,update_display,trash_run
from core.visualization.inspection import fitted,linear_table,tree_path,forest_probabilities,neighbors,neighbor_projection,tree_dot,tree_figure,decision_slice
class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=pd.read_csv(Path(__file__).resolve().parents[1]/'data'/'hotel_booking.csv');cls.features=['hotel','lead_time','adults','children','country','agent','adr','previous_cancellations']
    def test_history_and_visualization(self):
        algs=[('Logistic Regression',{'max_iter':1000}),('KNN',{'n_neighbors':7,'weights':'distance'}),('Decision Tree',{'max_depth':6}),('Random Forest',{'n_estimators':12,'max_depth':6}),('SVM',{'variant':'LinearSVC','max_iter':5000}),('SVM',{'variant':'SVC','kernel':'rbf'}),('SVM',{'variant':'SVC','kernel':'linear'})]
        with tempfile.TemporaryDirectory() as tmp:
            for alg,p in algs:
                with self.subTest(alg=alg,p=p):
                    original=train_experiment(self.df,self.features,alg,p,sample_limit=1500);rid=save_run(original,'Kiểm thử',root=tmp);r=read_run(rid,tmp);self.assertTrue(integrity(r)['Đạt'].all());r['pipeline']=load_pipeline(rid,tmp);pipe,pre,m,names=fitted(r);x=r['test_examples'].iloc[[0]];z=pre.transform(x);np.testing.assert_array_equal(pipe.predict(r['test_examples']),original['pipeline'].predict(original['test_examples']));self.assertEqual(len(names),m.n_features_in_)
                    if hasattr(m,'coef_'):
                        f=linear_table(m,names,z);self.assertAlmostEqual(f['Đóng góp'].sum()+m.intercept_[0],m.decision_function(z)[0],places=5)
                    if alg=='SVM':
                        a,b,scores=decision_slice(m,z,0,1,2.,2.);self.assertAlmostEqual(scores[12,12],m.decision_function(z)[0],places=5)
                    if alg=='KNN':
                        f=neighbors(r,z);self.assertAlmostEqual(f.loc[f.Nhãn==1,'Tỷ phần'].sum(),m.predict_proba(z)[0,1]);self.assertEqual(neighbor_projection(r,z).shape,(8,2))
                    if alg in ['Decision Tree','Random Forest']:
                        t=m if alg=='Decision Tree' else m.estimators_[0];self.assertEqual(tree_path(t,z,names).iloc[-1]['Nút'],t.apply(z)[0]);self.assertIn('digraph',tree_dot(t,names,3));fig=tree_figure(t,names,2);fig.savefig(Path(tmp)/'tree.png')
                        if alg=='Random Forest':self.assertAlmostEqual(forest_probabilities(m,z)['P(hủy)'].mean(),m.predict_proba(z)[0,1])
            self.assertEqual(len(catalog(tmp)),7);first=catalog(tmp)[0]['run_id'];update_display(first,'Đã đổi tên','note',tmp);self.assertEqual(read_run(first,tmp)['metadata']['name'],'Đã đổi tên');(Path(tmp)/first/'test_examples.json').unlink();self.assertNotIn('test_examples',read_run(first,tmp));self.assertTrue(integrity(read_run(first,tmp))['Đạt'].all());trash_run(first,tmp);self.assertEqual(len(catalog(tmp)),6)
    def test_invalid_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):read_run('../abc',tmp)
    def test_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=train_experiment(self.df,self.features,'Decision Tree',{'max_depth':4},sample_limit=1000);rid=save_run(r,'test',root=tmp);run=read_run(rid,tmp);run['metrics']['Testing']['Accuracy']=0.;self.assertFalse(integrity(run)['Đạt'].all());(Path(tmp)/rid/'pipeline.joblib').unlink();self.assertNotEqual(catalog(tmp)[0]['status'],'OK')
if __name__=='__main__':unittest.main()
