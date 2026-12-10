import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('pilot_judge',Path(__file__).with_name('judge.py'))
judge=importlib.util.module_from_spec(spec);spec.loader.exec_module(judge)

class ScoringTest(unittest.TestCase):
    def records(self):
        return [{'control':'normal','budget_cycles':b,'ok':True,'accuracy':a} for b,a in zip(judge.BUDGETS,[0.1,0.55,1.0]) for _ in range(3)]
    def test_auc_weights(self):
        points,score=judge.score_points(self.records(),[1,2,3]);self.assertAlmostEqual(score,50.0)
    def test_one_failed_episode_zeroes_budget(self):
        records=self.records();records[3]['ok']=False
        points,score=judge.score_points(records,[1,2,3]);self.assertFalse(points[1]['valid']);self.assertAlmostEqual(score,25.0)
    def test_missing_episode_zeroes_budget(self):
        records=self.records();records.pop()
        points,score=judge.score_points(records,[1,2,3]);self.assertFalse(points[2]['valid']);self.assertAlmostEqual(score,25.0)

if __name__=='__main__':unittest.main()
