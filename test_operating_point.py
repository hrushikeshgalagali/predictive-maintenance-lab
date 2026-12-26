import unittest
import numpy as np
from maintenance import dataset
from operating_point import split_groups, point, select_threshold, perturb, run

class TestOperatingPoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result=run()

    def test_group_isolation(self):
        x,y,g=dataset()
        a,b,c=split_groups(x,y,g)
        self.assertEqual([len(set(g[i])) for i in (a,b,c)],[36,12,12])
        self.assertEqual(len(set(np.concatenate([a,b,c]))),len(x))
        self.assertFalse(set(g[a]) & set(g[b]))
        self.assertFalse(set(g[a]) & set(g[c]))
        self.assertFalse(set(g[b]) & set(g[c]))

    def test_cost_and_equality(self):
        p=point([0,0,1,1],[.1,.7,.5,.3],.5)
        self.assertEqual([p[k] for k in ("tn","fp","fn","tp")],[1,1,1,1])
        self.assertEqual(p["cost"],6)
        self.assertEqual(p["recall"],.5)

    def test_threshold_selection_and_tie(self):
        p=select_threshold([0,1],[.1,.8])
        self.assertEqual(p["threshold"],.8)
        self.assertEqual(p["cost"],0)

    def test_invalid_inputs(self):
        for y,s,t in [([],[],.5),([0],[1,2],.5),([1],[np.nan],.5),
                      ([2],[.5],.5),([0],[1.1],.5),([0],[.5],1.1)]:
            with self.assertRaises(ValueError):point(y,s,t)
        with self.assertRaises(ValueError):point([0],[.5],.5,fn_cost=-1)

    def test_shift_is_deterministic_and_nonmutating(self):
        x=np.ones((10,3)); x0=x.copy()
        np.testing.assert_allclose(perturb(x),perturb(x))
        np.testing.assert_array_equal(x,x0)
        self.assertFalse(np.array_equal(perturb(x),x))

    def test_selected_on_validation_only(self):
        r=self.result; v=r["validation_selected"]
        self.assertEqual(v["cost"],min(p["cost"] for p in r["validation_curve"]))
        self.assertEqual(v["threshold"],r["test_selected"]["threshold"])
        self.assertEqual(v["threshold"],r["shifted_test_selected"]["threshold"])
        for k in ("test_default","test_selected","shifted_test_selected"):
            self.assertEqual(sum(r[k][i] for i in ("tn","fp","fn","tp")),1200)
        for k in ("test_score_quality","shifted_score_quality"):
            self.assertTrue(all(0<=v<=1 for v in r[k].values()))

if __name__=="__main__":unittest.main()
