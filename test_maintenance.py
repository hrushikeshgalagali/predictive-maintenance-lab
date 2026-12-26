import unittest
import numpy as np
from maintenance import *
class Test(unittest.TestCase):
    def test_shape(self):
        x,y,g=dataset(machines=4,samples=10);self.assertEqual(x.shape,(40,3));self.assertEqual(len(set(g)),4)
    def test_training(self):
        model,r=train();self.assertEqual(r["train_machines"]+r["test_machines"],60)
        self.assertEqual(sum(map(sum,r["confusion"])),1500)
        self.assertTrue(0<=model.predict_proba([[40,1,6]])[0,1]<=1)
if __name__=="__main__":unittest.main()
