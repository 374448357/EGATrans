import unittest
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from runtime import PreparedInputs


class Features:
    def protein(self,key):
        return {'a':torch.arange(15,dtype=torch.float32).reshape(5,3),
                'b':torch.ones((2,3))}[key]

    def rna(self,seq):
        alphabet=dict(A=1,T=2,C=3,G=4,U=5)
        return torch.tensor([alphabet.get(x.upper(),0) for x in seq])


class InputTests(unittest.TestCase):
    def test_padding_order_targets_and_duplicates(self):
        frame=pd.DataFrame(dict(embedding_key=['a','b','a','b'],Sequence=['AT','uN?g','AT','A'],
            y_delta=[0.,.1,1.,.5],y_E=[.4,.5,.3,.2],weight=[.1,.25,.4,.1]))
        features=Features()
        inputs=PreparedInputs(frame,features,device='cpu')
        for indices in [[0,1],[3],[2,0,1]]:
            rows=frame.iloc[indices]
            p,a,y,w=inputs.batch(indices)
            expected_p=pad_sequence([features.protein(k) for k in rows.embedding_key],batch_first=True)
            tokens=pad_sequence([features.rna(s) for s in rows.Sequence],batch_first=True)
            expected_a=torch.nn.functional.one_hot(tokens,num_classes=6).float()
            self.assertTrue(torch.equal(p,expected_p))
            self.assertTrue(torch.equal(a,expected_a))
            self.assertTrue(torch.equal(y,torch.tensor(rows[['y_delta','y_E']].to_numpy(),dtype=torch.float32)))
            self.assertTrue(torch.equal(w,torch.tensor(rows.weight.to_numpy(),dtype=torch.float32)))


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
