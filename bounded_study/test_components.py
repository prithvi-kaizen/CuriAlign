"""Hand-computable transition and reward checks."""

import unittest
import numpy as np
import torch

from bounded_study.fixtures import cases,exact,semantic
from bounded_study.icm import predictor
from bounded_study.icm_math import indexed,intrinsic,masked_loss,valid_actions


class Curiosity(unittest.TestCase):
    def test_action_alignment(self):
        prefix=4
        before,after=indexed(np.arange(20).reshape(10,2),prefix,3)
        np.testing.assert_array_equal(before[:,0],[6,8,10])
        np.testing.assert_array_equal(after[:,0],[8,10,12])

    def test_masks_ignore_padding_special_tokens_and_disjoint_eos_tail(self):
        m=valid_actions([2,11,3,4,5,9,7,11],{9,11,5},9)
        np.testing.assert_array_equal(m,[True,False,True,True,False,False,False,False])

    def test_squared_masked_error_and_gradient(self):
        net=predictor(2,2)
        state=torch.ones(3,2,requires_grad=True)
        action=torch.ones(3,2,requires_grad=True)
        target=torch.ones(3,2,requires_grad=True)
        m=torch.tensor([True,False,True])
        pred=net(torch.cat([state.detach(),action.detach()],1))
        pred.retain_grad()
        value=masked_loss(pred,target,m)
        self.assertAlmostEqual(float(value.detach()),float((pred.detach()[m]-1).square().sum(1).mean()/2))
        value.backward()
        self.assertIsNone(state.grad)
        self.assertIsNone(action.grad)
        self.assertIsNone(target.grad)
        self.assertGreater(float(net[-1].weight.grad.abs().sum()),0)
        self.assertTrue(torch.equal(pred.grad[1],torch.zeros(2)))
        self.assertIsNone(masked_loss(pred,target,torch.zeros(3,dtype=torch.bool)))

    def test_topk_signed_clipped_and_mean_all_valid(self):
        r,c,g=intrinsic([2,4,10,99],[1,1,1,0],[2,3,4,7],[[8,2],[1,2],[1,5],[7,8]],1.5,.25,eps=0)
        np.testing.assert_array_equal(r,[0,1,3,0])
        np.testing.assert_array_equal(g,[False,True,True,False])
        self.assertEqual(c,4/3)
        self.assertEqual(intrinsic([2],[1],[3],[2],1.5,.25,eps=0)[1],-1.)
        self.assertEqual(intrinsic([99],[0],[3],[2],1.5,.25,eps=0)[1],0.)


class PreferenceFixtures(unittest.TestCase):
    def test_distinct_templates_and_format_compliance(self):
        rows=list(cases())
        self.assertEqual(len({x["prompt"] for x in rows}),len(rows))
        for split in ("train","dev","final"):
            intended={x["template"] for x in rows if x["split"]==split}
            other={x["template"] for x in rows if x["split"]!=split}
            self.assertFalse(intended&other)
        example=next(r for r in rows if r["split"]=="final" and r["domain"]=="arithmetic")
        gold=example["gold"]
        self.assertFalse(exact(gold,f"The answer is {gold}."))
        self.assertTrue(semantic(example,f"The answer is {gold}."))
        self.assertIsNone(semantic(example,"I would need to see the rest of the question."))


if __name__=="__main__":
    unittest.main()
