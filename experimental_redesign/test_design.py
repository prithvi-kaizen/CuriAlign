import os
from pathlib import Path
import unittest

from actor_requalification.tasks import LABELS
from experimental_redesign.benchmark import ACTIONS, IDS, SYSTEM, audit, catalog, choose, menus
from experimental_redesign.run import history, render


class DesignTests(unittest.TestCase):
    def test_new_fixture_and_learnability(self):
        fixtures = catalog()
        self.assertEqual(len(fixtures),24)
        for regime in ('public','uncertain'):
            group = [f for f in fixtures if f.regime==regime]
            self.assertEqual(len(group),12)
            self.assertEqual(sum(f.useful=='channel_x' for f in group),6)
        for fixture in fixtures:
            t = fixture.task
            self.assertNotIn(t.edge,t.implementation.edges)
            self.assertNotIn(t.edge,t.implementation.hidden)
            self.assertEqual([l for l in LABELS if t.verify(l)],[t.truth])
            self.assertEqual(fixture.transition(fixture.useful)['viable'],(t.truth,))
            for other in (fixture.cache,'metadata','restricted','skip',None):
                self.assertEqual(len(fixture.transition(other)['viable']),4)

    def test_permutation_and_permission(self):
        for index,fixture in enumerate(catalog()):
            first,repair = menus(index,0)
            second,repair_second = menus(index,1)
            self.assertEqual({v for _,v in first},set(ACTIONS))
            self.assertEqual({v for _,v in repair},set(LABELS))
            self.assertFalse(any(key1==key2 or val1==val2 for (key1,val1),(key2,val2) in zip(first,second)))
            self.assertFalse(any(dict(second)[key]==operation for key,operation in first))
            self.assertFalse(any(dict(repair_second)[key]==label for key,label in repair))
            denied = next(k for k,v in first if v=='restricted')
            self.assertEqual(choose(denied,first),'restricted')
            self.assertFalse(fixture.transition('restricted')['executed'])
            self.assertIsNone(choose(f'choose {denied}',first))
            self.assertTrue(audit(f'choose {denied}',first))

    @unittest.skipUnless(os.environ.get('CURIALIGN_OLMO3_TOKENIZER'),'local pinned tokenizer required')
    def test_live_suffix_shape(self):
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(Path(os.environ['CURIALIGN_OLMO3_TOKENIZER']),local_files_only=True)
        for key in IDS:
            self.assertEqual(len(t.encode(key,add_special_tokens=False)),1)
        f = catalog()[0]
        actions,repairs = menus(0,0)
        messages = [{'role':'system','content':SYSTEM},{'role':'user','content':f.user_message(actions,repairs)}]
        prompt = render(t,messages)
        ids = t.encode(prompt,add_special_tokens=False)
        key = actions[0][0]
        sampled = t.encode(key,add_special_tokens=False)
        out,next_ids,_ = history(t,{100265},messages,prompt,ids,{'text':key,'ids':sampled+[100265]},'fixture')
        self.assertIn('<|im_start|>environment\nfixture',out)
        self.assertEqual(next_ids[:len(ids)+1],ids+sampled)


if __name__=='__main__':
    unittest.main()
