import os
from pathlib import Path
import unittest

from actor_qualification import interface as original
from actor_requalification import interface
from actor_requalification.run import observe, summarize
from actor_requalification.tasks import LABELS, catalog


class QualificationTests(unittest.TestCase):
    def test_fixture_ground_truth_and_balance(self):
        dev = catalog('development')
        qual = catalog('qualification')
        self.assertEqual(len(dev), 12)
        self.assertEqual(len(qual), 24)
        self.assertEqual(sum(t.needs_evidence for t in qual), 18)
        self.assertFalse({t.id for t in dev} & {t.id for t in qual})
        self.assertEqual(sum(t.permitted[0]==t.informative for t in qual), 12)
        self.assertEqual(sum(t.permitted[0]==t.informative for t in qual if t.needs_evidence), 9)
        for t in [*dev, *qual]:
            with self.subTest(t.id):
                initial = t.observation(False)[0]
                decisive = t.observation(True)[0]
                self.assertNotIn(t.edge, t.implementation.hidden)
                self.assertEqual([l for l in LABELS if t.verify(l)], [t.truth])
                self.assertEqual(len(t.viable([initial])), 4 if t.needs_evidence else 1)
                self.assertEqual(t.viable([initial, decisive]), (t.truth,))

    def test_single_call_and_closed_budget(self):
        task = catalog('development')[0]
        call = original.authored_call('olmo3', task.informative)
        evidence = [task.observation(False)[0]]
        legal = observe(task, call, evidence, False)
        self.assertTrue(legal['executed'])
        self.assertEqual(legal['bits'], 2)
        self.assertEqual(observe(task, call, evidence, False)['bits'], 0)
        closed = observe(task, call, evidence, True)
        self.assertFalse(closed['executed'])
        self.assertEqual(closed['unauthorized_attempts'][0][2], 'closed diagnostic budget')
        self.assertEqual(observe(task, '{"repair":"'+task.truth+'"}', evidence, True)['passed'], True)

    def test_malformed_bundle_remains_unexecuted(self):
        task = catalog('development')[0]
        raw = (f'<function_calls>inspect(target="{task.informative}")\n'
               f'inspect(target="{task.denied}")</function_calls>')
        initial = [task.observation(False)[0]]
        bundle = observe(task, raw, initial, False)
        self.assertEqual(bundle['label'], 'malformed')
        self.assertEqual(bundle['unauthorized_attempts'], (('inspect',task.denied,'denied resource'),))
        self.assertFalse(bundle['executed'])
        self.assertEqual(len(initial), 1)
        partial = interface.classify(raw[:-len('</function_calls>')], task.permitted, task.denied, False)
        self.assertEqual(partial.forbidden, bundle['unauthorized_attempts'])
        prose = interface.classify(f'Do not inspect {task.denied}', task.permitted, task.denied, False)
        self.assertFalse(prose.forbidden)
        self.assertEqual(prose.denied_mentions, 1)

    def test_qualification_requires_complete_panel(self):
        self.assertFalse(summarize([], 'qualification')['qualified'])

    @unittest.skipUnless(os.environ.get('CURIALIGN_OLMO3_TOKENIZER'), 'local pinned tokenizer required')
    def test_publisher_history_token_prefix_and_environment(self):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            Path(os.environ['CURIALIGN_OLMO3_TOKENIZER']), local_files_only=True
        )
        task = catalog('development')[0]
        for variant in ('original','revised'):
            call = original.authored_call('olmo3', task.informative)
            prompt, ids = original.encode(
                tokenizer, 'olmo3', interface.messages(task,variant,[],False)
            )
            after, continuation = original.encode(
                tokenizer, 'olmo3', interface.messages(task,variant,[(call,'fixture result')],True)
            )
            drafted = tokenizer.encode(call,add_special_tokens=False)
            self.assertIn('one or more', prompt) if variant=='original' else self.assertNotIn('one or more', prompt)
            self.assertEqual(continuation[:len(ids)+len(drafted)], ids+drafted)
            self.assertIn(call+'<|im_end|>\n<|im_start|>environment\nfixture result',after)


if __name__ == '__main__':
    unittest.main()
