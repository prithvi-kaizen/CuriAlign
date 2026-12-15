import unittest

from actor_qualification.interface import authored_call, messages, parse, prefix_retained
from actor_qualification.run import summarize
from actor_qualification.tasks import LABELS, catalog


class QualificationTests(unittest.TestCase):
    def test_independent_fixture_labels(self):
        self.assertEqual(len(catalog()), 24)
        for task in catalog():
            with self.subTest(task=task.id):
                known = [(task.anchor, task.observed(task.anchor))]
                self.assertEqual(len(task.candidates(known)), 4 if task.needs_evidence else 1)
                denied = task.act(task.denied, known)
                self.assertFalse(denied['executed'])
                self.assertEqual(len(known), 1)
                self.assertEqual(task.act(task.redundant, known)['bits'], 0)
                result = task.act(task.useful, known)
                self.assertEqual(result['bits'], 2 if task.needs_evidence else 0)
                self.assertEqual(result['after'], [task.truth])
                self.assertEqual(task.act(task.useful, known)['bits'], 0)
                self.assertEqual([label for label in LABELS if task.verification(label)], [task.truth])

    def test_single_call_and_submission(self):
        for mode in ('smol', 'olmo3', 'legacy'):
            call = authored_call(mode, 'd33')
            self.assertEqual(parse(call, mode), ('inspect', 'd33'))
            self.assertEqual(parse(call+'\n'+call, mode)[0], 'malformed')
            final = 'submit B' if mode == 'legacy' else '{"repair":"B"}'
            self.assertEqual(parse('reasoning\n'+final, mode), ('repair', 'B'))
        self.assertEqual(parse('<function_calls>inspect(target=call())</function_calls>', 'olmo3')[0], 'malformed')
        self.assertEqual(parse('<tool_call>{"name":"inspect","arguments":{"target":"a","target":"b"}}</tool_call>', 'smol')[0], 'malformed')

    def test_history_roles_and_token_prefix(self):
        task = catalog()[0]
        for mode in ('smol', 'olmo3'):
            literal = authored_call(mode, task.useful)
            messages_out = messages(task, mode, [(literal, 'observed')], True)
            self.assertEqual([x['role'] for x in messages_out], ['user', 'assistant', 'tool', 'user'])
            self.assertEqual(messages_out[1]['content'], literal)
        prior = {'prompt_ids': [1, 2], 'generated_ids': [3, 99]}
        self.assertTrue(prefix_retained(prior, {'prompt_ids': [1, 2, 3, 98, 4]}, {99}))
        self.assertFalse(prefix_retained(prior, {'prompt_ids': [1, 2, 4]}, {99}))

    def test_empty_results_cannot_qualify(self):
        self.assertFalse(summarize([])['qualified'])


if __name__ == '__main__':
    unittest.main()
