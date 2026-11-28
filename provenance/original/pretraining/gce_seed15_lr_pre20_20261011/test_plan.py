import copy
import unittest
import manage


class PlanTests(unittest.TestCase):
    def test_only_requested_pretraining_fields_change(self):
        original = dict(pretraining=dict(seed=9, epochs=300, effective_batch=32, microbatch=4,
            lr=1e-4, weight_decay=1e-5, warmup=.1, archive_every=10, evaluate_every=10,
            q=.7, optimizer='AdamW', loss='unchanged'), data='unchanged')
        before = copy.deepcopy(original)
        for arm, rate in manage.RATES.items():
            p = manage.protocol_for(original, arm)
            expected = copy.deepcopy(original['pretraining'])
            expected.update(seed=15, lr=rate, archive_every=1)
            self.assertEqual(p['pretraining'], expected)
            self.assertEqual(p['execution']['stop_after_epoch'], 20)
            self.assertEqual(p['execution']['scheduler_budget_epochs'], 300)
            self.assertEqual(p['pretraining']['epochs'] * p['pretraining']['warmup'], 30)
            self.assertEqual(p['data'], original['data'])
        self.assertEqual(original, before)

    def test_bounded_matrix(self):
        tasks = {(arm, e, f) for arm in manage.RATES for e in manage.STAGES for f in manage.FOLDS}
        self.assertEqual(len(tasks), 16)
        self.assertEqual(manage.FOLDS, (1, 3))
        self.assertTrue(all(1 <= e <= 20 for e in manage.STAGES))

    def test_short_scheduler_rejected(self):
        with self.assertRaises(AssertionError):
            manage.protocol_for(dict(pretraining=dict(epochs=20, warmup=.1)), 'lr2e5')


if __name__ == '__main__':
    unittest.main()
