import unittest
from importlib.util import find_spec

from diffa_math500_grade import grade


@unittest.skipUnless(find_spec('math_verify'), 'requires the isolated math grader')
class Grader(unittest.TestCase):
    def test_hash_fraction_and_decimal(self):
        self.assertTrue(all(grade(r'\frac{1}{2}', 'Work\n#### 0.5').values()))
        self.assertTrue(all(grade('0.5', r'#### \frac{1}{2}').values()))

    def test_flexible_and_strict(self):
        self.assertEqual(grade('3', r'\boxed{3}'),
                         {'strict-match': False, 'flexible-math': True, 'format-compliant': False})
        self.assertFalse(any(grade('3', '').values()))
        self.assertEqual(grade('3', '3\n#### 4'),
                         {'strict-match': False, 'flexible-math': False, 'format-compliant': True})
