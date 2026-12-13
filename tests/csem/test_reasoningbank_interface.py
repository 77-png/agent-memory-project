import unittest
from baselines.reasoningbank.interface import MemoryItem,ProxyJudgment,validate_extraction


class ReasoningBankInterfaceTests(unittest.TestCase):
    def test_three_item_limit(self):
        item=MemoryItem('t','d','c')
        self.assertEqual(len(validate_extraction((item,item,item))),3)
        with self.assertRaises(ValueError): validate_extraction((item,item,item,item))
    def test_unknown_is_explicit(self):
        self.assertEqual(ProxyJudgment('unknown','insufficient public evidence').status,'unknown')
    def test_invalid_item_rejected(self):
        with self.assertRaises(ValueError): MemoryItem('','','')


if __name__=='__main__': unittest.main()
