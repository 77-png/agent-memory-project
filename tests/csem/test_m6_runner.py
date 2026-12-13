import unittest

from csem.appworld_adapter import METHODS
from csem.schema import SchemaError
from m6_memory_runner.runner import M6Runner, RunnerConfig
from tests.csem.test_strategy_abstraction import trace, TASK


class M6RunnerTests(unittest.TestCase):
    def test_five_config_complete_path(self):
        for method in METHODS:
            runner=M6Runner('isolated-'+method,RunnerConfig(method))
            result=runner.run_task('t1',TASK,trace())
            self.assertEqual(result['episode']['termination'],'trace_end')
            self.assertTrue(result['memory_audit']['continue_base_agent'])
            if method=='Basic Strategy Memory':
                self.assertGreater(result['formation']['added'],0)
                self.assertTrue(result['episode']['memory_seen'])

    def test_unknown_does_not_block_base_agent(self):
        runner=M6Runner('unknown',RunnerConfig('CSEM Full'))
        result=runner.run_task('t','Unparsed current task.',trace())
        self.assertFalse(result['episode']['memory_seen'])
        self.assertEqual(result['episode']['output'],'mock_agent_completed')

    def test_conflict_rejected(self):
        runner=M6Runner('conflict',RunnerConfig('CSEM Full'))
        result=runner.run_task('t','Songs of which genre have I liked the least in my Spotify album library?',trace())
        conflicts=[x for x in result['memory_audit']['decisions'] if x['status']=='Conflict']
        self.assertTrue(conflicts); self.assertTrue(all(not x['accepted'] for x in conflicts))

    def test_budget_failure_rolls_back(self):
        runner=M6Runner('budget',RunnerConfig('No Memory',per_task_usd=.01,per_method_usd=.01,total_usd=.01))
        before=runner.snapshot()
        with self.assertRaises(SchemaError): runner.run_task('t',TASK,charge=.02)
        self.assertEqual(runner.snapshot(),before)

    def test_meter_failure_rolls_back(self):
        class BadAgent:
            def __call__(self,*args): return {'output':'missing meter fields'}
        runner=M6Runner('meter',RunnerConfig('No Memory'),agent=BadAgent())
        before=runner.snapshot()
        with self.assertRaises(SchemaError): runner.run_task('t',TASK)
        self.assertEqual(runner.snapshot(),before)

    def test_group_isolation(self):
        a=M6Runner('run',RunnerConfig('Basic Strategy Memory'))
        b=M6Runner('run',RunnerConfig('CSEM Full'))
        a.run_task('t',TASK,trace())
        self.assertNotEqual(a.adapter.snapshot_hash(),b.adapter.snapshot_hash())
        with self.assertRaises(SchemaError):
            b.adapter.restore(a.adapter.snapshot(),b.owner,b.adapter.config,len,())


if __name__=='__main__': unittest.main()
