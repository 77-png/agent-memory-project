import json,tempfile,unittest
from pathlib import Path

from csem.evidence import ActorView,Source
from csem.strategy import abstract_strategies,adapt_strategy
from m6_memory_runner.manifest import validate_manifest,unknown_paths,UNKNOWN
from m6_memory_runner.metering import BudgetLedger
from m6_memory_runner.production_glue import ProductionMemoryHook,mock_v11_lifecycle
from m6_memory_runner.factories import bind_mock_factories
from tests.csem.test_strategy_abstraction import trace

class RealReadinessTests(unittest.TestCase):
    def strategy(self): return next(x for x in abstract_strategies(trace())[0] if x.rule=='read_before_mutation')
    def decision(self,text):
        s=Source('t','t','public_task',text);return adapt_strategy(self.strategy(),ActorView((s,),frozenset({'t'})),'t')
    def test_playlist_query_general_rule(self):
        for rank in ('most','least'):
            self.assertEqual(self.decision(f'Songs of which genre have I liked the {rank} in my Spotify playlists?').status,'Conflict')
    def test_query_missing_scope_remains_unknown(self):
        self.assertEqual(self.decision('Songs of which genre have I liked the most?').status,'Unknown')
    def test_unknown_manifest_blocks_real(self):
        data={k:1 for k in __import__('m6_memory_runner.manifest',fromlist=['REQUIRED']).REQUIRED}
        data.update(provider=UNKNOWN,task_ids=['b7a9ee9_2','3ab5b8b_2'],seeds=[0],experiment_total_usd=.42,
                    per_task_usd=.03,per_method_usd=.10,official_scoring_isolation={'score_to_memory':False})
        self.assertIn('provider',unknown_paths(data))
        with self.assertRaises(Exception):validate_manifest(data,real=True)
    def test_mock_factory_surface(self):
        f=lambda *a,**k:None
        bundle=bind_mock_factories(f,f,f,f,f,f)
        self.assertEqual(bundle.mode,'mock')
    def test_global_reservation_is_fail_closed(self):
        from m6_memory_runner.metering import Usage
        ledger=BudgetLedger(.03,.10,.42);ledger.reserve('t','m',.03)
        ledger.record(Usage('generator','t','m',usd=.03))
        with self.assertRaises(Exception):ledger.reserve('t','m',.0001)

if __name__=='__main__':unittest.main()
