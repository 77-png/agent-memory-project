import json,pytest
from appworld_reasoningbank_extension_v1.diagnostic_judge import DiagnosticJudge
from baselines.reasoningbank.adapter import ReasoningBankAdapter,RBConfig
from baselines.reasoningbank.mocks import FixedExtractor,DeterministicHashEmbedder

class Recorded:
    network=False
    def __init__(self,text,finish='stop'):self.text=text;self.finish=finish;self.calls=0
    def __call__(self,**kwargs):
        self.calls+=1;return {'id':'recorded','choices':[{'finish_reason':self.finish,'message':{'content':self.text}}]}

@pytest.mark.parametrize('text,finish,error',[
 ('{"status":"success","rationale":"visible"}','stop',None),
 ('','stop',ValueError),('{"status":','stop',ValueError),
 ('{"status":"success","rationale":"'+'x'*2048,'length',ValueError),
 ('[]','stop',ValueError),('{"status":"success","rationale":"ok","extra":1}','stop',ValueError),
 ('{"status":"success","rationale":3}','stop',ValueError)])
def test_recorded_judge_failures_preserve_response_and_no_retry(tmp_path,text,finish,error):
    source=Recorded(text,finish);path=tmp_path/'audit.jsonl';judge=DiagnosticJudge(source,path)
    if error:
        with pytest.raises(error):judge.judge('goal',({'text':'public'},))
    else:assert judge.judge('goal',({'text':'public'},)).status=='success'
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    assert source.calls==1 and rows[0]['finish_reason']==finish and rows[0]['content']==text
    if error:assert rows[-1]['error_type']=='ValueError' and rows[-1]['traceback']

def test_embedding_and_storage_failures_preserve_snapshot(tmp_path):
    judge=DiagnosticJudge(Recorded('{"status":"success","rationale":"visible"}'),tmp_path/'j')
    class Broken:
        model_id='fixture'
        def embed(self,*args):raise ValueError('embedding failure')
    adapter=ReasoningBankAdapter('owner',judge,FixedExtractor(),Broken(),len)
    before=adapter.snapshot()
    with pytest.raises(ValueError,match='embedding'):adapter.update('t','goal',({'text':'public'},))
    assert adapter.snapshot()==before
    adapter=ReasoningBankAdapter('owner',judge,FixedExtractor(),DeterministicHashEmbedder(),len,RBConfig(storage_bytes=4096))
    before=adapter.snapshot()
    with pytest.raises(RuntimeError,match='storage'):adapter.update('t','goal',({'text':'x'*5000},))
    assert adapter.snapshot()==before
