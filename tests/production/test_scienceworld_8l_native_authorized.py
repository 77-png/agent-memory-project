"""Isolated synthetic grant, recorded transport, real dev Worlds; no network."""
import hashlib,json,re,threading
from pathlib import Path
from types import SimpleNamespace
import pytest
from experiments.m6_memory_runner.scienceworld_authorization import generate_authorization,validate_pre_authorization,validate_and_consume
from experiments.m6_memory_runner.scienceworld_deepseek import prompt_sha256
from experiments.m6_memory_runner.scienceworld_execution_cli import execute_authorized

ROOT=Path(__file__).resolve().parents[2]

def write(path,obj):
 path.write_text(json.dumps(obj,sort_keys=True),encoding='utf8');return hashlib.sha256(path.read_bytes()).hexdigest()

def make_plan(tmp_path):
 goals=json.loads((ROOT/'artifacts/m8_scienceworld_phase8k_candidate_public_reset.json').read_text(encoding='utf8'))['tasks']
 tasks=[{'task_id':x['task_id'],'task_name':'test-conductivity','split':'dev',
         'public_goal_sha256':hashlib.sha256(x['public_goal'].encode()).hexdigest()} for x in goals]
 candidate=tmp_path/'candidate.json';ch=write(candidate,{'rows':tasks})
 ledger=tmp_path/'ledger.json';lh=write(ledger,{'rows':[{'task_id':t['task_id'],'classification':'development_exposed'} for t in tasks]})
 lock=ROOT/'artifacts/m8_scienceworld_phase8l_acceptance/environment_pip_freeze_v1.txt'
 environment=ROOT/'artifacts/m8_scienceworld_phase8l_acceptance/environment_identity_v1.json'
 sources={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
          for base in (ROOT/'csem',ROOT/'experiments/m6_memory_runner') for p in base.rglob('*.py')}
 return {'schema_version':'scienceworld-conductivity-two-task-v1','manifest_version':'8l-preauthorization',
 'status':'READY_TO_REQUEST_AUTHORIZATION','real_execution_authorized':False,'authorization':None,
 'initial_state_protocol_confirmed':True,'methods':['CSEM Full'],'seed':0,'provider':'DeepSeek Official API',
 'model_id':'deepseek-flash','api_base_url':'https://api.deepseek.com','thinking_mode':'disabled',
 'tool_calling':'disabled','automatic_retries':False,'held_out_access':False,'memory_initialization':'independent_empty',
 'formation_model_calls':0,'other_model_calls':0,'prompt_sha256':prompt_sha256(),'context_tokens':1000000,
 'memory_injection_tokens':4000,'tasks':tasks,'candidate_manifest':{'path':str(candidate),'sha256':ch},
 'exposure_ledger':{'path':str(ledger),'sha256':lh},'environment_lock':{'path':str(lock),'sha256':hashlib.sha256(lock.read_bytes()).hexdigest()},
 'environment_identity':{'path':str(environment),'sha256':hashlib.sha256(environment.read_bytes()).hexdigest()},
 'source_hashes':sources,'limits':{'max_steps':40,'max_output_tokens':512,'calls_per_task':40,'calls_per_method':80,
 'calls_experiment':80,'usd_per_task':1.5,'usd_per_method':3.0,'usd_experiment':3.0,
 'input_usd_per_million':.3,'cached_input_usd_per_million':.006,'output_usd_per_million':1.2},
 'result_directory':str(tmp_path/'results')}

def test_isolated_grant_concurrent_consume_and_tamper(tmp_path,monkeypatch):
 monkeypatch.chdir(ROOT)
 source=tmp_path/'source.json';sh=write(source,make_plan(tmp_path))
 auth=tmp_path/'auth.json';record=tmp_path/'record.json'
 approval=f'TEST ONLY {sh} test-conductivity:450 test-conductivity:451 40 calls/task $1.50/task $3.00/global'
 with pytest.raises(Exception):
  generate_authorization(source_path=source,expected_sha256=sh,manifest_path=auth,record_path=record,
      approval='USER_APPROVED',approval_sha256=hashlib.sha256(b'USER_APPROVED').hexdigest())
 assert not auth.exists() and not record.exists()
 ident,ash=generate_authorization(source_path=source,expected_sha256=sh,manifest_path=auth,record_path=record,
   approval=approval,approval_sha256=hashlib.sha256(approval.encode()).hexdigest())
 with pytest.raises(Exception):validate_and_consume(auth,record,'0'*64,ident)
 assert not Path(str(record)+'.consumed.json').exists()
 outcomes=[];barrier=threading.Barrier(2)
 def consume():
  barrier.wait()
  try:validate_and_consume(auth,record,ash,ident);outcomes.append('consumed')
  except FileExistsError:outcomes.append('rejected')
 threads=[threading.Thread(target=consume) for _ in range(2)]
 for thread in threads:thread.start()
 for thread in threads:thread.join()
 assert sorted(outcomes)==['consumed','rejected']
 with pytest.raises(FileExistsError):validate_and_consume(auth,record,ash,ident)

def test_two_task_manual_cli_rejects_noninteractive(tmp_path,monkeypatch):
 from experiments.m6_memory_runner import scienceworld_authorization_cli as cli
 monkeypatch.chdir(ROOT)
 source=tmp_path/'source.json';sh=write(source,make_plan(tmp_path))
 monkeypatch.setattr(cli.sys.stdin,'isatty',lambda:False)
 with pytest.raises(SystemExit):cli.main(['--mode','generate','--source-manifest',str(source),
     '--expected-source-sha256',sh,'--authorized-manifest',str(tmp_path/'auth.json'),
     '--authorization-record',str(tmp_path/'record.json')])
 assert not (tmp_path/'auth.json').exists()

def test_manual_terminal_phrase_generates_only_isolated_test_grant(tmp_path,monkeypatch):
 from experiments.m6_memory_runner import scienceworld_authorization_cli as cli
 monkeypatch.chdir(ROOT)
 source=tmp_path/'source.json';sh=write(source,make_plan(tmp_path))
 monkeypatch.setattr(cli.sys.stdin,'isatty',lambda:True)
 monkeypatch.setattr(cli.sys.stdout,'isatty',lambda:True)
 phrase=f'APPROVE {sh} test-conductivity:450 test-conductivity:451 40 calls/task $1.50/task $3.00/global'
 monkeypatch.setattr('builtins.input',lambda _:phrase)
 assert cli.main(['--mode','generate','--source-manifest',str(source),'--expected-source-sha256',sh,
                  '--authorized-manifest',str(tmp_path/'auth.json'),'--authorization-record',str(tmp_path/'record.json')])==0
 assert (tmp_path/'auth.json').exists() and (tmp_path/'record.json').exists()

def test_isolated_native_authorized_entry_success(tmp_path,monkeypatch):
 monkeypatch.chdir(ROOT);monkeypatch.setenv('DEEPSEEK_API_KEY','offline-test-only')
 source=tmp_path/'source.json';source_sha=write(source,make_plan(tmp_path));validate_pre_authorization(source,source_sha)
 approval=f'TEST ONLY {source_sha} test-conductivity:450 test-conductivity:451 40 calls/task $1.50/task $3.00/global'
 authorized=tmp_path/'authorized.json';record=tmp_path/'record.json'
 ident,manifest_sha=generate_authorization(source_path=source,expected_sha256=source_sha,manifest_path=authorized,
     record_path=record,approval=approval,approval_sha256=hashlib.sha256(approval.encode()).hexdigest())
 queues={}
 def recorded(**request):
  prompt=request['messages'][0]['content'];task=450 if 'red box' in prompt else 451
  if task not in queues:
   prefix=['open door to hallway','go to hallway','open door to workshop','go to workshop','look around',
      'look at battery','look at green light bulb','look at switch','connect anode in battery to cathode in green light bulb',
      'connect battery cathode to anode in green light bulb','look at battery','look at green light bulb','wait',
      'look at green light bulb','disconnect battery','disconnect green light bulb','focus on paper clip',
      'move paper clip to inventory','connect anode in battery to paper clip','connect cathode in green light bulb to paper clip',
      'connect battery cathode to anode in green light bulb','look at battery','look at paper clip','wait',
      'look at green light bulb','move paper clip to '+('red box' if task==450 else 'green box')]
   queues[task]=prefix
  mapping={value:key for key,value in (line.split('\t',1) for line in prompt.splitlines() if re.fullmatch(r'A\d+\t.*',line))}
  if queues[task] and queues[task][0]=='look at green light bulb' and queues[task][0] not in mapping and 'look at orange light bulb' in mapping:
   queues[task]=[x.replace('green light bulb','orange light bulb') for x in queues[task]]
  if queues[task] and queues[task][0].startswith('open door to ') and queues[task][0] not in mapping and 'open door' in mapping:
   queues[task][0]='open door'  # exact public referent when there is one visible door
  if queues[task] and queues[task][0].startswith('open door to ') and queues[task][0] not in mapping and len(queues[task])>1 and queues[task][1] in mapping:
   queues[task].pop(0)
  wanted=queues[task].pop(0)
  assert wanted in mapping,'Recorded action unavailable: '+wanted
  return {'choices':[{'finish_reason':'stop','message':{'content':'Thought: offline replay\nAction-ID: '+mapping[wanted]}}],
   'usage':{'prompt_tokens':100,'completion_tokens':5,'prompt_cache_hit_tokens':0,'prompt_cache_miss_tokens':100,
   'total_tokens':105,'completion_tokens_details':{'reasoning_tokens':0}}}
 args=SimpleNamespace(manifest=authorized,authorization_record=record,manifest_sha256=manifest_sha,authorization_id=ident)
 output=execute_authorized(args,provider_factory=lambda _:recorded,token_counter_factory=lambda _:lambda text:100)
 rows=[json.loads(x) for x in (output/'results.jsonl').read_text().splitlines()]
 assert len(rows)==2 and all(x['world_close'] for x in rows)
 assert (Path(str(record)+'.consumed.json')).is_file()
 assert (output/'memory_journal.jsonl').is_file() and (output/'usage_settlements.jsonl').is_file()
 assert any(json.loads(x).get('event')=='runtime_attestation' for x in (output/'execution_audit.jsonl').read_text().splitlines())
 initial=[json.loads(x) for x in (output/'step_journal.jsonl').read_text().splitlines() if json.loads(x).get('event')=='native_initial_state']
 assert len(initial)==2 and all(x['native_seed_applied'] is False and len(x['observation_sha256'])==64 and len(x['admissible_actions_sha256'])==64 for x in initial)
 assert all(x['status']=='completed' for x in rows)
