"""Conservative verification of a public focus action, not task success."""
import re
from .benchmark import EpisodeEnvelope
from .schema import digest,require
from .evidence import Source
import hashlib

def verify_public_conductivity_procedure(envelope):
    """Verify a narrow, ordered public circuit procedure; do not infer material properties."""
    require(isinstance(envelope,EpisodeEnvelope),'Invalid ScienceWorld envelope')
    if envelope.benchmark_id!='scienceworld':return {'status':'Unknown','reason':'wrong_benchmark'}
    match=re.search(r'determine if (.+?) is electrically conductive',envelope.instruction,re.I)
    if not match:return {'status':'Unknown','reason':'goal_unparsed'}
    material=match.group(1).strip(); rows=envelope.metadata.get('executed_public_actions')
    if not isinstance(rows,list):return {'status':'Unknown','reason':'missing_public_actions'}
    feedback={e.source_id:e for e in envelope.feedback}; verified=[]
    for row in rows:
        if not isinstance(row,dict):return {'status':'Unknown','reason':'malformed_action'}
        action=row.get('action'); step=row.get('step')
        actor=next((a for a in envelope.actions if a.step==step),None)
        obs=feedback.get(row.get('observation_source_id'))
        if (not isinstance(action,str) or not actor or not actor.executed or digest(action)!=actor.action_sha256
            or row.get('action_sha256')!=actor.action_sha256 or not obs or obs.step!=step
            or obs.task_id!=envelope.task_id or obs.kind!='public_observation'
            or row.get('observation_sha256')!=obs.source_hash or row.get('admissible_before_execution') is not True):
            return {'status':'Unknown','reason':'unbound_or_tampered_action_observation'}
        verified.append((step,action,obs))
    if any(a[0]>=b[0] for a,b in zip(verified,verified[1:])):
        return {'status':'Unknown','reason':'action_order_invalid'}
    stages=(
      (r'connect anode in battery to cathode in (.+ light bulb)',r'anode on battery is now connected to cathode on (.+ light bulb)'),
      (r'connect battery cathode to anode in {bulb}',r'cathode on battery is now connected to anode on {bulb}'),
      (r'look at {bulb}',r'a {bulb}, which is on\..*'),
      (r'disconnect battery',r'battery has been disconnected'),
      (r'disconnect {bulb}',r'{bulb} has been disconnected'),
      (r'connect anode in battery to {material}',r'anode on battery is now connected to terminal 1 on {material}'),
      (r'connect cathode in {bulb} to {material}',r'cathode on {bulb} is now connected to terminal 2 on {material}'),
      (r'connect battery cathode to anode in {bulb}',r'cathode on battery is now connected to anode on {bulb}'),
      (r'look at {bulb}',r'a {bulb}, which is (?:on|off)\..*'))
    stage=0; bulb=None; evidence=[]; final_state=None
    for step,action,obs in verified:
        pattern,obspattern=stages[stage]
        pattern=pattern.replace('{material}',re.escape(material)).replace('{bulb}',re.escape(bulb or ''))
        m=re.fullmatch(pattern,action,re.I)
        if not m:continue
        if stage==0:
            bulb=m.group(1)
            observed=re.fullmatch(obspattern,obs.content,re.I)
            if not observed or observed.group(1).casefold()!=bulb.casefold():return {'status':'Unknown','reason':'apparatus_observation_mismatch'}
        else:
            obspattern=obspattern.replace('{material}',re.escape(material)).replace('{bulb}',re.escape(bulb))
            if not re.fullmatch(obspattern,obs.content,re.I):return {'status':'Unknown','reason':'operation_observation_mismatch'}
        evidence.append(obs.source_hash)
        if stage==8:final_state='on' if 'which is on.' in obs.content.casefold() else 'off'
        stage+=1
        if stage==len(stages):
            return {'status':'Supported','material':material,'apparatus':bulb,'observed_state':final_state,
                    'evidence_hashes':tuple(evidence),'property_claim':'not_inferred',
                    'applicability_goal':envelope.instruction}
    return {'status':'Unknown','reason':'required_ordered_procedure_missing'}

def verify_observed_lamp_state(task_id, goal, steps):
    """Verify a specific observed circuit wiring and lamp state, not conductivity.

    The input must be a trusted public recorder's rows. Hashes verify internal
    consistency, not independent authenticity. A single 'off' observation is
    not an experimental change, causal result, or transferable strategy.
    """
    match=re.search(r'determine if (.+?) is electrically conductive',goal,re.I)
    if not match:return {'status':'Unknown','reason':'public_material_unparsed'}
    material=match.group(1).strip(); stages=[]; bulb=None
    for row in steps:
        if row.get('event')!='step':continue
        action=row.get('action');obs=row.get('observation');step=row.get('step')
        if not isinstance(action,str) or not isinstance(obs,str) or type(step) is not int:
            return {'status':'Unknown','reason':'missing_action_or_observation'}
        if (row.get('admissible_before') is not True or row.get('action_sha256')!=hashlib.sha256(action.encode()).hexdigest()
            or row.get('observation_sha256')!=hashlib.sha256(obs.encode()).hexdigest()):
            return {'status':'Unknown','reason':'tampered_or_unexecuted_action'}
        try:source=Source(row['source_id'],task_id,'public_observation',obs,step)
        except (KeyError,TypeError,ValueError):return {'status':'Unknown','reason':'missing_evidence_reference'}
        if source.digest()!=row.get('source_hash'):return {'status':'Unknown','reason':'evidence_hash_mismatch'}
        if stages and step<=stages[-1][1]:return {'status':'Contradicted','reason':'operation_order_invalid'}
        if not stages and action.casefold()=='focus on '+material.casefold() and re.fullmatch(r'You focus on (?:the )?'+re.escape(material)+r'\.?',obs,re.I):
            stages.append(('focus',step,row['source_id'],row['source_hash']));continue
        if len(stages)==1:
            m=re.fullmatch(r'connect anode in battery to anode in ((?:green|orange|violet) light bulb)',action,re.I)
            if m and re.fullmatch(r'anode on battery is now connected to anode on '+re.escape(m.group(1)),obs,re.I):
                bulb=m.group(1);stages.append(('battery_lamp',step,row['source_id'],row['source_hash']));continue
        if len(stages)==2 and action.casefold()==('connect cathode in '+bulb+' to '+material).casefold():
            if re.fullmatch(r'cathode on '+re.escape(bulb)+r' is now connected to terminal 1 on '+re.escape(material),obs,re.I):
                stages.append(('lamp_material',step,row['source_id'],row['source_hash']));continue
        if len(stages)==3 and action.casefold()==('connect battery cathode to '+material).casefold():
            if re.fullmatch(r'cathode on battery is now connected to terminal 2 on '+re.escape(material),obs,re.I):
                stages.append(('material_battery',step,row['source_id'],row['source_hash']));continue
        if len(stages)==4 and action.casefold()==('look at '+bulb).casefold():
            state=re.match(r'a '+re.escape(bulb)+r', which is (on|off)\.',obs,re.I)
            if state:
                stages.append(('lamp_observation',step,row['source_id'],row['source_hash']))
                return {'status':'Supported','claim_type':'observed_lamp_state', 'material':material,'apparatus':bulb,
                        'lamp_state':state.group(1).lower(),'evidence':stages,'conductivity':'Unknown',
                        'strategy':'Unknown','official_success':'not_inferred'}
    return {'status':'Unknown','reason':'ordered_circuit_or_lamp_observation_missing',
            'conductivity':'Unknown','strategy':'Unknown','official_success':'not_inferred'}

def verify_observed_battery_connections(task_id,goal,steps):
    """Verify only recorded wiring events; never infer current or conductivity.

    `steps` must originate from the trusted Actor-visible recorder. Hashes
    establish consistency, not authenticity of a caller-controlled record.
    """
    goal_match=re.search(r'determine if (.+?) is electrically conductive',goal,re.I)
    if not goal_match:return {'status':'Unknown','reason':'public_material_unparsed'}
    material=goal_match.group(1).strip();connections={};focus_step=None
    for row in steps:
        if row.get('event')!='step':continue
        action=row.get('action');obs=row.get('observation');step=row.get('step')
        if not isinstance(action,str) or not isinstance(obs,str) or type(step) is not int:
            return {'status':'Unknown','reason':'missing_action_or_observation'}
        if (row.get('action_sha256')!=hashlib.sha256(action.encode()).hexdigest()
            or row.get('observation_sha256')!=hashlib.sha256(obs.encode()).hexdigest()
            or row.get('admissible_before') is not True):
            return {'status':'Unknown','reason':'tampered_or_unexecuted_action'}
        try:source=Source(row['source_id'],task_id,'public_observation',obs,step)
        except (KeyError,ValueError,TypeError):return {'status':'Unknown','reason':'missing_evidence_reference'}
        if source.digest()!=row.get('source_hash'):return {'status':'Unknown','reason':'evidence_hash_mismatch'}
        if action.casefold()=='focus on '+material.casefold():
            focus_step=step;continue
        if not re.search(r'\bconnect\b',action,re.I):continue
        if material.casefold() not in action.casefold():
            return {'status':'Contradicted','reason':'wrong_material'}
        if 'battery' not in action.casefold():return {'status':'Contradicted','reason':'wrong_apparatus'}
        terminal=next((x for x in ('anode','cathode') if re.search(r'\b'+x+r'\b',action,re.I)),None)
        if terminal is None:return {'status':'Unknown','reason':'battery_terminal_missing'}
        pattern=r'\b'+terminal+r'\s+on\s+battery\s+is\s+now\s+connected\s+to\s+terminal\s+\d+\s+on\s+'+re.escape(material)+r'\b'
        if not re.search(pattern,obs,re.I):return {'status':'Unknown','reason':'connection_observation_unconfirmed'}
        connections[terminal]=(step,row['source_id'],row['source_hash'])
    if not focus_step or set(connections)!={'anode','cathode'}:
        return {'status':'Unknown','reason':'required_public_steps_missing'}
    if any(x[0]<=focus_step for x in connections.values()):
        return {'status':'Contradicted','reason':'connection_precedes_focus'}
    return {'status':'Supported','claim':'both battery terminals were visibly connected to the named material after focus',
            'material':material,'evidence':connections,'conductivity':'Unknown','official_success':'not_inferred'}

def verify_public_focus(envelope, expected_target):
    require(isinstance(envelope,EpisodeEnvelope),"Invalid ScienceWorld envelope")
    require(type(expected_target) is str and bool(expected_target.strip()),"Missing expected target")
    if not re.search(r'\b'+re.escape(expected_target.strip())+r'\b',envelope.instruction,re.I):
        return {'status':'Unknown','reason':'target_not_grounded_in_public_goal'}
    rows=envelope.metadata.get('executed_public_actions',[])
    if not isinstance(rows,list):return {'status':'Unknown','reason':'missing_public_actions'}
    feedback={e.source_id:e for e in envelope.feedback}
    for row in rows:
        if not isinstance(row,dict):return {'status':'Unknown','reason':'malformed_action_evidence'}
        action=row.get('action');step=row.get('step')
        matching=next((a for a in envelope.actions if a.step==step),None)
        obs=feedback.get(row.get('observation_source_id'))
        if (not isinstance(action,str) or not matching or not matching.executed or
            digest(action)!=matching.action_sha256 or row.get('action_sha256')!=matching.action_sha256 or
            not obs or obs.step!=step or row.get('observation_sha256')!=obs.source_hash or
            row.get('admissible_before_execution') is not True):
            return {'status':'Unknown','reason':'unbound_or_tampered_action_observation'}
        parsed=re.fullmatch(r'focus on\s+(.+?)\s*',action,re.I)
        if not parsed:continue
        if parsed.group(1).casefold()!=expected_target.strip().casefold():
            return {'status':'Contradicted','reason':'wrong_target'}
        escaped=re.escape(expected_target.strip())
        if re.search(r'\b(?:failed|cannot|not|unable)\b',obs.content,re.I):
            return {'status':'Contradicted','reason':'observation_reports_failure'}
        if re.fullmatch(r'\s*(?:you\s+)?focus(?:ed)?\s+on\s+(?:the\s+)?'+escaped+r'[.!]?\s*',obs.content,re.I):
            return {'status':'Supported','reason':'public_focus_confirmed','action_step':step,
                    'observation_source_id':obs.source_id,'observation_sha256':obs.source_hash}
        return {'status':'Unknown','reason':'observation_does_not_confirm_focus'}
    return {'status':'Unknown','reason':'no_focus_action'}
