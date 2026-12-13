"""PACE-only contract hardening. Frozen baselines and M17-C stay untouched."""
import re

from csem.alfworld_contract import parse_placement_public
from csem.alfworld_state_contract import parse_state_transformation_public
from csem.alfworld_state_memory import public_protocol_text
from csem.schema import canonical, digest
from m6_memory_runner.alfworld_production_runner import ALFWorldProductionRunner
from reports.m17_c_pace_native_runner.runner import PaceBank as PriorBank, PaceRunner as PriorRunner, public_state
from baselines.trajectory_memory import embed


def fields(goal):
    for parser in (parse_state_transformation_public, parse_placement_public):
        parsed = parser(goal)
        if not parsed.issues:
            return {f.path: f.value for f in parsed.facts}
    return {}


def full_status(source, unit, target, state):
    previous = fields(source["goal"])
    if not previous or not target:
        return "Unknown"
    if previous != target:
        return "Conflict"
    if state.get("has_effect") or state.get("anomaly"):
        return "Conflict"
    proof = unit.get("full_proof")
    if not proof or not proof["actions"] or not set(proof["actions"]) <= state.get("admissible_hashes", set()):
        return "Unknown"
    return "Compatible" if tool_protocol(target, state) else "Unknown"


def tool_protocol(target, state):
    tool = target.get("transformation.tool_type")
    return bool(tool and state.get("protocol") == public_protocol_text(tool))


class PaceBank(PriorBank):
    def update(self, trajectory):
        before = self.snapshot()
        try:
            result = super().update(trajectory)
            if result["added"]:
                row = self.rows[-1]
                goal = fields(row["goal"])
                obj = goal["selection.entities"][0].replace(" ", "")
                dest = goal["mutation.target"].replace(" ", "")
                relation = goal["placement.relation"]
                operation = goal["transformation.operation"]
                for unit in row["units"]:
                    if unit["kind"] != "Full Trajectory":
                        continue
                    # Native "move ... to ..." alone cannot prove in versus on.
                    pickup = transform = False
                    for event in unit["text"]:
                        text = event["text"].lower().strip()
                        if re.fullmatch(rf"you pick up the {re.escape(obj)} (\d+) from the .+\.", text):
                            pickup = re.fullmatch(rf"you pick up the ({re.escape(obj)} \d+) from the .+\.", text)[1]
                        if pickup and re.fullmatch(rf"you {operation} the {pickup} using the .+\.", text):
                            transform = True
                        if transform and re.fullmatch(rf"you (?:put|place) the {pickup} {relation} the {re.escape(dest)} \d+\.", text):
                            unit["full_proof"] = {"actions": [a["action_sha256"] for a in trajectory.actions if a["executed"]]}
                            break
                if len(self.snapshot().encode()) > self.capacity:
                    raise RuntimeError("PACE capacity exceeded")
            return result
        except Exception:
            self.restore(before)
            raise

    def route(self, goal, state):
        target = fields(goal)
        query = embed(goal)
        ranked = sorted(self.rows, key=lambda r: -sum(v * query.get(k, 0) for k,v in embed(r["goal"]).items()))
        context, decisions = "", []
        for source in ranked:
            old = fields(source["goal"])
            for unit in source["units"]:
                kind = unit["kind"]
                status = "Unknown"
                if kind == "Full Trajectory":
                    status = full_status(source, unit, target, state)
                elif kind == "Local Segment":
                    if any(x.split()[0] == unit["container"] for x in state["closed"]):
                        status = "Compatible"
                    elif any(v.startswith(unit["container"]+" ") and e=="open" for e,v in state["effects"]):
                        status = "Conflict"
                elif kind == "Strategy" and old and target:
                    relevant = ("selection.entity_type", "selection.entities", "placement.required_count",
                                "transformation.operation", "transformation.required_state")
                    if any(old.get(k) != target.get(k) for k in relevant) or state.get("confirmed_transformation_or_placement"):
                        status = "Conflict"
                    elif tool_protocol(target,state) and not state.get("anomaly"):
                        status = "Compatible"
                wire = canonical([dict(id=unit["id"],kind=kind,source_task_id=source["task_id"],
                                      source_span=unit["span"],experience=unit["text"])])
                tokens = self.count(wire)
                accepted = not context and status == "Compatible" and tokens <= self.limit
                if accepted:
                    context = wire
                decisions.append(dict(id=unit["id"],granularity=kind,status=status,accepted=accepted,
                     actual_tokens=tokens,source_task_id=source["task_id"],span=unit["span"],
                     over_budget=tokens>self.limit))
        return context, decisions


class PaceRunner(PriorRunner):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for part in self.partitions.values():
            part.adapter = PaceBank(part.owner, self.count_tokens, 4000)

    def run_task(self, task):
        self.anomaly_seen = set()
        return super().run_task(task)

    def _prompt(self,goal,observation,history,actions,memory,public_protocol):
        bank = self.partitions[self.task.category].adapter
        state = public_state(observation,actions,history)
        self.effects_seen.update(state["effects"])
        state["has_effect"] = bool(self.effects_seen)
        state["confirmed_transformation_or_placement"] = any(e in ("clean","cool","heat","move") for e,_ in self.effects_seen)
        state["protocol"] = public_protocol
        key = digest([state["closed"],sorted(self.effects_seen)])
        anomaly = " ".join(observation.lower().split()) if state["anomaly"] else ""
        fresh = anomaly and anomaly not in self.anomaly_seen
        if anomaly:
            self.anomaly_seen.add(anomaly)
        trigger = None
        if self.last is None:
            trigger = "task_start"
        elif self.dynamic and fresh:
            trigger = "explicit_anomaly"
        elif self.dynamic and key != self.last:
            trigger = "verified_effect_or_affordance_change"
        if trigger:
            current = dict(state, admissible_hashes={digest(a) for a in actions})
            self.context,self.decisions = bank.route(goal,current)
            self.trigger = trigger
            self.emit(event="retrieval",task_id=self.task.task_id,trigger=trigger,public_state=state,
                      decisions=self.decisions,memory=self.context)
        self.last = key
        # Revalidate the selected unit on every send in both arms. Static never
        # searches for a replacement during execution.
        context = self.context
        if context:
            selected = next(d for d in self.decisions if d["accepted"])
            unit = next(u for row in bank.rows for u in row["units"] if u["id"] == selected["id"])
            if unit["kind"] == "Full Trajectory":
                source = next(row for row in bank.rows if row["task_id"] == selected["source_task_id"])
                if full_status(source,unit,fields(goal),dict(state,admissible_hashes={digest(a) for a in actions})) != "Compatible":
                    context = ""
            elif unit["kind"] == "Local Segment":
                if not any(x.split()[0] == unit["container"] for x in state["closed"]):
                    context = ""
            elif state["confirmed_transformation_or_placement"] or state["anomaly"]:
                context = ""
        prompt = ALFWorldProductionRunner._prompt(self,goal,observation,history,actions,context,public_protocol)
        self.emit(event="actor_prompt_prepared",task_id=self.task.task_id,prompt_hash=digest(prompt),
                  trigger=self.trigger,selected=[d for d in self.decisions if d["accepted"]] if context else [],
                  input_tokens=self.count_tokens(prompt),memory_tokens=self.count_tokens(context) if context else 0)
        return prompt
