"""Independent lifecycle and formation ablation for ScienceWorld."""

from csem.scienceworld_local_memory import ScienceWorldLocalMemory
from csem.scienceworld_memory import ScienceWorldCSEMMemory
from csem.schema import require
from .scienceworld_production_runner import ScienceWorldProductionRunner

ARMS = ("original", "extended_update", "extended_local")


class ScienceWorldLocalEvidenceRunner(ScienceWorldProductionRunner):
    def __init__(self, *, arm, memory_tokens=4000, frozen_bank=None, **kwargs):
        require(arm in ARMS, "Unknown ScienceWorld ablation arm")
        memory_type = ScienceWorldLocalMemory if arm == "extended_local" else ScienceWorldCSEMMemory
        memory = memory_type(kwargs.get("count_tokens") or (lambda text: len(text.encode("utf8"))),
                             memory_tokens)
        if frozen_bank is not None:
            memory.restore(frozen_bank)
        super().__init__(method="CSEM Full", memory=memory, **kwargs)
        self.arm = arm
        self._extended_update = arm != "original"
        self._defer_update_until_close = True
        self._freeze_memory = frozen_bank is not None

    def _step_memory(self, task, actions, context, row):
        if self.arm != "extended_local":
            return context
        context, audit = self.memory.retrieve_public(task, actions)
        row["memory"].update(audit)
        self._journal({"event": "local_applicability", "task_id": task["task_id"],
                       "step_index": row["world_steps"] + 1, "memory": audit,
                       "rendered_context": context})
        return context

    def _update_memory(self, task, envelope, row):
        self._journal({"event": "public_formation_evidence", "task_id": task["task_id"],
                       "envelope": envelope.to_dict()})
        super()._update_memory(task, envelope, row)
