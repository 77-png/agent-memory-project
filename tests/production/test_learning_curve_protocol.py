import pytest

from m6_memory_runner.learning_curve import (BASELINE_METHODS,PrequentialPoint,
                                               build_prequential_curves)


TASKS=("task_a","task_b","task_c")


def rows(protocol="p1"):
    result=[]
    for mi,method in enumerate(BASELINE_METHODS):
        for position,task in enumerate(TASKS,1):
            result.append(PrequentialPoint(protocol,method,position,task,
              success_before_update=(position+mi)%2==0,actor_calls=position,
              input_tokens=position*100,output_tokens=position*10,
              provider_latency_seconds=float(position),cost_usd=float(position)/100,
              memory_bytes_after_update=0 if method=="No Memory" else position*50,
              update_committed=True))
    return result


def test_builds_true_prequential_cumulative_curves():
    result=build_prequential_curves(rows(),protocol_id="p1",task_order=TASKS)
    assert result["evaluation"]=="prequential_predict_then_update"
    for method,curve in result["curves"].items():
        assert [x["training_tasks_seen_before_prediction"] for x in curve]==[0,1,2]
        assert curve[-1]["cumulative_actor_calls"]==6
        assert curve[-1]["cumulative_input_tokens"]==600
        assert curve[-1]["cumulative_cost_usd"]==pytest.approx(.06)
    assert result["curves"]["No Memory"][-1]["memory_bytes_after_update"]==0
    assert result["curves"]["CSEM Full"][-1]["memory_bytes_after_update"]==150


def test_rejects_missing_duplicate_reordered_and_mixed_protocol_rows():
    base=rows()
    with pytest.raises(Exception):build_prequential_curves(base[:-1],protocol_id="p1",task_order=TASKS)
    duplicate=base.copy();duplicate[-1]=duplicate[-2]
    with pytest.raises(Exception):build_prequential_curves(duplicate,protocol_id="p1",task_order=TASKS)
    with pytest.raises(Exception):build_prequential_curves(base,protocol_id="p1",task_order=tuple(reversed(TASKS)))
    mixed=base.copy();mixed[-1]=PrequentialPoint(**{**mixed[-1].__dict__,"protocol_id":"p2"})
    with pytest.raises(Exception):build_prequential_curves(mixed,protocol_id="p1",task_order=TASKS)


def test_rejects_uncommitted_update_invalid_metrics_and_method_drift():
    base=rows();base[-1]=PrequentialPoint(**{**base[-1].__dict__,"update_committed":False})
    with pytest.raises(Exception):build_prequential_curves(base,protocol_id="p1",task_order=TASKS)
    with pytest.raises(Exception):PrequentialPoint("p","No Memory",1,"t",True,-1,0,0,0.0,0.0,0,True)
    with pytest.raises(Exception):build_prequential_curves(rows(),protocol_id="p1",task_order=TASKS,
      methods=("No Memory","CSEM Full","Basic Strategy Memory"))
