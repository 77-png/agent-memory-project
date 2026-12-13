"""Zero-retry DeepSeek binding and lossless ScienceWorld action-ID protocol."""
from __future__ import annotations

from .m10_e_logging import observe_transport_memory
import re

from csem.schema import SchemaError, digest, require
from .alfworld_deepseek import _usage
from .alfworld_production_runner import ProviderUsage
from .clocking import call_with_monotonic_latency

MODEL_ID="deepseek-flash"
MODEL_VERSION="DeepSeek-V4.1-Flash-1017"
CONTEXT_TOKENS=1_000_000
CHAT_BOS="<\uFF5Cbegin\u2581of\u2581sentence\uFF5C>"
CHAT_USER="<\uFF5CUser\uFF5C>"
CHAT_ASSISTANT="<\uFF5CAssistant\uFF5C>"
PROMPT_TEMPLATE="""You are a frozen-weight ReAct agent acting in ScienceWorld.
Public task:
{goal}

Current public observation:
{observation}

Retrieved long-term memory (may be empty):
{memory}

Available actions (lossless ID-to-action mapping):
{actions}

Choose exactly one listed action ID. Respond exactly as:
Thought: <brief reasoning>
Action-ID: <exact ID>
"""

def conservative_input_token_bound(prompt):
    require(type(prompt) is str,"Invalid ScienceWorld prompt")
    serialized=CHAT_BOS+CHAT_USER+prompt+CHAT_ASSISTANT
    return len(serialized.encode("utf-8"))


class ScienceWorldProviderResponseFailure(Exception):
    """A billable response arrived but failed the frozen output contract."""
    def __init__(self, reason, *, usage, raw_content=None, provider_response_id=None,
                 failure_class="system_integrity_failure", response_diagnostics=None):
        super().__init__(reason)
        self.reason = reason
        self.failure_class = failure_class
        self.usage = usage
        self.raw_content = raw_content
        self.provider_response_id = provider_response_id
        self.response_diagnostics = response_diagnostics or {}


class ScienceWorldProviderUsageFailure(Exception):
    def __init__(self, provider_response_id, response_diagnostics):
        super().__init__("Provider usage missing or invalid")
        self.provider_response_id = provider_response_id
        self.response_diagnostics = response_diagnostics


def prompt_sha256():return digest(PROMPT_TEMPLATE)

def lossless_action_table(actions):
    require(type(actions) in (tuple,list) and bool(actions)
            and all(type(x) is str and bool(x) for x in actions),"Invalid action table")
    width=max(4,len(str(len(actions))))
    mapping={f"A{index:0{width}d}":action for index,action in enumerate(actions,1)}
    return "\n".join(key+"\t"+value for key,value in mapping.items()),mapping

def render_prompt(goal,observation,memory,actions):
    table,mapping=lossless_action_table(actions)
    return PROMPT_TEMPLATE.format(goal=goal,observation=observation,
        memory=memory or "(empty)",actions=table),mapping

class ScienceWorldDeepSeekProvider:
    network=True
    def __init__(self,transport):require(callable(transport),"Invalid transport");self.transport=transport;self.calls=0
    def complete(self,*,prompt,action_map,model,max_output_tokens,**_):
        require(model==MODEL_ID and type(max_output_tokens)is int and max_output_tokens>0,"Provider contract drift")
        request={"model":model,"messages":[{"role":"user","content":prompt}],"temperature":0,
            "max_tokens":max_output_tokens,"stream":False,"extra_body":{"thinking":{"type":"disabled"}}}
        observe_transport_memory(request['messages'])
        response,elapsed=call_with_monotonic_latency(self.transport,**request);self.calls+=1
        envelope=response if isinstance(response,dict) else {}
        response_id=envelope.get("id") if type(envelope.get("id")) is str else None
        choices=envelope.get("choices")
        has_choice=isinstance(choices,list) and len(choices)==1 and type(choices[0]) is dict
        choice=choices[0] if has_choice else {}
        message=choice.get("message")
        content=message.get("content") if type(message) is dict else None
        reason=choice.get("finish_reason")
        complete=reason=="stop" and type(content) is str and bool(content.strip())
        diagnostics=dict(finish_reason=reason if reason in (
            None,"stop","length","content_filter","tool_calls","function_call") else "unrecognized",
            content_type=type(content).__name__ if type(message) is dict else "invalid_message",
            output_complete=complete)
        try:
            prompt_tokens,completion_tokens,cached,reasoning=_usage(response)
        except SchemaError:
            raise ScienceWorldProviderUsageFailure(response_id, diagnostics) from None
        usage=ProviderUsage(prompt_tokens,completion_tokens,cached,reasoning,float(elapsed))
        if not has_choice:
            raise ScienceWorldProviderResponseFailure(
                "provider_choices_mismatch", usage=usage,
                provider_response_id=response_id,
                response_diagnostics=diagnostics,
                failure_class="system_integrity_failure")
        if not complete:
            explicit_length=(reason=="length" and bool(response_id)
                             and type(content) is str and bool(content.strip()))
            raise ScienceWorldProviderResponseFailure(
                "provider_output_length" if explicit_length else "provider_response_incomplete",
                usage=usage,
                provider_response_id=response_id,
                response_diagnostics=diagnostics,
                failure_class="system_integrity_failure")
        match=re.search(r"(?:^|\n)Action-ID:\s*(A\d+)\s*$",content)
        if not (match is not None and match.group(1) in action_map):
            raise ScienceWorldProviderResponseFailure(
                "provider_action_id_not_admissible", usage=usage, raw_content=content,
                provider_response_id=response_id,
                response_diagnostics=diagnostics,
                failure_class="model_output_failure")
        return {"action":action_map[match.group(1)],"usage":usage,"raw_content":content,
                "provider_response_id":response_id,"response_diagnostics":diagnostics}
