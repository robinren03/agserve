import asyncio
from typing import List, Dict, Any, Tuple
from client.inference import SimpleLLMCaller, LLMCaller
from client.agent.typings import (
    TaskOutput,
    AgentOutput,
    ChatHistoryItem,
    SampleIndex,
    TaskSampleExecutionResult,
)

class Session:
    def __init__(self, scheduler_url=None, caller:LLMCaller = None, session_id=None, model_name=None, api_path=None) -> None:
        self.history: List[ChatHistoryItem] = []
        if caller is None: 
            self.caller = SimpleLLMCaller(session_id=session_id, model_name=model_name, api_path = api_path)
        else:
            self.caller = caller
        self.sample_task = None
        
    def inject(self, item):
        if not item:
            return
        if isinstance(item, ChatHistoryItem):
            self.history.append(item)
        elif isinstance(item, Dict):
            self.history.append(ChatHistoryItem.parse_obj(item))
        elif isinstance(item, List):
            for sub_item in item:
                self.inject(sub_item)
        else:
            raise TypeError("Unsupported type %s" % type(item))

    def clear(self):
        self.history = []

    @staticmethod
    def _calc_segments(msg: str):
        segments = 0
        current_segment = ""
        inside_word = False

        for char in msg:
            if char.isalpha():
                current_segment += char
                if not inside_word:
                    inside_word = True
                if len(current_segment) >= 7:
                    segments += 1
                    current_segment = ""
                    inside_word = False
            else:
                if inside_word:
                    segments += 1
                    current_segment = ""
                    inside_word = False
                if char not in [" ", "\n"]:
                    segments += 1

        if len(current_segment) > 0:
            segments += 1

        return segments

    def filter_messages(self, messages: List[ChatHistoryItem]) -> List[ChatHistoryItem]:
        if len(messages) % 2 != 1:
            print(messages)
        assert len(messages) % 2 == 1, "Invalid message length"

        threshold_segments = 8000
        return_messages: List[ChatHistoryItem] = []
        # only include the latest {threshold_segments} segments

        segments = self._calc_segments(messages[0].content)

        for message in messages[:0:-1]:
            segments += self._calc_segments(message.content)
            if segments >= threshold_segments:
                break
            return_messages.append(message)

        if len(return_messages) > 0 and return_messages[-1].role == "user":
            return_messages.pop()

        instruction = messages[0].content

        omit = len(messages) - len(return_messages) - 1

        if omit > 0:
            instruction += f"\n\n[NOTICE] {omit} messages are omitted."
            # print(f"Warning: {omit} messages are omitted.")

        return_messages.append(ChatHistoryItem(role="user", content=instruction))

        return_messages.reverse()
        return return_messages

    def convert_to_input(self, messages: List[ChatHistoryItem]) -> List[Dict[str, str]]:
        return [{"role": "assistant" if message.role=="agent" else "user", "content": message.content} for message in messages]

    async def action(self, *injection, reuse_adjuster=2) -> AgentOutput:
        self.inject(list(injection))
        # print("pulling env")
        messages = self.convert_to_input(self.filter_messages(self.history))
        session_reuse = len(self.history) - reuse_adjuster if len(self.history) == len(messages) else 2
        agent_response = await self.caller.call(messages, session_reuse=session_reuse, idx=len(self.history), sample_task=self.sample_task)
        self.history.append(
            ChatHistoryItem(
                role="agent", content=agent_response.content or agent_response.status
            )
        )
        return agent_response

    async def finish(self) -> None:
        self.caller.release()

    def can_promote(self) -> bool:
        return self.caller.can_promote()

    def request_promote(self) -> bool:
        self.caller.request_update()

    def request_change(self) -> bool:
        self.caller.request_change()

    def get_openai_tokens(self) -> Tuple[int, int]:
        return self.caller.get_in_out_tokens()
    
    def go_back(self) -> bool:
        self.caller.go_back()
        
class Task:
    def __init__(self, name: str, concurrency: int = 1, *args, **kwargs):
        self.name = name
        self.concurrency = concurrency

    def get_indices(self) -> List[SampleIndex]:
        raise NotImplementedError()

    async def start_sample(
        self, index: SampleIndex, session: Session
    ) -> TaskSampleExecutionResult:
        raise NotImplementedError()

    def calculate_overall(self, results: List[TaskOutput]) -> Dict[str, Any]:
        raise NotImplementedError()

    def release(self):
        pass


class VirtualTask(Task):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(name="virtual-task", *args, **kwargs)

    def get_indices(self) -> List[Any]:
        return list(range(10))

    async def start_sample(self, index, session: Session):
        # print("task start sample")
        for loop_times in range(3):
            await asyncio.sleep(1)
            res = await session.action(
                {"role": "user", "content": "Loop: %d" % loop_times}
            )
            # print("TASK", res)
        return {"succeed": True, "round": 10}

    def calculate_overall(self, results: List[TaskOutput]) -> Dict[str, Any]:
        return {"score": 0.4}
