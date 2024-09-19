import abc
import asyncio

class LLM(abc.ABC):
    def __init__(self, is_open:bool, model_name:str):
        self.is_open = is_open
        self.model_name = model_name
    
    def get_open(self):
        return self.is_open 

    def get_modelname(self, model_name):
        return self.model_name
    
    @abc.abstractclassmethod
    async def get_first_tokens(self, query, k=10, threshold=0.5, agentstatus=False, session_reuse = None):
        pass

    @abc.abstractclassmethod
    async def get_output_tokens(self, query, agentstatus=False, session_reuse = -1):
        pass

    @abc.abstractclassmethod
    def append_user_input(self, origin, new):
        pass

    @abc.abstractclassmethod
    def append_system_input(self, origin, new):
        pass
    
    def release(self):
        pass