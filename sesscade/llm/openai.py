# This code has removed confidential information.
from llm.llm import LLM
import os
# from openai import AsyncOpenAI
from openai import OpenAI
# import asyncio
from client.agent.typings import AgentOutput, AgentOutputStatus
import asyncio

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

class OpenAILLM(LLM):
    def __init__(self, model_name:str, address:str, model_size:str = "bigger", rrq = None, session_id:str = None):
        super().__init__(False, model_name)
        self.model_name = model_name
        self.client:OpenAI = OpenAI(api_key=os.environ['OPENAI_API_KEY'], 
                                    base_url=os.environ['OPENAI_BASE_URL'] or address)
        self.rrq = rrq
        self.model_size = model_size
        self.in_tokens = 0
        self.out_tokens = 0
        
    async def get_first_tokens(self, query, k=15, threshold=0.5, agentstatus=False, session_reuse = None, sample_task=None):
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=query,
            temperature=1,
            max_tokens=100,
            stream=True,
            top_p=1
        ) 

        response_str = ""
        judge_criteria = k
        
        async for chunk in response:
            new_content = chunk.choices[0].delta.content
            response_str += new_content
            import re
            word_count = len(re.findall(r'\b\w+\b', response_str))
            action_match = re.search(r'action:', response_str, re.IGNORECASE)

            if word_count >= judge_criteria or action_match:
                # If "action:" is found, truncate at that point; otherwise, remove trailing incomplete word
                if action_match:
                    cleaned_response = response_str[:action_match.start()]
                else:
                    cleaned_response = re.sub(r'\s+\S*$', '', response_str)
                
                 # Check quality of the response
                if (sample_task):
                    query_str = sample_task
                else:
                    query_str = query[0]['content'].strip().split('.')[0] + "."

                query_str += " Now, " + query[-1]['content'].strip().split('.')[0] + "."

                # Check quality of the response
                if self.rrq and self.rrq(cleaned_response, self.model_size, query_str) > threshold:
                    response.close()
                    return AgentOutput(status=AgentOutputStatus.UPDATE_REQUIRED, content=None)

                # Set judge_criteria to a high value to skip further checks
                judge_criteria = 0x7fffffff
        
        if agentstatus:
            return AgentOutput(status=AgentOutputStatus.NORMAL, content=response_str)
        else:
            return response_str

    async def get_output_tokens(self, query, agentstatus=False, session_reuse = None):
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=query,
            temperature=0.7,
            max_tokens=100,
            top_p=1
        )
        self.in_tokens += response.usage.prompt_tokens
        self.out_tokens +=response.usage.completion_tokens 
        response = response.choices[0].message
        response_str = response.content
        if (agentstatus): 
            return AgentOutput(status=AgentOutputStatus.NORMAL, content=response_str)
        else:
            return response_str

    def append_user_input(self, origin, new):
        origin.append({"role": "user", "content": new})

    def append_system_input(self, origin, new):
        origin.append({"role": "system", "content": new})
