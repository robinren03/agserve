import re
import threading
from config import Config
import enum


from client.agent_config import AgentConfig
import requests


from client.agent.typings import AgentOutput, AgentOutputStatus
import random
import aiohttp

import concurrent.futures

from typing import Dict

version = "v2"
PRE_REQUEST_URL = "/pre"
REQUEST_URL = "/get_machine" if version == "v1" else f"/get_machine/{version}"


class SerialJudgerClient:
    def __init__(self, base_url="http://localhost:3000"):
        self.base_url = base_url

    def call_qhj(self, prompt):
        url = f"{self.base_url}/qhj"
        payload = {"prompt": prompt}
        response = requests.post(url, json=payload)
        return response.json()

    def qhj(self, prompt):
        rst = self.call_qhj(prompt)
        return int(rst['result'])

    def call_rrp(self, prompt, token_per_round):
        url = f"{self.base_url}/rrp"
        payload = {
            "prompt": prompt,
            "token_per_round": token_per_round
        }
        response = requests.post(url, json=payload)
        return response.json()
    
    def rrp(self, prompt, token_per_round):
        rst = self.call_rrp(prompt, token_per_round)
        return int(rst['result']), float(rst['gpu_resource'])

    def call_rqj(self, prompt, model_info, question):
        url = f"{self.base_url}/rqj"
        payload = {
            "prompt": prompt,
            "model_info": model_info,
            "question": question
        }
        response = requests.post(url, json=payload)
        return response.json()
    
    def rqj(self, prompt, model_info, question):
        res = self.call_rqj(prompt, model_info, question)
        return float(res['result'])


class LLMCallerState(enum.Enum):
    '''
    LLMCallerState is an enumeration class that represents the current state of
    the LLMCaller. The states include:
    - INIT: The initial state of the LLMCaller.
    - READY_OPEN: The LLMCaller is ready to make a request to an open-source LLM API.
    - UPDATE_REQUESTED: The LLMCaller requests for a service update of LLM.
    - CHANGE_REQUESTED: The LLMCaller requests for change in service due to failed a-
      ttempts, service downgrade is possible in this case.
    - ERROR: The LLMCaller has encountered an error.
    '''
    INIT = 0
    READY = 1
    UPDATE_REQUESTED = 2
    CHANGE_REQUESTED = 3
    ERROR = 4

from llm.openai import OpenAILLM
from llm.opensrc import OpenLLM
from llm.llm import LLM
from llm.llumnix import Llumnix

class SimpleLLMCaller:
    def __init__(self, model_name = None, api_path=None, session_id=None, threshold:float = 0.5):
        self.llm:LLM = None
        if api_path is not None:
            self.llm = OpenLLM(model_name, api_path, session_id=session_id, rrq=None)
        self.api_path = api_path
        self.session_id = session_id
        self.prompt_token = 0
        self.gen_token = 0
        self.model = model_name
        self.threshold = threshold
    
    async def request_route(self):
        # self.llm = OpenAILLM("gpt-4", "https://api.openai.com/v1/chat/completions", model_size="bigger")
        pass

    async def call(self, prompt, session_reuse=-1, idx=-1, sample_task=None):
        if self.llm is None:
            return AgentOutput(status=AgentOutputStatus.CANCELLED, content=None)
        output = await self.llm.get_output_tokens(prompt, agentstatus=True, session_reuse=session_reuse)
        # print(output)
        return output
    
    def get_in_out_tokens(self):
        if (self.llm and not self.llm.is_open):
            self.prompt_token += self.llm.in_tokens
            self.gen_token += self.llm.out_tokens   
        return self.prompt_token, self.gen_token
    

    def release(self):
        if self.llm: self.llm.release()
    
    def can_promote(self):
        return False
    
    def request_update(self):
        # Not implemented, just keep the same
        self.llm = None
        return
    
    def request_change(self):
        # Not implemented, just keep the same
        return 

    def go_back(self):
        pass

class Eval2Caller(SimpleLLMCaller):
    '''
    Eval2Caller acts as the caller for eval2, which bypasses the scheduler and
    chooses the preset model directly. The Eval2Caller also includes
    SerialJudger.
    '''
    def __init__(self,
                 hier_url: Dict[str, str],
                 hier_local: Dict[str, str],
                 serial_judge_host:str = None, 
                 config:AgentConfig = AgentConfig(), check_freq:int = 8, 
                 threshold:float = 0.5, session_id=None):
        self.state = LLMCallerState.INIT
        self.hier_url = hier_url
        self.hier_local = hier_local
        self.config = config
        self.check_freq = check_freq
        self.current_level = -1
        if serial_judge_host:
            self.serial_judge = SerialJudgerClient(serial_judge_host) 
        else:
            self.serial_judge = None
        super().__init__(session_id=session_id, threshold=threshold)
        self.call_thread = None
        self.check_pass = True
        self.session_id = session_id
        self.retry_round = 0
        self.prompt_round = 0
    
    def check_quality(self, cleaned_response, query_str, real_threshold):
         if (self.serial_judge is None): 
             return
         rrq = self.serial_judge.rqj
         if rrq is not None:
            k=rrq(cleaned_response, self.model_size, query_str) 
            # print("RRQ", k)
            if k > real_threshold:
                self.check_pass = False
    
    async def request_route(self, prompt):
        '''
        request_route is a method that sends a request to the scheduler to
        determine the best route for the LLM API to use.
        '''
        hier = self.config.hier
        self.check_pass = True
        if self.serial_judge is not None:
            if (self.current_level >= len(hier) - 2): 
                self.current_level += 1
            else:
                query_str = prompt[0]['content']
                if len(prompt) > 1:
                    query_str += "\n\n" + prompt[-1]['content']
                hardness = self.serial_judge.qhj(query_str)
                self.current_level = max(self.current_level + 1, hardness) 
        else:
            self.current_level += 1

        if self.llm is not None:
            thread2 = threading.Thread(target=self.llm.release)
            thread2.start()
            if not self.llm.is_open:
                self.prompt_token += self.llm.in_tokens
                self.gen_token += self.llm.out_tokens
                self.llm.in_tokens = self.llm.out_tokens = 0

        if (self.current_level >= len(hier)):
            model_name = "gpt-4"
            self.model_size = "biggest"
            self.llm = OpenAILLM(model_name, "https://api.openai.com/v1/chat/completions", model_size="biggest") 
        else:
            model_name = hier[self.current_level]

            while model_name not in self.hier_url:
                self.current_level += 1
                if (self.current_level >= len(hier)):
                    model_name = "gpt-4"
                    self.model_size = "biggest"
                    self.llm = OpenAILLM(model_name, "https://api.openai.com/v1/chat/completions", model_size="biggest")
                    break
                else:
                    model_name = hier[self.current_level]
            
            if (self.current_level < len(hier)):
                self.model_size = ["big", "bigger", "biggest"][self.current_level]
                self.llm = OpenLLM(self.hier_local[model_name], self.hier_url[model_name], model_size=self.model_size, session_id=self.session_id)
        
        print(f"Route to model {model_name} is established.")
        self.model = model_name
        # if self.model == "gpt-4": self.state = LLMCallerState.ERROR
        self.state = LLMCallerState.READY

    def go_back(self):
        self.current_level = -1
        self.state = LLMCallerState.INIT
        self.call_thread = None
        self.prompt_round = 0
        self.retry_round = 0

    async def call(self, prompt, session_reuse=-1, idx=-1, sample_task=None):
        if self.call_thread is not None:
            self.call_thread.join()
            self.call_thread = None
            if not self.check_pass:
                self.retry_round += 1
                if (self.retry_round >= 2 or random.random() > Config.update_thres): 
                    self.retry_round = 0
                    self.state = LLMCallerState.UPDATE_REQUESTED
            else:
                self.prompt_round = 0
                self.retry_round = 0

        if self.state == LLMCallerState.INIT:
            await self.request_route(prompt)
        if self.state == LLMCallerState.UPDATE_REQUESTED:
            await self.request_route(prompt)
        if self.state == LLMCallerState.CHANGE_REQUESTED:
            return AgentOutput(status=AgentOutputStatus.CANCELLED, content=None)
        if self.state == LLMCallerState.READY:
            # print("Calling with", self.model)
            real_prompt = prompt
            self.prompt_round += 1
            response:AgentOutput = await self.llm.get_output_tokens(real_prompt, session_reuse=session_reuse, agentstatus=True)
            
            if response.status == AgentOutputStatus.CANCELLED:
                return response

            if response.status == AgentOutputStatus.CHANGE_REQUIRED:
                return AgentOutput(status=AgentOutputStatus.CANCELLED, content=None)
            
            elif response.status == AgentOutputStatus.UPDATE_REQUIRED and self.model != self.config.hier[-1]:
                self.state = LLMCallerState.UPDATE_REQUESTED
                self.prompt_round -= 1 
                return await self.call(prompt, idx)
            
            elif self.prompt_round >= self.check_freq and self.model != self.config.hier[-1]: # passed the thought check
                if (sample_task):
                    query_str = sample_task
                else:
                    query_str = prompt[0]['content'].strip().split('.')[0] + "."
                
                cleaned_response = response.content
                action_match = re.search(r'action:', cleaned_response, re.IGNORECASE)
                if action_match:
                    cleaned_response = cleaned_response[:action_match.start()]
                query_str += " Now, " + prompt[-1]['content'].strip().split('.')[0] + "."
                self.check_stage = idx
                self.call_thread = threading.Thread(target=self.check_quality, args=(cleaned_response, query_str, self.threshold))
                self.call_thread.start()

            self.retry_round = 0
            if (self.call_thread is None or self.call_thread.is_alive()):
                return response
            else:
                self.call_thread = None
                if self.check_pass:
                    return response
                else:
                    self.retry_round += 1
                    if (self.retry_round >= 2 or random.random() > Config.update_thres): 
                        self.retry_round = 0
                        self.state = LLMCallerState.UPDATE_REQUESTED
                    self.prompt_round -= 1 
                    return await self.call(prompt, idx)
        else:
            return AgentOutput(status=AgentOutputStatus.CANCELLED, content=None)
    
    def request_update(self):
        # if repeat too many times, then update
        self.state = LLMCallerState.UPDATE_REQUESTED
        self.prompt_round = 0
    
    def get_in_out_tokens(self):
        if (self.llm and not self.llm.is_open):
            self.prompt_token += self.llm.in_tokens
            self.gen_token += self.llm.out_tokens  
            self.llm.in_tokens = self.llm.out_tokens = 0 
        return self.prompt_token, self.gen_token
    
    def request_change(self):
        pass

    def can_promote(self):
        return False
    
    


class LLMCaller(SimpleLLMCaller):
    '''
    LLMCaller acts as the intermediate layer between AgentLite and the LLM API.
    It is responsible to make LLM accomodates with the client's needs in an 
    automated manner. The components of LLMCaller includes our three pretrained
    models: the Question Hardness Judge (QHJ), the Resource Requirement Predictor
    (RRP), the Response Quality Judge (RQJ).
    '''
    def __init__(self, serial_judge_host:str, scheduler_url, 
                 config:AgentConfig = AgentConfig(), check_freq:int = 8, 
                 threshold:float = 0.5, session_id=None):
        self.state = LLMCallerState.INIT
        self.prompt_at_check = 0
        self.prompt_round = 0
        self.retry_round = 0
        self.check_freq = check_freq
        self.config = config
        self.serial_judge = SerialJudgerClient(serial_judge_host) 
        self.use_storage = config.use_storage
        self.call_thread = None
        self.check_pass = True
        self.check_stage = 0
        self.scheduler_url = scheduler_url
        self.sent_config = False
        self.lowest_level = 0
        super().__init__(session_id=session_id, threshold=threshold)
    
    def check_quality(self, cleaned_response, query_str, real_threshold):
         if self.serial_judge.rqj(cleaned_response, self.model_size, query_str) > real_threshold:
             self.check_pass = False

    def go_back(self):
        self.state = LLMCallerState.INIT

    async def request_route(self, prompt, for_promotion = False):
        '''
        request_route is a method that sends a request to the scheduler to
        determine the best route for the LLM API to use.
        '''
        import threading  

        def send_async_post(url, json_data):  
            """Function to send asynchronous POST request."""  
            requests.post(url, json=json_data)  
        
        if (for_promotion and self.model == "gpt-4"):
            self.state = LLMCallerState.ERROR
            return
        
        pre_request_url = self.scheduler_url + PRE_REQUEST_URL  
        pre_request_data = {"hier": self.config.hier}  
        thread1 = threading.Thread(target=send_async_post, args=(pre_request_url, pre_request_data))  
        thread1.start()  
        self.check_pass = True

        if self.llm is not None:
            thread2 = threading.Thread(target=self.llm.release)
            thread2.start()
            if not self.llm.is_open:
                self.prompt_token += self.llm.in_tokens
                self.gen_token += self.llm.out_tokens
                self.llm.in_tokens = self.llm.out_tokens = 0

        # print("Requesting route!")
        with concurrent.futures.ThreadPoolExecutor() as executor:   
            rrp_future = executor.submit(self.serial_judge.rrp, prompt, self.config.token_per_round)  
            if (for_promotion and self.model == self.config.hier[1]): 
                hardness = len(self.config.hier) - 1
            else:
                query_str = prompt[0]['content']
                if len(prompt) > 1:
                    query_str += "\n\n" + prompt[-1]['content']
                qhj_future = executor.submit(self.serial_judge.qhj, query_str)
                hardness = qhj_future.result() 
            
            rounds, resource = rrp_future.result()  
        
        # print("Get rounds and hardness", rounds, hardness)
        self.config.anticipate_round = rounds
        
        if for_promotion:
            last_idx = 0
            for idx, model in enumerate(self.config.hier):
                if self.model == model:
                    last_idx = idx

            hardness = max(hardness, last_idx + 1)
        
        self.lowest_level = max(hardness, self.lowest_level)
        hardness = self.lowest_level
        
        if (version in ["v1", "v3"]):
            request_json = {
                "models_list":self.config.hier, 
                "anticipate_round":rounds,
                "lowest_model":hardness, 
                "virtual_kvcache":resource}
        else:
            request_json = {
                "models_list":self.config.hier, 
                "anticipate_round":rounds,
                "lowest_model":hardness, 
                "agent_config": {
                    "ip": len(prompt) + sum([len(p['content'].strip().split()) for p in prompt]),
                    "p": self.config.token_per_round,
                    "tau": self.config.round_duration
                }
            }
            
        # print("Requesting route with", request_json)
        async with aiohttp.ClientSession() as session:  
            # Construct the full URL if needed, assume self.scheduler_url is complete  
            async with session.post(self.scheduler_url + REQUEST_URL, json=request_json) as response:  
                if response.status == 200:
                    response = await response.json()
                    if response["model"] == self.model and self.api_path == response["addr"]:
                        return
                    self.api_path = response["addr"]
                    self.session_id = response["session_id"]
                    self.model = response["model"]
                    if self.model.startswith("gpt-4"):
                        self.model_size = "bigger"
                        self.llm = OpenAILLM(self.model, response["addr"], model_size="bigger",
                                        rrq=self.serial_judge.rqj, session_id=self.session_id)
                    else:
                        model_size = self.config.hier.index(self.model)
                        model_size = ["big", "bigger", "biggest"][model_size]
                        self.model_size = model_size
                        self.llm = OpenLLM(response["local_name"], response["addr"], model_size=model_size,
                                        session_id=self.session_id, rrq=self.serial_judge.rqj)
                    self.retry_round = 0
                    # print(f"Route to model {self.model} is established.")
                    self.sent_config = True
                    self.state = LLMCallerState.READY
                else:
                    print(f"Failed to get a route. Status code: {response.status}")
                    if (self.llm is None): self.state = LLMCallerState.ERROR
                
    async def call(self, prompt, session_reuse=-1, idx=-1, sample_task=None):
        if self.call_thread is not None:
            self.call_thread.join()
            self.call_thread = None
            if self.check_pass:
                self.prompt_at_check = self.check_stage
            else:
                self.retry_round += 1
                if (self.retry_round >= 2 or random.random() > Config.update_thres): 
                    self.retry_round = 0
                    self.state = LLMCallerState.UPDATE_REQUESTED
                if (self.use_storage): return AgentOutput(status=AgentOutputStatus.UPDATE_REQUIRED, content = self.prompt_at_check)

        if self.state == LLMCallerState.INIT:
            await self.request_route(prompt)
            if self.model == "gpt-4":
                self.state = LLMCallerState.ERROR
        if self.state == LLMCallerState.UPDATE_REQUESTED:
            await self.request_route(prompt, for_promotion=True)
        if self.state == LLMCallerState.CHANGE_REQUESTED:
            await self.request_route(prompt)
        if self.state == LLMCallerState.READY:
            real_prompt = prompt
            self.prompt_round += 1

            # if (self.prompt_round >= self.check_freq and self.model != "gpt-4"): 
            #     response:AgentOutput = await self.llm.get_first_tokens(real_prompt, session_reuse=session_reuse, agentstatus=True, sample_task=sample_task)
            # else: 
            #     response:AgentOutput = await self.llm.get_output_tokens(real_prompt, session_reuse=session_reuse, agentstatus=True)
            response:AgentOutput = await self.llm.get_output_tokens(real_prompt, session_reuse=session_reuse, agentstatus=True, config=self.config if self.sent_config else None)

            if response.status == AgentOutputStatus.CANCELLED:
                return response
            
            # print("Response in the middle", response.status)

            if response.status == AgentOutputStatus.CHANGE_REQUIRED and response.content is None:
                self.prompt_round -= 1 
                self.state = LLMCallerState.CHANGE_REQUESTED
                return await self.call(prompt, idx)
            elif response.status == AgentOutputStatus.CHANGE_REQUIRED and response.content:
                await self.request_route(prompt)
                response.status = AgentOutputStatus.NORMAL
            elif response.status == AgentOutputStatus.UPDATE_REQUIRED and self.model != self.config.hier[-1]:
                self.retry_round += 1
                if (self.retry_round >= 2 or random.random() > Config.update_thres): 
                    self.retry_round = 0
                    self.state = LLMCallerState.UPDATE_REQUESTED

                if (self.use_storage): return AgentOutput(status=AgentOutputStatus.UPDATE_REQUIRED, content = self.prompt_at_check)
                else:
                    self.prompt_round -= 1 
                    return await self.call(prompt, idx)
                
            if self.prompt_round >= self.check_freq and self.model != self.config.hier[-1]: # passed the thought check
                if (sample_task):
                    query_str = sample_task
                else:
                    query_str = prompt[0]['content'].strip().split('.')[0] + "."
                
                cleaned_response = response.content
                action_match = re.search(r'action:', cleaned_response, re.IGNORECASE)
                if action_match:
                    cleaned_response = cleaned_response[:action_match.start()]
                query_str += " Now, " + prompt[-1]['content'].strip().split('.')[0] + "."
                self.check_stage = idx
                self.call_thread = threading.Thread(target=self.check_quality, args=(cleaned_response, query_str, self.threshold))
                self.call_thread.start()

            self.retry_round = 0
            if (self.call_thread is None or self.call_thread.is_alive()):
                return response
            else:
                self.call_thread = None
                if self.check_pass:
                    self.prompt_at_check = idx
                    return response
                else:
                    self.retry_round += 1
                    if (self.retry_round >= 2 or random.random() > Config.update_thres): 
                        self.retry_round = 0
                        self.state = LLMCallerState.UPDATE_REQUESTED

                    if (self.use_storage): return AgentOutput(status=AgentOutputStatus.UPDATE_REQUIRED, content = self.prompt_at_check)
                    else:
                        self.prompt_round -= 1 
                        return await self.call(prompt, idx)
        else:
            return AgentOutput(status=AgentOutputStatus.CANCELLED, content=None)
    
    def request_update(self):
        # if repeat too many times, then update
        self.state = LLMCallerState.UPDATE_REQUESTED
        self.prompt_round = 0
    
    def get_in_out_tokens(self):
        if (self.llm and not self.llm.is_open):
            self.prompt_token += self.llm.in_tokens
            self.gen_token += self.llm.out_tokens  
            self.llm.in_tokens = self.llm.out_tokens = 0 
        return self.prompt_token, self.gen_token
    
    def request_change(self):
        self.state = LLMCallerState.CHANGE_REQUESTED
        self.prompt_round = 0

    def can_promote(self):
        # return self.model != "gpt-4"
        return self.model != self.config.hier[-1]
    
class LlumnixCaller(Eval2Caller):
    '''
    Eval2Caller acts as the caller for eval2, which bypasses the scheduler and
    chooses the preset model directly. The Eval2Caller also includes
    SerialJudger.
    '''
    def __init__(self,
                 hier_url: Dict[str, str],
                 hier_local: Dict[str, str],
                 serial_judge_host:str = None, 
                 config:AgentConfig = AgentConfig(), check_freq:int = 8, 
                 threshold:float = 0.5, session_id=None):
        super().__init__(hier_url=hier_url, hier_local=hier_local,
                         serial_judge_host=serial_judge_host,
                         config=config, check_freq=check_freq,
                         session_id=session_id, threshold=threshold)

    
    async def request_route(self, prompt):
        '''
        request_route is a method that sends a request to the scheduler to
        determine the best route for the LLM API to use.
        '''
        hier = self.config.hier
        self.check_pass = True
        if self.serial_judge is not None:
            if (self.current_level >= len(hier) - 2): 
                self.current_level += 1
            else:
                query_str = prompt[0]['content']
                if len(prompt) > 1:
                    query_str += "\n\n" + prompt[-1]['content']
                hardness = self.serial_judge.qhj(query_str)
                self.current_level = max(self.current_level + 1, hardness) 
        else:
            self.current_level += 1

        if self.llm is not None:
            thread2 = threading.Thread(target=self.llm.release)
            thread2.start()
            if not self.llm.is_open:
                self.prompt_token += self.llm.in_tokens
                self.gen_token += self.llm.out_tokens
                self.llm.in_tokens = self.llm.out_tokens = 0

        if (self.current_level >= len(hier)):
            model_name = "gpt-4"
            self.model_size = "biggest"
            self.llm = OpenAILLM(model_name, "https://api.openai.com/v1/chat/completions", model_size="biggest") 
        else:
            model_name = hier[self.current_level]

            while model_name not in self.hier_url:
                self.current_level += 1
                if (self.current_level >= len(hier)):
                    model_name = "gpt-4"
                    self.model_size = "biggest"
                    self.llm = OpenAILLM(model_name, "https://api.openai.com/v1/chat/completions", model_size="biggest")
                    break
                else:
                    model_name = hier[self.current_level]
            
            if (self.current_level < len(hier)):
                self.model_size = ["big", "bigger", "biggest"][self.current_level]
                self.llm = Llumnix(self.hier_local[model_name], self.hier_url[model_name], model_size=self.model_size, session_id=self.session_id)
        
        print(f"Route to model {model_name} is established.")
        self.model = model_name
        self.state = LLMCallerState.READY
    
    def request_change(self):
        pass

    def can_promote(self):
        return self.model != "gpt-4"