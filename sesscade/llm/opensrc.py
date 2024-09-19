# This code has removed confidential information.
from llm.llm import LLM
# from openai import AsyncOpenAI
from client.agent.typings import AgentOutput, AgentOutputStatus
import requests


class OpenLLM(LLM):
    def __init__(self, model_name:str, address:str, model_size:str = "smaller", rrq = None, session_id:str = None):
        super().__init__(True, model_name)
        openai_api_key = "EMPTY"
        openai_api_base = address
        self.api_key = openai_api_key
        self.base_url = openai_api_base
        self.rrq = rrq
        self.session_id = session_id
        self.model_size = model_size

    async def get_first_tokens(self, query, k=20, threshold=0.5, agentstatus=False, session_reuse=-1, sample_task=None):
        response = requests.post(
            url=self.base_url + "/v1/chat/completions",
            headers={
                "Authorization": self.api_key,
                "Content-Type": "application/json"
            },
            json={
                "model": self.model_name,
                "messages": query,
                "temperature": 1,
                "max_tokens": 100,
                "stream": True,
                "top_p": 1,
                "session_id": self.session_id,
                "session_reuse": session_reuse
            },
            stream=True
        )

        response_str = ""
        judge_criteria = k
        left_brace = 0
        chunk = ""
        try:
            for ch in response.iter_content():
                in_char = ch.decode("utf-8")
                if in_char == "{":
                    left_brace += 1
                if left_brace > 0:
                    chunk += in_char
                if in_char == "}":
                    left_brace -= 1
                    if left_brace == 0:
                        import json
                        chunk = json.loads(chunk)
                        response_str += chunk["choices"][0]["delta"].get("content", "")
                        chunk = ""
                        import re
                        word_count = len(re.findall(r'\b\w+\b', response_str))
                        action_match = re.search(r'action:', response_str, re.IGNORECASE)

                        if judge_criteria < 0x7fffffff and (word_count >= judge_criteria or action_match):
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
                            
                            if (action_match): real_threshold = threshold
                            else: real_threshold = threshold + 0.1
                            
                            if self.rrq is not None and self.rrq(cleaned_response, self.model_size, query_str) > real_threshold:
                                # print("Checked failed!", cleaned_response)
                                response.close()
                                return AgentOutput(status=AgentOutputStatus.UPDATE_REQUIRED, content=None)
                            # print("Checked okay!", cleaned_response)

                            # Set judge_criteria to a high value to skip further checks
                            judge_criteria = 0x7fffffff
        except requests.exceptions.ChunkedEncodingError as e:
            print("Chunked encoding error", e)
            return AgentOutput(status=AgentOutputStatus.CHANGE_REQUIRED, content=None)

        if agentstatus:
            return AgentOutput(status=AgentOutputStatus.SAVE_STATE, content=response_str)
        return response_str

    async def get_output_tokens(self, query, agentstatus=False, session_reuse = -1):
        try:
            content = {
                    "model": self.model_name,
                    "messages": query,
                    "temperature": 1.0,
                    "max_tokens": 100,
                    "top_p": 1,
                    "session_id": self.session_id,
                    "session_reuse": session_reuse
                }
            response = requests.post(
                url=self.base_url + "/v1/chat/completions",
                headers={
                    "Authorization": self.api_key,
                    "Content-Type": "application/json"
                },
                json=content,
                timeout=60
            )
        except requests.exceptions.ConnectionError:
            return AgentOutput(status=AgentOutputStatus.CHANGE_REQUIRED, content=None)
        except requests.exceptions.ReadTimeout:
            return AgentOutput(status=AgentOutputStatus.CHANGE_REQUIRED, content=None)
        
        if (response.status_code != 200):
            try:
                health_check = requests.get(self.base_url + "/health", timeout=2)
                if health_check.status_code == 200:
                    return AgentOutput(status=AgentOutputStatus.AGENT_CONTEXT_LIMIT, content=f"Request failed with {response.status_code}")
                else:
                    return AgentOutput(status=AgentOutputStatus.CHANGE_REQUIRED, content=None)
            except:
                return AgentOutput(status=AgentOutputStatus.CHANGE_REQUIRED, content=None)
        
        response= response.json()
        response = response['choices'][0]
        response_str = response['message']['content']
        if (agentstatus): 
            return AgentOutput(status=AgentOutputStatus.NORMAL if response['stop_reason'] is None else AgentOutputStatus.AGENT_CONTEXT_LIMIT, content=response_str)
        return response_str

    def append_user_input(self, origin, new):
        origin.append({"role": "user", "content": new})

    def append_system_input(self, origin, new):
        origin.append({"role": "system", "content": new})

    def release(self):
        import threading
        def send_post_request(url, headers, json):
            try:
                requests.post(url, headers=headers, json=json)
            except requests.exceptions.RequestException as e:
                print(f"Request failed: {e}")

        if self.session_id is None:
            return 
        url=self.base_url + "/v1/chat/completions"
        headers={
                "Authorization": self.api_key,
                "Content-Type": "application/json"
        }
        json={
            "model": self.model_name,
            "messages": [],
            "request_stop": True,
            "session_id": self.session_id
        }
        thread = threading.Thread(target=send_post_request, args=(url, headers, json))
        thread.start()
