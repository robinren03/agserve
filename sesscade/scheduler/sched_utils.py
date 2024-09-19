import requests
from prometheus_client.parser import text_string_to_metric_families

from scheduler.protocol import AgentConfig
from typing import List, Tuple

import aiohttp, asyncio

async def get_metrics(url):
    try:  
        # 设置2秒的超时  
        timeout = aiohttp.ClientTimeout(total=2)  

        async with aiohttp.ClientSession(timeout=timeout) as session:  
            async with session.get(url+"/metrics") as response:  
                metrics_text = await response.text()  
                
    except asyncio.TimeoutError:
        return None  
    except aiohttp.ClientError: 
        return None  
    

    metrics_dict = {}

    for family in text_string_to_metric_families(metrics_text):
        metric_list = []
        for sample in family.samples:
            metric_data = {
                'name': sample[0],
                'labels': sample[1],
                'value': sample[2]
            }
            metric_list.append(metric_data)
        
        metrics_dict[family.name] = {
            'documentation': family.documentation,
            'type': family.type,
            'samples': metric_list
        }

    return metrics_dict

async def get_future_metrics(url):  
    timeout = aiohttp.ClientTimeout(total=2)  
    async with aiohttp.ClientSession(timeout=timeout) as session:  
        async with session.get(url + '/future') as response:  
            if response.status == 200:   
                json_response = await response.json()  
                return json_response.get("gpu_guess", [])  
            else:  
                return []  

def sp_at_time(config:AgentConfig, model_max_len: int, t:float, t0:float, rounds:float):
    point1 = config.tau * (model_max_len-config.ip) / config.p
    point2 = config.tau * rounds
    
    new_t = t - t0
    if new_t > point2:
        return 0
    elif new_t > point1:
        return model_max_len
    return config.ip + config.p * new_t / config.tau

def sp_breaking_point(config:AgentConfig, model_max_len: int, t0:float, rounds:float):
    point1 = round(config.tau * (model_max_len-config.ip) / config.p + t0, 2)
    point2 = round(config.tau * rounds + t0, 2)

    if point1 < point2:
        return [point1, point2]
    else:
        return [point2]

def maximum_sp(config:AgentConfig, model_max_len:int, t0:float, rounds:float, bps:List[Tuple[float, float]]):
    points = sp_breaking_point(config, model_max_len, t0, rounds)
    finish_point = points[-1]
    prev_p = bps[0]
    max_tokens = 0

    for t, sp in bps:
        if t<t0:
            prev_p = (t,sp) 
            continue
        if t>finish_point: break
        current_token = sp + sp_at_time(config, model_max_len, t, t0, rounds)
        if current_token > max_tokens:
            max_tokens = current_token

        for p in points:
            if prev_p[0] < p and t>=p:
                current_token = sp_at_time(config, model_max_len, p, t0, rounds) + (sp-prev_p[1])*(p-t)/(t-prev_p[0]) + sp
                if current_token > max_tokens:
                    max_tokens = current_token

        prev_p = (t,sp)
    return max_tokens / 16
        

if __name__ == "__main__":
    print(get_metrics("http://localhost:6001"))