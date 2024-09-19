import fastapi
import asyncio
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from fastapi.requests import Request
from collections import deque 
from config import Config
from scheduler.protocol import RegisterMachineRequest, \
    GetMachineRequest, \
    PreRequest, \
    GetMachineRequestv2
from scheduler.sched_utils import maximum_sp
import time
import aiohttp

app = FastAPI()

model2api_block = {model:[] for model in Config.support_models}
model_request_times = {"llama-8b":1000, "llama-70b":2000} # the request times for each model
model_request_times_new = {"llama-8b": 1000, "llama-70b": 2000}
model_request_times_real = {"llama-8b": 1000, "llama-70b": 2000}
failed_request_times = {"llama-8b":1000, "llama-70b":2000}
last_update = {model:0 for model in Config.support_models} # the last update time for cache usage
last_update_v2 = {model:0 for model in Config.support_models}
model_coef = Config.model_coef
model_lock = {model: asyncio.Lock() for model in Config.local_models}
model_total_gpu = {model:0 for model in Config.local_models}
host_model2port_gpu = {}
api2local = {}
tmp_model_num = {}

register_lock = asyncio.Lock()
failed_url = {}
machine_lock = {}
cache_usage = {}

def calc_required_val(visited_time, model_num, coef):
    # TODO: may optimize the required val equation here with cache usage here
    # coef is here to correct the power of model_num (the number of sessions can be 
    # simutaneously run on the machine)
    if (model_num): return visited_time * coef / model_num
    else: return visited_time * coef / 8000

def get_host(url)->str:
    return ':'.join(url.split(":")[:-1])

def get_port(url)->int:
    return int(url.split(":")[-1])

import threading

async def maintenance_task():
    global tmp_model_num
    tmp_model_num = {"llama-8b":0, "llama-70b":0}
    await asyncio.sleep(80)
    released_time = time.time()
    while True:
        iterations = failed_url.items()
        for url, tm in iterations:
            if tm > 10:
                ok = False
                for model in Config.support_models:
                    for (t_url, total_block) in model2api_block[model]:
                        if (t_url == url):
                            await unregister_machine(RegisterMachineRequest(source_url=url, model=model, local_name="", 
                                gpu_cost= None, total_gpu_blocks=total_block), is_report=False)
                            break
                    if (ok): break
        required_values = {}  
        # tmp_model_num = {}
        released = False
        # global tmp_model_num
        tmp_model_num = {"llama-8b":0, "llama-70b":0}
        increased = {}
        for model in Config.loaded_models:
            tmp_model_num[model] = sum([block for _, block in model2api_block[model]])
            await update_cache_usage([url for url, _ in model2api_block[model]], model)
            old_time = model_request_times[model]
            model_request_times[model] = max(0, model_request_times_new[model] - model_request_times_real[model])  + model_request_times[model] * 0.5
            increased[model] = model_request_times[model] > old_time * 11 / 10
            if model_request_times_new[model] <= 4 + model_request_times_real[model]:
                model_request_times[model] /= 4
            model_request_times_real[model] = model_request_times_new[model]
            failed_request_times[model] *= 0.8     
        if time.time() < released_time + 60:
            await asyncio.sleep(25)
            continue

        for model, times in model_request_times.items(): 
            if model in Config.loaded_models: 
                coef = model_coef.get(model, 1)  
                required_values[model] = calc_required_val(times, tmp_model_num[model], coef)
        sorted_models = sorted(required_values.items(), key=lambda x: (-x[1], tmp_model_num[x[0]] * model_coef.get(x[0], 1)))
        busy_name = sorted_models[0][0]
        sp = -1
        avail_model = []
        
        while(abs(sp) <= len(sorted_models)):
            sp_name = sorted_models[sp][0]
            if (model_total_gpu[sp_name] == 0):
                sp -= 1
                continue
            from math import ceil
            sp_num_mac = model_total_gpu[sp_name] - ceil(Config.machine_cost[busy_name] / Config.machine_cost[sp_name]) * Config.machine_cost[sp_name]
            sp_num = Config.one_inst_block[sp_name] * sp_num_mac / Config.machine_cost[sp_name]
            if sp_num_mac > Config.machine_cost[sp_name]:
                sp_num = max(sp_num, 0.8 * tmp_model_num[sp_name] * sp_num_mac / model_total_gpu[sp_name])

            new_sp_val = calc_required_val(model_request_times[sp_name], sp_num, model_coef.get(sp_name, 1))
            if (new_sp_val >= sorted_models[0][1]):
                break
            sp -= 1
            if not increased[sp_name]: avail_model.append(sp_name)
        
        needed_gpu = Config.machine_cost[busy_name]

        for idx, model_name in enumerate(avail_model):
            url_block_num = sorted(model2api_block[model_name], key=lambda x: (cache_usage.get(x[0], 0), x[1]))
            # release the less busy urls first
            for url, block_num in url_block_num:
                total_lists = []
                avail_gpu = 0
                host = get_host(url)
                host_insts = host_model2port_gpu[get_host(url)]
                for model in avail_model[:idx+1]:
                    list_port_gpu = host_insts.get(model, None)
                    list_port_gpu = sorted(list_port_gpu, key=lambda x: x[1])
                    if Config.machine_cost[model] > needed_gpu:
                        port, gpu = list_port_gpu[0]
                        total_lists = [(host + ":" + str(port), model, gpu)]
                        avail_gpu = needed_gpu
                    else:
                        for port, gpu in list_port_gpu:
                            if gpu >= needed_gpu:
                                total_lists = [(host + ":" + str(port), model, gpu)]
                                avail_gpu = needed_gpu
                                break
                            elif gpu < needed_gpu:
                                total_lists.append((host + ":" + str(port), model, gpu))
                                avail_gpu += gpu
                            if avail_gpu >= needed_gpu: break

                    if (avail_gpu>=needed_gpu): 
                        break
                
                if (avail_gpu>=needed_gpu):
                    routines = []
                    for url, model, gpu_num in total_lists:
                        print(f"Unregister {url} of {model} for {busy_name}")
                        routines.append(unregister_machine(RegisterMachineRequest(source_url=url, model=model,  local_name="",
                            gpu_cost=gpu_num, total_gpu_blocks=-1), is_report=False))
                    asyncio.gather(*routines)
                    released = True
                    break
            
            if (released): 
                released_time = time.time()
                break
        await asyncio.sleep(25)
        

@app.on_event("startup")
def on_startup():
    asyncio.create_task(maintenance_task())

@app.get("/new_machine")
async def new_machine(num_gpu:int):
    required_values = {}  
    model_alloc = {}
    while (num_gpu > 0):
        for model, times in model_request_times.items():  
            if model not in Config.loaded_models: continue
            coef = model_coef.get(model, 1)  
            required_values[model] = calc_required_val(times, tmp_model_num[model], coef) 

        sorted_models = sorted(required_values.items(), key=lambda x: (-x[1], tmp_model_num[x[0]] * model_coef.get(x[0], 1)))  

        for model, _ in sorted_models:  
            if model in Config.loaded_models and num_gpu >= Config.machine_cost[model]:  
                if model in model_alloc:
                    model_alloc[model] += Config.machine_cost[model]
                else:
                    model_alloc[model] = Config.machine_cost[model]
                tmp_model_num[model] += Config.one_inst_block[model]
                num_gpu -= Config.machine_cost[model]
                break
        else:
            break
            
    ret_value = []
    for model, machine in model_alloc.items():
        if (machine & 1): ret_value.append((model, 1))
        if (machine & 2): ret_value.append((model, 2))
        if (machine & 4): ret_value.append((model, 4))
        if (machine & 8): 
            ret_value.append((model, 4))
            ret_value.append((model, 4))
        # ret_value.append((model, machine))

    if (len(ret_value) > 0): return JSONResponse(content={"alloc": ret_value})
        
    return JSONResponse(status_code=501, content={"reason":"Cannot find an available model"})

@app.post("/register_machine")
async def register_machine(request: RegisterMachineRequest):
    model_url = request.source_url
    model_name = request.model
    if model_name not in Config.support_models:
        return Response(status_code=501, content="Not supported model")
    else: 
        async with register_lock:
            model2api_block[model_name].append((model_url, request.total_gpu_blocks))
            api2local[model_url] = request.local_name
            machine_lock[model_url] = asyncio.Lock()
            failed_url[model_url] = 0
            host = get_host(model_url)
            port = get_port(model_url)
            num_gpu = request.gpu_cost
            if host not in host_model2port_gpu:
                host_model2port_gpu[host] = {}
            if model_name not in host_model2port_gpu[host]:
                host_model2port_gpu[host][model_name] = []
            host_model2port_gpu[host][model_name].append((port, num_gpu))
            model_total_gpu[model_name] += num_gpu
    return Response(status_code=200)

@app.post("/unregister_machine")
async def unregister_machine(request: RegisterMachineRequest, is_report: bool = True):
    model_url = request.source_url
    model_name = request.model
    if model_name not in Config.support_models:
        return Response(status_code=500, content="Not supported model")
    else:         
        async with register_lock:
            try:
                if request.total_gpu_blocks >= 0:
                    model2api_block[model_name].remove((model_url, request.total_gpu_blocks))
                else:
                    total_gpu_blocks =  -1
                    for url, block_num in model2api_block[model_name]:
                        if url == model_url:
                            total_gpu_blocks = block_num
                            break
                    model2api_block[model_name].remove((model_url, total_gpu_blocks))
                    tmp_model_num[model_name] -= total_gpu_blocks
                
                del failed_url[model_url]
                del machine_lock[model_url]
                del api2local[model_url]
                host = get_host(model_url)
                port = get_port(model_url)
                host_model2port_gpu[host][model_name].remove((port, request.gpu_cost))
                model_total_gpu[model_name] -= request.gpu_cost
                
            except ValueError or KeyError as e:
                print(e)
                return Response(status_code=500, content="Model has not been registered")
            finally:
                if not is_report:
                    # Send the model_url a model exit signal
                    async with aiohttp.ClientSession() as session:
                        exit_url = model_url + "/exit"
                        await session.get(exit_url)
    
    return Response(status_code=200)

async def update_url_stat(url):
    from scheduler.sched_utils import get_metrics
    metrics = await get_metrics(url)
    if metrics is None:
        failed_url[url] += 1
        cache_usage[url] = 1
        return 0
    
    async with machine_lock[url]:
        samples = metrics['vllm:gpu_cache_usage_perc']['samples']
        # print(samples)
        if len(samples)>0: cache_usage[url] = samples[0]['value']
        else: cache_usage[url] = 0
    # print(metrics["vllm:request_success"])
    samples = metrics["vllm:request_success"]["samples"]
    return 0 if len(samples)==0 else sum([sample["value"] for sample in samples])


async def update_url_stat_v2(url):
    # print("###Update url stat v2", url)
    from scheduler.sched_utils import get_future_metrics
    metrics = await get_future_metrics(url)
    global cache_usage_v2
    async with machine_lock[url]:
        cache_usage_v2[url] = metrics


async def update_cache_usage(urls, model):
    if len(urls) == 0 or last_update[model] + 1 > time.time():
        return
    tasks = []
    async with model_lock[model]:
        if last_update[model] + 1 > time.time():
            return
        for url in urls:
            tasks.append(update_url_stat(url))
        request_nums = await asyncio.gather(*tasks, return_exceptions=True)
        new_val = sum(request_nums) + failed_request_times[model]
        model_request_times_new[model] = new_val
        last_update[model] = time.time()

async def check_if_busy(urls, model):
    num_half_full = 0
    for url in urls:
        if cache_usage[url] > 0.05:
            num_half_full += 1
    num_machine = len(urls)
    return num_half_full / num_machine >= Config.busy_thres

def calc_relative_coef(model_a, model_b):
    coef_a = model_coef.get(model_a, 1)
    coef_b = model_coef.get(model_b, 1)
    return coef_a / coef_b

@app.post("/pre")
async def pre_request(request: PreRequest):
    hier = request.hier
    # print(hier)
    tasks = []
    for model in hier:
        if model in Config.local_models:
            tasks.append(update_cache_usage([url for url, _ in model2api_block[model]], model))
    await asyncio.gather(*tasks, return_exceptions=True)

@app.post("/get_machine")
async def get_machine_v1(request:GetMachineRequest):
    # print(request)
    # print(model2api_block)
    lowest_rank = request.lowest_model
    import uuid
    model_hi = request.models_list
    most_available_layer = None
    most_available_model = None
    most_available_score = float("inf")
    session_id = str(uuid.uuid1())

    for model in model_hi[lowest_rank:]:
        if model in Config.local_models:
            if len(model2api_block[model]) == 0:
                model_request_times[model] += request.anticipate_round / (3 - lowest_rank)
                failed_request_times[model] += request.anticipate_round / (3 - lowest_rank)
                continue

            await update_cache_usage([url for url, _ in model2api_block[model]], model)
            is_busy = await check_if_busy([url for url, _ in model2api_block[model]], model)
            if is_busy:
                closest_machine = None
                closest_cache = float("inf")
                closest_positive_machine = None
                closest_positive_cache = float("inf")
                for url, total_block in model2api_block[model]:
                    needed_block = request.virtual_kvcache / total_block
                    if abs(1-cache_usage[url]-needed_block) < closest_cache:
                       closest_machine = url
                       closest_cache = abs(1-cache_usage[url]-needed_block)
                    if 1 - cache_usage[url] > needed_block and 1 - cache_usage[url]-needed_block < closest_positive_cache:
                        closest_positive_machine = url
                        closest_positive_cache = 1-cache_usage[url]-needed_block
                    
                if closest_positive_machine is not None:
                    most_available_layer = closest_positive_machine
                    most_available_model = model
                    break
                elif closest_machine is not None and most_available_score > closest_cache*calc_relative_coef(model, most_available_model):
                    most_available_layer = closest_machine
                    most_available_model = model
                    most_available_score = closest_cache
            else:
                emptiest_machine = None
                emptiest_cache = 0
                emptiest_total_block = 0

                for url, total_block in model2api_block[model]:
                    if (1 - cache_usage[url])> emptiest_cache:
                        emptiest_machine = url
                        emptiest_cache = 1- cache_usage[url]
                        emptiest_total_block = total_block
                    # print(url, emptiest_cache, emptiest_machine)
                
                needed_block = request.virtual_kvcache / emptiest_total_block
                closest_cache = abs(emptiest_cache - needed_block)
                if emptiest_cache > needed_block:
                    most_available_layer = emptiest_machine
                    most_available_model = model
                    break
                elif most_available_score > closest_cache * calc_relative_coef(model, most_available_model):
                    most_available_layer = emptiest_machine
                    most_available_model = model
                    most_available_score = closest_cache
                    failed_request_times[model] += 1

        elif most_available_layer is None or most_available_score > Config.cache_tolerant:
            return JSONResponse(status_code=200, content={"addr": "", "model":model, "local_name":"", "session_id": ""})
    
    if (most_available_layer is None):
        return JSONResponse(status_code=200, content={"addr": "", "model":"gpt-4", "local_name":"", "session_id": ""})
    else:
        return JSONResponse(status_code=200, content={"addr": most_available_layer, "model":most_available_model, \
                                                      "local_name":api2local.get(most_available_layer, most_available_layer), "session_id": session_id})

cache_usage_v2 = {}

async def update_cache_usage_v2(urls, model):
    if len(urls) == 0 or last_update_v2[model] + 1 > time.time():
        return
    if len(urls) == 0:
        return
    tasks = []
    async with model_lock[model]:
        if last_update_v2[model] + 1 > time.time():
            return
        for url in urls:
            tasks.append(update_url_stat_v2(url))
        await asyncio.gather(*tasks, return_exceptions=True)
        last_update_v2[model] = time.time()

@app.post("/get_machine/v2")
async def get_machine_v2(request:GetMachineRequestv2):
    lowest_rank = request.lowest_model
    import uuid
    model_hi = request.models_list
    most_available_model = None
    most_available_url = None
    most_available_score = float("inf")
    session_id = str(uuid.uuid1())

    for model in model_hi[lowest_rank:]:
        if model in Config.local_models:
            if len(model2api_block[model]) == 0: 
                model_request_times[model] += int(request.anticipate_round) + 1
                failed_request_times[model] += 1
                continue
            task1= update_cache_usage_v2([url for url, _ in model2api_block[model]], model)
            task2 = update_cache_usage([url for url, _ in model2api_block[model]], model)
            await task2
            is_busy = await check_if_busy([url for url, _ in model2api_block[model]], model)
            await task1
            if (is_busy):
                close_url = None
                close_url_score = float("inf")
                close_url_block = 0

                below_url = None
                below_url_score = float("inf")

                for url, block in model2api_block[model]:
                    bps = cache_usage_v2[url]
                    max_sp = maximum_sp(request.agent_config, Config.model_max_len.get(model, 32768), \
                                        time.time() + 1, request.anticipate_round, bps)
                    left_space = block * 0.1 - max_sp
                    if left_space >= 0 and left_space < below_url_score:
                        below_url_score = left_space
                        below_url = url
                    
                    if left_space < 0 and abs(left_space) < close_url_score:
                        close_url = url
                        close_url_score = abs(left_space)
                        close_url_block = block
                
                if below_url is not None:
                    most_available_url = below_url
                    most_available_model = model
                    break
                elif most_available_score < close_url_score / close_url_block * calc_relative_coef(model, most_available_model):
                    most_available_url = close_url
                    most_available_model = model
                    most_available_score = close_url_score / close_url_block
                    failed_request_times[model] += 1
            else:
                emptiest_machine = None
                emptiest_cache = 0

                for url, total_block in model2api_block[model]:
                    if (1 - cache_usage[url])> emptiest_cache:
                        emptiest_machine = url
                        emptiest_cache = 1- cache_usage[url]
                most_available_url = emptiest_machine
                most_available_model = model
                break

        elif most_available_url is None or most_available_score > Config.cache_tolerant_v2:
            most_available_model = model
            most_available_url = ""
            break

    if (most_available_url is None):
        return JSONResponse(status_code=200, content={"addr": "", "model":"gpt-4", "local_name":"", "session_id": ""})
    else:
        return JSONResponse(status_code=200, content={"addr": most_available_url, "model":most_available_model, "local_name":api2local.get(most_available_url, most_available_model), "session_id": session_id})


round_scheduler = {model : 0 for model in Config.support_models}
@app.post("/get_machine/v3")
async def get_machine(request:GetMachineRequest):
    import uuid
    session_id = str(uuid.uuid1())
    for model in request.models_list[request.lowest_model:]:
        if model == "gpt-4":
            return JSONResponse(status_code=200, content={"addr": "", "model":"gpt-4", "local_name":"", "session_id": ""})
        if len(model2api_block) == 0: continue
        round_scheduler[model] %= len(model2api_block[model])
        api = model2api_block[model][round_scheduler[model]][0]
        round_scheduler[model] += 1
        return JSONResponse(status_code=200, content={"addr":api, "model":model, "local_name":api2local.get(api, model), "session_id": session_id})