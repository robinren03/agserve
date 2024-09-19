import asyncio
import random
from benchmark.metrics import get_metrics
from client.agent.alfworld.task import ALFWorld
from client.agent.task import Task, Session
from client.agent.utils.config_loader import ConfigLoader
from client.inference import LLMCaller, AgentConfig
from typing import List, Tuple
import time
from concurrent.futures import ProcessPoolExecutor  

def build_clients(alf_args):
    alf_task:ALFWorld = ALFWorld(**alf_args)
    return alf_task

def execute_task_with_timing(task: Task, agent_type:int, sample_id: int, session: Session) -> float:
    """Execute a task and measure the time it takes, using an event loop."""
    print("Executing a new task")
    start_time = time.time()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    result = loop.run_until_complete(task.start_sample(sample_id, session))
    
    end_time = time.time()
    loop.run_until_complete(session.finish())
    loop.close()

    latency, quality, cost = get_metrics(result, end_time - start_time, agent_type)
    return latency, quality, cost

def process_tasks(scheduler_url: str, task: Task, serial_judger, agent_configs) -> List[float]:
    """Process tasks in parallel using multiprocessing."""
    results = []
    initial_time = time.time()
    random.seed(2024)
    print("Starting at the time: ", initial_time)
    num_tasks= 120
    with ProcessPoolExecutor(max_workers=30) as executor:
        futures = []

        for i in range(num_tasks):
            agent_configs.hier = ["llama-8b", "llama-70b"]
            caller = LLMCaller(serial_judger, scheduler_url, agent_configs, check_freq=1, threshold=0.01)
            session = Session(caller=caller)
            sample_id = random.randint(0, 19)
            futures.append(executor.submit(execute_task_with_timing, task, 0, sample_id, session))
            time.sleep(0.5)
        
        time.sleep(40)

        for i in range(num_tasks):
            agent_configs.hier = ["llama-8b", "llama-70b"]
            caller = LLMCaller(serial_judger, scheduler_url, agent_configs, check_freq=10, threshold=0.99)
            session = Session(caller=caller)
            sample_id = random.randint(0, 19)
            futures.append(executor.submit(execute_task_with_timing, task, 0, sample_id, session))
            time.sleep(0.5)

        for future in futures:
            latency, _, _ = future.result()
            results.append(latency)

    return results

def run_trace_file(scheduler_url: str, tasks: List[Task], serial_judger, agent_configs):
    """Run tasks from the trace file and compute the total latency using multiple processes."""
    results = process_tasks(scheduler_url, tasks, serial_judger, agent_configs)
    print("Total performance for all tasks: ", results)

def get_tasks(test_type:str):
    if test_type == "std":
        alf_args = ConfigLoader().load_from("client/agent/alfworld/alfworld.yaml")["std"]["parameters"]
    else:
        alf_args = ConfigLoader().load_from("client/agent/alfworld/alfworld.yaml")["dev"]["parameters"]
    
    return build_clients(alf_args)

if __name__ == "__main__":
    tasks = get_tasks("std")
    agent_configs:List[AgentConfig] = AgentConfig(token_per_round=80, round_duration=2)    

    # asyncio.run(run_trace_file(args.trace_file, args.scheduler_url, tasks))
    run_trace_file("http://172.17.0.1:3001", tasks, "http://172.17.0.1:3000", agent_configs)
    
