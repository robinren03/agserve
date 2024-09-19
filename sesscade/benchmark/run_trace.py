import asyncio
from benchmark.metrics import get_metrics
from client.agent.alfworld.task import ALFWorld
from client.agent.card_game.task import CardGame
from client.agent.knowledgegraph.task import KnowledgeGraph
from client.agent.mind2web.task import Mind2Web
from client.agent.task import Task, Session
from client.agent.utils.config_loader import ConfigLoader
from client.inference import LLMCaller, AgentConfig
from typing import List, Tuple
import time
import json
import argparse
from concurrent.futures import ProcessPoolExecutor  

def build_clients(alf_args, card_game_args, kg_args, m2w_args):
    alf_task, card_game_task, kg_task, m2w_task = None, None, None, None
    # print(alf_args)
    alf_task:ALFWorld = ALFWorld(**alf_args)
    # card_game_task:CardGame = CardGame(**card_game_args)
    # kg_task:KnowledgeGraph = KnowledgeGraph(**kg_args)
    # m2w_task:Mind2Web = Mind2Web(**m2w_args)
    return alf_task, card_game_task, kg_task, m2w_task

# async def issue_task_with_clock(task:Task, agent_type:int, sample_id:int, session:Session, session1: Session=None):
#     print("start a new task")
#     if (session1):
#         start = time.time()
#         result = await task.start_sample(sample_id, session, session1)
#         end = time.time()
#         latency, quality, cost = get_metrics(result, end-start, agent_type)
#         # print(f"End {end}, start {start}, duration: {end-start}")
#         await session.finish()
#         await session1.finish()
#     else:
#         start = time.time()
#         result = await task.start_sample(sample_id, session)
#         end = time.time()
#         latency, quality, cost = get_metrics(result, end-start, agent_type)
#         # print(f"End {end}, start {start}, duration: {end-start}")
#         await session.finish()
#     return latency, quality, cost

# async def async_request_gen(generator):
#     while True:
#         try:
#             delta, agent_type, sample_id = next(generator)
#             yield agent_type, sample_id
#             if delta != 0:
#                 await asyncio.sleep(delta)
#         except StopIteration:
#             return
    
# async def issue_task(generator:List[Tuple[float, int, int]], scheduler_url:str, tasks:List[Task]):
#     async_tasks = []
#     response = async_request_gen(iter(generator))

#     async for agent_type, sample_id in response:
#         task:Task = tasks[agent_type]
#         caller = LLMCaller(serial_judger, scheduler_url, configs[agent_type])
#         session:Session = Session(caller=caller)
#         if (agent_type==1):
#             session2:Session = Session(caller=caller)
#             async_tasks.append(asyncio.create_task(issue_task_with_clock(task, agent_type, sample_id, session, session2)))
#         else:
#             async_tasks.append(asyncio.create_task(issue_task_with_clock(task, agent_type, sample_id, session)))
    
#     result = await asyncio.gather(*async_tasks)
#     lts, qts, cts = [], [], []
#     for latency, quality, cost in result:
#         if latency:
#             lts.append(latency)
#         qts.append(quality)
#         cts.append(cost)
    
#     return sum(lts)/len(lts), sum(qts)/len(qts), sum(cts)/len(cts)

# async def run_trace_file(file_name, scheduler_url, tasks:List[Task]):
#     generator = json.load(open(file_name, "r"))
#     result = await issue_task(generator, scheduler_url, tasks)
#     print("###Total performance:\n", result)

def execute_task_with_timing(task: Task, agent_type:int, sample_id: int, session: Session, secondary_session: Session = None) -> float:
    """Execute a task and measure the time it takes, using an event loop."""
    print("Executing a new task")
    start_time = time.time()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    if secondary_session:
        result = loop.run_until_complete(task.start_sample(sample_id, session, secondary_session))
        loop.run_until_complete(secondary_session.finish())
    else:
        result = loop.run_until_complete(task.start_sample(sample_id, session))
    
    end_time = time.time()
    loop.run_until_complete(session.finish())
    loop.close()

    latency, quality, cost = get_metrics(result, end_time - start_time, agent_type)
    return latency, quality, cost

def process_tasks(task_schedule: List[Tuple[float, int, int]], scheduler_url: str, tasks: List[Task], serial_judger, agent_configs) -> List[float]:
    """Process tasks in parallel using multiprocessing."""
    results = []
    with ProcessPoolExecutor() as executor:
        futures = []

        for delay, agent_type, sample_id in task_schedule:
            task = tasks[agent_type]
            caller = LLMCaller(serial_judger, scheduler_url, agent_configs[agent_type])
            session = Session(caller=caller)

            if agent_type == 1:
                secondary_caller = LLMCaller(serial_judger, scheduler_url, agent_configs[agent_type])
                secondary_session = Session(caller=secondary_caller)
                futures.append(executor.submit(execute_task_with_timing, task, agent_type, sample_id, session, secondary_session))
            else:
                futures.append(executor.submit(execute_task_with_timing, task, agent_type, sample_id, session))

            if delay != 0:
                time.sleep(delay)  # simulate the asynchronous delay

        for future in futures:
            results.append(future.result())

    return results

def run_trace_file(trace_file_path: str, scheduler_url: str, tasks: List[Task], serial_judger, agent_configs):
    """Run tasks from the trace file and compute the total latency using multiple processes."""
    task_schedule = json.load(open(trace_file_path, "r"))
    results = process_tasks(task_schedule, scheduler_url, tasks, serial_judger, agent_configs)
    print("Total performance for all tasks: ", results)

def get_tasks(test_type:str):
    if test_type == "std":
        alf_args = ConfigLoader().load_from("client/agent/alfworld/alfworld.yaml")["std"]["parameters"]
        card_game_args = ConfigLoader().load_from("client/agent/card_game/card_game.yaml")["std"]["parameters"]
        kg_args = ConfigLoader().load_from("client/agent/knowledgegraph/knowledgegraph.yaml")["std"]["parameters"]
        m2w_args = ConfigLoader().load_from("client/agent/mind2web/mind2web.yaml")["std"]["parameters"]
    else:
        alf_args = ConfigLoader().load_from("client/agent/alfworld/alfworld.yaml")["dev"]["parameters"]
        card_game_args = ConfigLoader().load_from("client/agent/card_game/card_game.yaml")["dev"]["parameters"]
        kg_args = ConfigLoader().load_from("client/agent/knowledgegraph/knowledgegraph.yaml")["dev"]["parameters"]
        m2w_args = ConfigLoader().load_from("client/agent/mind2web/mind2web.yaml")["dev"]["parameters"]
    
    return build_clients(alf_args, card_game_args, kg_args, m2w_args)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace_file', help='Trace file')
    parser.add_argument('--scheduler_url', help='Scheduler URL')
    parser.add_argument('--test_type', choices=["std", "dev"], default="std")
    args = parser.parse_args()
    
    tasks = get_tasks(args.test_type)
    agent_configs:List[AgentConfig] = [AgentConfig(token_per_round=80, round_duration=2), 
                             AgentConfig(), AgentConfig(use_storage=True), AgentConfig()]    

    # asyncio.run(run_trace_file(args.trace_file, args.scheduler_url, tasks))
    run_trace_file(args.trace_file, args.scheduler_url, tasks, "http://localhost:3000", agent_configs)
    