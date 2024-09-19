from client.agent.typings.output import TaskSampleExecutionResult
from client.agent.typings.status import SampleStatus


def get_metrics(result:TaskSampleExecutionResult, latency:float, agent_type:int):
    if (agent_type != 1):
        if (result.status == SampleStatus.COMPLETED or result.status == SampleStatus.TASK_LIMIT_REACHED):
            quality = 25
        else:
            latency = None
            quality = 0
    
    if (agent_type == 0):
        if result.result["result"]:
            quality += 50
            quality += 25 - len(result.result["log"]) / 2
    elif (agent_type == 1):
        meta = list(result.result["meta"].values())[0]
        test_times = meta["test_times"]
        if (test_times == 0): 
            test_times = 1
        if (latency is not None):
            # latency /= meta['round_num']
            latency /= len(result.result["game"])
        print(meta)
        quality = meta["full_play"] / test_times * 25
        quality += meta["takedown"] / (4 * test_times) * 50
        quality += max(25, meta['round_num'] / (2 * test_times))

    elif (agent_type == 2):
        f1 = result.result["f1"]
        quality += 50 * f1
        if (f1>0): quality += 25 - len(result.result["actions"]) / 2
    elif (agent_type == 3):
        if metric := result.result.get("metrics", None):
            quality += metric["element_acc"] * 25
            quality += metric["step_sr"] * 25
            quality += metric["action_f1"] * 25
    else:
         raise ValueError("Invalid agent type")
    
    in_token, out_token = result.result["openai_tokens"]
    cost = (30 * in_token + 60 * out_token) / 1e6 # the pricing of GPT-4 tokens is 30$ per 1M in tokens and 60$ per 1M out tokens
    return latency, quality, cost