import argparse
import subprocess
import requests
import os
import yaml

# Function to parse command line arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Start serving models on multiple GPUs.")
    parser.add_argument('--router_api', required=True, help="The router API to get the recommended model.")
    parser.add_argument('--num_gpu', type=int, required=True, help="Number of GPUs on the machine, should be indexed from 0 to gpu_num-1.")
    parser.add_argument('--yaml_config', type=str, required=True, help="The model configuration YAML file.")
    parser.add_argument('--local_ip', type=str, required=True, help="The local IP address of the machine.")
    return parser.parse_args()

NEW_MACHINE_URL = "/new_machine"
g_port_index = 8010
cleaned_ports = []

# Main function
def main(router_api, free_gpus, address_config, local_ip):
    global g_port_index
    num_gpu = len(free_gpus)
    # Load address config YAML file
    with open(address_config, 'r') as file:
        config_data = yaml.safe_load(file)

    address = config_data['address']['models']['local_models']
    tp_model = config_data['address']['models']['tp_models']

    response = requests.get(router_api + NEW_MACHINE_URL, params={"num_gpu": num_gpu})
    if response.status_code != 200:
        print("Failed to get recommendation from router API.")
        return [], free_gpus
    response_data = response.json().get("alloc", [])
    
    gpu_index = 0

    process_handler = []
    print(response_data)
    for model_name, num in response_data:
        assert model_name in address
        
        gpu_avail = [free_gpus[i] for i in range(gpu_index, gpu_index + num)] 
        gpu_avail_str = ','.join(str(gpu) for gpu in gpu_avail)
        
        import copy
        process_env = copy.deepcopy(os.environ)
        process_env["CUDA_VISIBLE_DEVICES"] = gpu_avail_str
        
        if cleaned_ports:
            port_index = cleaned_ports.pop()
        else:
            port_index = g_port_index
            g_port_index += 10
        
        command = ["vllm", "serve",  address[model_name], "--host", local_ip, "--port", str(port_index), "--disable_sliding_window", 
                   "--enable_chunked_prefill=False", "--global_name", model_name]
        if model_name == "llama-70b":
            command.extend(["--gpu_memory_utilization", "0.9",  "--max_model_len", "8192"])

        tp = tp_model.get(model_name, 1)
        assert num % tp == 0
        
        # command.extend(["--tensor_parallel_size", str(tp_model[model_name])])
        # command.extend(["--pipeline_parallel_size", str(num // tp_model[model_name])])
        command.extend(["--tensor_parallel_size", str(num)])
        print(' '.join(command))
        print("GPU", gpu_avail_str)
        out_file = open(f"stdout_{port_index}.txt", "a+")
        error_file = open(f"stderr_{port_index}.txt", "a+")
        process_handler.append((subprocess.Popen(command, env=process_env, stdout=out_file, stderr=error_file), gpu_avail, port_index))

        gpu_index += num

    free_gpus = free_gpus[gpu_index:]
    return process_handler, free_gpus

import time
def track_and_restart(process_handler, free_gpu, router_api, address_config, local_ip):   
    def all_children_terminated(processes):    
        for proc, _, _ in processes:  
            if proc.poll() is not None:
                return True  
        return False  
    while True:
        while True:  
            if all_children_terminated(process_handler):  
                break
            time.sleep(3) # Check every 3 seconds

        time.sleep(0.1)  # Wait for 0.1 seconds before restarting
        to_removed = []
        for proc, gpu_list, port_index in process_handler:
            if proc.poll() is not None:
                to_removed.append((proc, gpu_list, port_index))
                free_gpu.extend(gpu_list)
                cleaned_ports.append(port_index)
                print("freed", gpu_list, cleaned_ports, free_gpu)

        for proc, gpu_list, port_index in to_removed:
            process_handler.remove((proc, gpu_list, port_index))
        
        new_process_handler, free_gpu = main(router_api, free_gpu, address_config, local_ip)  
        
        process_handler.extend(new_process_handler)

if __name__ == "__main__":
    args = parse_args()
    router_api = args.router_api
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICE", None)
    if visible_devices and len(visible_devices)==1: 
        g_port_index += 10 * int(visible_devices)

    num_gpu = args.num_gpu
    if (visible_devices): visible_devices = [int(gpu) for gpu in visible_devices.split(",")]
    else: visible_devices = list(range(0, num_gpu))
    os.environ["SARS_ROUTER_API"] = router_api
    address_config = args.yaml_config
    print(router_api, visible_devices, address_config)
    process_handler, free_gpus = main(router_api, visible_devices, address_config, args.local_ip)
    
    track_and_restart(process_handler, free_gpus, router_api, address_config, args.local_ip)

