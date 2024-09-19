class Config:
    support_models = ["gpt-4", "llama-8b", "llama-70b", "llama-405b"]
    local_models = ["llama-8b", "llama-70b", "llama-405b"]
    loaded_models = ["llama-8b", "llama-70b"]
    history_len = 100
    model_coef = {"gpt-4": 0.05, "llama-8b": 1, "llama-70b": 2, "llama-405b": 0.5} # As an example
    machine_cost = {"llama-8b": 1, "llama-70b": 4, "llama-405b": 4}
    model_max_len = {"llama-8b": 8192, "llama-70b": 8192}
    default_hier = ["llama-8b", "llama-70b", "gpt-4"]
    max_failed = 10 # Maximum number of failed requests
    htp_thres = 1000 # Threshold for the number of requests per machine that can be considered as high-throughput
    busy_thres = 0.8 # Threshold for the number of machines that are half full
    cache_tolerant = 0.05 # Tolerance for cache usage, i.e. 0.05 = 5% of GPU's memory
    cache_tolerant_v2 = 16, # Tolerance for extra blocks (or 16*cache_tolerant_v2 extra tokens)
    routeq_address = '<anonymized path>'
    update_thres = 0.5 # the per cent of default service quality update
    one_inst_block = {"llama-8b": 27955, "llama-70b": 29726, "llama-405b": 6487}