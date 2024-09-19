# serial_judger.py
import re
import torch
import torch.nn as nn

import os
import numpy as np
import torch.nn.functional as F

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from transformers import BertModel, BertTokenizerFast

class BertForRegression(nn.Module):
    def __init__(self, path, n_features):
        super(BertForRegression, self).__init__()
        self.tokenizer = BertTokenizerFast.from_pretrained(path)
        self.bert = BertModel.from_pretrained(path)
        self.regressor = nn.Linear(n_features, 1)  # Predicting a single continuous variable
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        return self.regressor(pooled_output).cpu().item()


class RRPModel:
    def __init__(self, bert_path, path, device):
        self.model = BertForRegression(bert_path, n_features=768)
        # self.model.load_state_dict(torch.load(os.path.join(path, "rrq_best.pt"), map_location=device, weights_only=False))
        self.model = self.model.to(device)
        self.model.eval()
        self.device = device
    
    def extract(self, text):
        text = text.strip().replace('\n', '. ')
        sentences = re.split(r'(?<=[.!?]) +', text)
        if len(sentences) <= 6:
            return text
        else:
            result = sentences[:4] + sentences[-2:]
            return ''.join(result)
        
    def __call__(self, prompt, token_per_round):
        input = ' [CLS] ' + self.extract(prompt[0]['content'])
        if len(prompt) > 2: 
            input += '[SEP] '.join([self.extract(p['content']) for p in reversed(prompt[2::2])])
        input += ' [SEP]'
        input = self.model.tokenizer(input, truncation="longest_first", padding="max_length", return_tensors="pt", max_length=512)
        input = {'input_ids': input['input_ids'].to(self.device), 'attention_mask': input['attention_mask'].to(self.device)}
        with torch.no_grad():
            output = self.model(**input)
        print("Answer:", output)
        output = int(max(1, (output + 1) * 25))
        gpu_resource = output * token_per_round / 16
        # print("RRP model", output, gpu_resource)
        return output, gpu_resource

class QHJModel:
    def __init__(self, path, device):
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = self.model.to(device)
        self.model.eval()
        self.device = device
    
    def __call__(self, prompt):
        if (not isinstance(prompt, str)):
            input = prompt[-1]['content']
            # if (len(prompt)>1): input = prompt[0]["content"] + "\n\n" + input
        else:
            input = prompt
        input = self.tokenizer(input, truncation="longest_first", padding="max_length", return_tensors="pt", max_length=512)
        input = input.to(self.device)
        with torch.no_grad():
            output = self.model(**input)

        output = F.softmax(output[0].cpu(), dim=-1)
        output[0][0] += 0.2
        # output[0][1] += 0.1
        return int(np.argmax(output))

class RQJModel:
    def __init__(self, path, device):
        self.model = DistilBertForSequenceClassification.from_pretrained(path)
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(path)
        self.model = self.model.to(device)
        self.model.eval()
        self.device = device
    
    def __call__(self, prompt, model_info, question):
        # input = "[CLS] " + "neural" + " [SEP] " + prompt + " [SEP] " + question + " [SEP]"
        input = "[CLS]" + model_info + " [SEP] " + prompt + " [SEP] " + question + " [SEP]"
        # print("START OF INPUT ###", input, "### END OF INPUT")
        input = self.tokenizer(input, truncation="longest_first", padding="max_length", return_tensors="pt", max_length=512)
        input = input.to(self.device)
        with torch.no_grad():
            output = self.model(**input)
        logits = output.logits.cpu()
        logits = F.softmax(logits, dim=-1)
        print("Logits", logits[0][0], float(logits[0][0]))
        return float(logits[0][0])

class SerialJudger:
    def __init__(self, qhj_path, rrp_path, rqj_path, bert_path, device="cuda"):
        if device == "cuda":
            num_gpu = torch.cuda.device_count()
            device_rrp = f"cuda:{1%num_gpu}"
            device_qhj = f"cuda:{0%num_gpu}"
            device_rqj = f"cuda:{2%num_gpu}"
        else:
            device_qhj = device_rrp = device_rqj = "cpu"

        self.qhj = QHJModel(qhj_path, device_qhj)
        self.rrp = RRPModel(bert_path, rrp_path, device_rrp)
        self.rqj = RQJModel(rqj_path, device_rqj)