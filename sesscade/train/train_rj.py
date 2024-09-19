from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from transformers import Trainer, TrainingArguments
import pandas as pd
import torch
import evaluate
import numpy as np

model2size = {'fastchat-t5-3b': 'small', 'chatglm-6b': 'small', 'mpt-7b-chat': 'small', 'vicuna-7b': 'small', 
 'stablelm-tuned-alpha-7b': 'small', 'claude-instant-v1' : 'middle', 'dolly-v2-12b' : 'middle', 
 'oasst-pythia-12b' : 'middle', 'alpaca-13b' : 'middle', 'koala-13b' : 'middle', 'llama-13b' : 'middle', 
 'vicuna-13b' : 'middle', 'vicuna-13b-v1.2': 'middle', 'gpt4all-13b-snoozy' : 'middle', 'wizardlm-13b' : 'middle', 
 'RWKV-4-Raven-14B' : 'middle', 'guanaco-33b' : 'middle', 'claude-v1': 'large',  
 'gpt-3.5-turbo': 'large', 'gpt-4': 'large', 'palm-2': 'large'}

model2rank = {'fastchat-t5-3b': 0, 'chatglm-6b': 1, 'mpt-7b-chat': 2, 'vicuna-7b': 2, 
 'stablelm-tuned-alpha-7b': 2, 'claude-instant-v1' : 3, 'dolly-v2-12b' : 4, 
 'oasst-pythia-12b' : 4, 'alpaca-13b' : 5, 'koala-13b' : 5, 'llama-13b' : 5, 
 'vicuna-13b' : 5, 'vicuna-13b-v1.2': 5, 'gpt4all-13b-snoozy' : 5, 'wizardlm-13b' : 5, 
 'RWKV-4-Raven-14B' : 6, 'guanaco-33b' : 7, 'claude-v1': 8,  
 'gpt-3.5-turbo': 9, 'gpt-4': 10, 'palm-2': 11}

class IMDbDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    from sklearn.metrics import accuracy_score
    return {"accuracy": accuracy_score(labels, predictions)}

def load_from_parquet(path="0000.parquet", cls_token="[CLS]", sep_token="[SEP]", add_model_info=False, model_convert = False):
    df = pd.read_parquet(path)
    train_texts = []
    train_labels = []
    for i in range(len(df)):
        row = df.iloc[i]
        question = row['conversation_a'][0]['content']
        answer = [row['conversation_a'][1]['content'], row['conversation_b'][1]['content']]
        if (model_convert): 
            # model_info = [model2size[row['model_a']], model2size[row['model_b']]]
            rank_a = model2rank[row['model_a']]
            rank_b = model2rank[row['model_b']]
            if (rank_a < rank_b): model_info = ["smaller", "bigger"]
            elif (rank_a == rank_b): model_info = ["neural", "neural"]
            else: model_info = ["bigger", "smaller"]
        else: model_info = [row['model_a'], row['model_b']]
        winner = row['winner']
        if winner == 'model_a': winner = 0
        elif winner == "model_b": winner = 1
        else: continue

        if (add_model_info):
            train_texts.append(f"{cls_token} {model_info[winner]} {sep_token} {question} {sep_token} {answer[winner]} {sep_token}")
            train_labels.append(1)
            train_texts.append(f"{cls_token} {model_info[1 - winner]} {sep_token} {question} {sep_token} {answer[1 - winner]} {sep_token}")
            train_labels.append(0)
        else:
            train_texts.append(f"{cls_token} {question} {sep_token} {answer[winner]} {sep_token}")
            train_labels.append(1)
            train_texts.append(f"{cls_token} {question} {sep_token} {answer[1 - winner]} {sep_token}")
            train_labels.append(0)

    return train_texts, train_labels

train_texts, train_labels = [], []

for path in ["gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet", "human-00000-of-00001-25f4910818759289.parquet"]:
    texts, labels = load_from_parquet(path, add_model_info=True, model_convert=True)
    train_texts += texts
    train_labels += labels

from sklearn.model_selection import train_test_split
train_texts, val_texts, train_labels, val_labels = train_test_split(train_texts, train_labels, test_size=.2)

tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length = 512)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length = 512)

train_dataset = IMDbDataset(train_encodings, train_labels)
val_dataset = IMDbDataset(val_encodings, val_labels)

training_args = TrainingArguments(
    output_dir='./cache',          # output directory
    num_train_epochs=6,              # total number of training epochs
    per_device_train_batch_size=16,  # batch size per device during training
    per_device_eval_batch_size=64,   # batch size for evaluation
    warmup_steps=500,                # number of warmup steps for learning rate scheduler
    weight_decay=0.01,               # strength of weight decay
    logging_dir='./logs',            # directory for storing logs
    logging_steps=10,
    evaluation_strategy="epoch",
	save_strategy ="epoch",
    load_best_model_at_end=True,
    seed=2023,
    )

model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
model = model.to('cuda')

trainer = Trainer(
    model=model,                         # the instantiated Transformers model to be trained
    args=training_args,                  # training arguments, defined above
    train_dataset=train_dataset,         # training dataset
    eval_dataset=val_dataset,             # evaluation dataset
    compute_metrics=compute_metrics
)

trainer.train()
trainer.save_model("./rj_model")
