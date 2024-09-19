from transformers import AutoModelForSequenceClassification, AutoTokenizer
# from transformers import BertForSequenceClassification, BertTokenizerFast
from transformers import Trainer, TrainingArguments
import pandas as pd
import torch
import torch.nn.functional as F
import evaluate
import numpy as np

model2rank = {'fastchat-t5-3b': 0, 'chatglm-6b': 1, 'mpt-7b-chat': 2, 'vicuna-7b': 2, 
 'stablelm-tuned-alpha-7b': 2, 'dolly-v2-12b' : 4, 
 'oasst-pythia-12b' : 4, 'alpaca-13b' : 5, 'koala-13b' : 5, 'llama-13b' : 5, 
 'vicuna-13b' : 5, 'vicuna-13b-v1.2': 5, 'gpt4all-13b-snoozy' : 5, 'wizardlm-13b' : 5, 
 'RWKV-4-Raven-14B' : 6, 'guanaco-33b' : 7, 'claude-instant-v1' : 8, 'claude-v1': 9,  
 'gpt-3.5-turbo': 10, 'gpt-4': 11, 'palm-2': 12}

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


def compute_metrics(eval_pred, bias = 0.55):
    logits, labels = eval_pred
    # predictions = np.argmax(logits, axis=1)
    logits = F.softmax(torch.tensor(logits), dim=-1)
    print(logits)
    predictions = np.argmax(logits, axis=1)
    print(predictions)
    # predictions = np.array([(0 if prob[0] >= bias else 1) for prob in logits])
    
    #only do this if it is a three-label one
    import copy

    cp_predictions = copy.deepcopy(predictions)
    cp_labels = copy.deepcopy(labels)
    cp_predictions[(cp_predictions == 0) | (cp_predictions == 1)] = 0
    cp_predictions[(cp_predictions == 2)] = 1

    cp_labels[(cp_labels == 0) | (cp_labels == 1)] = 0
    cp_labels[(cp_labels == 2)] = 1

    #otherwise
    # cp_predictions = predictions
    # cp_labels = labels

    from sklearn.metrics import accuracy_score
    zero_count = torch.sum(torch.eq(cp_predictions, 0)).item()
    percent_zero = zero_count / len(cp_predictions) * 100
    one_count = torch.sum(torch.eq(cp_predictions, 1)).item()
    percent_one = one_count / len(cp_predictions) * 100
    return {"accuracy": accuracy_score(cp_labels, cp_predictions), "one_percent": percent_one, "zero_percent": percent_zero}

def load_from_parquet(path, strategy, cls_token="[CLS]", sep_token="[SEP]"):
    df = pd.read_parquet(path)
    train_texts = []
    train_labels = []
    zero_count = 0
    one_count = 1
    debias = False

    for i in range(len(df)):
        row = df.iloc[i]
        question = row['conversation_a'][0]['content']
            # model_info = [model2size[row['model_a']], model2size[row['model_b']]]
        rank_a = model2rank[row['model_a']]
        rank_b = model2rank[row['model_b']]
        winner = row['winner']

        if strategy == 1:
            # data wash approach A
            if (rank_a>rank_b): big = "model_a"
            else: big = "model_b"

            if (rank_a == rank_b): continue
            if (winner == big and model2rank[row[winner]] > 8):
                train_labels.append(1)
            else:
                train_labels.append(0)
        elif strategy == 2:
            # data wash approach B
            if rank_a >= 8 and rank_b >= 8:
                continue
            if (winner == 'model_a'):
                if rank_a < 8: 
                    if (zero_count > 2 * one_count + 100 and debias): continue
                    zero_count += 1
                    train_labels.append(0)
                else: 
                    if (one_count > 2 * zero_count + 100 and debias): continue
                    one_count += 1
                    train_labels.append(1)
            elif (winner == 'model_b'):
                if rank_b < 8: 
                    if (zero_count > 2 * one_count + 100 and debias): continue
                    zero_count += 1
                    train_labels.append(0)
                else: 
                    if (one_count > 2 * zero_count + 100 and debias): continue
                    one_count += 1
                    train_labels.append(1)
            elif (rank_a >= 8 or rank_b >= 8): 
                if (zero_count > 2 * one_count + 100 and debias): continue
                zero_count += 1
                train_labels.append(0)
            else: continue
        elif strategy == 3:
            # data wash approach C
            small_a = (rank_a < 3)
            mid_a = (3 <= rank_a and rank_a < 8)
            big_a = (rank_a >= 8)

            small_b = (rank_b < 3)
            mid_b = (3 <= rank_b and rank_b < 8)
            big_b = (rank_b >= 8)

            if (winner == "model_a"):
                if small_a: train_labels.append(0)
                elif mid_a: train_labels.append(1)
                elif small_b or mid_b: train_labels.append(2)
                else: continue
            elif (winner == "model_b"):
                if small_b: train_labels.append(0)
                elif mid_b: train_labels.append(1)
                elif small_a or mid_a: train_labels.append(2)
                else: continue
            else:
                if (small_a ^ small_b): train_labels.append(0)
                elif (mid_a ^ mid_b): train_labels.append(1)
                elif (big_a and big_b): train_labels.append(2)
                else: continue
        else: raise NotImplementedError()
            
        train_texts.append(f"{cls_token} {question} {sep_token}")

    return train_texts, train_labels

if __name__ == "__main__":
    strategy = 3
    train_texts, train_labels = load_from_parquet(path="0000.parquet",strategy=strategy)

    for path in ["gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet", "human-00000-of-00001-25f4910818759289.parquet"]:
        texts, labels = load_from_parquet(path, strategy)
        train_texts += texts
        train_labels += labels

    from sklearn.model_selection import train_test_split
    train_texts, val_texts, train_labels, val_labels = train_test_split(train_texts, train_labels, test_size=0.3)

    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length = 128)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length = 128)

    train_dataset = IMDbDataset(train_encodings, train_labels)
    val_dataset = IMDbDataset(val_encodings, val_labels)

    training_args = TrainingArguments(
        output_dir='./cache',          # output directory
        num_train_epochs=10,              # total number of training epochs
        per_device_train_batch_size=16,  # batch size per device during training
        per_device_eval_batch_size=64,   # batch size for evaluation
        warmup_steps=100,                # number of warmup steps for learning rate scheduler
        weight_decay=0.01,               # strength of weight decay
        logging_dir='./logs',            # directory for storing logs
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy ="epoch",
        load_best_model_at_end=True,
        seed=2024,
        )

    model = AutoModelForSequenceClassification.from_pretrained('bert-base-uncased',  num_labels=2 if strategy<=2 else 3)
    model = model.to('cuda')

    trainer = Trainer(
        model=model,                         # the instantiated Transformers model to be trained
        args=training_args,                  # training arguments, defined above
        train_dataset=train_dataset,         # training dataset
        eval_dataset=val_dataset,             # evaluation dataset
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.save_model("./rrq_best")

    # logits = model(**train_encodings)
