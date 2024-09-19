import torch
from torch.utils.data.distributed import DistributedSampler
from transformers import BertTokenizer, BertModel
from torch.utils.data import DataLoader, Dataset, random_split
import torch.nn as nn
import torch.optim as optim
import json
from tqdm import tqdm
import os

torch.distributed.init_process_group('nccl')
rank = torch.distributed.get_rank()
num_ranks = torch.distributed.get_world_size()
# simpleimc.torch.ops.init(rank, num_ranks, -1, 0)
device = torch.device('cuda', rank)
torch.cuda.set_device(rank)
# os.environ["CUDA_VISIBLE_DEVICES"]=str(rank)

def collect_data(file_path):
    # Load data from file
    file = json.load(open(file_path, 'r'))
    texts, targets = [], []

    for session in file:
        conversation = session['conversations']
        current_text = ""
        if len(conversation) > 100:
            conversation = conversation[-100:]
        current_round = len(conversation) // 2
        for i in range(0, len(conversation), 2):
            # if conversation[i]['from'] != 'human':
            #     print(conversation)
            #     assert False
            current_text = conversation[i]['value'] + ' [SEP] ' + current_text
            texts.append(current_text)
            targets.append(current_round)
            current_round -= 1

    # Implement your data loading logic here
    return texts, targets

# Example custom dataset. Replace with your actual dataset.
class TextDataset(Dataset):
    def __init__(self, texts, targets, tokenizer, max_len=512):
        self.texts = texts
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, item):
        text = str(self.texts[item])
        target = self.targets[item]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            truncation=True,
            padding='max_length',
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'targets': torch.tensor(target, dtype=torch.float)
        }

# Modify BERT Model for Regression
class BertForRegression(nn.Module):
    def __init__(self, n_features):
        super(BertForRegression, self).__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.regressor = nn.Linear(n_features, 1)  # Predicting a single continuous variable
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        return self.regressor(pooled_output)

def evaluate(model, data_loader, criterion):
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['targets'].to(device)
            outputs = model(input_ids, attention_mask).squeeze()
            loss = criterion(outputs, targets)
            losses.append(loss.item())
    return sum(losses) / len(losses)
    
def main(local_rank):
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForRegression(n_features=768)  # For 'bert-base-uncased', the size is 768
    # model.load_state_dict(torch.load('./best_model_regression.pt', map_location='cuda:{}'.format(local_rank)))
    model = model.to(device)

    # Update: Wrap your model with DistributedDataParallel
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)

    texts_1, targets_1 = collect_data("cleaned_data_part1.json")
    texts_2, targets_2 = collect_data("cleaned_data_part2.json")
    texts = texts_1 + texts_2
    targets = targets_1 + targets_2

    max_length = 512
    batch_size = 32

    custom_dataset = TextDataset(texts, targets, tokenizer, max_length)
    train_size = int(0.8 * len(custom_dataset))
    val_size = len(custom_dataset) - train_size
    train_dataset, val_dataset = random_split(custom_dataset, [train_size, val_size])
    
    # Update: Use DistributedSampler
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=False, sampler=train_sampler)

    val_sampler = DistributedSampler(val_dataset)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, sampler=val_sampler)

    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    criterion = nn.MSELoss()
    best_loss = float('inf')

    for epoch in range(20):
        train_sampler.set_epoch(epoch)
        if local_rank == 0:
            data_iter = tqdm(train_loader, desc=f"Epoch {epoch+1} Training")
        else:
            data_iter = train_loader

        model.train()
        for batch in data_iter:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['targets'].to(device)
            outputs = model(input_ids, attention_mask).squeeze()
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        val_loss = evaluate(model, val_loader, criterion)
        if (local_rank == 0):
            print(f"Epoch {epoch+1}, Training Loss: {loss.item()}, Validation Loss: {val_loss}")

        if (val_loss < best_loss and local_rank == 0):
            best_loss = val_loss
            torch.save(model.module.state_dict(), './rrq_best.pt')
    
    if (local_rank == 0):
        torch.save(model.module.state_dict(), './rrq_last.pt')


if __name__ == "__main__":
    # print(rank)
    main(rank)