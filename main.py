

# Import libraries

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW #Improved version of the Adam optimizer
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from tqdm import tqdm #Progress bar

# Check GPU
device = "cpu"

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

print(f"Using device: {device}")

import os
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

# Add after each epoch
torch.mps.empty_cache()

# Load the dataset (use the first 100 rows)
df = pd.read_csv("IMDB Dataset.csv").head(10000)

# Encode sentiment labels to numerical values
label_encoder = LabelEncoder()
df['sentiment'] = label_encoder.fit_transform(df['sentiment'])


# Define custom dataset
class IMDBDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.labels = labels # corresponding labels of the text reviews [0,1,0]
        self.encoding = tokenizer(
            texts,
            truncation=True,
            padding='max_length',
            max_length=max_len,
            return_tensors='pt'
        )

    def __len__(self):
        return len(self.labels) # returns number of samples

    def __getitem__(self, idx): # get a training example by index
        
        return {
            'input_ids': self.encoding['input_ids'][idx],
            'attention_mask': self.encoding['attention_mask'][idx],
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }
    

# Tokenize and split dataset
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
dataset = IMDBDataset(df['review'].tolist(), df['sentiment'].tolist(), tokenizer)

# Split: 80% train, 20% test
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

# Data loaders
batch_size = 8
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)



# Initialize BERT model for classification, different versions: bert-base-cased, bert-large-uncased, bert-large-cased
# model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# model.to(device)

model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
model.load_state_dict(torch.load("bert_imdb_model.pt"))
model.to(device)

# Define optimizer
optimizer = AdamW(model.parameters(), lr=2e-5)


# freezing layers and weights
# for param in model.bert.embeddings.parameters():
#     param.requires_grad = False

# # Freeze first 8 of 12 transformer layers
# for layer in model.bert.encoder.layer[:8]:
#     for param in layer.parameters():
#         param.requires_grad = False

# # Layers 9-11 + classifier head remain trainable
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {trainable:,}")

from peft import get_peft_model, LoraConfig, TaskType

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=16,                          # rank of update matrices
    lora_alpha=32,
    target_modules=["query", "value"],  # only adapt attention projections
    lora_dropout=0.1,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


import time

batch = next(iter(train_loader))
start = time.time()
_ = next(iter(train_loader))
print(f"Batch load time: {time.time() - start:.3f}s")

# Training loop
epochs = 1
train_losses = []
train_accuracies = []

for epoch in range(epochs):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for batch in tqdm(train_loader):
        # move input to device 
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        
        loss.backward() #Compute gradient 
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # add this
        optimizer.step() #Update weights

        total_loss += loss.item()
        preds = torch.argmax(outputs.logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_losses.append(total_loss / len(train_loader))
    train_accuracies.append(correct / total)
    print(f"Epoch {epoch+1}: Loss = {train_losses[-1]:.4f}, Accuracy = {train_accuracies[-1]:.4f}")




# Save trained model
torch.save(model.state_dict(), "uv_bert_imdb_model.pt")

with open("train_losses.txt", "w") as f:
    for value in train_losses:
        f.write(f"{value}\n")

with open("train_accuracies.txt", "w") as f:
    for value in train_accuracies:
        f.write(f"{value}\n")