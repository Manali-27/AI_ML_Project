TEST_FRACTION = 0.30      
SECOND_SPLIT = 0.50       
RANDOM_SEED = 42          
NGRAM_SIZE = 3           
HIDDEN_SIZE = 64          
BATCH_SIZE = 32           
LEARNING_RATE = 0.01      
EPOCHS = 15               
THRESHOLD = 0.55         
DROPOUT = 0.2             
TFIDF_PIECES = (2, 4)     
MAX_ITER = 1000           

import re
import json
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

torch.manual_seed(RANDOM_SEED)


names = {
    "Walmart":   ["walmart", "wal mart", "walmart store", "wal-mart supercenter", "wm supercenter"],
    "Target":    ["target", "target store", "tgt target", "target t", "super target"],
    "Amazon":    ["amazon", "amazon prime", "amzn mktp", "amazon com", "amazon marketplace"],
    "Starbucks": ["starbucks", "starbucks coffee", "sbux", "starbucks store", "starbucks reserve"],
    "Uber":      ["uber", "uber trip", "uber eats", "uber ride", "uber help"],
}
amounts = [12.5, 45.2, 7.99, 150.0, 23.75]

rows = []
k = 0
for merchant, styles in names.items():
    for style in styles:
        versions = [style] + [style[:i] + style[i + 1:] for i in range(len(style))]
        for v in versions:
          
            amount = amounts[k % len(amounts)]
            date = f"{(k % 28) + 1:02d}/{(k % 12) + 1:02d}/2026"
            rows.append({"raw": f"{v.upper()} TOTAL ${amount} {date}", "merchant": merchant})
            k += 1
df = pd.DataFrame(rows)
print("rows:", len(df))
print(df.head(3).to_string())


AMOUNT_RE = re.compile(r"\$(\d+(?:\.\d{1,2})?)")
DATE_RE = re.compile(r"\d{2}/\d{2}/\d{4}")

def extract_fields(raw):
    a = AMOUNT_RE.search(raw)
    d = DATE_RE.search(raw)
    return {"amount": float(a.group(1)) if a else None, "date": d.group() if d else None}

def clean_text(raw):
    t = raw.lower()
    t = AMOUNT_RE.sub(" ", t)
    t = DATE_RE.sub(" ", t)
    t = re.sub(r"\btotal\b", " ", t)
    t = re.sub(r"[^a-z ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

df["clean"] = df["raw"].apply(clean_text)
print(df.loc[0, "raw"], "->", repr(df.loc[0, "clean"]), extract_fields(df.loc[0, "raw"]))

train_df, temp_df = train_test_split(df, test_size=TEST_FRACTION, stratify=df["merchant"], random_state=RANDOM_SEED)
val_df, test_df = train_test_split(temp_df, test_size=SECOND_SPLIT, stratify=temp_df["merchant"], random_state=RANDOM_SEED)
print("train/val/test/temp/df:", len(train_df), len(val_df), len(test_df), len(temp_df), len(df))

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=TFIDF_PIECES)
X_train = vec.fit_transform(train_df["clean"])
clf = LogisticRegression(max_iter=MAX_ITER)
clf.fit(X_train, train_df["merchant"])
print("ML val accuracy:", round(accuracy_score(val_df["merchant"], clf.predict(vec.transform(val_df["clean"]))), 3))


def char_ngrams(text, n=NGRAM_SIZE):
    text = f" {text} "
    return [text[i:i + n] for i in range(len(text) - n + 1)]


vocab = {}
for t in train_df["clean"]:
    for g in char_ngrams(t):
        if g not in vocab:
            vocab[g] = len(vocab)
classes = sorted(names)
label2id = {c: i for i, c in enumerate(classes)}
print("vocab size:", len(vocab), "classes:", classes)

def vectorize(text):
    v = torch.zeros(len(vocab))
    grams = char_ngrams(text)
    for g in grams:
        if g in vocab:
            v[vocab[g]] += 1
    return v / max(len(grams), 1)



class ReceiptDataset(Dataset):
    def __init__(self, texts, labels):
        self.X = torch.stack([vectorize(t) for t in texts])
        self.y = torch.tensor([label2id[l] for l in labels])
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.X[i], self.y[i]

train_loader = DataLoader(ReceiptDataset(train_df["clean"], train_df["merchant"]), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(ReceiptDataset(val_df["clean"], val_df["merchant"]), batch_size=BATCH_SIZE)
test_loader = DataLoader(ReceiptDataset(test_df["clean"], test_df["merchant"]), batch_size=BATCH_SIZE)

class MerchantNet(nn.Module):
    def __init__(self, vocab_size, hidden, num_classes):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(vocab_size, hidden), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(hidden, num_classes))
    def forward(self, x):
        return self.net(x)

model = MerchantNet(len(vocab), HIDDEN_SIZE, len(classes))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

def evaluate(loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            correct += (model(xb).argmax(dim=1) == yb).sum().item()
            total += len(yb)
    return correct / total

for epoch in range(EPOCHS):
    model.train()
    running = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        running += loss.item() * len(yb)
    print(f"epoch {epoch + 1:2d}  loss {running / len(train_loader.dataset):.4f}  val_acc {evaluate(val_loader):.3f}")

print("PyTorch TEST accuracy:", round(evaluate(test_loader), 3))
test_pred = clf.predict(vec.transform(test_df["clean"]))
print("ML TEST accuracy:", round(accuracy_score(test_df["merchant"], test_pred), 3))
print(classification_report(test_df["merchant"], test_pred, digits=3))


def predict_receipt(raw):
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(vectorize(clean_text(raw)).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(dim=0)
    merchant = classes[idx.item()] if conf.item() >= THRESHOLD else "UNKNOWN"
    return {"merchant": merchant, "confidence": round(conf.item(), 3), **extract_fields(raw)}

for text in ["W-LMRT TOTAL $9.99 05/06/2026", "starbcks coffe TOTAL $4.5 01/02/2026",
             "UBER TRIP TOTAL $20 11/11/2026", "AMAZN PRIME TOTAL $14.99 03/03/2026", "XYZ RANDOM SHOP TOTAL $3 01/01/2026"]:
    print(predict_receipt(text))

torch.save(model.state_dict(), "merchant_net.pt")
with open("vocab.json", "w") as f:
    json.dump({"vocab": vocab, "classes": classes}, f)
print("saved")
