import pandas as pd
import numpy as np
import warnings
import gc
import os
import random
import copy

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.svm import SVR

from xgboost import DMatrix, train
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool, GraphNorm
from torch.utils.data import Subset
from transformers import AutoTokenizer, AutoModel
import joblib

warnings.filterwarnings('ignore')
from rdkit import RDLogger, Chem
from rdkit.Chem import AllChem, Descriptors
RDLogger.DisableLog('rdApp.*')

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

CSV_PATH = "mcf7_mtt_48h.csv"
TEST_SIZE = 0.2
VAL_SIZE = 0.2

GN_EPOCHS_MAIN = 200
GN_PATIENCE = 15
BATCH_SIZE = 64

# LƯU MODEL 
SAVE_DIR = "mcf7_predictor_regression_v11_final/"
os.makedirs(SAVE_DIR, exist_ok=True)

#LOAD DATA
df = pd.read_csv(CSV_PATH)
df = df[df['smiles'].apply(lambda s: Chem.MolFromSmiles(s) is not None)].reset_index(drop=True)

print("Phân bố pIC50 (MCF7):")
print(df['pIC50'].describe())

bins = pd.qcut(df['pIC50'], q=10, duplicates='drop')
train_val_df, test_df = train_test_split(df, test_size=TEST_SIZE, stratify=bins, random_state=RANDOM_STATE)

bins_trainval = pd.qcut(train_val_df['pIC50'], q=10, duplicates='drop')
train_df, val_df = train_test_split(train_val_df, test_size=VAL_SIZE, stratify=bins_trainval, random_state=RANDOM_STATE)

train_val_df = train_val_df.reset_index(drop=True)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

y_train_val_raw = train_val_df['pIC50'].values.astype(np.float32)
y_test_raw = test_df['pIC50'].values.astype(np.float32)

y_scaler = StandardScaler()
y_train_val_scaled = y_scaler.fit_transform(y_train_val_raw.reshape(-1, 1)).flatten().astype(np.float32)
y_test_scaled = y_scaler.transform(y_test_raw.reshape(-1, 1)).flatten().astype(np.float32)

def get_fp_physchem(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(2061, dtype=np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048)
    fp_arr = np.zeros(2048, dtype=np.float32)
    fp_arr[list(fp.GetOnBits())] = 1.0

    desc = np.array([
        Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol), Descriptors.FractionCSP3(mol),
        Descriptors.NumAromaticRings(mol), Descriptors.MolMR(mol), mol.GetNumAtoms()
    ], dtype=np.float32)

    desc_eng = np.concatenate([np.log1p(desc), [desc[0]*desc[1]], [desc[2]/(desc[0]+1e-6)]])
    return np.concatenate([fp_arr, desc_eng]).astype(np.float32)

print("Precomputing FP + PhysChem...")
X_fp_train_val_raw = np.array([get_fp_physchem(s) for s in tqdm(train_val_df['smiles'])])
X_fp_test_raw = np.array([get_fp_physchem(s) for s in tqdm(test_df['smiles'])])

desc_scaler = StandardScaler()
X_fp_train_val_raw[:, 2048:] = desc_scaler.fit_transform(X_fp_train_val_raw[:, 2048:])
X_fp_test_raw[:, 2048:] = desc_scaler.transform(X_fp_test_raw[:, 2048:])

# ChemBERTa
tokenizer = AutoTokenizer.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
chem_model = AutoModel.from_pretrained("seyonec/ChemBERTa-zinc-base-v1").to(DEVICE).eval()

def get_bert_emb(smiles_list):
    embs = []
    for i in tqdm(range(0, len(smiles_list), 64), desc="ChemBERTa"):
        batch = smiles_list[i:i+64]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = chem_model(**inputs)
            emb = out.last_hidden_state.mean(dim=1)
            embs.append(emb.cpu().numpy())
    return np.vstack(embs)

X_bert_train_val_raw = get_bert_emb(train_val_df['smiles'].tolist())
X_bert_test_raw = get_bert_emb(test_df['smiles'].tolist())

del chem_model
torch.cuda.empty_cache()
gc.collect()

class MolDataset(InMemoryDataset):
    def __init__(self, smiles, y_scaled):
        super().__init__('.', transform=None)
        data_list = []
        for s, ys in zip(smiles, y_scaled):
            mol = Chem.MolFromSmiles(s)
            feats = [[a.GetAtomicNum()/100.0, a.GetDegree()/10.0, a.GetFormalCharge(),
                      int(a.GetHybridization())/10.0 if a.GetHybridization() else 0,
                      int(a.GetIsAromatic()), a.GetNumImplicitHs()/10.0,
                      int(a.GetChiralTag() != 0), a.GetMass()/200.0, int(a.IsInRing())]
                     for a in mol.GetAtoms()]
            x = torch.tensor(feats, dtype=torch.float)

            edge_index, edge_attr = [], []
            for b in mol.GetBonds():
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                edge_index += [[i, j], [j, i]]
                bt = b.GetBondTypeAsDouble()
                edge_attr += [[bt, int(b.GetIsAromatic()), int(b.GetIsConjugated()), int(b.IsInRing())]] * 2

            if len(edge_index) == 0:
                edge_index = [[0, 0]]
                edge_attr = [[0.0, 0, 0, 0]]

            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr, dtype=torch.float)

            data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([ys], dtype=torch.float))
            data_list.append(data)
        self.data, self.slices = self.collate(data_list)

train_val_graph_ds = MolDataset(train_val_df['smiles'].tolist(), y_train_val_scaled)
test_graph_ds = MolDataset(test_df['smiles'].tolist(), y_test_scaled)

train_indices = train_df.index.tolist()
val_indices = val_df.index.tolist()

train_loader = DataLoader(Subset(train_val_graph_ds, train_indices), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(Subset(train_val_graph_ds, val_indices), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_graph_ds, batch_size=BATCH_SIZE, shuffle=False)

class GINModel(torch.nn.Module):
    def __init__(self, hidden=128, dropout=0.3):
        super().__init__()
        nn1 = Sequential(Linear(9, hidden), ReLU(), Linear(hidden, hidden))
        nn2 = Sequential(Linear(hidden, hidden), ReLU(), Linear(hidden, hidden))
        nn3 = Sequential(Linear(hidden, hidden), ReLU(), Linear(hidden, hidden))

        self.conv1 = GINEConv(nn1, train_eps=True, edge_dim=4)
        self.conv2 = GINEConv(nn2, train_eps=True, edge_dim=4)
        self.conv3 = GINEConv(nn3, train_eps=True, edge_dim=4)

        self.norm1 = GraphNorm(hidden)
        self.norm2 = GraphNorm(hidden)
        self.norm3 = GraphNorm(hidden)

        self.lin1 = Linear(hidden, hidden)
        self.lin2 = Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, data):
        x = self.conv1(data.x, data.edge_index, data.edge_attr).relu()
        x = self.norm1(x, data.batch)
        x = self.conv2(x, data.edge_index, data.edge_attr).relu()
        x = self.norm2(x, data.batch)
        x = self.conv3(x, data.edge_index, data.edge_attr).relu()
        x = self.norm3(x, data.batch)
        x = global_mean_pool(x, data.batch)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin1(x).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x).squeeze(-1)

criterion = torch.nn.MSELoss()

def train_gnn(model, train_loader, val_loader, optimizer, epochs, patience):
    best_rmse = float('inf')
    best_state = None
    pat = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            out = model(batch)
            loss = criterion(out, batch.y.view(-1))
            loss.backward()
            optimizer.step()
            del batch
            torch.cuda.empty_cache()

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                out = model(batch)
                preds.append(out.cpu())
                trues.append(batch.y.cpu().view(-1))
                del batch

        y_true = torch.cat(trues).numpy()
        y_pred = torch.cat(preds).numpy()
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))

        if rmse < best_rmse:
            best_rmse = rmse
            best_state = copy.deepcopy(model.state_dict())
            pat = 0
        else:
            pat += 1
            if pat >= patience:
                break

        print(f"Epoch {epoch:3d} | Val RMSE: {rmse:.4f} | Best: {best_rmse:.4f}")
        torch.cuda.empty_cache()

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_rmse

train_idx = train_df.index.tolist()
val_idx = val_df.index.tolist()

# XGBoost
xgb_params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 7,
    'eta': 0.05,
    'subsample': 0.85,
    'colsample_bytree': 0.8,
    'gamma': 0.1,
    'lambda': 1.0,
    'seed': RANDOM_STATE,
    'tree_method': 'hist',
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

dtrain = DMatrix(X_fp_train_val_raw[train_idx], label=y_train_val_scaled[train_idx])
dval = DMatrix(X_fp_train_val_raw[val_idx], label=y_train_val_scaled[val_idx])

xgb_model = train(xgb_params, dtrain, num_boost_round=1500,
                  evals=[(dval, 'val')], early_stopping_rounds=80, verbose_eval=False)

xgb_test_scaled = xgb_model.predict(DMatrix(X_fp_test_raw))

# SVR
scaler_bert = StandardScaler()
X_bert_train = scaler_bert.fit_transform(X_bert_train_val_raw[train_idx])
X_bert_test = scaler_bert.transform(X_bert_test_raw)
svr_model = SVR(kernel='rbf', C=50, gamma=0.01, epsilon=0.1)
svr_model.fit(X_bert_train, y_train_val_scaled[train_idx])
svr_test_scaled = svr_model.predict(X_bert_test)

# GNN
gnn_model = GINModel(hidden=128, dropout=0.3).to(DEVICE)
optimizer_main = torch.optim.Adam(gnn_model.parameters(), lr=0.001, weight_decay=1e-5)
gnn_model, best_rmse = train_gnn(gnn_model, train_loader, val_loader, optimizer_main, GN_EPOCHS_MAIN, GN_PATIENCE)
gnn_model.eval()

test_gnn_scaled = []
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(DEVICE)
        out = gnn_model(batch)
        test_gnn_scaled.append(out.cpu())
        del batch
test_gnn_scaled = torch.cat(test_gnn_scaled).numpy().flatten()

# ENSEMBLE
final_scaled = (xgb_test_scaled + svr_test_scaled +  test_gnn_scaled) /3
final_preds = y_scaler.inverse_transform(final_scaled.reshape(-1, 1)).flatten()

r2 = r2_score(y_test_raw, final_preds)
rmse = np.sqrt(mean_squared_error(y_test_raw, final_preds))
mae = mean_absolute_error(y_test_raw, final_preds)

print(f" FINAL TEST RESULTS - MCF7")
print(f"R²   : {r2:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")

# SAVE 
joblib.dump(y_scaler, os.path.join(SAVE_DIR, 'y_scaler.joblib'))
joblib.dump(svr_model, os.path.join(SAVE_DIR, 'svr_model.joblib'))
xgb_model.save_model(os.path.join(SAVE_DIR, 'xgb_model.json'))

torch.save({
    'model_state_dict': gnn_model.state_dict(),
    'hidden': 128,
    'dropout': 0.3
}, os.path.join(SAVE_DIR, 'gnn_model.pt'))

tokenizer.save_pretrained(os.path.join(SAVE_DIR, 'chemberta_tokenizer'))

print(f"\n✅ HOÀN TẤT! Model MCF7 đã được lưu tại: {SAVE_DIR}")