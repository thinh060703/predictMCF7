import torch
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
import joblib
from transformers import AutoTokenizer, AutoModel
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv, global_mean_pool, GraphNorm
from torch.nn import Sequential, Linear, ReLU
import torch.nn.functional as F

MODEL_DIR = "mcf7_predictor_regression_v11_final/"  

y_scaler = joblib.load(MODEL_DIR + 'y_scaler.joblib')
svr_model = joblib.load(MODEL_DIR + 'svr_model.joblib')
xgb_model = joblib.load(MODEL_DIR + 'xgb_model.json') 

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR + 'chemberta_tokenizer')
chem_model = AutoModel.from_pretrained(MODEL_DIR + 'chemberta_tokenizer').to(DEVICE).eval()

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

# Load GNN
gnn_model = GINModel(hidden=128, dropout=0.3).to(DEVICE)
checkpoint = torch.load(MODEL_DIR + 'gnn_model.pt', map_location=DEVICE)
gnn_model.load_state_dict(checkpoint['model_state_dict'])
gnn_model.eval()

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

def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
  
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
    
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def predict_pic50(smiles: str):
    if not smiles or Chem.MolFromSmiles(smiles) is None:
        return "SMILES không hợp lệ!"

    
    x_fp = get_fp_physchem(smiles).reshape(1, -1)
    
    x_fp[:, 2048:] = joblib.load(MODEL_DIR + 'desc_scaler.joblib').transform(x_fp[:, 2048:]) 
    xgb_pred_scaled = xgb_model.predict(xgb.DMatrix(x_fp))[0]

    # 2. ChemBERTa → SVR
    inputs = tokenizer([smiles], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        emb = chem_model(**inputs).last_hidden_state.mean(dim=1).cpu().numpy()
    bert_scaled = joblib.load(MODEL_DIR + 'scaler_bert.joblib').transform(emb)  #
    svr_pred_scaled = svr_model.predict(bert_scaled)[0]

    # 3. GNN
    graph = smiles_to_graph(smiles)
    if graph is None:
        return "Lỗi tạo graph"
    batch = Batch.from_data_list([graph]).to(DEVICE)
    with torch.no_grad():
        gnn_pred_scaled = gnn_model(batch).cpu().item()

    # 4. Ensemble
    final_scaled = 0.6 * xgb_pred_scaled + 0.2 * svr_pred_scaled + 0.2 * gnn_pred_scaled
    pic50 = y_scaler.inverse_transform([[final_scaled]])[0][0]

    return round(float(pic50), 4)

if __name__ == "__main__":
    print("MCF7 pIC50 Predictor:")
    while True:
        smiles = input("\nNhập SMILES (hoặc 'exit' để thoát): ").strip()
        if smiles.lower() in ['exit', 'quit']:
            break
        if smiles:
            result = predict_pic50(smiles)
            if isinstance(result, str):
                print(result)
            else:
                print(f"pIC50 = {result:.4f}")