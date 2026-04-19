# ========================== INFERENCE HepG2 CLASSIFICATION ==========================
import torch
import numpy as np
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from transformers import AutoTokenizer, AutoModel
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv, global_add_pool, GraphNorm
from torch.nn import Sequential, Linear, ReLU
import torch.nn.functional as F
import xgboost as xgb 

MODEL_DIR = "mcf7_predictor_v2"  
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

ACTIVE_THRESHOLD = 5.0   

xgb_model = joblib.load(f"{MODEL_DIR}/xgb_model.json")  
svm_model = joblib.load(f"{MODEL_DIR}/svm_model.joblib")
meta_model = joblib.load(f"{MODEL_DIR}/meta_model.joblib")
scaler_bert = joblib.load(f"{MODEL_DIR}/scaler_bert.joblib")

# Load ChemBERTa
tokenizer = AutoTokenizer.from_pretrained(f"{MODEL_DIR}/chemberta_tokenizer")
chem_model = AutoModel.from_pretrained(f"{MODEL_DIR}/chemberta_tokenizer").to(DEVICE).eval()

# Load GNN
class GINModel(torch.nn.Module):
    def __init__(self, hidden=128, dropout=0.35):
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
        x = global_add_pool(x, data.batch)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin1(x).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x).squeeze(-1)

checkpoint = torch.load(f"{MODEL_DIR}/gnn_model.pt", map_location=DEVICE)
gnn_model = GINModel(hidden=checkpoint['hidden'], dropout=checkpoint['dropout']).to(DEVICE)
gnn_model.load_state_dict(checkpoint['model_state_dict'])
gnn_model.eval()

best_threshold = checkpoint.get('best_threshold_f1', 0.5)
print(f"Best F1 threshold: {best_threshold:.4f}")

def get_fp_physchem(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(2058, dtype=np.float32)
    
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048)
    fp_arr = np.zeros(2048, dtype=np.float32)
    fp_arr[list(fp.GetOnBits())] = 1.0
    
    desc = [
        Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol), Descriptors.FractionCSP3(mol),
        Descriptors.NumAromaticRings(mol), Descriptors.MolMR(mol), mol.GetNumAtoms()
    ]
    return np.concatenate([fp_arr, np.nan_to_num(desc)]).astype(np.float32)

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

def predict_hepg2(smiles: str, use_best_threshold=True):
    if Chem.MolFromSmiles(smiles) is None:
        return "SMILES không hợp lệ!"

    # 1. XGBoost
    x_fp = get_fp_physchem(smiles).reshape(1, -1)
    xgb_prob = xgb_model.predict(joblib.load(f"{MODEL_DIR}/xgb_model.json") 
    # Sửa: dùng xgb_model đã load
    xgb_prob = xgb_model.predict(xgb.DMatrix(x_fp))[0]   # Cần import xgboost as xgb

    # 2. SVM (ChemBERTa)
    inputs = tokenizer([smiles], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        emb = chem_model(**inputs).last_hidden_state[:, 0, :].cpu().numpy()   # CLS token
    emb_scaled = scaler_bert.transform(emb)
    svm_prob = svm_model.predict_proba(emb_scaled)[0, 1]

    # 3. GNN
    graph = smiles_to_graph(smiles)
    batch = Batch.from_data_list([graph]).to(DEVICE)
    with torch.no_grad():
        gnn_logit = gnn_model(batch)
        gnn_prob = torch.sigmoid(gnn_logit).cpu().item()

    # 4. Meta Learner
    stack = np.array([[xgb_prob, svm_prob, gnn_prob]])
    final_prob = meta_model.predict_proba(stack)[0, 1]

    # Decision
    threshold = best_threshold if use_best_threshold else 0.5
    is_active = final_prob >= threshold
    label = "ACTIVE" if is_active else "INACTIVE"

    return {
        "smiles": smiles,
        "probability_active": round(float(final_prob), 4),
        "predicted_label": label,
        "threshold_used": round(float(threshold), 4),
        "recommendation": "Có tiềm năng hoạt tính cao" if is_active else "Hoạt tính thấp hoặc không hoạt tính"
    }

if __name__ == "__main__":
    print("=== HepG2 Predictor ===")
    print("Nhập SMILES để dự đoán (gõ 'exit' để thoát)\n")
    
    
    
    while True:
        smiles = input("SMILES: ").strip()
        if smiles.lower() in ['exit', 'quit', 'thoát']:
            break
        if smiles:
            result = predict_hepg2(smiles, use_best_threshold=True)
            if isinstance(result, str):
                print(result)
            else:
                print(f"\nKết quả:")
                print(f"Xác suất Active : {result['probability_active']:.4f}")
                print(f"Dự đoán         : {result['predicted_label']}")
                print(f"Đánh giá        : {result['recommendation']}\n")