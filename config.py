import torch
import os


class Config:
    # ---------- 数据 ----------
    SEED = 42
    MAX_VOCAB_SIZE = 5000          # 词表大小（减小以加速）
    MAX_SRC_LEN = 15               # 源句最大长度（减小）
    MAX_TGT_LEN = 20               # 目标句最大长度（减小）
    MIN_FREQ = 2                   # 最低词频

    # ---------- 训练 ----------
    BATCH_SIZE = 128               # 增大批大小加速
    EMBED_DIM = 128                # 减小词嵌入维度
    HIDDEN_DIM = 128               # 减小RNN隐藏层维度
    NUM_LAYERS = 1                 # 减少层数
    DROPOUT = 0.2
    LR = 2e-3                      # 增大学习率
    WEIGHT_DECAY = 1e-5
    GRAD_CLIP = 1.0
    EPOCHS = 5                     # 减少训练轮数
    PATIENCE = 3                   # Early stopping patience

    # ---------- 模型结构 ----------
    RNN_TYPE = 'LSTM'              # 'LSTM' 或 'GRU'
    BIDIRECTIONAL = True           # Encoder 是否双向

    # ---------- Transformer 参数（控制在与 RNN 接近的参数量） ----------
    TF_D_MODEL = 128               # 减小 Transformer d_model
    TF_NHEAD = 4                   # 注意力头数
    TF_DFF = 256                   # 减小 FFN 内部维度
    TF_NUM_LAYERS = 2              # 减少 Transformer 层数
    TF_DROPOUT = 0.2

    # ---------- 设备 ----------
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---------- 路径 ----------
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(ROOT_DIR, 'data')
    RESULT_DIR = os.path.join(ROOT_DIR, 'results')
    FIGURE_DIR = os.path.join(ROOT_DIR, 'figures')
    MODEL_DIR = os.path.join(ROOT_DIR, 'models')

    # ---------- 评估 ----------
    BERT_MODEL = 'microsoft/deberta-large-mnli'

    @classmethod
    def ensure_dirs(cls):
        for d in [cls.RESULT_DIR, cls.FIGURE_DIR, cls.MODEL_DIR]:
            os.makedirs(d, exist_ok=True)