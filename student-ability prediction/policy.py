

import torch
import torch.nn as nn

class Policy(nn.Module):
    
    def __init__(self, n_tests=18, n_scores=6, hidden_size=64, n_classes=2, dropout=0.3):
        super().__init__()
        self.t_emb = nn.Embedding(n_tests, hidden_size // 2)
        self.s_emb = nn.Embedding(n_scores, hidden_size // 2)
        self.lstm = nn.LSTMCell(hidden_size, hidden_size)
        
        # Add dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        self.actor = nn.Linear(hidden_size, n_tests)
        self.critic = nn.Linear(hidden_size, 1)
        self.clf = nn.Linear(hidden_size, n_classes)

        # learnable start tokens (when no previous test/score available)
        self.start_test = nn.Parameter(torch.randn(hidden_size // 2))
        self.start_score = nn.Parameter(torch.randn(hidden_size // 2))

        self.hidden_size = hidden_size

    def forward(self, last_test, last_score, hidden):
     
        hx, cx = hidden
        batch = hx.size(0)

        # start embeddings
        if last_test is None and last_score is None:
            t = self.start_test.unsqueeze(0).repeat(batch, 1)  # (batch, emb)
            s = self.start_score.unsqueeze(0).repeat(batch, 1)
        else:
            if last_test.dim() == 1:
                last_test = last_test.unsqueeze(1)
            if last_score.dim() == 1:
                last_score = last_score.unsqueeze(1)
            t = self.t_emb(last_test).squeeze(1)   # (batch, emb)
            s = self.s_emb(last_score.long()).squeeze(1)

        x = torch.cat([t, s], dim=1)  # (batch, hidden_size)
        hx, cx = self.lstm(x, (hx, cx))

        # Apply dropout (only during training)
        hx_drop = self.dropout(hx)

        logits = self.actor(hx_drop)
        value = self.critic(hx_drop)
        clf_logits = self.clf(hx_drop)

        return logits, value, (hx, cx), clf_logits