import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=512, num_layers=2, dropout=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        init_range = 0.1
        self.embedding.weight.data.uniform_(-init_range, init_range)
        self.fc.weight.data.uniform_(-init_range, init_range)
        self.fc.bias.data.zero_()
    
    def forward(self, x, hidden=None):
        """
        Args:
            x: [batch_size, seq_len]
            hidden: tuple (h, c) or None
        
        Returns:
            logits: [batch_size, seq_len, vocab_size]
            hidden: tuple (h, c)
        """
        # Embedding
        emb = self.embedding(x)  # [batch_size, seq_len, embedding_dim]
        
        # LSTM
        lstm_out, hidden = self.lstm(emb, hidden)  # lstm_out: [batch_size, seq_len, hidden_dim]
        
        # Dropout
        lstm_out = self.dropout(lstm_out)
        
        # Output projection
        logits = self.fc(lstm_out)  # [batch_size, seq_len, vocab_size]
        
        return logits, hidden
    
    def init_hidden(self, batch_size, device='cpu'):
        """Initialize hidden state with zeros"""
        num_layers = self.lstm.num_layers
        hidden_dim = self.lstm.hidden_size
        
        h = torch.zeros(num_layers, batch_size, hidden_dim).to(device)
        c = torch.zeros(num_layers, batch_size, hidden_dim).to(device)
        return (h, c)
    
    def generate(self, start_tokens, max_length=100, temperature=1.0, top_k=None):
        """
        Generate tokens starting from start_tokens
        
        Args:
            start_tokens: list of token indices [seq_len] or tensor
            max_length: maximum total length of generated sequence
            temperature: sampling temperature (1.0 = normal, <1.0 = more confident, >1.0 = more random)
            top_k: if not None, use top-k sampling
        
        Returns:
            generated_tokens: list of token indices
        """
        self.eval()
        device = next(self.parameters()).device
        
        if isinstance(start_tokens, list):
            start_tokens = torch.tensor(start_tokens, dtype=torch.long)
        
        # Initialize with start tokens
        generated = start_tokens.clone().detach().to(device).unsqueeze(0)  # [1, seq_len]
        
        # Initialize hidden state
        hidden = None
        
        with torch.no_grad():
            for _ in range(max_length - len(start_tokens)):
                # Forward pass
                logits, hidden = self.forward(generated, hidden)  # logits: [1, current_len, vocab_size]
                
                # Get last token logits
                next_token_logits = logits[0, -1, :] / temperature  # [vocab_size]
                
                # Apply top-k filtering
                if top_k is not None:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                    next_token_logits = torch.full_like(next_token_logits, -float('inf'))
                    next_token_logits[top_k_indices] = top_k_logits
                
                # Convert to probabilities
                probs = F.softmax(next_token_logits, dim=-1)
                
                # Sample next token
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to generated sequence
                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
        
        return generated.squeeze(0).cpu().tolist()


# Test the model
if __name__ == "__main__":
    # Example usage
    vocab_size = 10000
    model = LSTMLanguageModel(vocab_size)
    
    # Test forward pass
    batch_size, seq_len = 4, 20
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    logits, hidden = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Hidden states: {len(hidden)}")
    
    # Test generation
    start_tokens = [1, 2, 3, 4, 5]
    generated = model.generate(start_tokens, max_length=20, temperature=0.8, top_k=50)
    print(f"Generated tokens ({len(generated)}): {generated[:10]}...")