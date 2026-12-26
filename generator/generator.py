import torch
from torch import nn
from model import Model
import tiktoken

class Generator():
    def __init__(self, checkpoint_path):
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        chckpnt = torch.load(checkpoint_path, weights_only= False, map_location= self.device)
        self.model = Model(chckpnt["config"])
        self.model.load_state_dict(chckpnt["model_state_dict"])
        self.model.to(self.device).eval()
        self.enc = tiktoken.get_encoding("gpt2")
        self.block_size = chckpnt["config"].seq_len
        # print(chckpnt["step"])
        # print(chckpnt["val_loss"])
    
    def encode(self, prompt):
        if not prompt:
            ids = [self.enc.eot_token]
        else:
            ids = self.enc.encode_ordinary(prompt)
        tokens = torch.tensor(ids, dtype= torch.long, device= self.device)
        return tokens.unsqueeze(0)

    def sample_next(self, logits, temperature, top_k, top_p= 0.9):
        if temperature == 0:
            return torch.argmax(logits, dim= -1, keepdim= True)
        logits = logits/temperature
        if top_k:
            k = min(top_k, logits.size(-1))
            topk_score = torch.topk(logits, k, dim= -1).values[:, -1:]
            logits = logits.masked_fill(logits < topk_score, float("-inf"))
        if top_p:
            sorted_logits, sorted_idxs = torch.sort(logits, dim= -1, descending= True)
            sorted_probs = torch.softmax(sorted_logits, dim= -1)
            cumulative = torch.cumsum(sorted_probs, dim= -1)
            remove_token = (cumulative - sorted_probs) > top_p
            sorted_logits = sorted_logits.masked_fill(remove_token, float('-inf'))
            logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idxs, sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)  

    @torch.no_grad()  
    def generate_no_cache(self, prompt, max_new_tokens= 200, temperature= 0.8, top_k= None, top_p= None):
        tokens = self.encode(prompt)
        start = tokens.size(1)

        for _ in range(max_new_tokens):
            context = tokens[:, -self.block_size:]
            logits = self.model(context)
            logits = logits[:,-1,:]
            next_token = self.sample_next(logits, temperature, top_k, top_p)
            if next_token.item() == self.enc.eot_token:
                break
            tokens = torch.cat([tokens, next_token], dim=1)
        
        new_ids = tokens[0, start:].tolist()
        return prompt + self.enc.decode(new_ids)
    
    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=200, temperature=0.8, top_k=None, top_p=None):
        tokens = self.encode(prompt)                      # (1, T) full sequence, for decoding at the end
        start = tokens.size(1)

        # Step 6: a fresh, separate cache dict for every layer
        caches = [{} for _ in range(len(self.model.decoder_stack))]

        # Step 7: prefill the (cropped) prompt once; this fills every layer's cache
        context = tokens[:, -self.block_size:]
        logits = self.model(context, caches, start_pos=0)   # (1, T, vocab)
        pos = context.size(1)                               # position the next token will have

        for _ in range(max_new_tokens):
            # Step 8: choose the next token from the last position's scores
            next_token = self.sample_next(logits[:, -1, :], temperature, top_k, top_p)
            if next_token.item() == self.enc.eot_token:
                break
            tokens = torch.cat([tokens, next_token], dim=1)

            if pos >= self.block_size:
                # Step 9: RoPE has no position 128, so re-prefill the last half with fresh caches
                caches = [{} for _ in range(len(self.model.decoder_stack))]
                context = tokens[:, -(self.block_size // 2):]
                logits = self.model(context, caches, start_pos=0)
                pos = context.size(1)
            else:
                # Decode: only the new token goes through the model; the cache holds the rest
                logits = self.model(next_token, caches, start_pos=pos)   # (1, 1, vocab)
                pos += 1

        new_ids = tokens[0, start:].tolist()
        return prompt + self.enc.decode(new_ids)

        
        
            
        
        


if __name__ == "__main__":
    checkpoints = {
        "pretrained":           "checkpoints/best.pt",
        "fine-tune 256, random": "runs/sft_256_random/checkpoints_sft/best.pt",
        "fine-tune 512, aligned": "checkpoints_sft/best.pt",
    }

    prompts = [
        "Words: umbrella, river, brave\n"
        "Features: Dialogue, BadEnding\n"
        "Summary: A little boy loses his umbrella in the river and tries to get it back.\n"
        "Story: \n",

        "Words: cake, jump, shiny\n"
        "Features: Dialogue\n"
        "Summary: Mia bakes a cake for her friend's birthday.\n"
        "Story: \n",
    ]

    for name, path in checkpoints.items():
        generator = Generator(path)
        for prompt in prompts:
            torch.manual_seed(42)      # same randomness for every model, so only the model differs
            print(f"===== {name} =====")
            print(generator.generate(prompt, max_new_tokens=300, temperature=0.8, top_p=0.9))
            print()        
