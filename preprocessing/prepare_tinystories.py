import ftfy
import tiktoken
import numpy as np

class PrepareTinyStories:
    def __init__(self, input_path, output_path):
        self.input_path = input_path
        self.output_path = output_path
        self.enc = tiktoken.get_encoding("gpt2")
    
    def read_stories(self):
        buffer = []
        with open(self.input_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip() == "<|endoftext|>":
                    yield "".join(buffer)
                    buffer = []
                else:
                    buffer.append(line)
            if buffer:
                yield "".join(buffer)
    
    def clean_text(self, story):
        if not story.strip():
            return None
        story = ftfy.fix_text(story)
        return story.strip()
    
    def tokenize(self, story):
        tokens = self.enc.encode_ordinary(story)
        tokens.append(50256)
        return tokens
    
    def write(self, ids, f):
        return np.array(ids, dtype=np.uint16).tofile(f)
    
    def run(self):
        batch = []
        total = 0
        with open(self.output_path, "wb") as f:
            for story in self.read_stories():
                story = self.clean_text(story)
                if story is None:
                    continue
                batch.extend(self.tokenize(story))
                if len(batch) >= 1_000_000:
                    self.write(batch, f)
                    total += len(batch)
                    batch = []
            if batch:
                self.write(batch, f)
                total += len(batch)
        print(f"{self.output_path}: {total:,} tokens")

if __name__ == "__main__":
    # PrepareTinyStories("./TinyStoriesData/TinyStoriesV2-GPT4-valid.txt", "./TinyStoriesData/tinystories_val.bin").run()
    # PrepareTinyStories("./TinyStoriesData/TinyStoriesV2-GPT4-train.txt", "./TinyStoriesData/tinystories_train.bin").run()        
    PrepareTinyStories("./TinyStoriesInstructData/TinyStories-Instruct-train.txt", "./TinyStoriesInstructData/tinystoriesinstruct_train.bin").run()        
    PrepareTinyStories("./TinyStoriesInstructData/TinyStories-Instruct-valid.txt", "./TinyStoriesInstructData/tinystoriesinstruct_valid.bin").run()        
        

        

