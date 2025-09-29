from typing import Iterable, Iterator

import tiktoken
import json
from cs336_basics.train_BPE_tokenizer import tokenize_bytes, gpt2_bytes_to_unicode

# Tokenizer 小结
# 1. encode 时候注意特殊处理，不然 [arc special_token] 这种情况下，没特殊处理可能变成 b'a',b'r',b'c',b' <'... 从而导致后面特殊符号分不出来。
# 2. \n 特殊处理，gpt-2 对于单一换行和双换行有一个特殊的规则：如果连续换行后面不是换行，那么这个连续换行按照两个单一换行进行编码
# 3. Merge 的时候注意 BPE Merging，而非最长匹配。

class BPE_tokenizer:

    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        self.special_tokens_id = {}

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        gpt2_byte_decoder = {v: k for k, v in gpt2_bytes_to_unicode().items()}
        with open(vocab_filepath) as f:
            vocab = json.load(f)
            vocab_standard_format = {
                gpt2_vocab_index: bytes([gpt2_byte_decoder[token] for token in gpt2_vocab_item])
                for gpt2_vocab_item, gpt2_vocab_index in vocab.items()
            }

        with open(merges_filepath) as f:
            merges = [tuple(line.rstrip().split(" ")) for line in f]
            merges_standard_format = [
                (
                    bytes([gpt2_byte_decoder[token] for token in merge_token_1]),
                    bytes([gpt2_byte_decoder[token] for token in merge_token_2]),
                )
                for merge_token_1, merge_token_2 in merges
            ]

        # add special tokens to vocab
        if special_tokens is not None:
            for token in special_tokens:
                token_bytes = token.encode("utf-8")
                if token_bytes not in vocab_standard_format.values():
                    vocab_standard_format[len(vocab_standard_format)] = token_bytes
                    cls.special_tokens_id[token] = len(vocab_standard_format) - 1
        
        return cls(vocab_standard_format, merges_standard_format, special_tokens)

    def encode(self, text: str) -> list[int]:
        return list(self.encode_iterable([text]))

    def is_multiple_newlines(self, token: bytes, next_token: bytes = None) -> bool:

        if token != b'\n\n':
            return False
        if (next_token == None or next_token.startswith(b'\n')):
            return False
        
        return True

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            text_bytes = text.encode("utf-8")
        
            if not self.special_tokens:
                tokens = tokenize_bytes(text_bytes, self.vocab, self.merges)
                for i, token in enumerate(tokens):
                    next_token = tokens[i+1] if i+1 < len(tokens) else None
                    
                    if self.is_multiple_newlines(token, next_token):
                        yield 198
                        yield 198
                    else:
                        for token_id, token_bytes in self.vocab.items():
                            if token == token_bytes:
                                yield token_id
                                break
                continue
            
            special_positions = []
            special_tokens_sorted = sorted(self.special_tokens, key=lambda x: -len(x))
            
            i = 0
            while i < len(text_bytes):
                matched = False
                for special_token in special_tokens_sorted:
                    special_bytes = special_token.encode("utf-8")
                    if (i + len(special_bytes) <= len(text_bytes) and 
                        text_bytes[i:i+len(special_bytes)] == special_bytes):
                        for token_id, token_bytes in self.vocab.items():
                            if token_bytes == special_bytes:
                                special_positions.append((i, i + len(special_bytes), token_id))
                                matched = True
                                i += len(special_bytes)
                                break
                        if matched:
                            break
                if not matched:
                    i += 1
            
            special_positions.sort()
            
            last_end = 0
            for start, end, token_id in special_positions:
                if start > last_end:
                    normal_text = text_bytes[last_end:start]
                    tokens = tokenize_bytes(normal_text, self.vocab, self.merges)
                    for i, token in enumerate(tokens):
                        next_token = tokens[i+1] if i+1 < len(tokens) else None
                        
                        if self.is_multiple_newlines(token, next_token):
                            yield 198  
                            yield 198
                        else:
                            for tid, token_bytes in self.vocab.items():
                                if token == token_bytes:
                                    yield tid
                                    break
                yield token_id
                last_end = end
            
            if last_end < len(text_bytes):
                normal_text = text_bytes[last_end:]
                tokens = tokenize_bytes(normal_text, self.vocab, self.merges)
                for i, token in enumerate(tokens):
                    next_token = tokens[i+1] if i+1 < len(tokens) else None
                    
                    if self.is_multiple_newlines(token, next_token):
                        yield 198
                        yield 198
                    else:
                        for tid, token_bytes in self.vocab.items():
                            if token == token_bytes:
                                yield tid
                                break

    def decode(self, ids: list[int]) -> str:
        byte_data = b""
        for token_id in ids:
            byte_data += self.vocab[token_id]   
        return byte_data.decode("utf-8", errors="replace")
    
        
if __name__ == "__main__":
    # vocab_filepath = "/home/ubuntu/arctanx/cs336/assignment1-basics/TinyStoriesV2-GPT4-train_vocab.json"
    # merges_filepath = "/home/ubuntu/arctanx/cs336/assignment1-basics/TinyStoriesV2-GPT4-train_merges.txt"
    reference_tokenizer = tiktoken.get_encoding("gpt2")


    vocab_filepath = "/home/ubuntu/arctanx/cs336/assignment1-basics/tests/fixtures/gpt2_vocab.json"
    merges_filepath = "/home/ubuntu/arctanx/cs336/assignment1-basics/tests/fixtures/gpt2_merges.txt"

    # special_tokens = ["<|endoftext|>"]
    # tokenizer = BPE_tokenizer.from_files(vocab_filepath, merges_filepath, special_tokens)

    tokenizer = BPE_tokenizer.from_files(vocab_filepath, merges_filepath)

    test_string = """ Leland Stanford Junior University (kurz Stanford University oder Stanford, Spitzname "Die Farm") ist eine private US-amerikanische Universität in Stanford, Kalifornien. Sie liegt etwa 60 Kilometer südöstlich von San Francisco in der Nähe von Palo Alto und wurde von Leland Stanford und seiner Ehefrau Jane Stanford im Jahr 1891 im Andenken an ihren früh verstorbenen, einzigen Sohn Leland Stanford junior gegründet. 2021 waren 16.937 Studenten an der Universität eingeschrieben und studierten an einer der sieben Fakultäten. Ihr Präsident war bis 2023 Marc Tessier-Lavigne.[2]"""
    reference_ids = reference_tokenizer.encode(test_string)
    encoded_ids = tokenizer.encode(test_string)

    print(reference_ids)
    print(encoded_ids)

    for i in range(len(reference_ids)):
        if reference_ids[i] != encoded_ids[i]:
            print(f"Difference at index {i}: {reference_ids[i]} != {encoded_ids[i]}")
            print(reference_tokenizer.decode([reference_ids[i]]))
            print(tokenizer.decode([encoded_ids[i]]))
            break
