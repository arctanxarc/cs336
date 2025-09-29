from cs336_basics.pretokenization_example import find_chunk_boundaries

import time
import json
import base64
import cProfile
import pstats
import regex as re
from tqdm import tqdm
import multiprocessing as mp
from collections import Counter
import functools

def initialize_vocab(special_tokens: list[str], original_vocab_size: int=256) -> dict[int, bytes]:
    vocab = {}

    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    byte_tokens = []
    
    # Add printable ASCII characters first (33-126: ! to ~)
    for i in range(33, 127):
        byte_tokens.append(bytes([i]))
    
    # Add high bytes (161-255) but skip 173 (\xad)
    for i in range(161, 256):
        if i != 173:  # Skip \xad
            byte_tokens.append(bytes([i]))
    
    # Add control characters (0-31)
    for i in range(0, 32):
        byte_tokens.append(bytes([i]))
    
    # Add space (32)
    byte_tokens.append(bytes([32]))
    
    # Add remaining bytes (127-160)
    for i in range(127, 161):
        byte_tokens.append(bytes([i]))
    
    # Add \xad at the very end
    byte_tokens.append(bytes([173]))
    
    for token in byte_tokens:
        vocab[len(vocab)] = token
        
    return vocab

def pre_tokenize(chunk: str, vocab_counts: dict[str, int]):
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    matches = re.findall(PAT, chunk)

    for match in matches:
        # if match[0] == " ":
        #     match = match[1:]
        if match in vocab_counts:
            vocab_counts[match] += 1
        else:
            vocab_counts[match] = 1

def tokenize_bytes_bpe(word_bytes: bytes, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]]) -> list[bytes]:

    # 1. Split the input into a single byte token
    tokens = [bytes([b]) for b in word_bytes]
    
    # 2. Create a merges dictionary for fast lookup
    merges_dict = {pair: i for i, pair in enumerate(merges)}
    
    # 3. Loop until there are no more merges
    while len(tokens) > 1:
        # Find all adjacent pairs
        pairs = [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]
        
        # 4. Find all mergeable pairs and their positions in merges
        merge_candidates = []
        for i, pair in enumerate(pairs):
            if pair in merges_dict:
                merge_candidates.append((i, merges_dict[pair]))
        
        # 5. If there are no mergeable pairs, break the loop
        if not merge_candidates:
            break
        
        # 6. Select the mergeable pair with the smallest index in merges
        merge_pos, _ = min(merge_candidates, key=lambda x: x[1])
        
        # 7. Merge the selected pair
        merged_token = tokens[merge_pos] + tokens[merge_pos + 1]
        tokens = tokens[:merge_pos] + [merged_token] + tokens[merge_pos+2:]
    
    return tokens

def tokenize_bytes(word_bytes: bytes, vocab: dict[int, bytes], merges=None) -> list[bytes]:
    if merges is None:
        tokens = []
        vocab_values = list(vocab.values())
        sorted_vocab = sorted(vocab_values, key=len, reverse=True)
        i = 0
        while i < len(word_bytes):
            matched = False
            for token in sorted_vocab:
                if i + len(token) <= len(word_bytes) and word_bytes[i:i+len(token)] == token:
                    tokens.append(token)
                    i += len(token)
                    matched = True
                    break
            if not matched:
                tokens.append(word_bytes[i:i+1])
                i += 1
        return tokens
    else:
        return tokenize_bytes_bpe(word_bytes, vocab, merges)

def tokenize_words(words: list[str], vocab: dict[int, bytes]) -> list[bytes]:
    return [tokenize_bytes(word.encode("utf-8"), vocab) for word in words]

def log_counts_positions(batched_data):
    temp_bigram_counts = {}
    temp_bigram_positions = {}
    temp_word_tokens = {}
    tokenset, words, counts = batched_data
    for tokens, word, count in list(zip(tokenset, words, counts)):
        # word_bytes = word.encode("utf-8")
        # tokens = tokenize_bytes(word_bytes, vocab)
        temp_word_tokens[word] = tokens
        
        for i in range(len(tokens) - 1):
            bigram = (tokens[i], tokens[i+1])
            
            if bigram not in temp_bigram_positions:
                temp_bigram_positions[bigram] = set()
            temp_bigram_positions[bigram].add(word)

            if bigram in temp_bigram_counts:
                temp_bigram_counts[bigram] += count
            else:
                temp_bigram_counts[bigram] = count
        
    return temp_bigram_counts, temp_bigram_positions, temp_word_tokens

def merge_bigram_counts(count_dicts):
    merged = {}
    for count_dict in count_dicts:
        for bigram, count in count_dict.items():
            if bigram in merged:
                merged[bigram] += count
            else:
                merged[bigram] = count
    return merged

def merge_bigram_positions(position_dicts):
    merged = {}
    for position_dict in position_dicts:
        for bigram, positions in position_dict.items():
            if bigram not in merged:
                merged[bigram] = set()
            merged[bigram].update(positions)
    return merged

def merge_word_tokens(word_tokens_dicts):
    merged = {}
    for word_tokens_dict in word_tokens_dicts:
        merged.update(word_tokens_dict)
    return merged

def convert_to_bytes(vocab_counts: dict[str, int], vocab: dict[int, bytes], bigram_counts: dict[tuple[bytes, bytes], int], frequent_bigram: tuple[bytes, bytes], 
                    word_tokens: dict[str, list[bytes]] = None, 
                    bigram_positions: dict[tuple[bytes, bytes], set[str]] = None) -> dict[tuple[bytes, bytes], int]:

    if bigram_counts == {}:
        words, counts = zip(*vocab_counts.items())
        num_cpus = mp.cpu_count()
        chunk_size = len(words) // num_cpus + 1
        chunk_groups = [words[i:i+chunk_size] for i in range(0, len(words), chunk_size)]
        with mp.Pool(processes=mp.cpu_count()) as pool:
            tokenset = pool.map(functools.partial(tokenize_words, vocab=vocab), chunk_groups)
        tokenset = [item for sublist in tokenset for item in sublist]

        # batched_data = [(tokenset[i:i+chunk_size], words[i:i+chunk_size], counts[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
        # with mp.Pool(processes=mp.cpu_count()) as pool:
        #     bigram_counts_temp, bigram_positions_temp, word_tokens_temp = zip(*pool.map(log_counts_positions, batched_data))

        # bigram_counts = merge_bigram_counts(bigram_counts_temp)
        # bigram_positions = merge_bigram_positions(bigram_positions_temp)
        # word_tokens = merge_word_tokens(word_tokens_temp)
        
        for tokens, word, count in list(zip(tokenset, words, counts)):
            # word_bytes = word.encode("utf-8")
            # tokens = tokenize_bytes(word_bytes, vocab)
            word_tokens[word] = tokens
            
            for i in range(len(tokens) - 1):
                bigram = (tokens[i], tokens[i+1])
                
                if bigram not in bigram_positions:
                    bigram_positions[bigram] = set()
                bigram_positions[bigram].add(word)

                if bigram in bigram_counts:
                    bigram_counts[bigram] += count
                else:
                    bigram_counts[bigram] = count
                    
    else: 
        assert bigram_counts.keys() == bigram_positions.keys()
        merged_token = frequent_bigram[0] + frequent_bigram[1]
        
        if frequent_bigram not in bigram_positions:
            return bigram_counts

        words = list(bigram_positions[frequent_bigram])
        for word in words:
            
            tokens = word_tokens[word][:]
            count = vocab_counts[word]

            _remove_word_bigrams(word, tokens, count, bigram_counts, bigram_positions)

            cnt = 0
            last_pos = -1
            for pos in range(len(tokens) - 1):
                pos = pos - cnt  # Adjust position based on previous merges
                if pos == last_pos:
                    continue
                if (pos < len(tokens) - 1 and 
                    tokens[pos] == frequent_bigram[0] and 
                    tokens[pos + 1] == frequent_bigram[1]):
                    tokens = tokens[:pos] + [merged_token] + tokens[pos+2:]
                    last_pos = pos
                    cnt+=1

            word_tokens[word] = tokens

            _add_word_bigrams(word, tokens, count, bigram_counts, bigram_positions)
        
        if frequent_bigram in bigram_positions:
            del bigram_positions[frequent_bigram]
        if frequent_bigram in bigram_counts:
            del bigram_counts[frequent_bigram]

    return bigram_counts

def _remove_word_bigrams(word: str, tokens: list[bytes], count: int, 
                        bigram_counts: dict, bigram_positions: dict):
    for i in range(len(tokens) - 1):
        bigram = (tokens[i], tokens[i+1])
        
        if bigram in bigram_counts:
            bigram_counts[bigram] -= count
            if bigram_counts[bigram] <= 0:
                del bigram_counts[bigram]
        
        if bigram in bigram_positions:
            if word in bigram_positions[bigram]:
                bigram_positions[bigram].remove(word)
                if not bigram_positions[bigram]:
                    del bigram_positions[bigram]

def _add_word_bigrams(word: str, tokens: list[bytes], count: int, 
                     bigram_counts: dict, bigram_positions: dict):
    for i in range(len(tokens) - 1):
        bigram = (tokens[i], tokens[i+1])
        
        bigram_counts[bigram] = bigram_counts.get(bigram, 0) + count
        
        if bigram not in bigram_positions:
            bigram_positions[bigram] = set()
        bigram_positions[bigram].add(word)

def get_most_frequent_bigram(bigram_counts: dict[tuple[bytes, bytes], int]) -> tuple[bytes, bytes]:
    max_freq = max(bigram_counts.values())

    max_bigrams = [bigram for bigram, count in bigram_counts.items() if count == max_freq]
    
    if len(max_bigrams) > 1:
        result = max(max_bigrams)
        return result
    else:
        return max_bigrams[0]
    # return max(bigram_counts.items(), key=lambda item: (item[1], item[0]), default=None)[0]

def merge_vocab(vocab: dict[int, bytes], vocab_counts: dict[str, int], vocab_size: int, visualize: bool = False) -> list[tuple[bytes, bytes]]:
    merges = []
    bigram_counts = {} 
    frequent_bigram = None
    
    word_tokens = {}
    bigram_positions = {}

    total_merges = vocab_size - len(vocab)

    if visualize:
        with tqdm(total=total_merges, desc="BPE Merging", unit="merge") as pbar:
            while len(vocab) < vocab_size:
                bigram_counts = convert_to_bytes(vocab_counts, vocab, bigram_counts, frequent_bigram, 
                                            word_tokens, bigram_positions)
                if len(bigram_counts) == 0 or all(count == 1 for count in bigram_counts.values()):
                    break
                # find the most frequent bigram
                frequent_bigram = get_most_frequent_bigram(bigram_counts) 
                merged_token = frequent_bigram[0] + frequent_bigram[1]
                vocab[len(vocab)] = merged_token
                merges.append(frequent_bigram)

                pbar.update(1)
                pbar.set_postfix({
                    'vocab_size': len(vocab),
                    'current_merge': f"{frequent_bigram[0]} + {frequent_bigram[1]}"
                })
    else:
        while len(vocab) < vocab_size:
            bigram_counts = convert_to_bytes(vocab_counts, vocab, bigram_counts, frequent_bigram, 
                                            word_tokens, bigram_positions)
            if len(bigram_counts) == 0 or all(count == 1 for count in bigram_counts.values()):
                break
            frequent_bigram = get_most_frequent_bigram(bigram_counts) 
            merged_token = frequent_bigram[0] + frequent_bigram[1]
            vocab[len(vocab)] = merged_token
            merges.append(frequent_bigram)

    return merges

def parrallel_pre_tokenize(clean_chunks: list[str]):
    local_vocab_counts = {}
    for clean_chunk in clean_chunks:
        if clean_chunk.strip():  # skip empty strings
            pre_tokenize(clean_chunk, local_vocab_counts)

    return local_vocab_counts

def BPE_training(input_path: str, vocab_size: int, special_tokens: list[str], debug: bool = False, visualize: bool = False, stastic: bool = False):

    # initialize vocab with special tokens and 256 bytes values
    vocab = initialize_vocab(special_tokens)
    vocab_counts = {}
    start_time = time.time()

    # pre-tokenize the input file
    num_processes = 10
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, "<|endoftext|>".encode("utf-8"))
        find_chunk_time = time.time()
        all_clean_chunks = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            pattern = '|'.join(re.escape(token) for token in special_tokens)
            clean_chunks = re.split(pattern, chunk)
            # clean_chunks = ''.join(clean_chunks)
            # pre_tokenize(clean_chunks, vocab_counts) # This is wrong, because it will not count the space as a token
            # Non-parallel version
            # Run pre-tokenization on your chunk and store the counts for each pre-token
            # for clean_chunk in clean_chunks:
            #     if clean_chunk.strip():  # skip empty strings
            #         pre_tokenize(clean_chunk, vocab_counts)
            all_clean_chunks.extend(clean_chunks)

    num_cpus = mp.cpu_count()
    chunk_size = len(all_clean_chunks) // num_cpus + 1
    chunk_groups = [all_clean_chunks[i:i+chunk_size] for i in range(0, len(all_clean_chunks), chunk_size)]
    with mp.Pool(processes=mp.cpu_count()) as pool:
        results = pool.map(parrallel_pre_tokenize, chunk_groups)
    
    vocab_counts_temp = Counter()
    for result in results:
        vocab_counts_temp.update(result)
    vocab_counts = dict(vocab_counts_temp)

    pre_tokenize_time = time.time()
    if debug:
        print(vocab_counts)

    # merge vocab according to all counts, return merges: list[tuple[bytes, bytes]] 
    merges = merge_vocab(vocab, vocab_counts, vocab_size, visualize)
    merge_time = time.time()

    if debug:
        print(vocab)
        print(len(vocab))
        print(merges)
    
    if stastic:
        print(f"find_chunk_time: {find_chunk_time - start_time}")
        print(f"pre_tokenize_time: {pre_tokenize_time - find_chunk_time}")
        print(f"merge_time: {merge_time - pre_tokenize_time}")
        print(f"total_time: {merge_time - start_time}")
        # longest vocab token
        longest_token = max(vocab.values(), key=len)
        print(f"longest_token: {longest_token}")

    return vocab, merges

def gpt2_bytes_to_unicode():
    """
    Returns list of utf-8 byte and a corresponding list of unicode strings.
    The reversible bpe codes work on unicode strings.
    This means you need a large # of unicode characters in your vocab if you want to avoid UNKs.
    When you're at something like a 10B token dataset you end up needing around 5K for decent coverage.
    This is a significant percentage of your normal, say, 32K bpe vocab.
    To avoid that, we want lookup tables between utf-8 bytes and unicode strings.
    """
    bs = list(range(ord("!"), ord("~")+1))+list(range(ord("¡"), ord("¬")+1))+list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8+n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))

def save_vocab_reference_format(vocab, output_path, special_tokens=None):
    bytes_to_unicode = gpt2_bytes_to_unicode()
    
    reference_vocab = {}
    
    for token in (special_tokens or ["<|endoftext|>"]):
        reference_vocab[token] = len(reference_vocab)
    
    for token_id, token_bytes in vocab.items():
        if token_id >= len(reference_vocab):
            if token_bytes.startswith(b' '):
                unicode_str = 'Ġ' + ''.join(bytes_to_unicode[b] for b in token_bytes[1:])
            else:
                unicode_str = ''.join(bytes_to_unicode[b] for b in token_bytes)
            reference_vocab[unicode_str] = token_id
    
    sorted_vocab = dict(sorted(reference_vocab.items(), key=lambda x: x[1]))
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sorted_vocab, f, ensure_ascii=False, indent=4)

def save_merges_reference_format(merges, output_path):
    bytes_to_unicode = gpt2_bytes_to_unicode()
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for first, second in merges:
            if first.startswith(b' '):
                first_str = 'Ġ' + ''.join(bytes_to_unicode[b] for b in first[1:])
            else:
                first_str = ''.join(bytes_to_unicode[b] for b in first)
                
            if second.startswith(b' '):
                second_str = 'Ġ' + ''.join(bytes_to_unicode[b] for b in second[1:])
            else:
                second_str = ''.join(bytes_to_unicode[b] for b in second)
                
            f.write(f"{first_str} {second_str}\n")

if __name__ == "__main__":
    # input_path = "/home/ubuntu/arctanx/cs336/data/owt_train.txt"
    # input_path = "/home/ubuntu/arctanx/cs336/data/TinyStoriesV2-GPT4-train.txt"
    # input_path = "/home/ubuntu/arctanx/cs336/assignment1-basics/tests/fixtures/corpus.en"
    # cProfile to get the stats
    cProfile.run("BPE_training('/home/ubuntu/arctanx/cs336/data/TinyStoriesV2-GPT4-train.txt', 10000, ['<|endoftext|>'], debug=False, visualize=True, stastic=True)", 'bpe_stats')
    p = pstats.Stats("bpe_stats")
    p.sort_stats("cumtime").print_stats(10)
    
    # vocab, merges = BPE_training(input_path, 32000, ["<|endoftext|>"], debug=False, visualize=True, stastic=True)

    # vocab, merges = BPE_training(input_path, 500, ["<|endoftext|>"], debug=False, visualize=False, stastic=False)

    # base_name = input_path.split('/')[-1].split('.')[0]
    # vocab_output_path = f"{base_name}_vocab.json"
    # merges_output_path = f"{base_name}_merges.txt"
    
    # save_vocab_reference_format(vocab, vocab_output_path)
    # save_merges_reference_format(merges, merges_output_path)
    
    # print(f"vocab saved to {vocab_output_path}")
    # print(f"merges saved to {merges_output_path}")

    # Toy Test
    # vocab = {0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'}
    # merges = [(b't', b'h'), (b' ', b'c'), (b' ', 'a'), (b'th', b'e'), (b' a', b't')]
    # print(encode("the cat ate", vocab, merges))
    # print(decode([9, 7, 1, 5, 10, 3], vocab, merges))





