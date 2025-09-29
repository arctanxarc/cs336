import os
from typing import BinaryIO
import regex as re

def find_chunk_boundaries(
    file: BinaryIO, 
    desired_num_chunks: int, 
    split_special_token: bytes
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), (
        "Must represent special token as a bytestring"
    )

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def convert_to_bigram_counts(word_counts: dict[str, int]) -> dict[tuple[bytes, bytes], int]:

    bigram_counts = {}
    
    # 遍历每个单词及其频率
    for word, count in word_counts.items():
        # 将单词转换为字节序列
        word_bytes = word.encode('utf-8')
        
        # 遍历单词中的每个二字母对
        for i in range(len(word_bytes) - 1):
            # 创建二字母对作为元组
            bigram = (word_bytes[i:i+1], word_bytes[i+1:i+2])
            
            # 更新频率统计
            if bigram in bigram_counts:
                bigram_counts[bigram] += count
            else:
                bigram_counts[bigram] = count
    
    return bigram_counts

if __name__ == "__main__":
    num_processes = 10
    # ## Usage
    with open("/home/ubuntu/arctanx/cs336/data/debug_data.txt", "rb") as f:
        boundaries = find_chunk_boundaries(
            f, num_processes, "<|endoftext|>".encode("utf-8"))
        
        print(boundaries)
        # The following is a serial implementation, but you can parallelize this 
        # by sending each start/end pair to a set of processes.
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            # Run pre-tokenization on your chunk and store the counts for each pre-token
            clean_chunks = [part for part in chunk.split("<|endoftext|>\n") if part]
            print(clean_chunks)
            input()
    # 测试
    # word_counts = {"low": 5, "lower": 2, "widest": 3, "newest": 6}
    # bigram_counts = convert_to_bigram_counts(word_counts)

    # # 打印结果（为了可读性转换回字符串表示）
    # readable_counts = {(b1.decode('utf-8'), b2.decode('utf-8')): count 
    #                 for (b1, b2), count in bigram_counts.items()}
    # print(readable_counts)