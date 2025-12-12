from typing import List


def buffer_merge(sentences: List[str], buffer_size: int) -> List[str]:
    """
    Merge sentences into buffered groups to preserve local context.

    This implements the BufferMerge(S, b) step from Algorithm 1 in the SemRAG paper.

    Args:
        sentences: List of raw sentences from the document.
        buffer_size: Number of neighbouring sentences on each side to merge.

    Returns:
        List of merged sentence windows.
    """
    if buffer_size <= 0:
        return sentences

    merged: List[str] = []
    n = len(sentences)

    for i in range(n):
        start = max(0, i - buffer_size)
        end = min(n, i + buffer_size + 1)
        window = sentences[start:end]
        merged.append(" ".join(window))

    return merged
