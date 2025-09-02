from collections import deque

def fifo(pages, capacity):
    page_set = set()
    page_queue = deque()
    hits = 0

    for page in pages:
        if page in page_set:
            hits += 1
            continue
        if len(page_set) >= capacity:
            removed = page_queue.popleft()
            page_set.remove(removed)
        page_queue.append(page)
        page_set.add(page)
    return hits, len(pages) - hits

def lru(pages, capacity):
    page_set = set()
    page_order = {}
    hits = 0

    for i, page in enumerate(pages):
        if page in page_set:
            hits += 1
        else:
            if len(page_set) >= capacity:
                lru_page = min(page_order, key=page_order.get)
                page_set.remove(lru_page)
                del page_order[lru_page]
            page_set.add(page)
        page_order[page] = i
    return hits, len(pages) - hits
