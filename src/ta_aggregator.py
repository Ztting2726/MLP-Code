from typing import List, Dict, Tuple
import numpy as np


def pairwise_support(preferences: Dict[int, List[int]], items: List[int]) -> np.ndarray:
	m = len(items)
	idx = {item: i for i, item in enumerate(items)}
	# s[x,y] = 支持x优于y的人数
	s = np.zeros((m, m), dtype=int)
	for order in preferences.values():
		pos = {item: p for p, item in enumerate(order)}
		for i in range(m):
			for j in range(m):
				if i == j:
					continue
				x = items[i]
				y = items[j]
				if pos[x] < pos[y]:
					s[i, j] += 1
	return s


def ranked_pairs(items: List[int], preferences: Dict[int, List[int]]) -> List[int]:
	m = len(items)
	s = pairwise_support(preferences, items)
	pairs = []
	for i in range(m):
		for j in range(m):
			if i == j:
				continue
			margin = s[i, j] - s[j, i]
			if margin > 0:
				pairs.append((i, j, s[i, j], margin))
	# 先按支持强度，再按净胜差排序（降序）
	pairs.sort(key=lambda x: (x[2], x[3]), reverse=True)
	# 构建锁定图（有向无环）
	locked = np.zeros((m, m), dtype=bool)

	def creates_cycle(u: int, v: int) -> bool:
		# 检查若加入u->v是否导致环：看是否存在v ->* u
		visited = [False] * m
		stack = [v]
		while stack:
			node = stack.pop()
			if node == u:
				return True
			for nxt in range(m):
				if locked[node, nxt] and not visited[nxt]:
					visited[nxt] = True
					stack.append(nxt)
		return False

	for u, v, _, _ in pairs:
		if not creates_cycle(u, v):
			locked[u, v] = True
	# 由有向无环图推导总排序：按入度升序拓扑
	in_deg = locked.sum(axis=0)
	order = []
	used = set()
	for _ in range(m):
		cands = [i for i in range(m) if i not in used and in_deg[i] == 0]
		cands.sort()
		if not cands:
			# fallback（不应发生），任取未用最小索引
			left = [i for i in range(m) if i not in used]
			order.append(left[0])
			used.add(left[0])
			continue
		v = cands[0]
		order.append(v)
		used.add(v)
		for j in range(m):
			if locked[v, j]:
				in_deg[j] -= 1
	return [items[i] for i in order]


def ranked_pairs_topk(items: List[int], preferences: Dict[int, List[int]], k: int) -> List[int]:
	order = ranked_pairs(items, preferences)
	return order[:k]
