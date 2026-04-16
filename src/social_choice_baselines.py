from typing import List, Dict, Tuple
import itertools
import numpy as np


def borda_aggregate(items: List[int], preferences: Dict[int, List[int]]) -> List[int]:
	m = len(items)
	scores = {i: 0 for i in items}
	for order in preferences.values():
		for pos, item in enumerate(order):
			scores[item] += (m - 1 - pos)
	return [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def copeland_aggregate(items: List[int], preferences: Dict[int, List[int]]) -> List[int]:
	m = len(items)
	idx = {item: i for i, item in enumerate(items)}
	# pairwise counts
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
	# wins-losses
	scores = {items[i]: 0 for i in range(m)}
	for i in range(m):
		for j in range(i + 1, m):
			if s[i, j] > s[j, i]:
				scores[items[i]] += 1
			elif s[j, i] > s[i, j]:
				scores[items[j]] += 1
			else:
				# tie: 0.5 each variant; here give 0
				pass
	return [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def kendall_tau_distance(order: List[int], ref: List[int]) -> int:
	pos = {item: p for p, item in enumerate(order)}
	inv = 0
	for i in range(len(ref)):
		for j in range(i + 1, len(ref)):
			inv += 1 if pos[ref[i]] > pos[ref[j]] else 0
	return inv


def kemeny_young_exact(items: List[int], preferences: Dict[int, List[int]]) -> List[int]:
	# 仅适用于m <= 10~12，小规模精确遍历
	m = len(items)
	best_order = None
	best_score = None
	ref_orders = list(itertools.permutations(items))
	# 预计算 pairwise 支持矩阵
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
	# Kemeny 分数等价于对所有成对一致判断的加总
	for perm in ref_orders:
		pos = {item: p for p, item in enumerate(perm)}
		score = 0
		for i in range(m):
			for j in range(i + 1, m):
				x = items[i]
				y = items[j]
				ix = pos[x]
				jy = pos[y]
				if ix < jy:
					score += s[i, j]
				else:
					score += s[j, i]
		if best_score is None or score > best_score:
			best_score = score
			best_order = list(perm)
	return best_order
