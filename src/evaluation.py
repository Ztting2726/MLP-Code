from typing import Dict, List, Tuple
import numpy as np


def ndcg_at_k(pred_order: List[int], true_order: List[int], k: int = 10) -> float:
	if len(pred_order) == 0:
		return 0.0
	k = min(k, len(pred_order))
	# 相关性：根据true_order的逆序分数
	true_pos = {item: p for p, item in enumerate(true_order)}
	def rel(item):
		# 越靠前越大
		return len(true_order) - 1 - true_pos[item]
	DCG = 0.0
	for i in range(k):
		DCG += (2 ** rel(pred_order[i]) - 1) / np.log2(i + 2)
	IDCG = 0.0
	for i in range(k):
		IDCG += (2 ** rel(true_order[i]) - 1) / np.log2(i + 2)
	return float(DCG / IDCG) if IDCG > 0 else 1.0


def kendall_distance(order: List[int], true_order: List[int]) -> int:
	pos = {item: p for p, item in enumerate(order)}
	inv = 0
	for i in range(len(true_order)):
		for j in range(i + 1, len(true_order)):
			inv += 1 if pos[true_order[i]] > pos[true_order[j]] else 0
	return inv


def condorcet_efficiency(winner: int, preferences: Dict[int, List[int]], items: List[int]) -> float:
	# 若winner为孔多塞胜者返回1，否则0
	m = len(items)
	pos_all = []
	for order in preferences.values():
		pos_all.append({it: p for p, it in enumerate(order)})
	def beats(x, y):
		cnt = 0
		for pos in pos_all:
			if pos[x] < pos[y]:
				cnt += 1
		return cnt
	for other in items:
		if other == winner:
			continue
		if beats(other, winner) > beats(winner, other):
			return 0.0
	return 1.0


def group_average_satisfaction(selected: List[int], true_orders: Dict[int, List[int]]) -> float:
	# 归一化满意度：平均 1 - rank/ (m-1)
	vals = []
	for u, order in true_orders.items():
		pos = {it: p for p, it in enumerate(order)}
		m = len(order)
		s = 0.0
		for it in selected:
			s += 1.0 - pos[it] / max(1, m - 1)
		vals.append(s / max(1, len(selected)))
	return float(np.mean(vals)) if vals else 0.0
