import os
import io
import zipfile
import json
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from .utils import ensure_dir


MOVIELENS_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_movielens_1m(cache_dir: str) -> str:
	ensure_dir(cache_dir)
	zip_path = os.path.join(cache_dir, "ml-1m.zip")
	root_dir = os.path.join(cache_dir, "ml-1m")
	if os.path.exists(root_dir):
		return root_dir
	if not os.path.exists(zip_path):
		resp = requests.get(MOVIELENS_1M_URL, stream=True, timeout=60)
		resp.raise_for_status()
		total = int(resp.headers.get('content-length', 0))
		with open(zip_path, 'wb') as f, tqdm(total=total, unit='B', unit_scale=True, desc='Downloading ml-1m') as pbar:
			for chunk in resp.iter_content(1024 * 256):
				if chunk:
					f.write(chunk)
					pbar.update(len(chunk))
	with zipfile.ZipFile(zip_path, 'r') as zf:
		zf.extractall(cache_dir)
	return root_dir


def load_movielens_1m(cache_dir: str) -> pd.DataFrame:
	root = download_movielens_1m(cache_dir)
	ratings_path = os.path.join(root, 'ratings.dat')
	# Format: UserID::MovieID::Rating::Timestamp
	df = pd.read_csv(
		ratings_path,
		sep='::',
		header=None,
		engine='python',
		names=['user_id', 'item_id', 'rating', 'timestamp']
	)
	return df


def build_implicit_signals(ratings: pd.DataFrame) -> pd.DataFrame:
	"""构造隐性信号代理（观看次数/时间接近度为权重）。
	注：仅用于演示，可根据需要替换为更复杂日志。
	"""
	df = ratings.copy()
	# 以最近行为增加权重（时间戳归一化后指数衰减）
	ts = df['timestamp'].astype(float)
	if ts.max() == ts.min():
		w_time = np.ones_like(ts.values, dtype=float)
	else:
		norm = (ts - ts.min()) / (ts.max() - ts.min())
		w_time = np.exp(2.0 * norm)  # 趋新
	df['implicit_score'] = 1.0 * w_time
	return df[['user_id', 'item_id', 'implicit_score']]


# -------------------- Mallows 模型合成器 --------------------

def sample_mallows_rankings(m: int, n: int, phi: float, rng: np.random.RandomState) -> np.ndarray:
	"""使用Mallows(central=identity, Kendall distance)采样n个m候选的全序排列。
	返回形状 [n, m] 的矩阵，每行是候选的顺序（0..m-1）。
	简化实现：基于Kendall逆序数的分解采样。
	"""
	central = np.arange(m)
	# 逆序数向量的分布：P(v_j = k) ∝ exp(-phi * k)
	rankings = []
	for _ in range(n):
		inv = []
		for j in range(m):
			# v_j ∈ {0..j}
			weights = np.exp(-phi * np.arange(j + 1))
			weights = weights / weights.sum()
			k = rng.choice(j + 1, p=weights)
			inv.append(k)
		# 将逆序数向量转为排列
		perm = []
		for j in reversed(range(m)):
			perm.insert(inv[j], central[j])
		rankings.append(perm)
	return np.array(rankings, dtype=int)


def synthesize_observations_from_true_prefs(rankings: np.ndarray,
										rng: np.random.RandomState,
										noise_explicit: float = 0.05,
										noise_implicit: float = 0.10) -> Tuple[pd.DataFrame, pd.DataFrame]:
	"""由真实偏好排列生成显式评分与隐性行为代理。
	- 显式评分：按排名转换为分数并加噪声（裁剪到[1,5]）
	- 隐性信号：按排名映射为强度并加入高斯噪声
	返回: ratings_df(user_id,item_id,rating), implicit_df(user_id,item_id,implicit_score)
	"""
	n, m = rankings.shape
	user_ids = np.arange(1, n + 1)
	item_ids = np.arange(1, m + 1)
	# 构建 rank 矩阵：rank[i, item] = position (0 best)
	rank = np.zeros((n, m), dtype=int)
	for i in range(n):
		for pos, item in enumerate(rankings[i]):
			rank[i, item] = pos
	# 显式评分：高名次对应高分
	base_scores = 5 - (rank * 4 / max(1, m - 1))
	ratings = base_scores + rng.normal(0, noise_explicit, size=base_scores.shape)
	ratings = np.clip(np.round(ratings), 1, 5)
	records_exp = []
	records_imp = []
	for i in range(n):
		for item in range(m):
			records_exp.append((int(user_ids[i]), int(item_ids[item]), int(ratings[i, item]), int(1_600_000_000 + i * m + item)))
			# 隐性：越靠前，强度越高
			implicit = (m - rank[i, item]) / m
			implicit += rng.normal(0, noise_implicit)
			records_imp.append((int(user_ids[i]), int(item_ids[item]), float(max(0.0, implicit))))
	ratings_df = pd.DataFrame(records_exp, columns=["user_id", "item_id", "rating", "timestamp"])
	implicit_df = pd.DataFrame(records_imp, columns=["user_id", "item_id", "implicit_score"])
	return ratings_df, implicit_df


def load_synthetic_mallows(n_users: int, m_items: int, phi: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
	rng = np.random.RandomState(seed)
	true_rankings = sample_mallows_rankings(m_items, n_users, phi, rng)
	ratings_df, implicit_df = synthesize_observations_from_true_prefs(true_rankings, rng)
	return ratings_df, implicit_df, true_rankings
