from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
from collections import defaultdict
import os

try:
	import torch
	import torch.nn as nn
	import torch.optim as optim
	TORCH_AVAILABLE = True
except ImportError:
	TORCH_AVAILABLE = False


def borda_scores_from_ranking(order: List[int]) -> Dict[int, int]:
	m = len(order)
	scores = {}
	for pos, item in enumerate(order):
		scores[item] = (m - 1 - pos)
	return scores


def ranking_from_scores(scores: Dict[int, float]) -> List[int]:
	return [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def build_explicit_ranking_for_user(df_ratings: pd.DataFrame) -> List[int]:
	# 高评分靠前，若并列按item_id升序
	grouped = df_ratings.groupby('item_id')['rating'].mean()
	order = grouped.sort_values(ascending=False).index.tolist()
	return order


def build_implicit_scores_for_user(df_implicit: pd.DataFrame) -> Dict[int, float]:
	# 聚合隐性强度
	grouped = df_implicit.groupby('item_id')['implicit_score'].mean()
	return grouped.to_dict()


def ranking_from_implicit_scores(scores: Dict[int, float]) -> List[int]:
	return [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


# ==================== MLP权重学习模型 ====================

class WeightLearningMLP(nn.Module):
	"""多层感知机，用于学习动态权重分配。
	
	输入特征：数据质量分数、时间新鲜度、个性化可信度等
	输出：权重调整因子αi ∈ [0, 1]
	"""
	def __init__(self, input_dim: int = 6, hidden_dims: List[int] = [32, 16], dropout: float = 0.1):
		"""初始化MLP模型。
		
		Args:
			input_dim: 输入特征维度（Qie, Qih, Fie, Fih, Trustie, Trustih）
			hidden_dims: 隐藏层维度列表
			dropout: Dropout比率
		"""
		super(WeightLearningMLP, self).__init__()
		
		if not TORCH_AVAILABLE:
			raise ImportError("PyTorch is required for MLP weight learning. Install with: pip install torch")
		
		layers = []
		prev_dim = input_dim
		
		for hidden_dim in hidden_dims:
			layers.append(nn.Linear(prev_dim, hidden_dim))
			layers.append(nn.ReLU())
			layers.append(nn.Dropout(dropout))
			prev_dim = hidden_dim
		
		# 输出层：输出一个标量αi
		layers.append(nn.Linear(prev_dim, 1))
		layers.append(nn.Sigmoid())  # 确保输出在[0,1]
		
		self.network = nn.Sequential(*layers)
	
	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""前向传播。
		
		Args:
			x: 输入特征张量 [batch_size, input_dim]
		
		Returns:
			权重调整因子 [batch_size, 1]
		"""
		return self.network(x)


def extract_weight_features(exp_df_u: pd.DataFrame, 
						   imp_df_u: pd.DataFrame,
						   user_id: int,
						   candidate_items: List[int],
						   all_ratings: pd.DataFrame = None,
						   lambda_decay: float = 0.1) -> np.ndarray:
	"""提取用于MLP输入的特征向量。
	
	Args:
		exp_df_u: 用户显式数据
		imp_df_u: 用户隐性数据
		user_id: 用户ID
		candidate_items: 候选项目列表
		all_ratings: 所有用户的评分数据
		lambda_decay: 时间衰减系数
	
	Returns:
		特征向量 [Qie, Qih, Fie, Fih, Trustie, Trustih]
	"""
	# 1. 数据质量分数
	quality_exp = compute_data_quality_score(exp_df_u, 'explicit', candidate_items)
	quality_imp = compute_data_quality_score(imp_df_u, 'implicit', candidate_items)
	
	# 2. 时间新鲜度
	freshness_exp = compute_temporal_freshness(exp_df_u, lambda_decay) if 'timestamp' in exp_df_u.columns else 0.5
	freshness_imp = 0.5  # 默认值
	
	# 3. 个性化可信度
	if user_id is not None and all_ratings is not None:
		trust_exp, trust_imp = compute_personalized_trust(user_id, exp_df_u, imp_df_u, all_ratings)
	else:
		trust_exp, trust_imp = 0.5, 0.5
	
	return np.array([quality_exp, quality_imp, freshness_exp, freshness_imp, trust_exp, trust_imp])


def train_weight_mlp(ratings: pd.DataFrame,
					implicit_df: pd.DataFrame,
					true_orders: Dict[int, List[int]],
					candidate_items: List[int],
					model_save_path: Optional[str] = None,
					hidden_dims: List[int] = [32, 16],
					learning_rate: float = 0.001,
					batch_size: int = 32,
					epochs: int = 50,
					lambda_decay: float = 0.1,
					device: str = 'cpu') -> WeightLearningMLP:
	"""训练MLP模型学习最优权重分配。
	
	使用合成数据集的真实偏好序作为标签，通过优化NDCG来学习最优权重。
	
	Args:
		ratings: 显式评分数据
		implicit_df: 隐性行为数据
		true_orders: 真实偏好序字典 {user_id: preference_order}
		candidate_items: 候选项目列表
		model_save_path: 模型保存路径
		hidden_dims: MLP隐藏层维度
		learning_rate: 学习率
		batch_size: 批次大小
		epochs: 训练轮数
		lambda_decay: 时间衰减系数
		device: 计算设备 ('cpu' 或 'cuda')
	
	Returns:
		训练好的MLP模型
	"""
	if not TORCH_AVAILABLE:
		raise ImportError("PyTorch is required for MLP training. Install with: pip install torch")
	
	device = torch.device(device)
	
	# 准备训练数据
	users = sorted(set(ratings['user_id']).union(set(implicit_df['user_id'])))
	X = []
	y_optimal_weights = []
	
	print(f"[MLP Training] Preparing training data for {len(users)} users...")
	
	# 为每个用户生成训练样本
	for u in users:
		exp_u = ratings[ratings['user_id'] == u].copy()
		imp_u = implicit_df[implicit_df['user_id'] == u].copy()
		exp_u = exp_u[exp_u['item_id'].isin(candidate_items)]
		imp_u = imp_u[imp_u['item_id'].isin(candidate_items)]
		
		if len(exp_u) == 0 and len(imp_u) == 0:
			continue
		
		# 提取特征
		features = extract_weight_features(exp_u, imp_u, u, candidate_items, ratings, lambda_decay)
		X.append(features)
		
		# 通过网格搜索找到最优权重（作为标签）
		best_ndcg = -1
		best_we = 0.5
		
		# 构建显式和隐性偏好序
		exp_order = build_explicit_ranking_for_user(exp_u) if len(exp_u) > 0 else []
		imp_scores = build_implicit_scores_for_user(imp_u) if len(imp_u) > 0 else {}
		imp_order = ranking_from_implicit_scores(imp_scores) if len(imp_scores) > 0 else []
		
		# 补全到候选集
		def complete(order: List[int]) -> List[int]:
			remain = [i for i in candidate_items if i not in order]
			return order + remain
		exp_order = complete(exp_order)
		imp_order = complete(imp_order)
		
		# 网格搜索最优权重
		if u in true_orders:
			true_order = true_orders[u]
			# 导入评估函数（避免循环导入）
			try:
				from .evaluation import ndcg_at_k
			except ImportError:
				# 如果无法导入，使用简单的Kendall距离
				def ndcg_at_k(pred, true, k):
					# 简化版本：计算前k个的重叠度
					pred_topk = set(pred[:k])
					true_topk = set(true[:k])
					return len(pred_topk & true_topk) / k if k > 0 else 0.0
			
			for we in np.linspace(0.0, 1.0, 21):  # 0.0到1.0，步长0.05
				wh = 1.0 - we
				fused_order = fuse_rankings_borda(exp_order, imp_order, we, wh, candidate_items)
				
				# 计算NDCG@10
				ndcg = ndcg_at_k(fused_order, true_order, k=10)
				
				if ndcg > best_ndcg:
					best_ndcg = ndcg
					best_we = we
		
		y_optimal_weights.append(best_we)
	
	X = np.array(X)
	y = np.array(y_optimal_weights)
	
	print(f"[MLP Training] Training samples: {len(X)}, Feature dim: {X.shape[1]}")
	
	# 转换为PyTorch张量
	X_tensor = torch.FloatTensor(X).to(device)
	y_tensor = torch.FloatTensor(y).unsqueeze(1).to(device)  # [N, 1]
	
	# 创建模型
	model = WeightLearningMLP(input_dim=X.shape[1], hidden_dims=hidden_dims).to(device)
	criterion = nn.MSELoss()
	optimizer = optim.Adam(model.parameters(), lr=learning_rate)
	
	# 训练
	model.train()
	for epoch in range(epochs):
		# 随机打乱
		indices = torch.randperm(len(X_tensor))
		X_shuffled = X_tensor[indices]
		y_shuffled = y_tensor[indices]
		
		total_loss = 0
		for i in range(0, len(X_shuffled), batch_size):
			batch_X = X_shuffled[i:i+batch_size]
			batch_y = y_shuffled[i:i+batch_size]
			
			optimizer.zero_grad()
			output = model(batch_X)
			loss = criterion(output, batch_y)
			loss.backward()
			optimizer.step()
			
			total_loss += loss.item()
		
		if (epoch + 1) % 10 == 0:
			avg_loss = total_loss / (len(X_shuffled) // batch_size + 1)
			print(f"[MLP Training] Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
	
	# 保存模型
	if model_save_path:
		os.makedirs(os.path.dirname(model_save_path) if os.path.dirname(model_save_path) else '.', exist_ok=True)
		torch.save(model.state_dict(), model_save_path)
		print(f"[MLP Training] Model saved to {model_save_path}")
	
	return model


def load_weight_mlp(model_path: str, 
					hidden_dims: List[int] = [32, 16],
					device: str = 'cpu') -> WeightLearningMLP:
	"""加载已训练的MLP模型。
	
	Args:
		model_path: 模型文件路径
		hidden_dims: MLP隐藏层维度（必须与训练时一致）
		device: 计算设备
	
	Returns:
		加载的MLP模型
	"""
	if not TORCH_AVAILABLE:
		raise ImportError("PyTorch is required for MLP. Install with: pip install torch")
	
	device = torch.device(device)
	
	# 创建模型（输入维度固定为6）
	model = WeightLearningMLP(input_dim=6, hidden_dims=hidden_dims).to(device)
	
	# 加载权重
	if os.path.exists(model_path):
		model.load_state_dict(torch.load(model_path, map_location=device))
		model.eval()
		print(f"[MLP] Model loaded from {model_path}")
	else:
		raise FileNotFoundError(f"Model file not found: {model_path}")
	
	return model


def compute_data_quality_score(df: pd.DataFrame, data_type: str, candidate_items: List[int] = None) -> float:
	"""计算数据质量分数（完整性和一致性）。
	
	Args:
		df: 用户数据DataFrame
		data_type: 'explicit' 或 'implicit'
		candidate_items: 候选项目列表，用于计算完整性
	
	Returns:
		数据质量分数 [0, 1]
	"""
	if len(df) == 0:
		return 0.0
	
	# 1. 完整性：数据覆盖度
	completeness = 1.0
	if candidate_items is not None and len(candidate_items) > 0:
		covered_items = set(df['item_id'].unique())
		completeness = len(covered_items) / len(candidate_items)
		completeness = min(1.0, completeness)  # 限制在[0,1]
	
	# 2. 一致性：显式数据用评分方差，隐性数据用分数方差
	consistency = 1.0
	if data_type == 'explicit' and 'rating' in df.columns:
		# 显式数据：评分方差越小，一致性越高
		rating_var = df['rating'].var()
		if pd.notna(rating_var):
			# 评分范围[1,5]，方差最大约为4，归一化
			max_var = 4.0
			consistency = max(0.0, 1.0 - rating_var / max_var)
		else:
			consistency = 1.0
	elif data_type == 'implicit' and 'implicit_score' in df.columns:
		# 隐性数据：分数方差越小，一致性越高
		score_var = df['implicit_score'].var()
		if pd.notna(score_var):
			# 假设分数范围[0,1]，归一化
			max_var = 0.25  # 经验值
			consistency = max(0.0, 1.0 - score_var / max_var)
		else:
			consistency = 1.0
	
	# 综合质量 = 完整性和一致性的加权平均
	quality = 0.6 * completeness + 0.4 * consistency
	return quality


def compute_temporal_freshness(df: pd.DataFrame, lambda_decay: float = 0.1) -> float:
	"""计算时间新鲜度因子。
	
	Args:
		df: 包含timestamp列的DataFrame
		lambda_decay: 时间衰减系数，默认0.1
	
	Returns:
		时间新鲜度因子 [0, 1]，值越大表示数据越新
	"""
	if len(df) == 0 or 'timestamp' not in df.columns:
		return 0.5  # 默认中等新鲜度
	
	# 获取当前时间（使用数据中的最大时间戳作为参考）
	current_time = df['timestamp'].max()
	if current_time == df['timestamp'].min():
		return 1.0  # 所有数据时间相同，视为最新
	
	# 计算平均时间年龄（相对于最新时间）
	time_deltas = current_time - df['timestamp']
	avg_delta = time_deltas.mean()
	max_delta = time_deltas.max()
	
	if max_delta == 0:
		return 1.0
	
	# 归一化平均时间差
	normalized_delta = avg_delta / max_delta
	
	# 时间新鲜度：使用指数衰减，ω ∝ exp(-λΔt)
	freshness = np.exp(-lambda_decay * normalized_delta)
	return float(freshness)


def compute_personalized_trust(user_id: int, 
							   exp_df_u: pd.DataFrame, 
							   imp_df_u: pd.DataFrame,
							   all_ratings: pd.DataFrame = None) -> Tuple[float, float]:
	"""计算个性化可信度权重。
	
	基于用户历史行为模式，判断该用户显式反馈和隐性行为的可信度。
	
	Args:
		user_id: 用户ID
		exp_df_u: 用户显式数据
		imp_df_u: 用户隐性数据
		all_ratings: 所有用户的评分数据（用于计算用户活跃度）
	
	Returns:
		(显式可信度, 隐性可信度) 元组，值在[0, 1]
	"""
	# 默认可信度
	exp_trust = 0.5
	imp_trust = 0.5
	
	# 1. 基于用户活跃度的可信度调整
	if all_ratings is not None:
		user_ratings = all_ratings[all_ratings['user_id'] == user_id]
		user_activity = len(user_ratings)
		
		# 活跃用户通常显式反馈更可靠
		if user_activity > 0:
			# 归一化活跃度（假设活跃度阈值100）
			activity_norm = min(1.0, user_activity / 100.0)
			exp_trust = 0.3 + 0.4 * activity_norm
	
	# 2. 基于数据丰富度的可信度调整
	exp_richness = len(exp_df_u) / max(1, len(set(exp_df_u['item_id'].unique()))) if len(exp_df_u) > 0 else 0
	imp_richness = len(imp_df_u) / max(1, len(set(imp_df_u['item_id'].unique()))) if len(imp_df_u) > 0 else 0
	
	# 丰富度越高，可信度越高
	exp_trust = min(1.0, exp_trust + 0.2 * min(1.0, exp_richness / 5.0))
	imp_trust = min(1.0, imp_trust + 0.2 * min(1.0, imp_richness / 5.0))
	
	return exp_trust, imp_trust


def dynamic_weights(exp_df_u: pd.DataFrame, 
					imp_df_u: pd.DataFrame,
					user_id: int = None,
					candidate_items: List[int] = None,
					all_ratings: pd.DataFrame = None,
					lambda_decay: float = 0.1,
					alpha_quality: float = 0.4,
					alpha_temporal: float = 0.3,
					alpha_trust: float = 0.3,
					use_mlp: bool = False,
					mlp_model: Optional[WeightLearningMLP] = None,
					device: str = 'cpu') -> Tuple[float, float]:
	"""动态权重分配函数，综合考虑数据质量、时间新鲜度和个性化可信度。
	
	根据论文第4.2节的要求，实现多因素动态权重分配策略。
	支持两种模式：
	1. 基于规则的加权组合（默认）
	2. 基于MLP的学习权重（use_mlp=True）
	
	Args:
		exp_df_u: 用户显式反馈数据（应包含item_id, rating, timestamp列）
		imp_df_u: 用户隐性行为数据（应包含item_id, implicit_score列）
		user_id: 用户ID，用于个性化可信度计算
		candidate_items: 候选项目列表，用于计算数据完整性
		all_ratings: 所有用户的评分数据，用于计算用户活跃度
		lambda_decay: 时间衰减系数，默认0.1
		alpha_quality: 数据质量权重系数，默认0.4（仅用于基于规则模式）
		alpha_temporal: 时间新鲜度权重系数，默认0.3（仅用于基于规则模式）
		alpha_trust: 个性化可信度权重系数，默认0.3（仅用于基于规则模式）
		use_mlp: 是否使用MLP模型学习权重，默认False
		mlp_model: MLP模型实例（use_mlp=True时必需）
		device: 计算设备（'cpu'或'cuda'，仅用于MLP模式）
	
	Returns:
		(显式权重we, 隐性权重wh) 元组，满足 we + wh = 1
	"""
	# 边界情况处理
	ne = len(exp_df_u)
	nh = len(imp_df_u)
	
	if ne == 0 and nh == 0:
		return 0.5, 0.5
	if ne == 0:
		return 0.0, 1.0
	if nh == 0:
		return 1.0, 0.0
	
	# 提取特征（两种模式都需要）
	quality_exp = compute_data_quality_score(exp_df_u, 'explicit', candidate_items)
	quality_imp = compute_data_quality_score(imp_df_u, 'implicit', candidate_items)
	freshness_exp = compute_temporal_freshness(exp_df_u, lambda_decay) if 'timestamp' in exp_df_u.columns else 0.5
	freshness_imp = 0.5
	
	if user_id is not None and all_ratings is not None:
		trust_exp, trust_imp = compute_personalized_trust(user_id, exp_df_u, imp_df_u, all_ratings)
	else:
		trust_exp, trust_imp = 0.5, 0.5
	
	# MLP模式：使用学习到的权重
	if use_mlp:
		if not TORCH_AVAILABLE:
			raise ImportError("PyTorch is required for MLP mode. Install with: pip install torch")
		if mlp_model is None:
			raise ValueError("mlp_model must be provided when use_mlp=True")
		
		# 提取特征向量
		features = extract_weight_features(exp_df_u, imp_df_u, user_id, candidate_items, all_ratings, lambda_decay)
		features_tensor = torch.FloatTensor(features).unsqueeze(0).to(device)  # [1, 6]
		
		# MLP预测权重调整因子αi
		mlp_model.eval()
		with torch.no_grad():
			alpha_i = mlp_model(features_tensor).item()  # αi ∈ [0, 1]
		
		# 根据论文公式计算权重
		# ωie = (αi * Qie * Fie) / (αi * Qie * Fie + (1-αi) * Qih * Fih)
		numerator_exp = alpha_i * quality_exp * freshness_exp
		numerator_imp = (1 - alpha_i) * quality_imp * freshness_imp
		denominator = numerator_exp + numerator_imp
		
		if denominator > 0:
			we = numerator_exp / denominator
			wh = numerator_imp / denominator
		else:
			we, wh = 0.5, 0.5
		
		return we, wh
	
	# 基于规则模式：加权组合
	else:
		# 显式权重 = α_quality * quality + α_temporal * freshness + α_trust * trust
		we = (alpha_quality * quality_exp + 
			  alpha_temporal * freshness_exp + 
			  alpha_trust * trust_exp)
		
		# 隐性权重 = α_quality * quality + α_temporal * freshness + α_trust * trust
		wh = (alpha_quality * quality_imp + 
			  alpha_temporal * freshness_imp + 
			  alpha_trust * trust_imp)
		
		# 归一化确保 we + wh = 1
		sumw = we + wh
		if sumw > 0:
			we /= sumw
			wh /= sumw
		else:
			we, wh = 0.5, 0.5
		
		return we, wh


def fuse_rankings_borda(exp_order: List[int], imp_order: List[int], we: float, wh: float, items: List[int]) -> List[int]:
	m = len(items)
	# 映射为Borda分数
	exp_scores = borda_scores_from_ranking(exp_order) if len(exp_order) == m else {i: 0 for i in items}
	imp_scores = borda_scores_from_ranking(imp_order) if len(imp_order) == m else {i: 0 for i in items}
	# 融合
	fused = {}
	for i in items:
		fused[i] = we * exp_scores.get(i, 0) + wh * imp_scores.get(i, 0)
	return ranking_from_scores(fused)


def build_individual_preferences(
		ratings: pd.DataFrame,
		implicit_df: pd.DataFrame,
		candidate_items: List[int],
		lambda_decay: float = 0.1,
		alpha_quality: float = 0.4,
		alpha_temporal: float = 0.3,
		alpha_trust: float = 0.3,
		use_mlp: bool = False,
		mlp_model: Optional[WeightLearningMLP] = None,
		device: str = 'cpu') -> Dict[int, List[int]]:
	"""为每个用户构建统一的全序偏好（严格偏序）。
	
	Args:
		ratings: 显式评分数据（应包含user_id, item_id, rating, timestamp列）
		implicit_df: 隐性行为数据（应包含user_id, item_id, implicit_score列）
		candidate_items: 需要在所有用户上统一的候选集合
		lambda_decay: 时间衰减系数
		alpha_quality: 数据质量权重系数（仅用于基于规则模式）
		alpha_temporal: 时间新鲜度权重系数（仅用于基于规则模式）
		alpha_trust: 个性化可信度权重系数（仅用于基于规则模式）
		use_mlp: 是否使用MLP模型学习权重，默认False
		mlp_model: MLP模型实例（use_mlp=True时必需）
		device: 计算设备（'cpu'或'cuda'，仅用于MLP模式）
	
	Returns:
		用户偏好字典 {user_id: preference_order}
	"""
	prefs = {}
	users = sorted(set(ratings['user_id']).union(set(implicit_df['user_id'])))
	
	for u in users:
		# 获取用户数据，保留timestamp列用于时间新鲜度计算
		exp_u = ratings[ratings['user_id'] == u].copy()
		imp_u = implicit_df[implicit_df['user_id'] == u].copy()
		
		# 约束到候选集
		exp_u = exp_u[exp_u['item_id'].isin(candidate_items)]
		imp_u = imp_u[imp_u['item_id'].isin(candidate_items)]
		
		# 动态权重分配（传递完整参数）
		we, wh = dynamic_weights(
			exp_u, 
			imp_u,
			user_id=u,
			candidate_items=candidate_items,
			all_ratings=ratings,
			lambda_decay=lambda_decay,
			alpha_quality=alpha_quality,
			alpha_temporal=alpha_temporal,
			alpha_trust=alpha_trust,
			use_mlp=use_mlp,
			mlp_model=mlp_model,
			device=device
		)
		
		# 显式/隐性排序
		exp_order = build_explicit_ranking_for_user(exp_u) if len(exp_u) > 0 else []
		imp_scores = build_implicit_scores_for_user(imp_u) if len(imp_u) > 0 else {}
		imp_order = ranking_from_implicit_scores(imp_scores) if len(imp_scores) > 0 else []
		
		# 若有缺失，补全到相同候选集（尾部）
		def complete(order: List[int]) -> List[int]:
			remain = [i for i in candidate_items if i not in order]
			return order + remain
		
		exp_order = complete(exp_order)
		imp_order = complete(imp_order)
		
		# 融合
		fused_order = fuse_rankings_borda(exp_order, imp_order, we, wh, candidate_items)
		prefs[u] = fused_order
	
	return prefs
