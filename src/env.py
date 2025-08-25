# -*- coding: utf-8 -*-
"""
2D Bin Packing Environment
==========================

This file contains a 2D adaptation of the Online 3D Bin Packing Environment
for 2D bin packing problems. The environment implements:

1. `Online2DBinPackingEnv` - OpenAI-Gym compatible environment for 2D bin packing
2. Utility functions for Bottom-Left-Fill (BLF) scoring and extreme point management
3. Simplified 2D-specific reward computation and feasibility checking

Key differences from 3D version:
- Items and container have only width (W) and height (H) dimensions
- No support constraints (items can float in 2D)
- Simplified extreme point generation (only right and top)
- 2D-specific rendering and visualization
"""

from __future__ import annotations

from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import defaultdict
import plotext as plt
import copy

# ‑‑‑ 2D Hyper‑parameters / configuration ------------------------------------
CONTAINER_2D_DIMS = np.array([16, 16], dtype=np.int32)  # W, H (units)
MAX_ITEMS_PER_EP_2D = 256  # Maximum items for 2D problem
MAX_EX_POINTS_2D = 8 # Extreme points candidates needed in 2D
MAX_STEPS = 256

# 2D Rotations: only 90-degree rotation possible in 2D
ROTATIONS_2D = np.array([
    [1, 0],  # no rotation multiplier for (W, H)
    [0, 1],  # 90° rotation multiplier for (H, W) - will be handled by dims[::-1]
])
N_ROTS_2D = 2  # Two rotations: 0° and 90°

# Reward weights adapted for 2D
ALPHA_G = 0.7
ALPHA_WASTE = 0.3
W_G = 0.8
W_LAST_STEP = 0.2

# Reward weights for final step
GAMMA_2D = 0.5        # Average score term
BETA_2D = 0.5         # Unused area term

# Object generation
MIN_DIM = 2
MAX_DIM = 5

# # ‑‑‑ 2D Helper functions -----------------------------------------------------
# this implementation is from bottom-left
# def create_2d_grid_score(container_dims: np.ndarray) -> np.ndarray:
#     """Compute static BLF-style grid score for 2D with L-shape distribution (higher @ bottom-left pixels)."""
#     W, H = container_dims
#     score = np.zeros((H, W), dtype=np.float32)
    
#     # Create L-shape score distribution
#     # Bottom row (H-1) and leftmost column (x=0) have highest scores (H)
#     # Then decreasing layers moving inward
#     for layer in range(min(H, W)):
#         score_value = H - layer

#         # Bottom edge of current layer
#         if H - 1 - layer >= 0:
#             score[H - 1 - layer, layer:] = score_value
#         # Left edge of current layer (excluding corners already set)
#         if layer < W:
#             score[:-layer - 1, layer] = score_value
#         print(score)
    
#     return score

# ‑‑‑ 2D Helper functions -----------------------------------------------------
def create_2d_grid_score(container_dims: np.ndarray) -> np.ndarray:
    """Compute static BLF-style grid score for 2D with L-shape distribution (higher @ top-left pixels)."""
    W, H = container_dims
    score = np.zeros((H, W), dtype=np.float32)
    
    # Create L-shape score distribution
    # top row (0) and leftmost column (x=0) have highest scores (H)
    # Then decreasing layers moving inward
    for layer in range(min(H, W)):
        score_value = H - layer

        # Bottom edge of current layer
        if H - 1 - layer >= 0:
            score[layer, layer:] = score_value
        # Left edge of current layer (excluding corners already set)
        if layer < W:
            score[layer:, layer] = score_value
    
    return score

def get_pixels_for_item_2d(origin: Tuple[int, int], dims: np.ndarray) -> np.ndarray:
    """Return a (N,2) array of pixel indices occupied by a 2D rectangle."""
    x0, y0 = origin
    w, h = dims
    x_range = np.arange(x0, x0 + w)
    y_range = np.arange(y0, y0 + h)
    yy, xx = np.meshgrid(y_range, x_range, indexing="ij")
    pixels = np.stack([xx.ravel(), yy.ravel()], axis=1)
    return pixels

import numpy as np
from typing import Tuple, Dict, Any

# ──────────────────────────────────────────────────────────────────────────────
def largest_empty_rect_2d(bin_mask: np.ndarray) -> Tuple[int, int, int]:
    """
    在 bool 矩阵中 (False=空, True=占) 找最大连续空矩形.
    返回 (h_max, w_max, area_max)
    """
    rows, cols = bin_mask.shape
    # heights[j] 表示当前行往上连续 False 的高度
    heights = np.zeros(cols, dtype=int)
    h_max = w_max = area_max = 0

    for i in range(rows):
        # 1. 更新柱状图
        heights[~bin_mask[i]] += 1      # 空格高度 +1
        heights[bin_mask[i]]  = 0       # 占用格清零

        # 2. 单行用栈求最大矩形
        stack = []
        for j in range(cols + 1):       # 末尾补一个 0 强制清栈
            cur_h = heights[j] if j < cols else 0
            while stack and cur_h < heights[stack[-1]]:
                top = stack.pop()
                h = heights[top]
                # 左边界是上一个栈顶，右边界是 j-1
                left = stack[-1] + 1 if stack else 0
                w = j - left
                area = h * w
                if area > area_max:
                    area_max, h_max, w_max = area, h, w
            stack.append(j)
    return int(h_max), int(w_max), int(area_max)

def largest_empty_rect_from_origin(bin_mask: np.ndarray):
    rows, cols = bin_mask.shape

    if rows == 0 or cols == 0 or bin_mask[0, 0]:
        return 0, 0, 0

    h_max = 0
    for i in range(rows):
        if not bin_mask[i, 0]:
            h_max += 1
        else:
            break

    w_max = 0
    for j in range(cols):
        if not bin_mask[0, j]:
            w_max += 1
        else:
            break

    max_area = 0
    final_h = final_w = 0
    current_w = w_max
    for i in range(h_max):
        row_w = 0
        for j in range(current_w):
            if not bin_mask[i, j]:
                row_w += 1
            else:
                break
        current_w = min(current_w, row_w)
        area = (i + 1) * current_w
        if area > max_area:
            max_area = area
            final_h = i + 1
            final_w = current_w

    return final_h, final_w, max_area


# ‑‑‑ 2D Environment ----------------------------------------------------------
class Online2DBinPackingEnv(gym.Env):
    """Custom Gym env for online 2D bin-packing."""

    metadata = {"render.modes": ["human"]}

    def __init__(self, 
                 container_dims=CONTAINER_2D_DIMS, 
                 seed: Optional[int] = None, 
                 eval: bool = False,
                 use_extreme_points_sorting: bool = True):
        super().__init__()
        self.container_dims = np.asarray(container_dims, dtype=np.int32)
        self.grid_score = create_2d_grid_score(self.container_dims)
        self.use_extreme_points_sorting = use_extreme_points_sorting
        self.placed_items_history = []  # Track placed items for sorting algorithm
        self.placed_extreme_point = []  # Track placed extreme points

        # Discrete action: index in [0, MAX_EX_POINTS_2D*N_ROTS_2D)
        self.action_space = spaces.Discrete(MAX_EX_POINTS_2D * N_ROTS_2D)

        # Observation: flattened occupancy grid (0/1), current item dims (2,),
        # number of remaining items
        occ_size = int(np.prod(self.container_dims))
        # obs_low = np.zeros(occ_size + 2, dtype=np.float32)
        obs_low = np.zeros(occ_size + 2 + MAX_EX_POINTS_2D * 2, dtype=np.float32)
        obs_low[occ_size : occ_size + 2] = MIN_DIM
        obs_high = np.ones_like(obs_low)
        obs_high[:occ_size] = 1.0  # occupancy 0/1
        obs_high[occ_size : occ_size + 2] = MAX_DIM  # dims
        obs_high[occ_size + 2:] = 1.0  # extreme points
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)

        self.eval = eval
        self.eval_fail_cnt = 0
        self.num_items_generated = 0

        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    # ‑‑ Gym core API ‑‑ -------------------------------------------------------
    def _sample_item_dims_2d(self) -> np.ndarray:
        """Sample 2D item dimensions (width, height)."""
        self.num_items_generated += 1
        return self.rng.integers(low=MIN_DIM, high=MAX_DIM, size=2, dtype=np.int32)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Container occupancy: (H, W) - height first for standard image convention
        W, H = self.container_dims
        self.container_occ = np.zeros((H, W), dtype=bool)

        # Container built for evaluation to compare the effect of heuristic algorithm
        self.eval_heuristic_container_occ = np.zeros((H, W), dtype=bool)
        self.eval_action_dist = defaultdict(int)
        
        self.extreme_points: List[Tuple[int, int]] = [(0, 0)]  # Start at bottom-left
        self.step_idx = 0
        self.episode_rewards: List[float] = []
        self.object_rewards: List[float] = []
        self.prev_step_score = 0.0
        self.current_item = None  # Will be generated on first observation
        self.placed_items_history = []  # Reset placed items history
        self.placed_extreme_point = []

        self.eval_fail_cnt = 0
        self.num_items_generated = 0

        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        occ_flat = self.container_occ.astype(np.float32).ravel()
        
        # Generate next item if needed
        if not hasattr(self, 'current_item') or self.current_item is None:
            self.current_item = self._sample_item_dims_2d()
        
        next_item = self.current_item.astype(np.float32)

        W, H = self.container_dims
        exps = [[-1, -1] for _ in range(MAX_EX_POINTS_2D)]
        for i, (x, y) in enumerate(self.extreme_points[:MAX_EX_POINTS_2D]):
            exps[i] = [x / W, y / H]
        exps = np.concatenate(exps)
        
        return np.concatenate([occ_flat, next_item, exps])
        # return np.concatenate([occ_flat, next_item])

    def get_action_mask(self):
        action_mask = [0 for _ in range(MAX_EX_POINTS_2D * N_ROTS_2D)]
        for i in range(min(len(self.extreme_points) * N_ROTS_2D, len(action_mask))):
            action_mask[i] = 1
        return action_mask


    def compute_2d_waste(
        self,
        container_occ: np.ndarray,       # shape (H, W) ，True=已占用
        ex_point: Tuple[int, int],       # (x0, y0) — 准备放置物体左下角
        dims: np.ndarray,                # (w, h) — 矩形宽高
    ) -> int:
        """
        返回把当前矩形放在 ex_point 后，在矩形正下方脚“踩空”的格子数。
        若超界或与已有物体重叠，返回一个极大浪费值 (np.inf) 方便后续排序。
        """
        H, W = container_occ.shape
        residual_info = self._calculate_remain_space_2d(
            self.container_dims, container_occ, dims, ex_point
        )
        total_residual_area = residual_info['total_residual_area']
        is_wasted = self._determine_waste_space_2d(residual_info, self.placed_items_history)
        if is_wasted:
            return int(total_residual_area)
        else:
            return 0
        
        # # 统计脚下空洞 (未占用)：
        # # 取矩形 x 范围，对应 y ∈ [0, y0)
        # # container_occ 里 False = 空洞
        # slice1 = container_occ[0 : y0, x0 : x0 + w]
        # slice2 = container_occ[y0: y0+h, 0 : x0]

        # waste = np.count_nonzero(slice1) + np.count_nonzero(slice2)

        # return int(waste)

    def execute_heuristic(self, occ_matrix: np.ndarray, dims: np.ndarray):
        success = False
        w, h = 0, 0
        ep = (0, 0)
        target_idx = None
        for i, ep in enumerate(self.extreme_points[2:MAX_EX_POINTS_2D] + self.extreme_points[:2]):
            find = False
            # check normal
            x0, y0 = ep
            w, h = dims
            W, H = self.container_dims
            if x0 + w <= W and y0 + h <= H:
                pixels = get_pixels_for_item_2d(ep, dims)
                occ = occ_matrix[pixels[:, 1], pixels[:, 0]]
                if not occ.any():
                    find = True
                    target_idx = i * 2

            # check rotated
            if not find:
                w, h = dims[::-1]
                if x0 + w <= W and y0 + h <= H:
                    pixels = get_pixels_for_item_2d(ep, dims[::-1])
                    occ = occ_matrix[pixels[:, 1], pixels[:, 0]]
                    if not occ.any():
                        find = True
                        target_idx = i * 2 + 1
            
            if find:
                occ_matrix[pixels[:, 1], pixels[:, 0]] = True
                success = True
                break

        return success, ep, (w, h), target_idx

    def step(self, action: int):
        # Decode action
        rot_idx = action % N_ROTS_2D
        ep_idx = action // N_ROTS_2D

        reward = 0.0
        info: Dict[str, Any] = {}
        done = False

        # Terminal check -------------------------------------------------------
        self.step_idx += 1
        if self.step_idx >= MAX_STEPS:
            done = True
        
        # Apply rotation to item dimensions
        if rot_idx == 0:
            item_dims = self.current_item.copy()
        else:  # rot_idx == 1
            item_dims = self.current_item[::-1].copy()  # swap W and H for 90° rotation

        # Invalid extreme-point index – heavy penalty - already masked
        if ep_idx >= (len(self.extreme_points) * N_ROTS_2D):
            assert(False), "action invalid"
            reward = -10.0
            self.episode_rewards.append(reward)
            return self._get_obs(), reward, done, False, info

        # check feasibility of target extreme point
        origin = self.extreme_points[ep_idx]
        
        # for recording
        info["ep"] = origin
        info["dims"] = item_dims

        feasible = self._check_feasible_2d(origin, item_dims)
        if not feasible:
            # Check for improved penalty based on alternative feasible actions
            penalty = self._compute_infeasible_penalty(rot_idx)
            reward = -penalty
            self.episode_rewards.append(reward)
            if self.eval:
                # Generate next item even if the placement failure
                self.current_item = self._sample_item_dims_2d()
                if self.placed_items_history:
                    self._update_extreme_points_2d(self.placed_extreme_point[-1], self.placed_items_history[-1])
                self.eval_fail_cnt += 1
            return self._get_obs(), reward, done, False, info

        if self.eval:
            # Heuristic for testing: not reliable rn, because we should build our own extreme points
            res, _ , _, _= self.execute_heuristic(self.eval_heuristic_container_occ, item_dims)
            info["heuristic_result"] = res
            # eval action distribution recording
            self.eval_action_dist[action] += 1            

        # Place the item -------------------------------------------------------
        pixels = get_pixels_for_item_2d(origin, item_dims)

        # Step-level reward computation ----------------------------------------
        G = self.grid_score[pixels[:, 1], pixels[:, 0]].max()
        waste = self.compute_2d_waste(self.container_occ, origin, item_dims)
    
        # Update
        self.container_occ[pixels[:, 1], pixels[:, 0]] = True
        self._update_grid_score_after_placement_2d(pixels)

        # Add placed item to history for extreme points sorting
        self.placed_items_history.append(item_dims.copy())
        self.placed_extreme_point.append(copy.deepcopy(origin))
        
        # Generate next item after successful placement
        self.current_item = self._sample_item_dims_2d()
        
        # Update and sort the extreme points - need the new item to check the order
        self._update_extreme_points_2d(origin, item_dims.copy())
        
        if ep_idx in (0, 1):  # Primary extreme points
            step_score = ALPHA_G * G - ALPHA_WASTE * waste
        else:
            step_score = W_LAST_STEP * self.prev_step_score + W_G * G
        
        # edited jul25 4.51: decrease step score
        # step_score *= 0.1

        # print("grid score:", G, "prev_step_score", self.prev_step_score, "waste", waste,
        #   "score1:", ALPHA_G * G - ALPHA_WASTE * waste, "score2:", W_LAST_STEP * self.prev_step_score + W_G * G)
        
        self.prev_step_score = step_score
        reward = step_score
        self.episode_rewards.append(reward)

        # the reward by placing an object
        self.object_rewards.append(reward)

        # Check if episode should end because no placement is possible
        # We don't check number of generated any more
        if not self._can_place_item_anywhere(self.current_item):
            done = True
            ep_reward = self._episode_terminal_reward_2d()
            reward += ep_reward
            info["episode"] = {
                "r": float(sum(self.episode_rewards)),
                "l": self.step_idx,
                "termination_reason": "done"
            }
        
        return self._get_obs(), reward, done, False, info

    # ‑‑ 2D-specific internal helpers ------------------------------------------
    def _check_feasible_2d(self, origin: Tuple[int, int], dims: np.ndarray) -> bool:
        """Check if placing item at origin with given dims is feasible in 2D."""
        x0, y0 = origin
        w, h = dims
        W, H = self.container_dims
        
        # Bounds check
        if x0 + w > W or y0 + h > H:
            return False
        
        # Overlap check
        pixels = get_pixels_for_item_2d(origin, dims)
        occ = self.container_occ[pixels[:, 1], pixels[:, 0]]
        if occ.any():
            return False
            
        return True

    def _update_extreme_points_2d(self, origin: Tuple[int, int], dims: np.ndarray):
        """Generate new extreme points for 2D bin packing."""
        x0, y0 = origin
        w, h = dims
        
        # In 2D, we generate points to the right and above the placed item
        candidates = [
            (x0 + w, y0),      # Right edge
            (x0, y0 + h),      # Top edge
        ]
        
        # to move the new extreme points to forward
        for p in candidates:
            # for stability
            # if not self._point_in_bounds_2d(p):
            #     continue
            if p in self.extreme_points:
                self.extreme_points.remove(p)
            self.extreme_points.insert(0, p)
        
        # Remove extreme points that are now inside the placed item
        self._remove_covered_extreme_points_2d(origin, dims)

        # Remove not feasible points
        self._remove_not_feasible_points()

        # Sort
        if self.use_extreme_points_sorting:
            self.extreme_points = self._sort_extreme_points_2d(
                self.extreme_points,
                self.container_dims,
                self.container_occ,
                self.current_item,
                self.placed_items_history
            )

        # to move the new extreme points to forward
        for p in candidates:
            if p in self.extreme_points:
                self.extreme_points.remove(p)
            self.extreme_points.insert(0, p)

        # Keep list length manageable
        # if len(self.extreme_points) > MAX_EX_POINTS_2D:
        #     self.extreme_points = self.extreme_points[-MAX_EX_POINTS_2D:]

    def _remove_covered_extreme_points_2d(self, origin: Tuple[int, int], dims: np.ndarray):
        """Remove extreme points that are now covered by the placed item."""
        x0, y0 = origin
        w, h = dims
        
        # Remove points that are inside the placed rectangle
        self.extreme_points = [
            (x, y) for (x, y) in self.extreme_points 
            if not (x0 <= x < x0 + w and y0 <= y < y0 + h)
        ]

    def _remove_not_feasible_points(self):

        self.extreme_points = [
            (x, y) for x, y in self.extreme_points if self._check_feasible_2d((x, y), (1,1)) 
        ]

    def _point_in_bounds_2d(self, p: Tuple[int, int]) -> bool:
        """Check if point is within container bounds."""
        x, y = p
        W, H = self.container_dims
        return 0 <= x < W and 0 <= y < H

    def _update_grid_score_after_placement_2d(self, pixels: np.ndarray):
        """Update grid score after item placement - occupied to 0, adjacent +3."""
        H, W = self.container_dims[1], self.container_dims[0]  # container_dims is (W, H)
        
        # Set occupied pixels to 0
        self.grid_score[pixels[:, 1], pixels[:, 0]] = 0.0
        
        # Find adjacent pixels and add 3 points
        for pixel in pixels:
            x, y = pixel[0], pixel[1]
            # Check all 8 directions (including diagonals)
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue  # Skip the occupied pixel itself
                    
                    adj_x, adj_y = x + dx, y + dy
                    if 0 <= adj_x < W and 0 <= adj_y < H:
                        # Only update if not occupied
                        if not self.container_occ[adj_y, adj_x]:
                            self.grid_score[adj_y, adj_x] += 3.0

    def _can_place_item_anywhere(self, item_dims: np.ndarray) -> bool:
        """Check if the item can be placed anywhere in the container with any rotation."""
        for rot_idx in range(N_ROTS_2D):
            if rot_idx == 0:
                rotated_dims = item_dims.copy()
            else:  # rot_idx == 1
                rotated_dims = item_dims[::-1].copy()  # swap W and H for 90° rotation
            for ep in self.extreme_points:
                if self._check_feasible_2d(ep, rotated_dims):
                    return True
        return False

    def _compute_infeasible_penalty(self, chosen_rot_idx: int) -> float:
        """Compute penalty for infeasible action based on available alternatives."""
        # Check if same orientation but different position is feasible
        if chosen_rot_idx == 0:
            chosen_dims = self.current_item.copy()
        else:  # chosen_rot_idx == 1
            chosen_dims = self.current_item[::-1].copy()  # swap W and H for 90° rotation
            
        same_orientation_feasible = False
        for ep in self.extreme_points:
            if self._check_feasible_2d(ep, chosen_dims):
                same_orientation_feasible = True
                break
        
        if same_orientation_feasible:
            return 10.0  # Same orientation, different position is feasible
        
        # Check if different orientation, different position is feasible
        different_orientation_feasible = False
        for rot_idx in range(N_ROTS_2D):
            if rot_idx != chosen_rot_idx:
                if rot_idx == 0:
                    rotated_dims = self.current_item.copy()
                else:  # rot_idx == 1
                    rotated_dims = self.current_item[::-1].copy()  # swap W and H for 90° rotation
                for ep in self.extreme_points:
                    if self._check_feasible_2d(ep, rotated_dims):
                        different_orientation_feasible = True
                        break
                if different_orientation_feasible:
                    break
        
        if different_orientation_feasible:
            return 5.0  # Different orientation, different position is feasible
        
        return 5.0  # Default penalty if no alternatives

    def _episode_terminal_reward_2d(self):
        """Compute terminal reward for 2D episode."""

        n_steps = len(self.episode_rewards)
        avg_step = sum(self.episode_rewards) / n_steps if n_steps else 0.0
        
        # n_objects = len(self.object_rewards)
        # avg_step = sum(self.object_rewards) / n_objects if n_objects else 0.0

        # Global utilization
        util = self.container_occ.sum()
        
        return GAMMA_2D * avg_step + BETA_2D * util


    def _sort_extreme_points_2d(self, extreme_points: List[Tuple[int, int]],
                               container_dims: np.ndarray,
                               container_occ: np.ndarray,
                               item_to_place: np.ndarray,
                               placed_items: List[np.ndarray]) -> List[Tuple[int, int]]:
        """Sort 2D extreme points by waste minimization."""
        scores = []
        details = []
        
        for ep in extreme_points:
            # check residual space after placing the item
            residual_info = self._calculate_remain_space_2d(
                container_dims, container_occ, item_to_place, ep
            )
            residual_info_rot = self._calculate_remain_space_2d(
                container_dims, container_occ, item_to_place[::-1], ep
            )
            total_residual_area = residual_info['total_residual_area']
            total_residual_area_rot = residual_info_rot['total_residual_area']
            if total_residual_area_rot > total_residual_area:
                residual_info = residual_info_rot
                total_residual_area = total_residual_area_rot
            
            # ---> 1. exact fit
            # ---> 2. made waste: sort by small waste to big waste
            # ---> 3. with available space: sort by space size?
            # check feasibility for both original and rotated
            if not self._check_feasible_2d(ep, item_to_place) and not self._check_feasible_2d(ep, item_to_place[::-1]):
                score = -500 + total_residual_area
                category = "not_feasible"
            else:
                # sort by least wasted
                if total_residual_area == 0:
                    score = 300
                    category = "no_residual"
                else:
                    is_wasted = self._determine_waste_space_2d(residual_info, placed_items)
                    if residual_info['x_residual'] == 0 or residual_info['y_residual'] == 0:
                        if is_wasted:
                            score = 200 - total_residual_area
                            category = "no_residual_on_axis but wasted"
                        else:
                            score = 200 + (total_residual_area - 100)
                            category = "no residual on one axis"
                    else:
                        if is_wasted:
                            score = 100 - total_residual_area
                            category = "wasted"
                        else:
                            score = total_residual_area - 100
                            category = "available"
                    # if residual_info['x_residual'] == 0 or residual_info['y_residual'] == 0:
                    #     score = 90
                    #     category = "no_residual_on_axis"

                    # is_wasted = self._determine_waste_space_2d(residual_info, placed_items)
                    # if is_wasted:
                    #     score = 90 - total_residual_area
                    #     category = "wasted"
                    # else:
                    #     # score = 0 # edited temporarily
                    #     score = total_residual_area - 100
                    #     category = "available"
            
            scores.append(score)
            details.append({
                'point': ep, 'score': score, 'category': category,
                'residual_info': residual_info
            })
        
        sorted_details = sorted(details, key=lambda x: x['score'], reverse=True)
        return [detail['point'] for detail in sorted_details]

    def _calculate_remain_space_2d(self, container_dims: np.ndarray,
                                  container_occ: np.ndarray,
                                  item_dims: np.ndarray,
                                  placement_point: Tuple[int, int]) -> Dict[str, Any]:
        """Calculate remaining space after placing a 2D item."""
        W, H = container_dims
        x0, y0 = placement_point
        w, h = item_dims
        
        # Check bounds
        if x0 + w > W or y0 + h > H:
            return {
                'x_residual': 0, 'y_residual': 0, 'total_residual_area': 0,
                'final_x_space': (0,0), 'final_y_space': (0,0)
            }
        
        # here we calculate the remain after placing the item
        # 右条剩余：同一行高 h，但要减去被占用部分
        right_mask = container_occ[y0:y0+h, x0+w:W]
        # right_residual_area = right_mask.size - right_mask.sum()
        # find the maximum continuous right space
        # right_h, right_w, available_right_space = largest_empty_rect_2d(right_mask)
        right_h, right_w, right_residual_area = largest_empty_rect_from_origin(right_mask)

        # 下条剩余：宽 w，高 H-(y0+h)
        bottom_mask = container_occ[y0+h:H, x0:x0+w]
        # bottom_residual_area = bottom_mask.size - bottom_mask.sum()
        # find the maximum continuous bottom space
        # bottom_h, bottom_w, available_bottom_space = largest_empty_rect_2d(bottom_mask)
        bottom_h, bottom_w, bottom_residual_area = largest_empty_rect_from_origin(bottom_mask)

        return {
            'x_residual': right_residual_area,
            'y_residual': bottom_residual_area,
            'total_residual_area': right_residual_area + bottom_residual_area,
            'final_x_space': (right_w, right_h),
            'final_y_space': (bottom_w, bottom_h)
        }

    def _can_fit_item_in_space_2d(self, space_dims: Tuple[int, int], item_dims: np.ndarray) -> bool:
        """Check if a 2D item can fit in space (with rotation)."""
        space_w, space_h = space_dims
        item_w, item_h = item_dims
        
        fits_normal = (item_w <= space_w and item_h <= space_h)
        fits_rotated = (item_h <= space_w and item_w <= space_h)
        
        return fits_normal or fits_rotated

    def _determine_waste_space_2d(self, residual_spaces: Dict[str, Any],
                                 placed_items: List[np.ndarray]) -> bool:
        """Determine if 2D residual spaces are wasted."""
        if not placed_items:
            return False
        
        final_x_space = residual_spaces['final_x_space']
        final_y_space = residual_spaces['final_y_space']
        
        for item_dims in placed_items:
            if self._can_fit_item_in_space_2d(final_x_space, item_dims):
                return False
            if self._can_fit_item_in_space_2d(final_y_space, item_dims):
                return False
        
        return True

    # ‑‑ 2D rendering ----------------------------------------------------------
    def render(self, mode="human"):
        """Render the 2D container state."""
        if mode != "human":
            raise NotImplementedError
        
        print("=" * 30)
        print("2D Container State:")
        print("=" * 30)
        
        # Print from top to bottom (y=0 at top)
        H, W = self.container_occ.shape
        for y in range(H):
            row = ""
            for x in range(W):
                if self.container_occ[y, x]:
                    row += "█ "  # Filled block
                else:
                    row += "· "  # Empty space
            print(f"{y:2d}| {row}")
        
        # Print column indices
        print("   " + "".join([f"{x:2d}" for x in range(W)]))
        print("=" * 30)
        
        # Print Action status
        if self.eval:
            print("Action Distribution")
            print(self.eval_action_dist)

        # Print statistics
        utilization = self.container_occ.sum() / self.container_occ.size
        print(f"Utilization: {utilization:.1%}")
        print(f"Extreme points: {len(self.extreme_points)}")
        if self.extreme_points:
            print(f"Points: {self.extreme_points}")
        print("=" * 30)

    def get_2d_utilization_metrics(self) -> Dict[str, float]:
        """Get 2D-specific utilization metrics."""
        total_pixels = self.container_occ.size
        occupied_pixels = self.container_occ.sum()
        
        # Basic utilization
        utilization = occupied_pixels / total_pixels
        
        # Bottom row utilization
        bottom_utilization = self.container_occ[-1].sum() / self.container_occ.shape[1]
        
        # Height utilization (how high items are stacked)
        height_usage = 0
        for y in range(self.container_occ.shape[0]):
            if self.container_occ[y].any():
                height_usage = y + 1
        height_utilization = height_usage / self.container_occ.shape[0]
        
        # Compactness (occupied pixels vs bounding box)
        if occupied_pixels > 0:
            occupied_coords = np.where(self.container_occ)
            bbox_area = (
                (occupied_coords[0].max() - occupied_coords[0].min() + 1) *
                (occupied_coords[1].max() - occupied_coords[1].min() + 1)
            )
            compactness = occupied_pixels / bbox_area
        else:
            compactness = 0.0
        
        return {
            'total_utilization': float(utilization),
            'bottom_utilization': float(bottom_utilization),
            'height_utilization': float(height_utilization),
            'compactness': float(compactness),
            'occupied_pixels': int(occupied_pixels),
            'total_pixels': int(total_pixels)
        }


# ‑‑‑ Environment factory -----------------------------------------------------
def make_env(seed: Optional[int] = None, eval: bool = False):
    """Create a 2D bin packing environment."""
    return Online2DBinPackingEnv(seed=seed, eval=eval)


# ‑‑‑ Constants for export ----------------------------------------------------
__all__ = [
    'Online2DBinPackingEnv',
    'make_env',
    'CONTAINER_2D_DIMS',
    'MAX_ITEMS_PER_EP_2D',
    'MAX_EX_POINTS_2D',
    'N_ROTS_2D',
    'MAX_STEPS'
]