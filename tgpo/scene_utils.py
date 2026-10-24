import jax
import jax.numpy as jnp
from flax import struct
import matplotlib.pyplot as plt
import numpy as np
from tgpo.scene_params import SimpleParams

from etils import epath
import mujoco
from typing import Sequence, NamedTuple, Optional, Tuple, Union, List, Dict, Any
import xml.etree.ElementTree as ET

import io
import brax
from PIL import Image, ImageDraw
import tgpo.jax_stl_core_v1 as jstl
from matplotlib.patches import Circle, Rectangle, Polygon
import matplotlib.ticker as mticker
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import griddata, interp1d
import tgpo.utils as utils 


############### GENERAL ###################
def _reach2d(x: jnp.ndarray, obj_name: str, env_params: SimpleParams):
    """
    Signed distance for 2D objects:
      type 0 = circle (obj_info[5] = radius)
      type 1 = rectangle (obj_info[5]=half_width, obj_info[6]=half_height)
    Positive inside, negative outside.
    """
    x2 = x[:2]
    
    obj_info = env_params.object_dict[obj_name]
    obj_type = obj_info[1]
    obj_center = jnp.array([obj_info[2], obj_info[3]], dtype=jnp.float32)
    
    # --- Circle (2D) ---
    is_circle = obj_type == 0
    circle_radius = obj_info[5]
    circle_dist = circle_radius**2 - jnp.sum((x2 - obj_center)**2)
    
    # --- Rectangle (2D) ---
    is_rect = obj_type == 1
    half_w = obj_info[5]
    half_h = obj_info[6]
    dx_signed = jnp.abs(x2[0] - obj_center[0]) - half_w
    dy_signed = jnp.abs(x2[1] - obj_center[1]) - half_h
    
    inside_rect = (dx_signed <= 0) & (dy_signed <= 0)
    inside_dist = (jnp.maximum(dx_signed, dy_signed))**2
    
    dx = jnp.maximum(dx_signed, 0.0)
    dy = jnp.maximum(dy_signed, 0.0)
    outside_dist = -(dx**2 + dy**2)
    
    rect_dist = jnp.where(inside_rect, inside_dist, outside_dist)
    
    result = (
        jnp.where(is_circle, circle_dist, 0.0) +
        jnp.where(is_rect,  rect_dist,   0.0)
    )
    return result

def _avoid2d(x: jnp.ndarray, obj_name: str, env_params: SimpleParams):
    return -1 * _reach2d(x, obj_name, env_params)

def _reach3d(x: jnp.ndarray, obj_name: str, env_params: SimpleParams):    
    x_3d = x[:3]
    
    obj_info = env_params.object_dict[obj_name]
    obj_type = obj_info[1]
    obj_center = jnp.array([obj_info[2], obj_info[3], obj_info[4]])
    
    # Circle (2D) - type 0
    is_cylinder = obj_type == 0
    cylinder_radius = obj_info[5]
    half_height = obj_info[7]
    shifted_x = x_3d[0] - obj_center[0]
    shifted_y = x_3d[1] - obj_center[1]
    shifted_z = x_3d[2] - obj_center[2]

    # Calculate distance to cylinder's central axis in xy-plane
    dist_xy_sq = jnp.sqrt(shifted_x**2 + shifted_y**2 + 1e-3)

    # Signed distance to the curved wall
    d_wall_signed = dist_xy_sq - cylinder_radius
    
    # Signed distance to the top and bottom caps
    d_height_signed = jnp.abs(shifted_z) - jnp.abs(half_height)
    
    inside_cylinder_dist_sq = -jnp.maximum(d_wall_signed, d_height_signed)
    outside_cylinder_dist_sq = -jnp.maximum(d_wall_signed,0) - jnp.maximum(d_height_signed,0)
    inside_cylinder = (d_wall_signed <= 0) & (d_height_signed<=0)
    cylinder_dist_sq = jnp.where(
        inside_cylinder,
        inside_cylinder_dist_sq, 
        outside_cylinder_dist_sq
    )       
    
    # Rectangle (2D) - type 1
    is_rect = obj_type == 1
    rect_half_width = obj_info[5]
    rect_half_height = obj_info[6]
    
    # Compute signed distances for each axis (negative inside, positive outside)
    dx_signed = jnp.abs(x_3d[0] - obj_center[0]) - rect_half_width
    dy_signed = jnp.abs(x_3d[1] - obj_center[1]) - rect_half_height
    
    # For points inside the rectangle
    inside_rect = (dx_signed <= 0) & (dy_signed <= 0)
    inside_dist = (jnp.maximum(dx_signed, dy_signed))**2  # Most positive value determines inside distance
    
    # For points outside the rectangle (negative value)
    dx = jnp.maximum(0.0, dx_signed)
    dy = jnp.maximum(0.0, dy_signed)
    outside_dist = -(dx**2 + dy**2)
    
    # Combine into a single signed distance
    rect_dist = jnp.where(inside_rect, inside_dist, outside_dist)
    
    # Sphere (3D) - type 2
    is_sphere = obj_type == 2
    sphere_radius = obj_info[5]
    sphere_dist = sphere_radius**2 - jnp.sum((x_3d - obj_center)**2)   # Positive inside, negative outside
    
    # Box (3D) - type 3
    is_box = obj_type == 3
    box_half_width = obj_info[5]
    box_half_height = obj_info[6]
    box_half_depth = obj_info[7]
    
    # Compute signed distances for each axis (negative inside, positive outside)
    dx_signed = jnp.abs(x_3d[0] - obj_center[0]) - box_half_width
    dy_signed = jnp.abs(x_3d[1] - obj_center[1]) - box_half_height
    dz_signed = jnp.abs(x_3d[2] - obj_center[2]) - box_half_depth
    
    # For points inside the box
    inside_box = (dx_signed <= 0) & (dy_signed <= 0) & (dz_signed <= 0)
    inside_dist = -jnp.maximum(jnp.maximum(dx_signed, dy_signed), dz_signed)  # Most positive value
    
    # For points outside the box (negative)
    dx = jnp.maximum(0.0, dx_signed)
    dy = jnp.maximum(0.0, dy_signed)
    dz = jnp.maximum(0.0, dz_signed)
    outside_dist = -jnp.sqrt(dx**2 + dy**2 + dz**2+1e-3)
    
    # Combine into a single signed distance
    box_dist = jnp.where(inside_box, inside_dist, outside_dist)
    
    # Combine results based on object type
    result_dist = (
        jnp.where(is_cylinder, cylinder_dist_sq, 0.0) +
        jnp.where(is_rect, rect_dist, 0.0) +
        jnp.where(is_sphere, sphere_dist, 0.0) +
        jnp.where(is_box, box_dist, 0.0)
    )
    
    return result_dist

def _avoid3d(x: jnp.ndarray, obj_name: str, env_params: SimpleParams):
    return -1 * _reach3d(x, obj_name, env_params)


def _reach2d_idx(x: jnp.ndarray, obj_name: int, env_params: SimpleParams):
    """
    Signed distance for 2D objects:
      type 0 = circle (obj_info[5] = radius)
      type 1 = rectangle (obj_info[5]=half_width, obj_info[6]=half_height)
    Positive inside, negative outside.
    """
    # only need first two coords
    x2 = x[:2]
    
    obj_info = env_params.object_list[obj_name]
    obj_type = obj_info[1]
    obj_center = jnp.array([obj_info[2], obj_info[3]], dtype=jnp.float32)
    
    # --- Circle (2D) ---
    is_circle = obj_type == 0
    circle_radius = obj_info[5]
    d_circle = jnp.sqrt(jnp.sum((x2 - obj_center)**2))
    circle_dist = circle_radius - d_circle  # positive inside
    
    # --- Rectangle (2D) ---
    is_rect = obj_type == 1
    half_w = obj_info[5]
    half_h = obj_info[6]
    dx_signed = jnp.abs(x2[0] - obj_center[0]) - half_w
    dy_signed = jnp.abs(x2[1] - obj_center[1]) - half_h
    
    inside_rect = (dx_signed <= 0) & (dy_signed <= 0)
    inside_dist = -jnp.maximum(dx_signed, dy_signed)
    
    dx = jnp.maximum(dx_signed, 0.0)
    dy = jnp.maximum(dy_signed, 0.0)
    outside_dist = -jnp.sqrt(dx**2 + dy**2)
    
    rect_dist = jnp.where(inside_rect, inside_dist, outside_dist)
    
    # combine
    result = (
        jnp.where(is_circle, circle_dist, 0.0) +
        jnp.where(is_rect,  rect_dist,   0.0)
    )
    return result

def _avoid2d_idx(x: jnp.ndarray, obj_name: int, env_params: SimpleParams):
    return -1 * _reach2d_idx(x, obj_name, env_params)

def _reach3d_idx(x: jnp.ndarray, obj_name: int, env_params: SimpleParams):    
    # x_3d = jnp.pad(x, (0, 3 - x.shape[0]), constant_values=0.0)
    x_3d = x[:3]
    
    obj_info = env_params.object_list[obj_name]
    obj_type = obj_info[1]
    obj_center = jnp.array([obj_info[2], obj_info[3], obj_info[4]])
    
    # # Circle (2D) - type 0    
    is_cylinder = obj_type == 0
    cylinder_radius = obj_info[5]
    half_height = obj_info[7]
    
    # Shift point to cylinder's center
    shifted_x = x_3d[0] - obj_center[0]
    shifted_y = x_3d[1] - obj_center[1]
    shifted_z = x_3d[2] - obj_center[2]

    # Calculate distance to cylinder's central axis in xy-plane
    dist_xy = jnp.sqrt(shifted_x**2 + shifted_y**2)

    # Signed distance to the curved wall
    d_wall_signed = dist_xy - cylinder_radius
    
    # Signed distance to the top and bottom caps
    d_height_signed = jnp.abs(shifted_z) - half_height
    
    inside_cylinder_dist = -jnp.maximum(d_wall_signed, d_height_signed)
    
    dr = jnp.maximum(d_wall_signed, 0.0)
    dh = jnp.maximum(d_height_signed, 0.0)
    
    outside_cylinder_dist = -jnp.sqrt(dr**2 + dh**2)
    
    # The squared version to match your existing code's convention
    inside_cylinder = (d_wall_signed <= 0) & (d_height_signed<=0)
    cylinder_dist = jnp.where(
        inside_cylinder, # inside trigger
        inside_cylinder_dist,
        outside_cylinder_dist
    )   
    
    # Rectangle (2D) - type 1
    is_rect = obj_type == 1
    rect_half_width = obj_info[5]
    rect_half_height = obj_info[6]
    
    # Compute signed distances for each axis (negative inside, positive outside)
    dx_signed = jnp.abs(x_3d[0] - obj_center[0]) - rect_half_width
    dy_signed = jnp.abs(x_3d[1] - obj_center[1]) - rect_half_height
    
    # For points inside the rectangle
    inside_rect = (dx_signed <= 0) & (dy_signed <= 0)
    inside_dist = -jnp.maximum(dx_signed, dy_signed)  # Most positive value determines inside distance
    
    # For points outside the rectangle (negative value)
    dx = jnp.maximum(0.0, dx_signed)
    dy = jnp.maximum(0.0, dy_signed)
    outside_dist = -jnp.sqrt(dx**2 + dy**2)
    
    # Combine into a single signed distance
    rect_dist = jnp.where(inside_rect, inside_dist, outside_dist)
    
    # Sphere (3D) - type 2
    is_sphere = obj_type == 2
    sphere_radius = obj_info[5]
    sphere_dist_to_center = jnp.sqrt(jnp.sum((x_3d - obj_center)**2))
    sphere_dist = sphere_radius - sphere_dist_to_center   # Positive inside, negative outside
    
    # Box (3D) - type 3
    is_box = obj_type == 3
    box_half_width = obj_info[5]
    box_half_height = obj_info[6]
    box_half_depth = obj_info[7]
    
    # Compute signed distances for each axis (negative inside, positive outside)
    dx_signed = jnp.abs(x_3d[0] - obj_center[0]) - box_half_width
    dy_signed = jnp.abs(x_3d[1] - obj_center[1]) - box_half_height
    dz_signed = jnp.abs(x_3d[2] - obj_center[2]) - box_half_depth
    
    # For points inside the box
    inside_box = (dx_signed <= 0) & (dy_signed <= 0) & (dz_signed <= 0)
    inside_dist = -jnp.maximum(jnp.maximum(dx_signed, dy_signed), dz_signed)  # Most positive value
    
    # For points outside the box (negative)
    dx = jnp.maximum(0.0, dx_signed)
    dy = jnp.maximum(0.0, dy_signed)
    dz = jnp.maximum(0.0, dz_signed)
    outside_dist = -jnp.sqrt(dx**2 + dy**2 + dz**2)
    
    # Combine into a single signed distance
    box_dist = jnp.where(inside_box, inside_dist, outside_dist)
    
    # Combine results based on object type
    result_dist = (
        jnp.where(is_cylinder, cylinder_dist, 0.0) +
        jnp.where(is_rect, rect_dist, 0.0) +
        jnp.where(is_sphere, sphere_dist, 0.0) +
        jnp.where(is_box, box_dist, 0.0)
    )
    
    return result_dist


def _avoid3d_idx(x: jnp.ndarray, obj_name: int, env_params: SimpleParams):
    return -1 * _reach3d_idx(x, obj_name, env_params)


def make_reach_avoid_aps(env_params, is_3d=False, proc_x_fn=None):
    assert len(env_params.object_dict)>0
    def reach_ap(obj_name, comment=None):
        comment = "Reach(%s)"%obj_name if comment is None else comment
        if is_3d:
            if proc_x_fn is not None:
                return jstl.JaxAP(lambda x: _reach3d(proc_x_fn(x)[0:3], obj_name, env_params), comment=comment)
            else:
                return jstl.JaxAP(lambda x: _reach3d(x[0:3], obj_name, env_params), comment=comment)
        else:
            if proc_x_fn is not None:
                return jstl.JaxAP(lambda x: _reach2d(proc_x_fn(x)[0:2], obj_name, env_params), comment=comment)
            else:
                return jstl.JaxAP(lambda x: _reach2d(x[0:2], obj_name, env_params), comment=comment)
    
    def avoid_ap(obj_name, comment=None, weights=1.0):
        comment = "Avoid(%s)"%obj_name if comment is None else comment
        if is_3d:
            if proc_x_fn is not None:
                return jstl.JaxAP(lambda x: weights*_avoid3d(proc_x_fn(x)[0:3], obj_name, env_params), comment=comment)
            else:
                return jstl.JaxAP(lambda x: weights*_avoid3d(x[0:3], obj_name, env_params), comment=comment)
        else:
            if proc_x_fn is not None:
                return jstl.JaxAP(lambda x: weights*_avoid2d(proc_x_fn(x)[0:2], obj_name, env_params), comment=comment)
            else:
                return jstl.JaxAP(lambda x: weights*_avoid2d(x[0:2], obj_name, env_params), comment=comment)
    
    return reach_ap, avoid_ap

def make_reach_avoid_apis(env_params, is_3d=False, proc_x_fn=None, use_str=False):
    assert len(env_params.object_dict)>0
    if use_str:
        rev_s_i_dict = {_s: _i for _i, _s in enumerate(env_params.object_dict)}
    
    def reach_api(x, obj_name):
        if use_str:
            obj_name = rev_s_i_dict[obj_name]
        if is_3d:
            if proc_x_fn is not None:
                return _reach3d_idx(proc_x_fn(x)[0:3], obj_name, env_params)
            else:
                return _reach3d_idx(x[0:3], obj_name, env_params)
        else:
            if proc_x_fn is not None:
                return _reach2d_idx(proc_x_fn(x)[0:2], obj_name, env_params)
            else:
                return _reach2d_idx(x[0:2], obj_name, env_params)
    
    def avoid_api(x, obj_name):
        if use_str:
            obj_name = rev_s_i_dict[obj_name]
        if is_3d:
            if proc_x_fn is not None:
                return _avoid3d_idx(proc_x_fn(x)[0:3], obj_name, env_params)
            else:
                return _avoid3d_idx(x[0:3], obj_name, env_params)
        else:
            if proc_x_fn is not None:
                return _avoid2d_idx(proc_x_fn(x)[0:2], obj_name, env_params)
            else:
                return _avoid2d_idx(x[0:2], obj_name, env_params)
    
    return reach_api, avoid_api


def convert_object_list(object_dict):
    new_list = []
    for ki, key in enumerate(object_dict):
        obj = object_dict[key]
        new_list.append(obj)
    return jnp.stack(new_list, axis=0)


def visualize_simple(trajs:jnp.ndarray, first_done:jnp.ndarray, env_params: SimpleParams, img_path:str, sparse_points=None, 
              n_rows=2, n_cols=2, cache_plot=None, show=False, waypoints=None, fontsize=None):
    # trajs in shape (T, N, k)
    # first_done (N)
    N_TRAJS = 4
    REGION_LW = 1.5
    REGION_ALPHA = 0.6
    FONTSIZE = 16 if fontsize is None else fontsize
    TRAJ_LW = 1.5
    TRAJ_ALPHA = 0.8
    if show:
        plt.figure(figsize=(6, 6))
    else:
        plt.figure(figsize=(10, 10))
    color_list = ["blue", "green", "grey", "orange", "royalblue", "purple", "brown", "salmon", "pink", "lightblue"]    
    traj_color_list = ["red", "orange", "green", "blue"] * 16
    REGION_ALPHA *= 0.3
    MARKER_SIZE = 2
    buffer = 0.5
    for sub_i in range(n_rows):
        for sub_j in range(n_cols):
            plt.subplot(n_rows, n_cols, sub_i*n_cols+sub_j+1)
            ax = plt.gca()
            color_idx = 0
            for key in env_params.object_dict:
                obj_array = env_params.object_dict[key]
                if obj_array[1]==0:  # circle case
                    ax.add_patch(Circle(obj_array[2:4], obj_array[5], color=color_list[color_idx], alpha=REGION_ALPHA, linewidth=REGION_LW))
                else:  # rectangle case
                    lower_x = obj_array[2] - obj_array[5]
                    lower_y = obj_array[3] - obj_array[6]
                    ax.add_patch(Rectangle([lower_x, lower_y], obj_array[5]*2, obj_array[6]*2, color=color_list[color_idx], alpha=REGION_ALPHA, linewidth=REGION_LW))
                plt.text(obj_array[2], obj_array[3], s=key, fontsize=FONTSIZE)
                color_idx = (color_idx + 1) % len(color_list)

            if trajs is not None:
                ni = sub_i*n_cols+sub_j
                if first_done is None:
                    t_max = trajs.shape[0]
                else:
                    t_max = first_done[ni]
                plt.scatter(trajs[0][ni,0], trajs[0][ni,1],color="orange", s=48, zorder=9999)
                if sparse_points is not None:
                    plt.scatter(sparse_points[:,ni,0], sparse_points[:,ni,1], marker='o', s=MARKER_SIZE*12, color="purple", alpha=TRAJ_ALPHA*0.5)
                for seg_i in range(t_max-1):
                    plt.plot(trajs[seg_i:seg_i+2,ni,0], trajs[seg_i:seg_i+2,ni,1], marker='o', markersize=MARKER_SIZE, color=traj_color_list[ni], linewidth=TRAJ_LW, alpha=TRAJ_ALPHA * max(0.1, 1.0-0.9*seg_i/int(t_max-1)))
                    if waypoints is not None:
                        plt.scatter(waypoints[seg_i:seg_i+1,ni,0], waypoints[seg_i:seg_i+1,ni,1], marker='o', s=MARKER_SIZE*12, color="cyan", alpha=TRAJ_ALPHA * max(0.1, 1.0-0.9*seg_i/int(t_max-1)))
                        plt.plot([trajs[seg_i,ni,0], waypoints[seg_i,ni,0]], [trajs[seg_i,ni,1], waypoints[seg_i,ni,1]], color="grey", linewidth=TRAJ_LW * 0.8, alpha=TRAJ_ALPHA * max(0.1, 1.0-0.9*seg_i/int(t_max-1)))
            if cache_plot is not None:
                tvars_trajs = cache_plot["tvars"]
                if tvars_trajs is not None:
                    ax = plt.gca()
                    if cache_plot["grid"]==True:
                        ax.set_title("t(%s)"%(", ".join(["%d"%xxx for xxx in tvars_trajs[0,ni]])))
                    else:
                        ax.set_title("t(%s)"%(", ".join(["%.1f"%xxx for xxx in tvars_trajs[0,ni]])))
            plt.axis("scaled")
            plt.xlim(env_params.min_x[0]-buffer, env_params.max_x[0]+buffer)
            plt.ylim(env_params.min_x[1]-buffer, env_params.max_x[1]+buffer)
    plt.tight_layout()
    if show:
        plt.show()
    else:
        plt.savefig(img_path, bbox_inches='tight', pad_inches=0.1)
        plt.close()


############### 2D plot #################    
def plot_curve(vals, xlabel, ylabel, img_path):
    plt.plot(vals)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    utils.plt_save_close(img_path)
    
def plot_historams(dictionary, img_path):
    titles, values = zip(*dictionary.items())
    n_subs = len(values)
    plt.figure(figsize=(12, 4))
    for i in range(n_subs):
        plt.subplot(1, n_subs, i+1)
        plt.hist(values[i], bins=20)
        plt.gca().set_title(titles[i])
    utils.plt_save_close(img_path)

def plot_sorted_bar_plots(indices, dictionary, levels, img_path):
    titles, values = zip(*dictionary.items())
    n_subs = len(values)
    xs = list(range(len(indices)))
    plt.figure(figsize=(10, 10))
    for i in range(n_subs):
        plt.subplot(n_subs, 1, i+1)
        plt.bar(xs, values[i][indices])
        plt.gca().set_title(titles[i])
        if i in levels:
            plt.axhline(y=levels[i], linestyle="--", color="gray", alpha=0.5)
    utils.plt_save_close(img_path)


def contour_plot(tvar, t_range0, t_range1, score, zero_level=True, img_name=None, top_tvars=None, points_off=False, cmap="viridis"):
    # Create a grid
    FONTSIZE=14
    N = 100
    grid_x, grid_y = np.meshgrid(
        np.linspace(t_range0[0], t_range0[1], N),
        np.linspace(t_range1[0], t_range1[1], N)
    )
    grid_z = griddata(points=tvar, values=score, xi=(grid_x, grid_y), method='linear')

    # Plot with contourf
    plt.figure(figsize=(6, 5))
    contour = plt.contourf(grid_x, grid_y, grid_z, levels=50, cmap=cmap)
    
    if zero_level:
        zero_contour = plt.contour(
            grid_x, grid_y, grid_z,
            levels=[0],          # specify score = 0
            colors='red',        # line color
            linewidths=2
        )
        plt.clabel(zero_contour, fmt="score=0", colors='red')  # optional label
    
    plt.colorbar(contour)
    unique_points, counts = np.unique(tvar[:,:2], axis=0, return_counts=True)
    if points_off==False:
        plt.scatter(unique_points[:, 0], unique_points[:, 1], s=counts*5, c='k', alpha=0.6)
    if top_tvars is not None:
        plt.scatter(top_tvars[:, 0], top_tvars[:, 1], s=1*5, c='red', alpha=0.95)
        
    plt.xlabel("Time variable 1", fontsize=FONTSIZE)
    plt.ylabel("Time variable 2", fontsize=FONTSIZE)
    plt.tight_layout()
    utils.plt_save_close(img_name)


def contour1d_plot(tvar, t_range0, score, zero_level=True, img_name=None):
    # Create a grid
    N = 100
    grid_x = np.linspace(t_range0[0], t_range0[1], N)
    inter_f = interp1d(tvar[:,0], score, kind="linear",fill_value="extrapolate")
    grid_z = inter_f(grid_x)

    # Plot with contourf
    plt.figure(figsize=(6, 5))
    contour = plt.plot(grid_x, grid_z)
    if zero_level:
        plt.axhline(y=0, linestyle="--", color='red')  # optional label

    plt.scatter(tvar[:,0], score, c='k', s=5, alpha=0.5)
    plt.xlabel("tvar[0]")
    plt.ylabel("Score")
    plt.title("Score contour1d plot")
    plt.tight_layout()
    utils.plt_save_close(img_name)


def plot_contour_plots(n_tvar, t_range0, t_range1, tvar, score=None, return_val=None, reward=None, value=None, viz_dir=None, prefix="eval_", top_tvars=None, test=False):
    tvar = np.array(tvar)
    if score is not None:
        score = np.array(score)
    if value is not None:
        value = np.array(value)
    if return_val is not None:
        return_val = np.array(return_val)
    
    if n_tvar==1:
        if score is not None:
            contour1d_plot(tvar, t_range0, score, zero_level=True, img_name="%s/%scontour0_stl_score.png"%(viz_dir,prefix))
        if return_val is not None:
            contour1d_plot(tvar, t_range0, return_val, zero_level=False, img_name="%s/%scontour1_retval.png"%(viz_dir,prefix))
        if reward is not None:
            contour1d_plot(tvar, t_range0, reward[:,-1], zero_level=False, img_name="%s/%scontour2_reward.png"%(viz_dir,prefix))
        if value is not None:
            contour1d_plot(tvar, t_range0, value, zero_level=False, img_name="%s/%scontour3_critic.png"%(viz_dir,prefix))
    else:
        if score is not None:
            contour_plot(tvar, t_range0, t_range1, score, zero_level=True, img_name="%s/%scontour0_stl_score.png"%(viz_dir,prefix), top_tvars=top_tvars)
            if test:
                contour_plot(tvar, t_range0, t_range1, score, zero_level=False, img_name="%s/%scontour0_stl_score_test.png"%(viz_dir,prefix), top_tvars=top_tvars, points_off=True)
        if return_val is not None:
            contour_plot(tvar, t_range0, t_range1, return_val, zero_level=False, img_name="%s/%scontour1_retval.png"%(viz_dir,prefix), top_tvars=top_tvars)
        if reward is not None:
            contour_plot(tvar, t_range0, t_range1, reward[:,-1], zero_level=False, img_name="%s/%scontour2_reward.png"%(viz_dir,prefix), top_tvars=top_tvars)
        if value is not None:
            contour_plot(tvar, t_range0, t_range1, value, zero_level=False, img_name="%s/%scontour3_critic.png"%(viz_dir,prefix), top_tvars=top_tvars)
            if test:
                contour_plot(tvar, t_range0, t_range1, value, zero_level=False, img_name="%s/%scontour3_critic_test.png"%(viz_dir,prefix), top_tvars=top_tvars, points_off=True)
                contour_plot(tvar, t_range0, t_range1, value, zero_level=False, img_name="%s/%scontour3_critic_test.pdf"%(viz_dir,prefix), top_tvars=top_tvars, points_off=True)    


def create_timelapse(
    frames_np: list,
    threshold: int = 30,
    start_alpha: int = 255,
    end_alpha: int = 70,
    start=15,
    end=180,
    freq=10,
) -> Image.Image:
    """
    Creates a time-lapse by isolating foreground objects from a list of NumPy array frames.

    Args:
        frames_np (list): A list of NumPy arrays (H, W, C) representing the frames.
        threshold (int): The sensitivity for detecting change (0-255). Lower is more sensitive.
        start_alpha (int): The alpha value for the foreground in the first frame.
        end_alpha (int): The alpha value for the foreground in the last frame.

    Returns:
        Image.Image: The final composite time-lapse image.
    """
    if not isinstance(frames_np, (list, np.ndarray)) or len(frames_np) == 0:
        raise ValueError("Input must be a non-empty list or array of NumPy frames.")

    print(f"Processing {len(frames_np)} frames...")

    # --- 1. Generate the Clean Background ---
    # Stack all frames into a single NumPy array (num_frames, H, W, C)
    stacked_frames = np.stack(frames_np, axis=0)
    
    # Calculate the median along the 'time' axis to get a clean background
    median_frame = np.median(stacked_frames, axis=0).astype(np.uint8)
    background = Image.fromarray(median_frame)
    
    # Prepare the final canvas, starting with the clean background
    canvas = background.convert("RGBA")
    
    # Convert background to grayscale NumPy array for efficient differencing
    # Using the luminosity method: Y = 0.299*R + 0.587*G + 0.114*B
    np_background_gray = np.dot(median_frame[...,:3], [0.299, 0.587, 0.114])

    # --- 2. Isolate and Composite Foreground from Each Frame ---
    num_frames = len(frames_np)
    for i, frame_np in enumerate(frames_np):
        if i!=0 and i<start:
            continue
        if i % freq != 0:
            continue
        if i>end:
            continue
        # Convert current frame to grayscale for differencing
        np_frame_gray = np.dot(frame_np[...,:3], [0.299, 0.587, 0.114])
        
        # Calculate the absolute difference from the background
        diff = np.abs(np_frame_gray - np_background_gray)
        
        # Create a binary mask where the difference is above the threshold
        mask_array = (diff > threshold).astype(np.uint8) * 255

        # Calculate the desired alpha for the current frame's trail
        ratio = i / (num_frames - 1) if num_frames > 1 else 0
        current_alpha = int(start_alpha - ratio * (start_alpha - end_alpha))
        if i==0:
            current_alpha=255

        # Combine the binary mask with the calculated alpha
        final_alpha_mask_array = (mask_array * (current_alpha / 255.0)).astype(np.uint8)
        final_alpha_mask = Image.fromarray(final_alpha_mask_array, mode='L')
        
        # Create a temporary layer for the semi-transparent foreground
        # This layer will contain the original frame's colors but only where the mask is white
        frame_pil = Image.fromarray(frame_np)
        foreground_layer = Image.new("RGBA", frame_pil.size, (0, 0, 0, 0))
        foreground_layer.paste(frame_pil, (0, 0), mask=final_alpha_mask)
        
        # Composite the semi-transparent foreground onto our main canvas
        canvas = Image.alpha_composite(canvas, foreground_layer)
        
        # if (i + 1) % 20 == 0:
        #     print(f"  Processed frame {i + 1}/{num_frames}")

    return canvas


def plot_corr(critic_values, stl_scores, img_name):
    v_pos_max = np.max(critic_values)
    v_pos_min = np.min(critic_values)
    s_pos_max = np.max(stl_scores)
    s_pos_min = np.min(stl_scores)
    critic_values = np.array(critic_values*(critic_values>=0)/v_pos_max-critic_values*(critic_values<0)/v_pos_min)
    stl_scores = np.array(stl_scores*(stl_scores>=0)/s_pos_max-stl_scores*(stl_scores<0)/s_pos_min)

    success = stl_scores > 0
    thresholds = np.linspace(np.min(critic_values), np.max(critic_values), num=30)
    cumulative_rates = []
    for t in thresholds:
        mask = critic_values >= t
        rate = np.mean(success[mask])
        cumulative_rates.append(rate)
    cumulative_rates = np.array(cumulative_rates)

    # 4. Create the line plot
    FONTSIZE = 16
    SCATTER_SIZE=16
    LINEWIDTH = 2.5
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax1 = plt.subplots(figsize=(4, 4))
    scatter_color = "tab:blue"
    ax1 = plt.gca()
    ax1.scatter(critic_values, stl_scores, color=scatter_color, alpha=0.3, s=SCATTER_SIZE)
    ax1.set_xlabel('Normalized Critic x', fontsize=FONTSIZE)
    ax1.set_ylabel('Normalized STL Score', fontsize=FONTSIZE, color=scatter_color)
    ax1.tick_params(axis='y', labelcolor=scatter_color)

    ax2 = ax1.twinx()
    line_color = 'tab:orange'
    valid_mask = ~np.isnan(cumulative_rates)
    ax2.plot(thresholds[valid_mask], cumulative_rates[valid_mask], 
            marker='*', linestyle='-', linewidth=LINEWIDTH, color=line_color)

    ax2.set_ylabel('Success Rate with Critic>x', fontsize=FONTSIZE, color=line_color)
    ax2.tick_params(axis='y', labelcolor=line_color)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, which='both', linestyle='--')
    plt.savefig(img_name, bbox_inches='tight', pad_inches=0.1)
    plt.close()


############### 3D plot ###################
def draw_cube(ax, center, size, color, alpha, zorder=None):
    cx, cy, cz = center
    dx, dy, dz = size
    x = [cx - dx, cx + dx]
    y = [cy - dy, cy + dy]
    z = [cz - dz, cz + dz]
    verts = [
        [(x[0], y[0], z[0]), (x[1], y[0], z[0]), (x[1], y[1], z[0]), (x[0], y[1], z[0])],
        [(x[0], y[0], z[1]), (x[1], y[0], z[1]), (x[1], y[1], z[1]), (x[0], y[1], z[1])],
        [(x[0], y[0], z[0]), (x[0], y[0], z[1]), (x[0], y[1], z[1]), (x[0], y[1], z[0])],
        [(x[1], y[0], z[0]), (x[1], y[0], z[1]), (x[1], y[1], z[1]), (x[1], y[1], z[0])],
        [(x[0], y[0], z[0]), (x[1], y[0], z[0]), (x[1], y[0], z[1]), (x[0], y[0], z[1])],
        [(x[0], y[1], z[0]), (x[1], y[1], z[0]), (x[1], y[1], z[1]), (x[0], y[1], z[1])],
    ]
    if zorder is not None:
        ax.add_collection3d(Poly3DCollection(verts, facecolors=color, alpha=alpha, linewidths=1, edgecolors='k', zorder=zorder))
    else:
        ax.add_collection3d(Poly3DCollection(verts, facecolors=color, alpha=alpha, linewidths=1, edgecolors='k'))

def draw_sphere(ax, center, radius, color, alpha):
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    x = radius * np.cos(u) * np.sin(v) + center[0]
    y = radius * np.sin(u) * np.sin(v) + center[1]
    z = radius * np.cos(v) + center[2]
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0)

def draw_cylinder(ax, center, radius, half_height, color, alpha):
    """
    Draws a cylinder standing on the xy-plane with height on the z-axis.

    Parameters:
    - ax: The matplotlib 3D axes object.
    - center: A tuple (cx, cy, cz) representing the center of the cylinder's base.
    - radius: The radius of the cylinder.
    - height: The height of the cylinder.
    - color: The color of the cylinder.
    - alpha: The transparency of the cylinder.
    """
    cx, cy, cz = center

    # Part 1: Draw the cylindrical surface
    z = np.linspace(-half_height, half_height, 50)
    theta = np.linspace(0, 2 * np.pi, 50)
    theta_grid, z_grid = np.meshgrid(theta, z)
    x = radius * np.cos(theta_grid) + cx
    y = radius * np.sin(theta_grid) + cy
    z = z_grid + cz

    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0)

    # Part 2: Draw the top and bottom faces (lids)
    theta_lid = np.linspace(0, 2 * np.pi, 50)
    x_lid = radius * np.cos(theta_lid) + cx
    y_lid = radius * np.sin(theta_lid) + cy

    # Bottom lid
    bottom_verts = [list(zip(x_lid, y_lid, [cz-half_height] * len(theta_lid)))]
    ax.add_collection3d(Poly3DCollection(bottom_verts, facecolors=color, alpha=alpha, linewidths=1, edgecolors='k'))

    # Top lid
    top_verts = [list(zip(x_lid, y_lid, [cz + half_height] * len(theta_lid)))]
    ax.add_collection3d(Poly3DCollection(top_verts, facecolors=color, alpha=alpha, linewidths=1, edgecolors='k'))
    

############### DRONE ###################
def visualize_drone(trajs, first_done, env_params, img_path, sparse_points=None, n_rows=2, n_cols=2, cache_plot=None, show=False, fontsize=None):
    N_TRAJS = 24
    REGION_ALPHA = 0.5
    TRAJ_ALPHA = 0.9
    TRAJ_LW = 2.0
    FONTSIZE = 8 if fontsize is None else fontsize
    color_list = ["blue", "green", "grey", "orange", "royalblue", "purple", "brown", "salmon", "pink", "lightblue"]
    if show:
        fig = plt.figure(figsize=(9, 3))
    else:
        fig = plt.figure(figsize=(18, 6))
    
    n_rows = 1
    n_cols = 3
    
    axs = [fig.add_subplot(n_rows, n_cols, i+1, projection='3d') for i in range(n_rows*n_cols)]
    views = [(30, 45), (90, -90), (22.5, -90)]  # default, top, front

    for ax, view in zip(axs, views):
        ax.view_init(*view)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_xlim(env_params.min_x[0] - 0.5, env_params.max_x[0] + 0.5)
        ax.set_ylim(env_params.min_x[1] - 0.5, env_params.max_x[1] + 0.5)
        ax.set_zlim(env_params.min_x[2] - 0.5, env_params.max_x[2] + 0.5)
        ax.set_proj_type('ortho')
        # ax.set_title(str(view))

    color_idx = 0
    for key in env_params.object_dict:
        if key.startswith("W"): # these are walls
            continue
        obj_array = env_params.object_dict[key]
        typ = int(obj_array[1])
        center = np.array(obj_array[2:5])
        size = np.array(obj_array[5:8])
        color = color_list[color_idx % len(color_list)]
        for ax in axs:
            if typ == 2:
                draw_sphere(ax, center, size[0], color=color, alpha=REGION_ALPHA)
            elif typ == 3:
                draw_cube(ax, center, size, color=color, alpha=REGION_ALPHA)
            elif typ == 0:
                draw_cylinder(ax, center, size[0], size[2], color=color, alpha=REGION_ALPHA)
            ax.text(*center, key, fontsize=FONTSIZE, color='black')
        color_idx += 1

    if trajs is not None:
        for ni in range(min(N_TRAJS, trajs.shape[1])):
            t_max = trajs.shape[0] if first_done is None else first_done[ni]
            xs, ys, zs = trajs[:t_max, ni, 0], trajs[:t_max, ni, 1], trajs[:t_max, ni, 2]
            for ax in axs:
                ax.scatter(xs[0], ys[0], zs[0], color="orange", s=48, zorder=9999)
                ax.plot(xs, ys, zs, marker='o', linewidth=TRAJ_LW, alpha=TRAJ_ALPHA)

    axs[0].set_title("3D View")
    axs[1].set_title("Top-down View")
    axs[2].set_title("Front View")
    
    plt.tight_layout()
    
    if show:
        plt.show()
    else:
        plt.savefig(img_path, bbox_inches='tight', pad_inches=0.1)
        plt.close()


############### ANT ###################
def handle_extra_scene(path, extra_scene, solid=False, test=False):
    random_seed = 1007
    
    # Parse XML
    path = str(epath.Path(path))  # convert epath to string path
    tree = ET.parse(path)
    root = tree.getroot()
    
    #####################
    # update init_qpos
    if 'x' in extra_scene.object_dict:
        init_qpos_elem = root.find(".//numeric[@name='init_qpos']")
        assert init_qpos_elem is not None, "init_qpos numeric tag not found"

        # Get object_dict['x'][2:4] as the new initial (x, y)
        new_xy = extra_scene.object_dict['x'][2:4]  # [x, y]

        # Parse and update the init_qpos data string
        qpos_values = [float(x) for x in init_qpos_elem.attrib['data'].split()]
        qpos_values[0:2] = new_xy  # replace x, y

        # Set back the updated data string
        init_qpos_elem.attrib['data'] = " ".join(str(x) for x in qpos_values)
    
    #####################
    # Find <worldbody>
    worldbody = root.find('worldbody')
    assert worldbody is not None, "worldbody section not found in XML"
    
    color_cnt = 0
    color_list = [
        [0, 204/255, 40/255, 0.6],
        [0, 255/255, 255/255, 0.6], 
        [160/255, 82/255, 45/255, 0.6],
    ]
    # add scene elements based on extra_scene
    # extra_scene.object_dict
    # object_dict: FrozenDict({}) in the form of
    # object_name: [obj_id, type, x, y, z, dx, dy, dz]
    # type (0-circle, 1-square, 2-sphere, 3-cube, 4-cylinder(then dx=dy=r, dz=half_height))
    # you can randomly assign colors for now
    # Add geoms    
    for name, (obj_id, obj_type, x, y, z, dx, dy, dz) in extra_scene.object_dict.items():
        geom_elem = ET.Element("geom")
        geom_elem.set("name", name)
        is_obstacle = "B" in name or "E" in name or "G" in name
        # print(name, is_obstacle)
        # Type and size
        region_h = 1.01 if is_obstacle else 0.01
        if obj_type == 0:  # circle (top-down cylinder)
            geom_elem.set("type", "cylinder")
            if test and is_obstacle:
                geom_elem.set("size", f"{dx * 0.9} {region_h}")
            else:
                geom_elem.set("size", f"{dx} {region_h}")
        elif obj_type == 1:  # square (top-down cube)
            geom_elem.set("type", "box")
            if test and is_obstacle and max(abs(x), abs(y))>4.0: # is a wall
                if dx < dy:
                    geom_elem.set("size", f"{0.8*dx} {dy} {region_h}")
                else:
                    geom_elem.set("size", f"{dx} {0.8*dy} {region_h}")
            else:
                geom_elem.set("size", f"{dx} {dy} {region_h}")
        elif obj_type == 2:  # sphere
            geom_elem.set("type", "sphere")
            geom_elem.set("size", f"{dx}")
        elif obj_type == 3:  # cube
            geom_elem.set("type", "box")
            geom_elem.set("size", f"{dx} {dy} {dz}")
        elif obj_type == 4:  # cylinder
            geom_elem.set("type", "cylinder")
            geom_elem.set("size", f"{dx} {dz}")  # dx = dy = radius, dz = half-height
        else:
            raise ValueError(f"Unsupported object type: {obj_type}")

        # Position
        geom_elem.set("pos", f"{x} {y} {z}")

        # Non-collidable
        if solid:
            if is_obstacle:
                geom_elem.set("contype", "1")
                geom_elem.set("conaffinity", "1")
            else:
                geom_elem.set("contype", "0")
                geom_elem.set("conaffinity", "0")
        else:
            geom_elem.set("contype", "0")
            geom_elem.set("conaffinity", "0")

        # Random color
        if test:
            if 'x' in name:
                rgba = [0.0, 0.0, 0.0, 0.0]
            elif "B" in name:
                rgba = [102/255, 51/255, 0/255, 1.0] #[0.0, 0.8, 0.8, 1.0]
            else:
                rgba = color_list[color_cnt%len(color_list)] 
                color_cnt+=1
        else:
            rgba = list(map(lambda x: round(x, 2), jax.random.uniform(jax.random.PRNGKey(random_seed + int(obj_id)), (3,), minval=0.3, maxval=1.0).tolist() + [1.0]))
        geom_elem.set("rgba", " ".join(map(str, rgba)))

        # Append to worldbody
        worldbody.append(geom_elem)

    # Save modified XML
    new_path = path.replace(".xml", ".tmp_xml")
    tree.write(new_path)
    
    # Convert XML tree to string
    xml_str = ET.tostring(root, encoding='unicode')

    return xml_str


def render_ant_array(
    sys: brax.System,
    trajectory: Union[List[brax.base.State], brax.base.State],
    height: int = 240,
    width: int = 320,
    camera: Optional[str] = None,
) -> Union[Sequence[np.ndarray], np.ndarray]:
    """Returns a sequence of np.ndarray images using the MuJoCo renderer."""
    renderer = mujoco.Renderer(sys.mj_model, height=height, width=width)
    camera = camera or -1
    def get_image(state: brax.base.State):
        d = mujoco.MjData(sys.mj_model)
        d.qpos = state[0:15]
        d.qvel = state[15:29]
        mujoco.mj_forward(sys.mj_model, d)
        renderer.update_scene(d, camera=camera)
        return renderer.render()

    if isinstance(trajectory, list):
        return [get_image(s) for s in trajectory]
    return get_image(trajectory)

def render_ant(
    sys: brax.System,
    trajectory: List[brax.base.State],
    height: int = 320,
    width: int = 320,
    camera: Optional[str] = None,
    fmt: str = 'png', return_images=False
) -> bytes:
    """Returns an image of a brax System."""
    if not trajectory:
        raise RuntimeError('must have at least one state')

    frames = render_ant_array(sys, trajectory, height, width, camera)
    bak_data = [np.array(image) for image in frames]
    bak_frames = [Image.fromarray(image) for image in frames]
    frames = [Image.fromarray(image) for image in frames]
    
    f = io.BytesIO()
    if len(frames) == 1:
        frames[0].save(f, format=fmt)
    else:
        frames[0].save(
            f,
            format=fmt,
            append_images=frames[1:],
            save_all=True,
            duration=sys.opt.timestep * 1000,
            loop=0,
        )
    if return_images:
        return f.getvalue(), bak_frames, bak_data
    else:
        return f.getvalue()


############### PANDA ###################
def rpy_to_matrix(rpy):
    """Convert RPY angles to rotation matrix using extrinsic xyz convention"""
    roll, pitch, yaw = rpy
    cr, sr = jnp.cos(roll), jnp.sin(roll)
    cp, sp = jnp.cos(pitch), jnp.sin(pitch)
    cy, sy = jnp.cos(yaw), jnp.sin(yaw)

    Rz = jnp.array([
        [cy, -sy, 0.0],
        [sy,  cy, 0.0],
        [0.0, 0.0, 1.0]
    ])
    Ry = jnp.array([
        [cp, 0.0, sp],
        [0.0, 1.0, 0.0],
        [-sp, 0.0, cp]
    ])
    Rx = jnp.array([
        [1.0, 0.0, 0.0],
        [0.0, cr, -sr],
        [0.0, sr, cr]
    ])
    return Rz @ Ry @ Rx  # Extrinsic xyz = ZYX intrinsic

def rpy_xyz_to_homogeneous(rpy, xyz):
    """Returns a (4, 4) homogeneous transform matrix"""
    T = jnp.eye(4)
    T = T.at[:3, :3].set(rpy_to_matrix(rpy))
    T = T.at[:3, 3].set(jnp.array(xyz))
    return T

def extract_transform_chain(joint_data):
    """
    Args:
        joint_data: list of dicts {'rpy': (3,), 'xyz': (3,)}
    Returns:
        T_list: jnp.ndarray of shape (N, 4, 4)
    """
    return jnp.stack([rpy_xyz_to_homogeneous(j['rpy'], j['xyz']) for j in joint_data])


def joint_rot_z(theta):
    """Returns 4x4 homogeneous rotation about z-axis"""
    ct, st = jnp.cos(theta), jnp.sin(theta)
    R = jnp.array([
        [ct, -st, 0, 0],
        [st,  ct, 0, 0],
        [0,    0, 1, 0],
        [0,    0, 0, 1.],
    ])
    return R

def compute_joint_positions(q, T_list):
    """
    Computes world-frame xyz positions of all joint frames (after applying joint rotations)
    
    Args:
        q: (7,) joint angles
        T_list: (7, 4, 4) static URDF transforms
    
    Returns:
        xyz_all: (7, 3) positions of each joint in world frame
    """
    def apply_joint(carry, i):
        T = carry
        T_joint = T @ T_list[i] @ joint_rot_z(q[i])
        pos = T_joint[:3, 3]
        return T_joint, pos

    _, xyz_all = jax.lax.scan(apply_joint, init=jnp.eye(4), xs=jnp.arange(8))
    return xyz_all

def compute_T_list(_joint_data=[
        {"xyz": (0.0, 0.0, 0.333),       "rpy": (0.0, 0.0, 0.0)},
        {"xyz": (0.0, 0.0, 0.0),         "rpy": (-jnp.pi/2, 0.0, 0.0)},
        {"xyz": (0.0, -0.316, 0.0),      "rpy": (jnp.pi/2, 0.0, 0.0)},
        {"xyz": (0.0825, 0.0, 0.0),      "rpy": (jnp.pi/2, 0.0, 0.0)},
        {"xyz": (-0.0825, 0.384, 0.0),   "rpy": (-jnp.pi/2, 0.0, 0.0)},
        {"xyz": (0.0, 0.0, 0.0),         "rpy": (jnp.pi/2, 0.0, 0.0)},
        {"xyz": (0.088, 0.0, 0.0),       "rpy": (jnp.pi/2, 0.0, 0.0)},
        # ← new: link7 → link8 (end-effector flange)
        {"xyz": (0.0, 0.0, 0.107),       "rpy": (0.0, 0.0, 0.0)},
    ]):
    transformation_matrices = extract_transform_chain(_joint_data)
    return transformation_matrices

def forward_kinematics(q):
    tmp_joint_data = [
        {"xyz": (0.0, 0.0, 0.333),       "rpy": (0.0, 0.0, 0.0)},
        {"xyz": (0.0, 0.0, 0.0),         "rpy": (-jnp.pi/2, 0.0, 0.0)},
        {"xyz": (0.0, -0.316, 0.0),      "rpy": (jnp.pi/2, 0.0, 0.0)},
        {"xyz": (0.0825, 0.0, 0.0),      "rpy": (jnp.pi/2, 0.0, 0.0)},
        {"xyz": (-0.0825, 0.384, 0.0),   "rpy": (-jnp.pi/2, 0.0, 0.0)},
        {"xyz": (0.0, 0.0, 0.0),         "rpy": (jnp.pi/2, 0.0, 0.0)},
        {"xyz": (0.088, 0.0, 0.0),       "rpy": (jnp.pi/2, 0.0, 0.0)},
        # ← new: link7 → link8 (end-effector flange)
        {"xyz": (0.0, 0.0, 0.107),       "rpy": (0.0, 0.0, 0.0)},
    ]
    trans_list = extract_transform_chain(tmp_joint_data)
    q8 = jnp.concatenate([q, jnp.array([0.0])])
    xyz_all = compute_joint_positions(q8, trans_list)
    return xyz_all

def is_in_bounds(center, size, xlim, ylim, zlim):
    """Checks if an object is within the given bounding box."""
    cx, cy, cz = center
    dx, dy, dz = size
    
    xmin, xmax = xlim
    ymin, ymax = ylim
    zmin, zmax = zlim
    
    # Check if any part of the object is inside the box
    x_in = (cx + dx >= xmin) and (cx - dx <= xmax)
    y_in = (cy + dy >= ymin) and (cy - dy <= ymax)
    z_in = (cz + dz >= zmin) and (cz - dz <= zmax)
    
    return x_in and y_in and z_in

fk_time = jax.vmap(forward_kinematics, in_axes=(0))  # maps (7,) -> (4,4)
fk_all = jax.vmap(fk_time, in_axes=(0))               # maps (T,N,7) -> (T,N,8,3)

def visualize_panda(trajs:jnp.ndarray, first_done:jnp.ndarray, env_params: SimpleParams, img_path:str, sparse_points=None, n_rows=2, n_cols=2, cache_plot=None, show=False, fontsize=None, init_pose=None):
    N_TRAJS = 24
    REGION_ALPHA = 0.5
    TRAJ_ALPHA = 0.9
    TRAJ_LW = 0.4
    color_list = ["blue", "green", "grey", "orange", "royalblue", "purple", "brown", "salmon", "pink", "lightblue"]
    FONTSIZE = 8 if fontsize is None else fontsize
    if trajs is not None:
        joints = fk_all(trajs)
        ee = joints[:, :, -1]
        xyz_links = joints[0, 0]
    elif init_pose is not None:
        joints = forward_kinematics(init_pose)
        ee = joints[-1]
        xyz_links = joints
    else:
        joints = jnp.zeros((5,5,5,3))
        ee = joints[:, :, -1]
        xyz_links = joints[0, 0]
    
    
    xyz_links = jnp.pad(xyz_links, ((1, 0), (0, 0)))
    
    fig = plt.figure(figsize=(9, 3))
    max_plot = 6
    n_rows = 1
    n_cols = 3
    axs = [fig.add_subplot(n_rows, n_cols, i+1, projection='3d') for i in range(n_rows*n_cols)]
    views = [(30, 45), (90, -90), (0, -90)]  # default, top, front
    XMIN = -0.85
    XMAX = 0.85
    YMIN = -0.85
    YMAX = 0.85
    ZMIN = -0.5
    ZMAX = 1.2
    
    ts=jnp.linspace(0,jnp.pi*2,200)
    cx = jnp.cos(ts) * 0.8
    cy = jnp.sin(ts) * 0.8
    cz = cx * 0.0
    
    for ax, view in zip(axs, views):
        ax.view_init(*view)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.axis("scaled")
        ax.set_xlim(XMIN, XMAX)
        ax.set_ylim(YMIN, YMAX)
        ax.set_zlim(ZMIN, ZMAX)
        ax.set_proj_type('ortho')
    
    color_idx = 0
    for key in env_params.object_dict:
        if key.startswith("W"): # these are walls
            continue
        obj_array = env_params.object_dict[key]
        _alpha = REGION_ALPHA
        typ = int(obj_array[1])
        center = np.array(obj_array[2:5])
        size = np.array(obj_array[5:8])
        color = color_list[color_idx % len(color_list)]
        for ax in axs:
            if typ == 2:
                draw_sphere(ax, center, size[0], color=color, alpha=_alpha)
            elif typ == 3:
                draw_cube(ax, center, size, color=color, alpha=_alpha)
            elif typ == 0:
                draw_cylinder(ax, center, size[0], size[2], color=color, alpha=REGION_ALPHA)
            ax.text(*center, key, fontsize=FONTSIZE, color='black')
            ax.plot(xyz_links[:, 0], xyz_links[:, 1], xyz_links[:, 2], '-o', markersize=1, color='black')
        color_idx += 1
    
    for ax in axs:
        ax.scatter(cx, cy, cz, s=0.5, alpha=0.9, color="red", zorder=99)
    
    if trajs is not None:
        for ni in range(max_plot):
            t_max = tmax = int(first_done[ni]) if first_done is not None else trajs.shape[0]
            for ax in axs:
                xs, ys, zs = ee[:t_max, ni, 0], ee[:t_max, ni, 1], ee[:t_max, ni, 2]
                ax.plot(xs, ys, zs, marker='o', linewidth=TRAJ_LW, markersize=1, alpha=TRAJ_ALPHA)        
        
    axs[0].set_title("3D View")
    axs[1].set_title("Top-down View")
    axs[2].set_title("Front View")
    plt.tight_layout()
    
    if show:
        plt.show()
    else:
        plt.savefig(img_path, bbox_inches='tight', pad_inches=0.1)
        plt.close()