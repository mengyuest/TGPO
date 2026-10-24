
import numpy as np
import chex
import jax.numpy as jnp
from flax import struct
from gymnax.environments.environment import EnvParams
from flax.core import FrozenDict
from dataclasses import replace

import tgpo.scene_utils as scene_utils
import tgpo.jax_stl_core_v1 as jstl
from tgpo.scene_params import SimpleParams


def setup_scene_and_aps(env_params, object_dict, is_3d, proc_x_fn=None):
    if isinstance(object_dict, FrozenDict):    
        env_params = replace(env_params, object_dict=object_dict)
    else:
        translation={"DISK":0, "RECT":1, "SPHERE":2, "CUBOID":3}
        new_dict = dict()
        for ki, entry in enumerate(object_dict): # (id,type,x,y,z,dx,dy,dz)
            name, shape_type, coord, radius = entry # ('A', 'RECT', (x,y,..), (dx,dy,..))
            assert (shape_type).upper() in translation.keys() # (0-circle, 1-square, 2-sphere, 3-cube)
            obj = jnp.zeros(8)
            obj = obj.at[0].set(ki)
            obj = obj.at[1].set(translation[shape_type.upper()])
            if len(coord)==2:
                obj = obj.at[2:4].set(coord[0:2])
                obj = obj.at[5:7].set(radius[0:2])
            else:
                obj = obj.at[2:5].set(coord[0:3])
                obj = obj.at[5:8].set(radius[0:3])
            new_dict[name] = obj
        env_params = replace(env_params, object_dict=FrozenDict(new_dict))
    env_params = replace(env_params, object_list=scene_utils.convert_object_list(env_params.object_dict))
    reach_ap, avoid_ap = scene_utils.make_reach_avoid_aps(env_params, is_3d=is_3d, proc_x_fn=proc_x_fn)
    return env_params, reach_ap, avoid_ap


def find_stl_tvars(jax_stl, AP_VAR_LIST):
    info={}
    tvar_dict = {}
    ap_dict = {}
    queue = [([], jax_stl, None, None, None)]
    while len(queue) != 0:
        node = queue[-1]
        del queue[-1]
        deps, curr, father, grandpa, is_left = node
        deps = [xx for xx in deps]
        if isinstance(curr, jstl.JaxEventually):
            new_var = "t_F%d"%(len(tvar_dict))
            tvar_dict[new_var] = {"start":curr.ts, "end":curr.te}
            deps.append(new_var)
        elif isinstance(curr, jstl.JaxUntil):
            new_var = "t_U%d"%(len(tvar_dict))
            tvar_dict[new_var] = {"start":curr.ts, "end":curr.te}
            deps.append(new_var)
        elif isinstance(curr, jstl.JaxAlways):
            new_var = "t_G%d"%(len(tvar_dict))
            tvar_dict[new_var] = {"start":curr.ts, "end":curr.te}
            deps.append(new_var)
        elif isinstance(curr, jstl.JaxNot):
            new_var = "NOT"
            deps.append(new_var)
        elif isinstance(curr, jstl.JaxAnd) or isinstance(curr, jstl.JaxListAnd):
            new_var = "AND"
            deps.append(new_var)
        elif isinstance(curr, jstl.JaxOr) or isinstance(curr, jstl.JaxListOr):
            new_var = "Or"
            deps.append(new_var)
        elif isinstance(curr, jstl.JaxAP):
            if "reach" in curr.comment.lower():
                obj_name = curr.comment.split("(")[1].split(")")[0]
                assert obj_name not in ap_dict
                ap_dict[obj_name] = ("reach", is_left, list(deps))
            elif "avoid" in curr.comment.lower():
                obj_name = curr.comment.split("(")[1].split(")")[0]
                assert obj_name not in ap_dict
                ap_dict[obj_name] = ("avoid", is_left, list(deps))
            else:
                raise NotImplementedError
        for child_i, child in reversed(list(enumerate(curr.children))):
            new_deps = [xx for xx in deps]
            if isinstance(curr, jstl.JaxUntil):
                queue.append((new_deps, child, curr, father, child_i==0))
            else:
                queue.append((new_deps, child, curr, father, is_left))
    # print(ap_dict)
    info["ap_dict"] = ap_dict
    info["tvar_dict"] = tvar_dict
    
    tvar_range = []
    tvar_rev_idx = {}
    for tvar in tvar_dict:
        if tvar.startswith("t_F") or tvar.startswith("t_U"):
            tvar_range.append([tvar_dict[tvar]["start"], tvar_dict[tvar]["end"]])
            tvar_rev_idx[tvar] = len(tvar_range)-1
    
    n_tvars = len(tvar_range)
    apt_w1 = []
    apt_w2 = []
    apt_b1 = []
    apt_b2 = []
    info["tau_ranges"]=[]
    info["n_tvar"] = n_tvars
    info["n_reach"] = 0
    info["n_avoid"] = 0
    info["n_Fs"] = 0
    info["n_Gs"] = 0
    min_temp_depth = 10000
    max_temp_depth = -1000
    for AP in AP_VAR_LIST:
        ap_obj_name = AP[6:]
        assert ap_obj_name in ap_dict
        ap = ap_obj_name
        ap_type, is_left, deps = ap_dict[ap]
        
        if ap_type=="avoid":
            if deps[-1] == "NOT":
                info["n_reach"] += 1
            else:
                info["n_avoid"] += 1
        elif ap_type=="reach":
            if deps[-1] == "NOT":
                info["n_avoid"] += 1
            else:
                info["n_reach"] += 1
        else:
            raise NotImplementedError
        
        apt_w1.append(np.zeros(n_tvars))
        apt_w2.append(np.zeros(n_tvars))
        apt_b1.append(np.zeros(1))
        apt_b2.append(np.zeros(1))
        last_temp_ops = None
        last_t_start = None
        last_t_end = None
        curr_temp_depth = 0
        for dep in deps: # F, U
            if dep in tvar_rev_idx:
                tvar = dep
                tvar_i = tvar_rev_idx[dep]
                if tvar.startswith("t_F"):
                    apt_w1[-1][tvar_i] = 1
                    apt_w2[-1][tvar_i] = 1
                    last_t_start = tvar_range[tvar_i][0]
                    last_t_end = tvar_range[tvar_i][1]
                    last_temp_ops = "F"
                elif tvar.startswith("t_U"):
                    if is_left:
                        apt_w1[-1][tvar_i] = 0
                        apt_w2[-1][tvar_i] = 1
                    else:
                        apt_w1[-1][tvar_i] = 1
                        apt_w2[-1][tvar_i] = 1
                    last_t_start = tvar_range[tvar_i][0]
                    last_t_end = tvar_range[tvar_i][1]
                    last_temp_ops = "U"
                else:
                    raise NotImplementedError
                curr_temp_depth+=1
            else: # G, NOT, AND, OR
                if dep.startswith("t_G"):
                    apt_b1[-1][0] = tvar_dict[dep]["start"]
                    apt_b2[-1][0] = tvar_dict[dep]["end"]
                    last_t_start = tvar_dict[dep]["start"]
                    last_t_end = tvar_dict[dep]["end"]
                    last_temp_ops = "G"
                    curr_temp_depth+=1
        min_temp_depth = min(min_temp_depth, curr_temp_depth)
        max_temp_depth = max(max_temp_depth, curr_temp_depth)
        assert last_t_start is not None
        assert last_t_end is not None
        if last_temp_ops=="F":
            info["n_Fs"]+=1 
        elif last_temp_ops=="G":
            info["n_Gs"]+=1 
        info["tau_ranges"].append([last_t_start, last_t_end])
    
    info["two_layers"] = (min_temp_depth == max_temp_depth == 2)
    tvar_range = jnp.array(tvar_range)
    apt_w1 = jnp.array(np.stack(apt_w1, axis=0))
    apt_w2 = jnp.array(np.stack(apt_w2, axis=0))
    apt_b1 = jnp.array(np.concatenate(apt_b1, axis=0))
    apt_b2 = jnp.array(np.concatenate(apt_b2, axis=0))
    
    return tvar_range, apt_w1, apt_w2, apt_b1, apt_b2, info

def update_with_tvars(env_params, jax_stl, AP_VAR_LIST):
    tvar_range, apt_w1, apt_w2, apt_b1, apt_b2, debug_info = find_stl_tvars(jax_stl, AP_VAR_LIST=AP_VAR_LIST)
    env_params = replace(env_params, tvar_range=tvar_range)
    env_params = replace(env_params, apt_w1=apt_w1)
    env_params = replace(env_params, apt_w2=apt_w2)
    env_params = replace(env_params, apt_b1=apt_b1)
    env_params = replace(env_params, apt_b2=apt_b2)
    env_params = replace(env_params, n_tvar=debug_info["n_tvar"])
    env_params = replace(env_params, n_reach=debug_info["n_reach"])
    env_params = replace(env_params, n_invar=debug_info["n_avoid"])
    
    if debug_info["two_layers"] == True:
        env_params = replace(env_params, t_start=tvar_range[0][0])
        env_params = replace(env_params, t_end=tvar_range[0][1])
        env_params = replace(env_params, tau_ranges=jnp.array(debug_info["tau_ranges"]))
        env_params = replace(env_params, taus=env_params.tau_ranges[:,1]-env_params.tau_ranges[:,0])
        env_params = replace(env_params, n_Fs=debug_info["n_Fs"])
        env_params = replace(env_params, n_Gs=debug_info["n_Gs"])

    debug_info["AP_VAR_LIST"]=AP_VAR_LIST
    return env_params, debug_info


def generate_scene(args):
    env_params = SimpleParams(
        n_dim = args.N_DIM,
        m_dim = args.M_DIM,
        dt=args.dt,
        nt=args.nt,
        # input tvar (K, )  // M APs, K tvars
        # tvar_range: (K, 2); apt_w: (M, K); apt_b: (M, ) -> return apt (M, )     
    )
    
    JF=jstl.JaxEventually
    JG=jstl.JaxAlways
    JAnd=jstl.JaxListAnd
    JU=jstl.JaxUntil
    
    stl_type = args.stl_type
    NT = env_params.nt
    if NT==100:
        X = 1
    else:
        X = env_params.nt / 100
    IS_3D = args.env in ["drone", "panda"]
    
    if args.env == "ant":
        wall_x = 5.0
        env_params = env_params.replace(min_x=jnp.array([-wall_x, -wall_x]), max_x=jnp.array([wall_x, wall_x]))
        if stl_type == 0:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-3.0, -3.0), (1.0, 1.0)),
                ("A", "DISK", (3.0, 3.0), (0.6, 0.6)),
                ("B", "DISK", (0.0, 0.0), (1.5, 1.5)),
            ], is_3d=IS_3D)

            jax_stl = jstl.JaxAnd(
                jstl.JaxEventually(70*X, 90*X, NT, reach_ap("A")), 
                jstl.JaxAlways(0, 100*X, NT, avoid_ap("B")))
                
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=["REACH_A", "AVOID_B"])
        
        elif stl_type == 13: # ant
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.81, -2.83), (0.80, 0.83)),
                ("A1", "DISK", (2.80, -2.75), (1.42, 1.42)),
                ("A2", "DISK", (0.07, 1.96), (1.80, 1.80)),
                ("B1", "RECT", (0.03, -4.66), (1.21, 3.79)),
                ("B2", "RECT", (0.00, 5.00), (5.50, 0.50)),
                ("B3", "RECT", (0.00, -5.00), (5.50, 0.50)),
                ("B4", "RECT", (-5.00, 0.00), (0.50, 5.50)),
                ("B5", "RECT", (5.00, 0.00), (0.50, 5.50))
            ], is_3d=IS_3D)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(0*X, 90*X, NT, reach_ap("A1")), 
                jstl.JaxEventually(40*X, 80*X, NT, reach_ap("A2")), 
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B2")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B3")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B4")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B5")),
            ])
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4", "AVOID_B5",])
        
        elif stl_type == 14: # ant
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.79, -2.76), (0.95, 0.95)),
                ("A", "RECT", (2.81, 2.79), (1.20, 1.20)),
                ("B1", "DISK", (0.05, -0.08), (1.62, 1.62)),
                ("B2", "RECT", (0.00, 5.00), (5.50, 0.50)),
                ("B3", "RECT", (0.00, -5.00), (5.50, 0.50)),
                ("B4", "RECT", (-5.00, 0.00), (0.50, 5.50)),
                ("B5", "RECT", (5.00, 0.00), (0.50, 5.50))
            ], is_3d=IS_3D)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(10*X, 90*X, NT, reach_ap("A")), 
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B2")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B3")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B4")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B5")),
            ])
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4", "AVOID_B5",])
        
        elif stl_type == 15: # ant
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.86, -2.93), (1.04, 1.08)),
                ("A1", "DISK", (2.77, -2.57), (1.46, 1.46)),
                ("A2", "DISK", (2.00, 2.35), (1.72, 1.72)),
                ("B1", "RECT", (-0.03, -3.48), (0.96, 1.86)),
                ("B2", "RECT", (0.00, 5.00), (5.50, 0.50)),
                ("B3", "RECT", (0.00, -5.00), (5.50, 0.50)),
                ("B4", "RECT", (-5.00, 0.00), (0.50, 5.50)),
                ("B5", "RECT", (5.00, 0.00), (0.50, 5.50)),
                ("A3", "RECT", (-2.67, 2.23), (1.34, 1.35))
            ], is_3d=IS_3D)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(0*X, 90*X, NT, reach_ap("A1")), 
                jstl.JaxEventually(40*X, 80*X, NT, jstl.JaxListAnd([
                    reach_ap("A2"), 
                    jstl.JaxEventually(10*X, 20*X, NT, jstl.JaxAlways(0*X, 10*X, NT, reach_ap("A3")))
                ])),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B2")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B3")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B4")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B5")),
            ])
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "REACH_A3", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4", "AVOID_B5",])
        
        elif args.stl_type==16: # ant
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-1.74, -2.97), (0.76, 0.78)),
                ("A1", "DISK", (0.30, -2.95), (0.81, 0.81)),
                ("A2", "RECT", (2.66, -1.88), (1.21, 1.31)),
                ("A3", "RECT", (2.54, 1.97), (1.47, 1.22)),
                ("A4", "DISK", (-1.10, 1.30), (1.28, 1.28)),
                ("B1", "RECT", (1.46, -4.33), (0.41, 0.79)),
                ("B2", "RECT", (0.00, 5.00), (5.50, 0.50)),
                ("B3", "RECT", (0.00, -5.00), (5.50, 0.50)),
                ("B4", "RECT", (-5.00, 0.00), (0.50, 5.50)),
                ("B5", "RECT", (5.00, 0.00), (0.50, 5.50)),
                ("B6", "DISK", (-3.70, -0.63), (1.28, 1.28)),
                ("B7", "RECT", (0.48, 3.69), (0.33, 1.33)),
                ("B8", "RECT", (-1.64, -0.70), (2.02, 0.39)),
                ("B9", "RECT", (4.19, 0.14), (1.01, 0.43))
            ], is_3d=IS_3D)
            
            jax_stl = JAnd([
                JF(5*X, 20*X, NT, 
                    JAnd([
                        reach_ap("A1"),
                        JF(10*X, 20*X, NT, 
                            JAnd([
                                JG(0*X, 5*X, NT, reach_ap("A2")),
                                JAnd([
                                    JF(10*X, 30*X, NT, JG(0*X, 5*X, NT, reach_ap("A3"))),
                                    JF(10*X, 30*X, NT, JG(0*X, 10*X, NT, reach_ap("A4")))
                                ])
                            ])
                        )
                    ])
                ), 
                JG(0*X, 100*X, NT, avoid_ap("B1")),
                JG(0*X, 100*X, NT, avoid_ap("B2")),
                JG(0*X, 100*X, NT, avoid_ap("B3")),
                JG(0*X, 100*X, NT, avoid_ap("B4")),
                JG(0*X, 100*X, NT, avoid_ap("B5")),
                JG(0*X, 100*X, NT, avoid_ap("B6")),
                JG(0*X, 100*X, NT, avoid_ap("B7")),
                JG(0*X, 100*X, NT, avoid_ap("B8")),
                JG(0*X, 100*X, NT, avoid_ap("B9")),
            ])
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "REACH_A3", "REACH_A4", 
                     "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4", "AVOID_B5",
                     "AVOID_B6", "AVOID_B7", "AVOID_B8", "AVOID_B9",])
        
        elif args.stl_type==17: # ant
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("x", "RECT", (-2.28, -3.16), (1.14, 0.67)),
                    ("K1", "RECT", (-3.19, -1.21), (0.74, 0.81)),
                    ("K2", "RECT", (-1.47, -1.20), (0.73, 0.83)),
                    ("K3", "RECT", (2.59, -3.11), (0.98, 1.02)),
                    ("D1", "RECT", (0.29, -3.43), (0.37, 1.71)),
                    ("D2", "RECT", (2.51, -1.04), (2.50, 0.22)),
                    ("D3", "RECT", (2.52, -0.29), (2.51, 0.28)),
                    ("G", "RECT", (2.60, 1.18), (0.83, 0.85)),
                    ("B1", "RECT", (0.00, 5.00), (5.50, 0.50)),
                    ("B2", "RECT", (0.00, -5.00), (5.50, 0.50)),
                    ("B3", "RECT", (-5.00, 0.00), (0.50, 5.50)),
                    ("B4", "RECT", (5.00, 0.00), (0.50, 5.50)),
                    ("B5", "RECT", (0.28, 1.57), (0.54, 3.67))
                ]
            , is_3d=IS_3D)
            
            jax_stl = JAnd([
                JU(0*X, 100*X, NT, avoid_ap("D1"), reach_ap("K1")),
                JU(0*X, 100*X, NT, avoid_ap("D2"), reach_ap("K2")),
                JU(0*X, 100*X, NT, avoid_ap("D3"), reach_ap("K3")),
                JF(80*X, 90*X, NT, JG(0*X, 5*X, NT, reach_ap("G"))),
                JG(0*X, 100*X, NT, avoid_ap("B1")),
                JG(0*X, 100*X, NT, avoid_ap("B2")),
                JG(0*X, 100*X, NT, avoid_ap("B3")),
                JG(0*X, 100*X, NT, avoid_ap("B4")),
                JG(0*X, 100*X, NT, avoid_ap("B5")),
            ])
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_K1", "REACH_K2", "REACH_K3", "REACH_G", 
                     "AVOID_D1", "AVOID_D2", "AVOID_D3", 
                     "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4", "AVOID_B5", 
                    ])
    
        elif args.stl_type==18: # ant
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("x", "RECT", (-2.83, -2.94), (0.96, 0.96)),
                    ("A", "DISK", (-0.59, 2.92), (1.05, 1.05)),
                    ("C", "DISK", (3.10, -0.57), (1.14, 1.14)),
                    ("B1", "RECT", (0.00, 5.00), (5.50, 0.50)),
                    ("B2", "RECT", (0.00, -5.00), (5.50, 0.50)),
                    ("B3", "RECT", (-5.00, 0.00), (0.50, 5.50)),
                    ("B4", "RECT", (5.00, 0.00), (0.50, 5.50)),
                    ("B5", "DISK", (-0.17, -0.25), (1.50, 1.50))
                ]
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JG(60*X, 80*X, NT, reach_ap("C")),
                JG(0*X, 90*X, NT, avoid_ap("B5")),
                JG(0*X, 90*X, NT, avoid_ap("B1")),
                JG(0*X, 90*X, NT, avoid_ap("B2")),
                JG(0*X, 90*X, NT, avoid_ap("B3")),
                JG(0*X, 90*X, NT, avoid_ap("B4")),
            ]))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "AVOID_B5", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4"])
        
        elif args.stl_type==19: # ant
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.53, -2.53), (0.96, 0.96)),
                ("A", "DISK", (-2.54, 1.92), (1.11, 1.11)),
                ("C", "DISK", (2.25, 2.12), (1.07, 1.07)),
                ("D", "DISK", (2.33, -2.16), (1.05, 1.05)),
                ("B0", "RECT", (0.00, -0.11), (2.19, 0.51)),
                ("B1", "RECT", (0.00, 5.00), (5.50, 0.50)),
                ("B2", "RECT", (0.00, -5.00), (5.50, 0.50)),
                ("B3", "RECT", (-5.00, 0.00), (0.50, 5.50)),
                ("B4", "RECT", (5.00, 0.00), (0.50, 5.50)),
                ("B5", "RECT", (0.07, -0.87), (0.47, 2.53))
                ]
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JF(40*X, 60*X, NT, reach_ap("C")),
                JG(70*X, 80*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B5")),
                JG(0*X, 90*X, NT, avoid_ap("B0")),
                JG(0*X, 90*X, NT, avoid_ap("B1")),
                JG(0*X, 90*X, NT, avoid_ap("B2")),
                JG(0*X, 90*X, NT, avoid_ap("B3")),
                JG(0*X, 90*X, NT, avoid_ap("B4")),
            ]))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "REACH_D", "AVOID_B5", "AVOID_B0", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4"])

        elif args.stl_type==20: # ant
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.76, -0.86), (0.84, 1.39)),
                ("A", "DISK", (-2.07, 2.18), (1.13, 1.13)),
                ("B", "DISK", (-0.08, -0.17), (1.17, 1.17)),
                ("C", "DISK", (3.24, 1.07), (0.89, 0.89)),
                ("D", "DISK", (1.95, 2.42), (0.83, 0.83)),
                ("E", "DISK", (3.58, -1.24), (0.65, 0.65)),
                ("F", "DISK", (1.58, -2.50), (1.11, 1.11)),
                ("B1", "RECT", (0.00, 5.00), (5.50, 0.50)),
                ("B2", "RECT", (0.00, -5.00), (5.50, 0.50)),
                ("B3", "RECT", (-5.00, 0.00), (0.50, 5.50)),
                ("B4", "RECT", (5.00, 0.00), (0.50, 5.50))
                ]
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JF(40*X, 50*X, NT, reach_ap("C")),
                JF(70*X, 80*X, NT, reach_ap("F")),
                JG(50*X, 60*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B")),
                JG(0*X, 90*X, NT, avoid_ap("E")),
                JG(0*X, 90*X, NT, avoid_ap("B1")),
                JG(0*X, 90*X, NT, avoid_ap("B2")),
                JG(0*X, 90*X, NT, avoid_ap("B3")),
                JG(0*X, 90*X, NT, avoid_ap("B4")),
            ]))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "REACH_F", "REACH_D", "AVOID_B", "AVOID_E", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4"])
        
        elif args.stl_type == 21: # ant
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.55, 0.29), (0.72, 0.72)),
                ("A", "DISK", (-1.12, 2.39), (0.94, 0.94)),
                ("B", "DISK", (-0.21, 0.04), (1.12, 1.12)),
                ("C", "DISK", (2.90, 0.26), (0.88, 0.88)),
                ("D", "DISK", (2.83, 2.29), (0.88, 0.88)),
                ("E", "DISK", (1.02, 3.51), (0.74, 0.74)),
                ("F", "DISK", (2.48, -1.68), (0.82, 0.82)),
                ("G", "DISK", (-3.26, 2.41), (0.63, 0.63)),
                ("H", "DISK", (0.64, -2.32), (0.86, 0.86)),
                ("B1", "RECT", (0.00, 5.00), (5.50, 0.50)),
                ("B2", "RECT", (0.00, -5.00), (5.50, 0.50)),
                ("B3", "RECT", (-5.00, 0.00), (0.50, 5.50)),
                ("B4", "RECT", (5.00, 0.00), (0.50, 5.50))
            ], is_3d=IS_3D)
 
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 30*X, NT, reach_ap("A")), 
                JF(30*X, 50*X, NT, reach_ap("C")),
                JF(70*X, 80*X, NT, reach_ap("F")),
                JF(75*X, 88*X, NT, reach_ap("H")),
                JG(50*X, 60*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B")),
                JG(0*X, 90*X, NT, avoid_ap("E")),
                JG(0*X, 90*X, NT, avoid_ap("G")),
                JG(0*X, 90*X, NT, avoid_ap("B1")),
                JG(0*X, 90*X, NT, avoid_ap("B2")),
                JG(0*X, 90*X, NT, avoid_ap("B3")),
                JG(0*X, 90*X, NT, avoid_ap("B4")),
            ]))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A", "REACH_C", "REACH_F", "REACH_H", "REACH_D", "AVOID_B", "AVOID_E", "AVOID_G", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4"])
    
        elif args.stl_type==22: # ant
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("x", "RECT", (0.00, -2.55), (2.63, 0.57)),
                    ("A", "DISK", (-1.23, 2.82), (0.84, 0.84)),
                    ("B1", "RECT", (0.00, 5.00), (5.50, 0.50)),
                    ("B2", "RECT", (0.00, -5.00), (5.50, 0.50)),
                    ("B3", "RECT", (-5.00, 0.00), (0.50, 5.50)),
                    ("B4", "RECT", (5.00, 0.00), (0.50, 5.50)),
                    ("B5", "DISK", (0.05, 0.23), (1.41, 1.41))
                ]
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 7*X, NT, JAnd([
                JF(50*X, 85*X, NT, reach_ap("A")), 
                JG(0*X, 90*X, NT, avoid_ap("B5")),
                JG(0*X, 90*X, NT, avoid_ap("B1")),
                JG(0*X, 90*X, NT, avoid_ap("B2")),
                JG(0*X, 90*X, NT, avoid_ap("B3")),
                JG(0*X, 90*X, NT, avoid_ap("B4")),
            ]))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "AVOID_B5", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4"])
        
        else:
            raise NotImplementedError

    elif args.env == "drone":
        WALLS = [("W1", "CUBOID", (0.0, 0.0, 5.0), (6.0, 6.0, 1.0)),
                ("W2", "CUBOID", (0.0, 0.0, -5.0), (6.0, 6.0, 1.0)),
                ("W3", "CUBOID", (0.0, 5.0, 0.0), (6.0, 1.0, 6.0)),
                ("W4", "CUBOID", (0.0, -5.0, 0.0), (6.0, 1.0, 6.0)),
                ("W5", "CUBOID", (5.0, 0.0, 0.0), (1.0, 6.0, 6.0)),
                ("W6", "CUBOID", (-5.0, 0.0, 0.0), (1.0, 6.0, 6.0))]
        def make_wall_aps(_avoid_ap):
            return [
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W1")),
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W2")),
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W3")),
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W4")),
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W5")),
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W6")),
            ]
        WALL_AP_VARS = ["AVOID_W%d"%(wall_i+1) for wall_i in range(6)]
        
        if stl_type == 0:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "CUBOID",   (-3.0, -3.0, 1.0), (1.0, 1.0, 0.0)),
                ("A", "SPHERE", (3.0, 3.0, 3.0), (0.5, 0.5, 0.5)),
                ("B", "CUBOID", (0.0, 0.0, 3.0), (1.5, 1.5, 1.5)),
            ], is_3d=IS_3D)
            
            jax_stl = jstl.JaxAnd(
                jstl.JaxEventually(92*X, 100*X, NT, reach_ap("A")), 
                jstl.JaxAlways(0, 100*X, NT, avoid_ap("B")))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=["REACH_A", "AVOID_B"])
            
        elif stl_type == 13: # drone
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "CUBOID", (-2.79, -2.74, 1.0), (0.59, 0.61, 1.0)),
                ("A1", "DISK", (2.91, -2.70, 0.0), (1.55, 1.55, 5.0)),
                ("A2", "DISK", (0.50, 3.00, 0.0), (1.55, 1.55, 5.0)),
                ("B1", "CUBOID", (0.03, -2.68, 0.0), (1.21, 2.20, 5.0)),
            ]+WALLS, is_3d=IS_3D)            
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(0*X, 90*X, NT, reach_ap("A1")), 
                jstl.JaxEventually(40*X, 80*X, NT, reach_ap("A2")), 
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
            ]+make_wall_aps(avoid_ap))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "AVOID_B1"]+WALL_AP_VARS)
            
        elif stl_type == 14: # drone
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "CUBOID", (-2.8, -2.8, 0.0), (0.8, 0.8, 2.0)),
                ("A", "CUBOID", (2.50, 2.5, 0.0), (0.6, 0.6, 5.0)),
                ("B1", "DISK", (0.0, 0.0, 0.0), (2.4, 2.4, 5.0)),
            ]+WALLS, is_3d=IS_3D)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(10*X, 90*X, NT, reach_ap("A")), 
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
            ]+make_wall_aps(avoid_ap))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A", "AVOID_B1"] + WALL_AP_VARS)
            
        elif stl_type == 15: # drone
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "CUBOID", (-2.79, -2.74, 0.0), (0.59, 0.61, 1.0)),
                ("A1", "DISK", (2.91, -2.70, 0.0), (1.25, 1.25, 3.0)),
                ("A2", "SPHERE", (0.50, 3.00, 0.0), (0.85, 0.85, 0.85)),
                ("B1", "CUBOID", (0.03, -2.16, -2.0), (1.21, 2.72, 1.5)),
                ("A3", "SPHERE", (-2.79, 2.44, 0.0), (0.85, 0.85, 0.85))
            ]+WALLS, is_3d=IS_3D)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(0*X, 90*X, NT, reach_ap("A1")), 
                jstl.JaxEventually(40*X, 60*X, NT, jstl.JaxListAnd([
                    reach_ap("A2"), 
                    jstl.JaxEventually(15*X, 30*X, NT, jstl.JaxAlways(0*X, 5*X, NT, reach_ap("A3")))
                ])),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
            ]+make_wall_aps(avoid_ap))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "REACH_A3", "AVOID_B1"] + WALL_AP_VARS)
        
        elif stl_type == 16: # drone
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "CUBOID", (-3.23, -3.10, 0.0), (0.37, 0.38, 1.0)),
                ("A1", "DISK", (-1.44, -3.04, 0.0), (0.85, 0.85, 4.0)),
                ("A2", "CUBOID", (3.10, -2.88, 0.0), (0.43, 0.75, 3.0)),
                ("A3", "CUBOID", (3.12, 2.66, 0.0), (0.65, 0.61, 3.0)),
                ("A4", "DISK", (-3.17, 2.45, 0.0), (0.55, 0.55, 2.55)),
                ("B1", "CUBOID", (1.87, -3.19, 3.0), (0.41, 1.13, 1.0)),
                ("B6", "DISK", (-2.49, 0.01, 3.0), (1.47, 1.47, 2.47)),
                ("B7", "CUBOID", (-0.10, 3.51, 3.0), (0.41, 1.06, 2.0)),
                ("B8", "CUBOID", (-0.89, 0.03, 3.0), (1.02, 0.65, 3.0)),
                ("B9", "CUBOID", (3.36, 0.12, 3.0), (0.92, 0.65, 1.0))
                ]+WALLS, is_3d=IS_3D)
            
            jax_stl = JAnd([
                JF(25*X, 30*X, NT,
                    JAnd([
                        reach_ap("A1"),
                        JF(20*X, 28*X, NT, 
                            JAnd([
                                JG(0*X, 5*X, NT, reach_ap("A2")),
                                JAnd([
                                    JF(10*X, 30*X, NT, JG(0*X, 5*X, NT, reach_ap("A3"))),
                                    JF(10*X, 30*X, NT, JG(0*X, 10*X, NT, reach_ap("A4")))
                                ])
                            ])
                        )
                    ])
                ), 
                JG(0*X, 100*X, NT, avoid_ap("B1")),
                JG(0*X, 100*X, NT, avoid_ap("B6")),
                JG(0*X, 100*X, NT, avoid_ap("B7")),
                JG(0*X, 100*X, NT, avoid_ap("B8")),
                JG(0*X, 100*X, NT, avoid_ap("B9")),
            ]+make_wall_aps(avoid_ap))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "REACH_A3", "REACH_A4", 
                     "AVOID_B1", "AVOID_B6", "AVOID_B7", "AVOID_B8", "AVOID_B9",] + WALL_AP_VARS)
        
        elif stl_type == 17: # drone
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("x", "CUBOID", (-2.72, -1.00, 0.0), (0.37, 0.38, 1.0)),
                    ("K1", "CUBOID", (-3.17, 2.16, 0.0), (0.37, 0.38, 5.0)),
                    ("K2", "CUBOID", (-1.59, 2.17, 0.0), (0.37, 0.38, 5.0)),
                    ("K3", "CUBOID", (2.17, -3.08, 0.0), (0.37, 0.38, 5.0)),
                    ("D1", "CUBOID", (-0.04, -2.92, 0.0), (0.37, 1.20, 5.0)),
                    ("D2", "CUBOID", (2.20, -0.94, 0.0), (1.96, 0.40, 5.0)),
                    ("D3", "CUBOID", (2.21, 0.16, 0.0), (1.97, 0.40, 5.0)),
                    ("G", "CUBOID", (1.21, 3.08, 0.0), (0.37, 0.38, 5.0)),
                    ("B5", "CUBOID", (-0.04, 1.40, 1.5), (0.56, 3.52, 3.0))
                ]+WALLS, is_3d=IS_3D)
            
            jax_stl = JAnd([
                JU(0*X, 100*X, NT, avoid_ap("D1"), reach_ap("K1")),
                JU(0*X, 100*X, NT, avoid_ap("D2"), reach_ap("K2")),
                JU(0*X, 100*X, NT, avoid_ap("D3"), reach_ap("K3")),
                JF(80*X, 90*X, NT, JG(0*X, 5*X, NT, reach_ap("G"))),
                JG(0*X, 100*X, NT, avoid_ap("B5")),
            ]+make_wall_aps(avoid_ap))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                [
                "REACH_K1", "REACH_K2", "REACH_K3", "REACH_G", 
                "AVOID_D1", "AVOID_D2", "AVOID_D3", 
                "AVOID_B5", 
                ]+WALL_AP_VARS)
            
        elif args.stl_type==18: # drone
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("x", "CUBOID", (-2.53, -2.53, 0.0), (0.96, 0.96, 1.0)),
                    ("A", "DISK", (-1.10, 3.16, 0.0), (0.50, 0.50, 4.0)),
                    ("C", "DISK", (3.27, -1.10, 0.0), (0.50, 0.50, 4.0)),
                    ("B5", "DISK", (0.00, 0.00, 0.0), (1.50, 1.50, 4.0)),
                ]+WALLS
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JG(60*X, 80*X, NT, reach_ap("C")),
                JG(0*X, 90*X, NT, avoid_ap("B5")),
            ]+make_wall_aps(avoid_ap)))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "AVOID_B5"]+WALL_AP_VARS)
            
        elif args.stl_type==19: # drone
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "CUBOID", (-2.53, -2.53, 0.0), (0.96, 0.96, 1.0)),
                ("A", "DISK", (-2.30, 2.72, 0.0), (0.50, 0.50, 5.0)),
                ("C", "DISK", (2.51, 2.38, 0.0), (0.50, 0.50, 5.0)),
                ("D", "DISK", (2.38, -1.86, 0.0), (0.50, 0.50, 5.0)),
                ("B0", "CUBOID", (0.10, -0.10, 0.0), (2.44, 0.66, 5.0)),
                ("B5", "CUBOID", (0.09, -0.03, 0.0), (0.73, 2.37, 5.0))
                ]+WALLS
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JF(40*X, 60*X, NT, reach_ap("C")),
                JG(70*X, 80*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B5")),
                JG(0*X, 90*X, NT, avoid_ap("B0")),
            ]+make_wall_aps(avoid_ap)))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "REACH_D", "AVOID_B5", "AVOID_B0"]+WALL_AP_VARS)

        elif args.stl_type==20: # drone
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "CUBOID", (-2.80, -1.12, 0.0), (0.60, 0.93, 1.0)),
                ("A", "DISK", (-2.56, 2.16, 0.0), (0.50, 0.50, 5.0)),
                ("B", "DISK", (0.00, 0.00, 0.0), (1.50, 1.50, 5.0)),
                ("C", "DISK", (2.91, 1.27, 0.0), (0.50, 0.50, 5.0)),
                ("D", "DISK", (0.19, 3.02, 0.0), (0.50, 0.50, 5.0)),
                ("E", "DISK", (2.56, -1.88, 0.0), (0.65, 0.65, 5.0)),
                ("F", "DISK", (-0.26, -2.99, 0.0), (0.50, 0.50, 5.0)),
                ]+WALLS
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JF(40*X, 50*X, NT, reach_ap("C")),
                JF(70*X, 80*X, NT, reach_ap("F")),
                JG(50*X, 60*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B")),
                JG(0*X, 90*X, NT, avoid_ap("E")),
            ]+make_wall_aps(avoid_ap)))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "REACH_F", "REACH_D", "AVOID_B", "AVOID_E"]+WALL_AP_VARS)
        
        elif args.stl_type==21: # drone
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "CUBOID", (-2.72, -2.72, 0.0), (0.72, 0.72, 1.0)),
                ("A", "DISK", (-1.97, 3.10, 0.0), (0.50, 0.50, 5.0)),
                ("B", "DISK", (0.00, 0.00, 0.0), (1.50, 1.50, 5.0)),
                ("C", "DISK", (3.16, -0.99, 0.0), (0.50, 0.50, 5.0)),
                ("D", "DISK", (3.00, 2.16, 0.0), (0.50, 0.50, 5.0)),
                ("E", "DISK", (0.81, 2.88, 0.0), (0.67, 0.67, 5.0)),
                ("F", "DISK", (1.59, -2.49, 0.0), (0.50, 0.50, 5.0)),
                ("G", "DISK", (-3.00, 0.50, 0.0), (0.30, 0.30, 5.0)),
                ("H", "DISK", (-0.60, -3.09, 0.0), (0.50, 0.50, 5.0)),
            ]+WALLS, is_3d=IS_3D)
 
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 30*X, NT, reach_ap("A")), 
                JF(30*X, 50*X, NT, reach_ap("C")),
                JF(70*X, 80*X, NT, reach_ap("F")),
                JF(75*X, 88*X, NT, reach_ap("H")),
                JG(50*X, 60*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B")),
                JG(0*X, 90*X, NT, avoid_ap("E")),
                JG(0*X, 90*X, NT, avoid_ap("G")),
            ]+make_wall_aps(avoid_ap)))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A", "REACH_C", "REACH_F", "REACH_H", "REACH_D", "AVOID_B", "AVOID_E", "AVOID_G"]+WALL_AP_VARS)
    
        elif args.stl_type == 22: # drone
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("x", "CUBOID", (0.00, -2.55, 0.0), (2.63, 0.57, 1.0)),
                    ("A", "DISK", (-1.79, 2.75, 0.0), (0.50, 0.50, 5.0)),
                    ("B5", "DISK", (0.05, 0.23, 0.0), (1.41, 1.41, 5.0))
                ]+WALLS
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 7*X, NT, JAnd([
                JF(50*X, 85*X, NT, reach_ap("A")), 
                JG(0*X, 90*X, NT, avoid_ap("B5")),
            ]+make_wall_aps(avoid_ap)))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "AVOID_B5"]+WALL_AP_VARS)
        
        else:
            raise NotImplementedError
    
    elif args.env=="panda":
        WALLS = [("W1", "CUBOID", (0.0, 0.0, 2.0), (2.0, 2.0, 1.0)),
                ("W2", "CUBOID", (0.0, 0.0, -1.5), (2.0, 2.0, 1.0)),
                ("W3", "CUBOID", (0.0, 2.0, 0.0), (2.0, 1.0, 2.0)),
                ("W4", "CUBOID", (0.0, -2.0, 0.0), (2.0, 1.0, 2.0)),
                ("W5", "CUBOID", (2.0, 0.0, 0.0), (1.0, 2.0, 2.0)),
                ("W6", "CUBOID", (-2.0, 0.0, 0.0), (1.0, 2.0, 2.0))]
        def make_wall_aps(_avoid_ap):
            return [
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W1")),
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W2")),
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W3")),
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W4")),
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W5")),
                jstl.JaxAlways(0*X, 100*X, NT, _avoid_ap("W6")),
            ]
        WALL_AP_VARS = ["AVOID_W%d"%(wall_i+1) for wall_i in range(6)]
        
        fkee = lambda qq: scene_utils.forward_kinematics(qq)[-1]
        if stl_type == 0:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "CUBOID",   (0.0, 0.0, 0.0), (0.8, 0.6, 0.05)),
                ("A", "SPHERE", (0.3, 0.15, 0.0), (0.1, 0.1, 0.0)),
                ("B", "SPHERE", (-0.1, -0.27, 0.0), (0.12, 0.05, 0.0)),
            ], is_3d=IS_3D, proc_x_fn=fkee)
            
            jax_stl = jstl.JaxAnd(
                jstl.JaxEventually(92*X, 100*X, NT, reach_ap("A")), 
                jstl.JaxAlways(0, 100*X, NT, avoid_ap("B")))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=["REACH_A", "AVOID_B"])
            
        elif stl_type == 13: # panda
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("A1", "DISK", (0.4, -0.170, 0.0), (0.15, 0.15, 0.2)),
                ("A2", "DISK", (0.150, 0.500, 0.0), (0.15, 0.15, 0.2)),
                ("B1", "CUBOID", (-0.1, -0.168, 0.0), (0.10, 0.30, 0.3)),
                ("B2", "DISK", (0.250, 0.250, 0.5), (0.3, 0.3, 0.2)),
            ]+WALLS, is_3d=IS_3D, proc_x_fn=fkee)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(0*X, 90*X, NT, reach_ap("A1")), 
                jstl.JaxEventually(40*X, 80*X, NT, reach_ap("A2")), 
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B2")),
                ]+make_wall_aps(avoid_ap))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A1", "REACH_A2", "AVOID_B1", "AVOID_B2"]+WALL_AP_VARS)            
        
        elif stl_type == 14: # panda
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("A", "CUBOID", (0.250, 0.25, 0.0), (0.06, 0.06, 0.1)),
                ("B1", "DISK", (0.0, 0.0, 0.0), (0.24, 0.24, 0.5)),
                ("B2", "DISK", (0.250, 0.250, 0.5), (0.4, 0.4, 0.2)),
            ]+WALLS, is_3d=IS_3D, proc_x_fn=fkee)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(10*X, 90*X, NT, reach_ap("A")), 
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B2")),
            ]+make_wall_aps(avoid_ap))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A", "AVOID_B1", "AVOID_B2"] + WALL_AP_VARS)
        
        elif stl_type == 15: # panda
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("A1", "DISK", (0.291, -0.270, 0.0), (0.125, 0.125, 0.3)),
                ("A2", "SPHERE", (0.050, 0.300, 0.0), (0.085, 0.085, 0.085)),
                ("B1", "CUBOID", (0.03, -0.216, -0.20), (0.121, 0.272, 0.15)),
                ("A3", "SPHERE", (-0.279, 0.244, 0.0), (0.085, 0.085, 0.085))
            ]+WALLS, is_3d=IS_3D, proc_x_fn=fkee)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(0*X, 90*X, NT, reach_ap("A1")), 
                jstl.JaxEventually(40*X, 60*X, NT, jstl.JaxListAnd([
                    reach_ap("A2"), 
                    jstl.JaxEventually(15*X, 30*X, NT, jstl.JaxAlways(0*X, 5*X, NT, reach_ap("A3")))
                ])),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
            ]+make_wall_aps(avoid_ap))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "REACH_A3", "AVOID_B1"] + WALL_AP_VARS)
        
        elif stl_type == 16: # panda
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("A1", "DISK", (-0.144, -0.304, 0.0), (0.085, 0.085, 0.4)),
                ("A2", "CUBOID", (0.310, -0.288, 0.0), (0.043, 0.075, 0.3)),
                ("A3", "CUBOID", (0.312, 0.266, 0.0), (0.065, 0.061, 0.3)),
                ("A4", "DISK", (-0.317, 0.245, 0.0), (0.055, 0.055, 0.255)),
                ("B1", "CUBOID", (0.187, -0.319, 0.30), (0.041, 0.113, 0.1)),
                ("B6", "DISK", (-0.249, 0.01, 0.30), (0.147, 0.147, 0.247)),
                ("B7", "CUBOID", (-0.010, 0.351, 0.30), (0.041, 0.106, 0.20)),
                ("B8", "CUBOID", (-0.089, 0.03, 0.3), (0.102, 0.065, 0.30)),
                ("B9", "CUBOID", (0.336, 0.012, 0.30), (0.092, 0.065, 0.10))
                ]+WALLS, is_3d=IS_3D, proc_x_fn=fkee)
            
            jax_stl = JAnd([
                JF(25*X, 30*X, NT,   # 5 20
                    JAnd([
                        reach_ap("A1"),
                        JF(20*X, 28*X, NT, 
                            JAnd([
                                JG(0*X, 5*X, NT, reach_ap("A2")),
                                JAnd([
                                    JF(10*X, 30*X, NT, JG(0*X, 5*X, NT, reach_ap("A3"))),
                                    JF(10*X, 30*X, NT, JG(0*X, 10*X, NT, reach_ap("A4")))
                                ])
                            ])
                        )
                    ])
                ), 
                JG(0*X, 100*X, NT, avoid_ap("B1")),
                JG(0*X, 100*X, NT, avoid_ap("B6")),
                JG(0*X, 100*X, NT, avoid_ap("B7")),
                JG(0*X, 100*X, NT, avoid_ap("B8")),
                JG(0*X, 100*X, NT, avoid_ap("B9")),
            ]+make_wall_aps(avoid_ap))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "REACH_A3", "REACH_A4", 
                     "AVOID_B1", "AVOID_B6", "AVOID_B7", "AVOID_B8", "AVOID_B9",] + WALL_AP_VARS)
            
        elif stl_type == 17: # panda
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("K1", "CUBOID", (0.277, 0.216, 0.0), (0.067, 0.068, 0.2)),
                    ("K2", "CUBOID", (0.159, -0.117, 0.0), (0.067, 0.068, 0.2)),
                    ("K3", "CUBOID", (-0.217, -0.308, 0.0), (0.067, 0.068, 0.2)),
                    ("D1", "CUBOID", (0.004, -0.292, 0.0), (0.037, 0.120, 0.35)),
                    ("D2", "CUBOID", (-0.220, -0.094, 0.0), (0.196, 0.040, 0.35)),
                    ("D3", "CUBOID", (-0.221, 0.016, 0.0), (0.197, 0.040, 0.35)),
                    ("G", "CUBOID", (-0.181, 0.258, 0.0), (0.067, 0.068, 0.30)),
                    ("B5", "CUBOID", (0.004, 0.140, 0.15), (0.056, 0.352, 0.3)),
                    ("B1", "CUBOID", (0.0, 0.45, 0.18), (0.5, 0.07, 0.2)),
                    ("B2", "CUBOID", (0.0, -0.45, 0.18), (0.5, 0.07, 0.2)),
                    ("B3", "CUBOID", (0.45, 0.0, 0.18), (0.07, 0.5, 0.2)),
                    ("B4", "CUBOID", (-0.45, 0.0, 0.18), (0.07, 0.5, 0.2)),
                ]+WALLS, is_3d=IS_3D, proc_x_fn=fkee)
            
            jax_stl = JAnd([
                JU(0*X, 100*X, NT, avoid_ap("D1"), reach_ap("K1")),
                JU(0*X, 100*X, NT, avoid_ap("D2"), reach_ap("K2")),
                JU(0*X, 100*X, NT, avoid_ap("D3"), reach_ap("K3")),
                JF(80*X, 90*X, NT, JG(0*X, 5*X, NT, reach_ap("G"))),
                JG(0*X, 100*X, NT, avoid_ap("B5")),
                JG(0*X, 100*X, NT, avoid_ap("B1")),
                JG(0*X, 100*X, NT, avoid_ap("B2")),
                JG(0*X, 100*X, NT, avoid_ap("B3")),
                JG(0*X, 100*X, NT, avoid_ap("B4")),
            ]+make_wall_aps(avoid_ap))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                [
                "REACH_K1", "REACH_K2", "REACH_K3", "REACH_G", "AVOID_D1", "AVOID_D2", 
                "AVOID_D3", "AVOID_B5", "AVOID_B1","AVOID_B2","AVOID_B3","AVOID_B4",
                ]+WALL_AP_VARS)
            
        elif stl_type == 18: # panda
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("A", "DISK", (-0.110, 0.316, 0.0), (0.12, 0.120, 0.2)),
                    ("C", "DISK", (0.327, -0.110, 0.0), (0.120, 0.120, 0.2)),
                    ("B5", "DISK", (0.05, 0.05, 0.0), (0.150, 0.150, 0.4)),
                ]+WALLS
            , is_3d=IS_3D, proc_x_fn=fkee)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JG(60*X, 80*X, NT, reach_ap("C")),
                JG(0*X, 90*X, NT, avoid_ap("B5")),
            ]+make_wall_aps(avoid_ap)))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "AVOID_B5"]+WALL_AP_VARS)
        
        elif stl_type == 19: # panda
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("A", "DISK", (-0.230, 0.272, 0.0), (0.080, 0.080, 0.15)),
                ("C", "DISK", (0.251, 0.238, 0.0), (0.080, 0.080, 0.15)),
                ("D", "DISK", (0.238, -0.186, 0.0), (0.080, 0.080, 0.15)),
                ("B0", "CUBOID", (0.010, -0.010, 0.0), (0.344, 0.066, 0.40)),
                ("B5", "CUBOID", (0.009, -0.003, 0.0), (0.073, 0.337, 0.40))
                ]+WALLS
            , is_3d=IS_3D, proc_x_fn=fkee)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JF(40*X, 60*X, NT, reach_ap("C")),
                JG(70*X, 80*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B5")),
                JG(0*X, 90*X, NT, avoid_ap("B0")),
            ]+make_wall_aps(avoid_ap)))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "REACH_D", "AVOID_B5", "AVOID_B0"]+WALL_AP_VARS)
        
        elif stl_type == 20: # panda
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("A", "DISK", (-0.256, 0.216, 0.0), (0.10, 0.10, 0.25)),
                ("B", "DISK", (0.00, 0.00, 0.0), (0.130, 0.130, 0.18)),
                ("C", "DISK", (0.291, 0.127, 0.0), (0.090, 0.090, 0.25)),
                ("D", "DISK", (0.019, 0.302, 0.0), (0.090, 0.090, 0.25)),
                ("E", "DISK", (0.256, -0.188, 0.0), (0.065, 0.065, 0.25)),
                ("F", "DISK", (-0.026, -0.299, 0.0), (0.090, 0.090, 0.25)),
                ]+WALLS
            , is_3d=IS_3D, proc_x_fn=fkee)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JF(40*X, 50*X, NT, reach_ap("C")),
                JF(70*X, 80*X, NT, reach_ap("F")),
                JG(50*X, 60*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B")),
                JG(0*X, 90*X, NT, avoid_ap("E")),
            ]+make_wall_aps(avoid_ap)))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "REACH_F", "REACH_D", "AVOID_B", "AVOID_E"]+WALL_AP_VARS)
        
        elif stl_type == 21: # panda
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("A", "DISK", (-0.197, 0.310, 0.0), (0.050, 0.050, 0.50)),
                ("B", "DISK", (0.00, 0.00, 0.0), (0.150, 0.150, 0.50)),
                ("C", "DISK", (0.316, -0.099, 0.0), (0.050, 0.050, 0.50)),
                ("D", "DISK", (0.300, 0.216, 0.0), (0.050, 0.050, 0.50)),
                ("E", "DISK", (0.081, 0.288, 0.0), (0.067, 0.067, 0.50)),
                ("F", "DISK", (0.159, -0.249, 0.0), (0.050, 0.050, 0.50)),
                ("G", "DISK", (-0.300, 0.050, 0.0), (0.030, 0.030, 0.50)),
                ("H", "DISK", (-0.060, -0.309, 0.0), (0.050, 0.050, 0.50)),
            ]+WALLS, is_3d=IS_3D, proc_x_fn=fkee)
 
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 30*X, NT, reach_ap("A")), 
                JF(30*X, 50*X, NT, reach_ap("C")),
                JF(70*X, 80*X, NT, reach_ap("F")),
                JF(75*X, 88*X, NT, reach_ap("H")),
                JG(50*X, 60*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B")),
                JG(0*X, 90*X, NT, avoid_ap("E")),
                JG(0*X, 90*X, NT, avoid_ap("G")),
            ]+make_wall_aps(avoid_ap)))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A", "REACH_C", "REACH_F", "REACH_H", "REACH_D", "AVOID_B", "AVOID_E", "AVOID_G"]+WALL_AP_VARS)

        elif stl_type == 22: # panda
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("A", "DISK", (-0.179, 0.275, 0.0), (0.050, 0.050, 0.20)),
                    ("B5", "DISK", (0.285, 0.223, 0.0), (0.281, 0.281, 0.40))
                ]+WALLS
            , is_3d=IS_3D, proc_x_fn=fkee)
            
            jax_stl = JF(5*X, 7*X, NT, JAnd([
                JF(50*X, 85*X, NT, reach_ap("A")), 
                JG(0*X, 90*X, NT, avoid_ap("B5")),
            ]+make_wall_aps(avoid_ap)))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "AVOID_B5"]+WALL_AP_VARS)
        
        else:
            raise NotImplementedError
    
    else:
        if stl_type == 0:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-3.0, -3.0), (1.0, 1.0)),
                ("A", "DISK", (3.0, 3.0), (0.3, 0.3)),
                ("B", "DISK", (0.0, 0.0), (1.5, 1.5)),
            ], is_3d=IS_3D)
            jax_stl = jstl.JaxAnd(
                jstl.JaxEventually(30*X, 100*X, NT, reach_ap("A")), 
                jstl.JaxAlways(0, 100*X, NT, avoid_ap("B")))
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=["REACH_A", "AVOID_B"])
        
        elif stl_type == 13: # 2tvar, good example
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.79, -2.74), (0.59, 0.61)),
                ("A1", "DISK", (2.91, -2.70), (0.55, 0.55)),
                ("A2", "DISK", (0.50, 3.00), (0.55, 0.55)),
                ("B1", "RECT", (0.03, -2.68), (1.21, 2.20)),
                ("B2", "RECT", (-0.01, 4.39), (4.96, 0.56)),
                ("B3", "RECT", (0.02, -4.39), (4.96, 0.56)),
                ("B4", "RECT", (-4.42, 0.01), (0.56, 4.94)),
                ("B5", "RECT", (4.45, 0.02), (0.56, 4.94))
            ], is_3d=IS_3D)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(0*X, 90*X, NT, reach_ap("A1")), 
                jstl.JaxEventually(40*X, 80*X, NT, reach_ap("A2")), 
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B2")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B3")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B4")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B5")),
            ])
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4", "AVOID_B5",])
        
        elif stl_type == 14: # 1 tvar, simple case
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.8, -2.8), (0.8, 0.8)),
                ("A", "RECT", (2.50, 2.5), (0.6, 0.6)),
                ("B1", "DISK", (0.0, 0.0), (2.4, 2.4)),
                ("B2", "RECT", (-0.01, 4.39), (4.96, 0.56)),
                ("B3", "RECT", (0.02, -4.39), (4.96, 0.56)),
                ("B4", "RECT", (-4.42, 0.01), (0.56, 4.94)),
                ("B5", "RECT", (4.45, 0.02), (0.56, 4.94)),
            ], is_3d=IS_3D)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(10*X, 90*X, NT, reach_ap("A")), 
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B2")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B3")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B4")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B5")),
            ])
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4", "AVOID_B5",])
        
        elif args.stl_type==15:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.79, -2.74), (0.59, 0.61)),
                ("A1", "DISK", (2.91, -2.70), (0.55, 0.55)),
                ("A2", "DISK", (0.50, 3.00), (0.55, 0.55)),
                ("B1", "RECT", (0.03, -2.16), (1.21, 2.72)),
                ("B2", "RECT", (-0.01, 4.39), (4.96, 0.56)),
                ("B3", "RECT", (0.02, -4.39), (4.96, 0.56)),
                ("B4", "RECT", (-4.42, 0.01), (0.56, 4.94)),
                ("B5", "RECT", (4.45, 0.02), (0.56, 4.94)),
                ("A3", "RECT", (-2.79, 2.44), (0.66, 0.67))
            ], is_3d=IS_3D)
            
            jax_stl = jstl.JaxListAnd([
                jstl.JaxEventually(0*X, 90*X, NT, reach_ap("A1")), 
                jstl.JaxEventually(40*X, 80*X, NT, jstl.JaxListAnd([
                    reach_ap("A2"), 
                    jstl.JaxEventually(10*X, 20*X, NT, jstl.JaxAlways(0*X, 10*X, NT, reach_ap("A3")))
                ])),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B1")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B2")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B3")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B4")),
                jstl.JaxAlways(0*X, 100*X, NT, avoid_ap("B5")),
            ])
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "REACH_A3", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4", "AVOID_B5",])
        
        elif args.stl_type==16:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-3.23, -3.10), (0.37, 0.38)),
                ("A1", "DISK", (0.34, -3.04), (0.55, 0.55)),
                ("A2", "RECT", (3.10, -2.88), (0.43, 0.75)),
                ("A3", "RECT", (3.12, 2.66), (0.65, 0.61)),
                ("A4", "DISK", (-3.17, 2.45), (0.55, 0.55)),
                ("B1", "RECT", (1.87, -3.19), (0.41, 1.13)),
                ("B2", "RECT", (-0.01, 4.39), (4.96, 0.56)),
                ("B3", "RECT", (0.02, -4.39), (4.96, 0.56)),
                ("B4", "RECT", (-4.42, 0.01), (0.56, 4.94)),
                ("B5", "RECT", (4.45, 0.02), (0.56, 4.94)),
                ("B6", "DISK", (-2.49, 0.01), (1.47, 1.47)),
                ("B7", "RECT", (-0.10, 3.51), (0.41, 1.06)),
                ("B8", "RECT", (-0.89, 0.03), (1.02, 0.65)),
                ("B9", "RECT", (3.36, 0.12), (0.92, 0.65))
            ], is_3d=IS_3D)
            
            jax_stl = JAnd([
                JF(5*X, 20*X, NT, 
                    JAnd([
                        reach_ap("A1"),
                        JF(10*X, 20*X, NT, 
                            JAnd([
                                JG(0*X, 5*X, NT, reach_ap("A2")),
                                JAnd([
                                    JF(10*X, 30*X, NT, JG(0*X, 5*X, NT, reach_ap("A3"))),
                                    JF(10*X, 30*X, NT, JG(0*X, 10*X, NT, reach_ap("A4")))
                                ])
                            ])
                        )
                    ])
                ), 
                JG(0*X, 100*X, NT, avoid_ap("B1")),
                JG(0*X, 100*X, NT, avoid_ap("B2")),
                JG(0*X, 100*X, NT, avoid_ap("B3")),
                JG(0*X, 100*X, NT, avoid_ap("B4")),
                JG(0*X, 100*X, NT, avoid_ap("B5")),
                JG(0*X, 100*X, NT, avoid_ap("B6")),
                JG(0*X, 100*X, NT, avoid_ap("B7")),
                JG(0*X, 100*X, NT, avoid_ap("B8")),
                JG(0*X, 100*X, NT, avoid_ap("B9")),
            ])
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A1", "REACH_A2", "REACH_A3", "REACH_A4", 
                     "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4", "AVOID_B5",
                     "AVOID_B6", "AVOID_B7", "AVOID_B8", "AVOID_B9",])
        
        elif args.stl_type==17:    
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("x", "RECT", (-2.72, -1.00), (0.37, 0.38)),
                    ("K1", "RECT", (-3.17, 2.16), (0.37, 0.38)),
                    ("K2", "RECT", (-1.59, 2.17), (0.37, 0.38)),
                    ("K3", "RECT", (2.17, -3.08), (0.37, 0.38)),
                    ("D1", "RECT", (-0.04, -2.92), (0.37, 1.20)),
                    ("D2", "RECT", (2.20, -0.94), (1.96, 0.40)),
                    ("D3", "RECT", (2.21, 0.16), (1.97, 0.40)),
                    ("G", "RECT", (1.21, 3.08), (0.37, 0.38)),
                    ("B1", "RECT", (4.45, 0.03), (0.56, 4.94)),
                    ("B2", "RECT", (-0.01, 4.39), (4.96, 0.56)),
                    ("B3", "RECT", (0.02, -4.39), (4.96, 0.56)),
                    ("B4", "RECT", (-4.42, 0.01), (0.56, 4.94)),
                    ("B5", "RECT", (-0.04, 1.40), (0.56, 3.52))
                ]
            , is_3d=IS_3D)
            
            jax_stl = JAnd([    
                JU(0*X, 100*X, NT, avoid_ap("D1"), reach_ap("K1")),
                JU(0*X, 100*X, NT, avoid_ap("D2"), reach_ap("K2")),
                JU(0*X, 100*X, NT, avoid_ap("D3"), reach_ap("K3")),
                JF(80*X, 90*X, NT, JG(0*X, 5*X, NT, reach_ap("G"))),
                JG(0*X, 100*X, NT, avoid_ap("B1")),
                JG(0*X, 100*X, NT, avoid_ap("B2")),
                JG(0*X, 100*X, NT, avoid_ap("B3")),
                JG(0*X, 100*X, NT, avoid_ap("B4")),
                JG(0*X, 100*X, NT, avoid_ap("B5")),
            ])
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    [
                        "REACH_K1", "REACH_K2", "REACH_K3", "REACH_G", 
                        "AVOID_D1", "AVOID_D2", "AVOID_D3", "AVOID_B1", 
                        "AVOID_B2", "AVOID_B3", "AVOID_B4", "AVOID_B5"
                    ])
    
        elif args.stl_type==18:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("x", "RECT", (-2.53, -2.53), (0.96, 0.96)),
                    ("A", "DISK", (-1.10, 3.16), (0.50, 0.50)),
                    ("C", "DISK", (3.27, -1.10), (0.50, 0.50)),
                    ("B1", "RECT", (4.45, 0.03), (0.56, 4.94)),
                    ("B2", "RECT", (-0.01, 4.39), (4.96, 0.56)),
                    ("B3", "RECT", (0.02, -4.39), (4.96, 0.56)),
                    ("B4", "RECT", (-4.42, 0.01), (0.56, 4.94)),
                    ("B5", "DISK", (0.00, 0.00), (1.50, 1.50)),
                ]
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JG(60*X, 80*X, NT, reach_ap("C")),
                JG(0*X, 90*X, NT, avoid_ap("B5")),
                JG(0*X, 90*X, NT, avoid_ap("B1")),
                JG(0*X, 90*X, NT, avoid_ap("B2")),
                JG(0*X, 90*X, NT, avoid_ap("B3")),
                JG(0*X, 90*X, NT, avoid_ap("B4")),
            ]))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "AVOID_B5", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4"])
        
        elif args.stl_type==19:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.53, -2.53), (0.96, 0.96)),
                ("A", "DISK", (-2.30, 2.72), (0.50, 0.50)),
                ("C", "DISK", (2.51, 2.38), (0.50, 0.50)),
                ("D", "DISK", (2.38, -1.86), (0.50, 0.50)),
                ("B0", "RECT", (0.10, -0.10), (2.44, 0.66)),
                ("B1", "RECT", (4.45, 0.03), (0.56, 4.94)),
                ("B2", "RECT", (-0.01, 4.39), (4.96, 0.56)),
                ("B3", "RECT", (0.02, -4.39), (4.96, 0.56)),
                ("B4", "RECT", (-4.42, 0.01), (0.56, 4.94)),
                ("B5", "RECT", (0.09, -0.03), (0.73, 2.37))
                ]
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JF(40*X, 60*X, NT, reach_ap("C")),
                JG(70*X, 80*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B5")),
                JG(0*X, 90*X, NT, avoid_ap("B0")),
                JG(0*X, 90*X, NT, avoid_ap("B1")),
                JG(0*X, 90*X, NT, avoid_ap("B2")),
                JG(0*X, 90*X, NT, avoid_ap("B3")),
                JG(0*X, 90*X, NT, avoid_ap("B4")),
            ]))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "REACH_D", "AVOID_B5", "AVOID_B0", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4"])

        elif args.stl_type==20:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.80, -1.12), (0.60, 0.93)),
                ("A", "DISK", (-2.56, 2.16), (0.50, 0.50)),
                ("B", "DISK", (0.00, 0.00), (1.50, 1.50)),
                ("C", "DISK", (2.91, 1.27), (0.50, 0.50)),
                ("D", "DISK", (0.19, 3.02), (0.50, 0.50)),
                ("E", "DISK", (2.56, -1.88), (0.65, 0.65)),
                ("F", "DISK", (-0.26, -2.99), (0.50, 0.50)),
                ("B1", "RECT", (4.45, 0.03), (0.56, 4.94)),
                ("B2", "RECT", (-0.01, 4.39), (4.96, 0.56)),
                ("B3", "RECT", (0.02, -4.39), (4.96, 0.56)),
                ("B4", "RECT", (-4.42, 0.01), (0.56, 4.94))
                ]
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 50*X, NT, reach_ap("A")), 
                JF(40*X, 50*X, NT, reach_ap("C")),
                JF(70*X, 80*X, NT, reach_ap("F")),
                JG(50*X, 60*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B")),
                JG(0*X, 90*X, NT, avoid_ap("E")),
                JG(0*X, 90*X, NT, avoid_ap("B1")),
                JG(0*X, 90*X, NT, avoid_ap("B2")),
                JG(0*X, 90*X, NT, avoid_ap("B3")),
                JG(0*X, 90*X, NT, avoid_ap("B4")),
            ]))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "REACH_C", "REACH_F", "REACH_D", "AVOID_B", "AVOID_E", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4"])
        
        elif args.stl_type == 21:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                ("x", "RECT", (-2.72, -2.72), (0.72, 0.72)),
                ("A", "DISK", (-1.97, 3.10), (0.50, 0.50)),
                ("B", "DISK", (0.00, 0.00), (1.50, 1.50)),
                ("C", "DISK", (3.16, -0.99), (0.50, 0.50)),
                ("D", "DISK", (3.00, 2.16), (0.50, 0.50)),
                ("E", "DISK", (0.81, 2.88), (0.67, 0.67)),
                ("F", "DISK", (1.59, -2.49), (0.50, 0.50)),
                ("G", "DISK", (-3.00, 0.50), (0.30, 0.30)),
                ("H", "DISK", (-0.60, -3.09), (0.50, 0.50)),
                ("B1", "RECT", (4.45, 0.03), (0.56, 4.94)),
                ("B2", "RECT", (-0.01, 4.39), (4.96, 0.56)),
                ("B3", "RECT", (0.02, -4.39), (4.96, 0.56)),
                ("B4", "RECT", (-4.42, 0.01), (0.56, 4.94))
            ], is_3d=IS_3D)
 
            jax_stl = JF(5*X, 10*X, NT, JAnd([
                JF(0*X, 30*X, NT, reach_ap("A")), 
                JF(30*X, 50*X, NT, reach_ap("C")),
                JF(70*X, 80*X, NT, reach_ap("F")),
                JF(75*X, 88*X, NT, reach_ap("H")),
                JG(50*X, 60*X, NT, reach_ap("D")),
                JG(0*X, 90*X, NT, avoid_ap("B")),
                JG(0*X, 90*X, NT, avoid_ap("E")),
                JG(0*X, 90*X, NT, avoid_ap("G")),
                JG(0*X, 90*X, NT, avoid_ap("B1")),
                JG(0*X, 90*X, NT, avoid_ap("B2")),
                JG(0*X, 90*X, NT, avoid_ap("B3")),
                JG(0*X, 90*X, NT, avoid_ap("B4")),
            ]))
            
            env_params, debug_info = update_with_tvars(env_params, jax_stl, AP_VAR_LIST=
                    ["REACH_A", "REACH_C", "REACH_F", "REACH_H", "REACH_D", "AVOID_B", "AVOID_E", "AVOID_G", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4"])
    
        elif args.stl_type==22:
            env_params, reach_ap, avoid_ap = setup_scene_and_aps(env_params, object_dict=[
                    ("x", "RECT", (0.00, -2.55), (2.63, 0.57)),
                    ("A", "DISK", (-1.79, 2.75), (0.50, 0.50)),
                    ("B1", "RECT", (4.45, 0.03), (0.56, 4.94)),
                    ("B2", "RECT", (-0.01, 4.39), (4.96, 0.56)),
                    ("B3", "RECT", (0.02, -4.39), (4.96, 0.56)),
                    ("B4", "RECT", (-4.42, 0.01), (0.56, 4.94)),
                    ("B5", "DISK", (0.05, 0.23), (1.41, 1.41))
                ]
            , is_3d=IS_3D)
            
            jax_stl = JF(5*X, 7*X, NT, JAnd([
                JF(50*X, 85*X, NT, reach_ap("A")), 
                JG(0*X, 90*X, NT, avoid_ap("B5")),
                JG(0*X, 90*X, NT, avoid_ap("B1")),
                JG(0*X, 90*X, NT, avoid_ap("B2")),
                JG(0*X, 90*X, NT, avoid_ap("B3")),
                JG(0*X, 90*X, NT, avoid_ap("B4")),
            ]))

            env_params, debug_info = update_with_tvars(env_params, jax_stl, 
                AP_VAR_LIST=["REACH_A", "AVOID_B5", "AVOID_B1", "AVOID_B2", "AVOID_B3", "AVOID_B4"])
        
    env_params = replace(env_params, n_dim=env_params.n_dim + env_params.n_tvar)
    
    # Generate AP_VALS_FUNC
    if args.env == "panda":
        fkee = lambda qq: scene_utils.forward_kinematics(qq)[-1]
        REACH, AVOID = scene_utils.make_reach_avoid_apis(env_params, is_3d=True, proc_x_fn=fkee, use_str=True)
    elif args.env == "drone":
        REACH, AVOID = scene_utils.make_reach_avoid_apis(env_params, is_3d=True, use_str=True)
    else:
        REACH, AVOID = scene_utils.make_reach_avoid_apis(env_params, use_str=True)
    AP_VAR_LIST = debug_info["AP_VAR_LIST"]
    def ap_vals_func(S):
        def REACH_(name):
            return REACH(S, name)
        def AVOID_(name):
            return AVOID(S, name)
        FUNC_dict = {"REACH": REACH_, "AVOID": AVOID_}
        return jnp.array([FUNC_dict[AP_STR[:5]](AP_STR[6:]) for AP_STR in AP_VAR_LIST])
    
    return env_params, jax_stl, ap_vals_func
