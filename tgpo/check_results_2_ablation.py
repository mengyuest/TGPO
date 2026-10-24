import os
import numpy as np
import tgpo.utils as utils

def nice_s(arr):
    return " ".join(["%.2f"%xx for xx in arr])

group_d={}
seeds = []

EXP_DIR="../" + utils.THE_EXP_ROOT_DIR + "/"

IGNORES = ["OBSOLETE", "ANT", "GOAL_ANT"]

START_NAME=""
END_NAME="NANANA"

LOAD_CACHE = False
CODE_NAME_LIST = ["axis", "bolt", "core", "dart"]


env_trans_d = {
    "linear":"0lin",
}

methods_trans_d = {
    "ours": "0ours",
}

start=True
end = False
dirs = sorted(os.listdir(EXP_DIR))
data_list=[]

for dd in dirs:
    if dd.startswith(START_NAME):
        start=True
    if start and not end and "DEBUG" not in dd:
        ignore_this_one = False
        include_this_one = False
        for ignore_key in IGNORES:
            if ignore_key in dd:
                ignore_this_one = True
        if ignore_this_one:
            continue
        for code_name in CODE_NAME_LIST:
            if code_name in dd:
                include_this_one = True
                break
        if include_this_one==False:
            continue
        data_path = os.path.join(EXP_DIR, dd, "results.npz")
        if os.path.exists(data_path):
            data = np.load(data_path, allow_pickle=True)['data'].item()
            data_list.append((dd, data))
    if dd.startswith(END_NAME):
        end=True
# env->method->stl_i
find_key_list=[
        "stl_acc_bayesian_one",
        "stl_acc_bayesian_critic", 
        "stl_acc_bayesian_sim",
        "stl_acc_topk_tvar_critic",
        "stl_acc_topk_tvar_sim",
        "stl_acc_samp_critic",
        ]

print(len(data_list))

metrics = {}
for item_i, (dname, item) in enumerate(data_list):    
    args = item['meta']['args']
    
    horizon = args.nt
    seed = args.seed
        
    if args.env != "linear":
        continue
    
    if args.method != "ours":
        continue
    
    if args.nt != 100:
        continue
    
    method_name = methods_trans_d[args.method]
    if args.oursB:
        method_name = "1oursB"
    
    abl_suffix = ""
    if (dname.split("_")[-1]).isnumeric()==False:
        if "ABL-" in dname:
            abl_suffix = "_" + dname.split("ABL-")[1]
        elif "abl0-" in dname:
            abl_suffix = "_" + dname.split("_abl0-")[-1]
        else:
            continue
    method_name +=  abl_suffix
    
    if seed not in seeds:
        seeds.append(seed)
    
    env_name = env_trans_d[args.env]
    if env_name not in metrics:
        metrics[env_name]={}
    
    if method_name not in metrics[env_name]:
        metrics[env_name][method_name] = {}

    if seed not in metrics[env_name][method_name]:
        metrics[env_name][method_name][seed] = {}

    stl_type = dname.split("_")[4]
    if stl_type not in metrics[env_name][method_name][seed]:
        metrics[env_name][method_name][seed][stl_type]={}
    else:
        print("!!!!here is an override for existing exp", dname)
        exit()
    di = metrics[env_name][method_name][seed][stl_type]
    
    di["train_acc"] = item["stl_rate"][-1]
    di["stl_acc_0"] = item["stl_acc_0"]
    di["stl_acc_sim"] = item["stl_acc_sim"]
    di["train"] = item["times"]["train"]
    di["stl_rate"] = item["stl_rate"]
    for key in find_key_list:
        if key in item:
            di[key] = item[key]
        else:
            di[key] = -1
    
    print("%04d %50s %10s %10s %d %02d %.4f %.4f %.4f"%(
        item_i, item["meta"]["exp_dir_full"], item["meta"]["env"], method_name, seed, item["meta"]["stl_type"], 
        di["train_acc"], di["stl_acc_0"], di["stl_acc_topk_tvar_critic"]))

trans_acc_keys = ["train", "test0", "test_sim", "bay_0", "bay_cri", "bay_sim", "topT_cri", "topT_sim", "samp_cri"]
seeds = [1007, 1008, 1009, 1010, 1011, 1012, 1013]
envs = sorted(set([kk.split("-")[-1] for kk in metrics]))
print(envs)

cnt=0
env="0lin"
viz_metrics={env: {}}
for mi, method in enumerate(metrics[env_name]):
    viz_metrics[env][method]={}
    n_stls = len(metrics[env_name][method])
    cnt+=1
    for seed in seeds:
        if seed not in metrics[env_name][method]:
            continue
        all_stls = list(metrics[env_name][method][seed].keys())
        if len(all_stls)!=10:
            print(all_stls)
            continue
        acc_keys = list([xx for xx in metrics[env_name][method][seed][all_stls[0]].keys() if xx != "train" and xx!= "stl_rate"])
        viz_metrics[env][method][seed]={}
        for stl_i in all_stls:
            if method in ["0ours","0ours_pureBay","0ours_mixBay"]:
                target_key = "stl_acc_samp_critic"
            elif "1oursB" in method or method in ['0ours_mixTvar', '0ours_pureTop', '0ours_bayTop']:
                target_key = "stl_acc_topk_tvar_critic"
            else:
                target_key = "stl_acc_sim"
                
            viz_metrics[env][method][seed][stl_i] = {
                "success rate": metrics[env][method][seed][stl_i][target_key],
                "train": metrics[env][method][seed][stl_i]["train"],
                "stl_rate": metrics[env][method][seed][stl_i]["stl_rate"],
            }
        viz_metrics[env][method][seed]["avg_test"] = np.mean([viz_metrics[env][method][seed][stl_i]["success rate"] for stl_i in all_stls])
        viz_metrics[env][method][seed]["avg_train"] = np.mean([viz_metrics[env][method][seed][stl_i]["stl_rate"][-1] for stl_i in all_stls])
        
        for key in acc_keys:
            metrics[env_name][method][seed]["avg_"+key] = \
                np.mean([metrics[env_name][method][seed][kk][key] for kk in all_stls])
            metrics[env_name][method][seed]["str_"+key] = \
                "".join(["1" if metrics[env_name][method][seed][kk][key]>0 else "O" for kk in sorted(all_stls)])
        if cnt==1:
            print("%-28s"%env, "TLEN", " ".join(["%21s"%xx for xx in trans_acc_keys]), )
            cnt += 1
        print("%-28s"%(method), seed, " ".join(["%9.4f(%10s)"%(metrics[env_name][method][seed]["avg_"+key], 
                                                    metrics[env_name][method][seed]["str_"+key]) for key in acc_keys]))

prev_seeds = list(seeds)

for mi, method in enumerate(metrics[env_name]):
    viz_metrics[env][method]["avg_train_mean"] = np.mean([viz_metrics[env][method][seed]["avg_train"] for seed in seeds])
    viz_metrics[env][method]["avg_train_std"] = np.std([viz_metrics[env][method][seed]["avg_train"] for seed in seeds])
    viz_metrics[env][method]["avg_test_mean"] = np.mean([viz_metrics[env][method][seed]["avg_test"] for seed in seeds])
    viz_metrics[env][method]["avg_test_std"] = np.std([viz_metrics[env][method][seed]["avg_test"] for seed in seeds])
print()


for env in viz_metrics:
    for method in viz_metrics[env]:
        print("%25s %.7f ±%.7f %.7f ±%.7f"%(method, 
                viz_metrics[env][method]["avg_train_mean"], 
                viz_metrics[env][method]["avg_train_std"], 
                viz_metrics[env][method]["avg_test_mean"],
                viz_metrics[env][method]["avg_test_std"],
                ))
