import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import tgpo.utils as utils

def nice_s(arr):
    return " ".join(["%.2f"%xx for xx in arr])

group_d={}

EXP_DIR="../" + utils.THE_EXP_ROOT_DIR + "/"

IGNORES = ["OBSOLETE", "ANT", "GOAL_ANT", "1car", "2arm", "3drone", "4ant", "ABL-", "abl0-", "dart"]

#AWS1-4
START_NAME=""
END_NAME="NANANA"

LOAD_FILES = True
CODE_NAME_LIST = ["axis", "bolt"]

env_trans_d = {
    "linear":"0lin",
}

methods_trans_d = {
    "ours": "0ours",
    # "ours": "1oursB",
    "grad": "2grad",
    "cem": "3cem",
    "tau-mdp": "4taumdp",
    "rnn": "5rnn",
    "f-mdp": "6fmdp",
}

if LOAD_FILES:
    start=True
    end = False
    dirs = sorted(os.listdir(EXP_DIR))
    data_list=[]

    for dd in dirs:
        # if dd.startswith(START_NAME):
        #     start=True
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

    horizons = []
    seeds = []
    print(len(data_list))
    valid_cnt = 0

    metrics = {}
    for item_i, (dname, item) in enumerate(data_list):    
        args = item['meta']['args']
        
        horizon = args.nt
        seed = args.seed
            
        if args.env != "linear":
            continue
        
        if seed not in seeds:
            seeds.append(seed)
        
        if args.nt > 100 and args.dt==0.2:
            continue
        
        if args.stl_type not in [18,19,20,21,22]:
            continue
        
        if dname.split("_")[-1].isnumeric()==False:
            last_word = dname.split("_")[-1]
            if "ABL" in last_word or "abl0" in last_word:
                continue
            
            elif last_word.startswith("nt")==False or last_word.split("nt")[1].isnumeric()==False:
                continue
        
        if horizon not in horizons:
            horizons.append(horizon)
        
        env_name = env_trans_d[args.env] # g0909-220139_axis_0lin_0ours_13
        if env_name not in metrics:
            metrics[env_name]={}
        
        method_name = methods_trans_d[args.method]
        if args.oursB:
            method_name = "1oursB"

        if method_name not in metrics[env_name]:
            metrics[env_name][method_name]={}
        
        if horizon not in metrics[env_name][method_name]:
            metrics[env_name][method_name][horizon]={}
        
        if seed not in metrics[env_name][method_name][horizon]:
            metrics[env_name][method_name][horizon][seed]={}
        
        stl_type = dname.split("_")[4]
        if stl_type not in metrics[env_name][method_name][horizon][seed]:
            metrics[env_name][method_name][horizon][seed][stl_type]={}
        else:
            print("already there", env_name, method_name, horizon, seed, stl_type, dname)
            raise NotImplementedError
        di = metrics[env_name][method_name][horizon][seed][stl_type]
        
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
        valid_cnt+=1
        print("%04d %04d %50s %8s %4s %10s %10s %02d %.4f %.4f %.4f"%(
            item_i, valid_cnt, item["meta"]["exp_dir_full"], horizon, seed, item["meta"]["env"], item["meta"]["method"], item["meta"]["stl_type"], 
            di["train_acc"], di["stl_acc_0"], di["stl_acc_topk_tvar_critic"]))

    trans_acc_keys = ["train", "test0", "test_sim", "bay_0", "bay_cri", "bay_sim", "topT_cri", "topT_sim", "samp_cri"]

    envs = sorted(set([kk.split("-")[-1] for kk in metrics]))
    for env in metrics:
        for method_name in metrics[env]:
            for horizon in metrics[env][method_name]:
                tmp_cnt=0
                for seed in metrics[env][method_name][horizon]:
                    tmp_cnt += len(metrics[env][method_name][horizon][seed])
                print(env, method_name, horizon, tmp_cnt)

    viz_metrics={}
    for env in envs:
        cnt=0
        for env_name in metrics:
            if env in env_name:
                viz_metrics[env]={}
                split_part=env_name.split("-")[0]
                for mi, method in enumerate(metrics[env_name]):
                    viz_metrics[env][method]={}
                    for horizon in metrics[env_name][method]:
                        viz_metrics[env][method][horizon]={}
                        for seed in metrics[env_name][method][horizon]:
                            viz_metrics[env][method][horizon][seed]={}
                            
                            n_stls = len(metrics[env_name][method][horizon][seed])
                            cnt+=1
                            all_stls = list(metrics[env_name][method][horizon][seed].keys())
                            acc_keys = list([xx for xx in metrics[env_name][method][horizon][seed][all_stls[0]].keys() if xx != "train" and xx!= "stl_rate"])
                            
                            for stl_i in all_stls:
                                if method=="0ours":
                                    target_key = "stl_acc_samp_critic"
                                elif method=="1oursB":
                                    target_key = "stl_acc_topk_tvar_critic"
                                else:
                                    target_key = "stl_acc_sim"
                                viz_metrics[env][method][horizon][seed][stl_i] = {
                                    "success rate": metrics[env][method][horizon][seed][stl_i][target_key],
                                    "train": metrics[env][method][horizon][seed][stl_i]["train"],
                                    "stl_rate": metrics[env][method][horizon][seed][stl_i]["stl_rate"],
                                }
                                
                            for key in acc_keys:    
                                metrics[env_name][method][horizon][seed]["avg_"+key] = \
                                    np.mean([metrics[env_name][method][horizon][seed][kk][key] for kk in all_stls])
                                metrics[env_name][method][horizon][seed]["str_"+key] = \
                                    "".join(["1" if metrics[env_name][method][horizon][seed][kk][key]>0 else "O" for kk in sorted(all_stls)])
                            if cnt==1:
                                print("%-8s"%env, "TLEN", "SEED", " ".join(["%21s"%xx for xx in trans_acc_keys]), )
                                # print("%-9s"%env_name, " ".join(["%9s"%xx[-7:] for xx in ["train_acc", "train_acc0", "stl_acc_sim"]+find_key_list]), )
                            print("%-8s"%(method), "%4s"%(horizon), seed, " ".join(["%9.4f(%10s)"%(metrics[env_name][method][horizon][seed]["avg_"+key], 
                                                                            metrics[env_name][method][horizon][seed]["str_"+key]) for key in acc_keys]))
        print()        

    for env_name in viz_metrics:
        for method in viz_metrics[env_name]:
            for horizon in viz_metrics[env_name][method]:
                tmp_cnt=0
                for seed in viz_metrics[env_name][method][horizon]:
                    tmp_cnt += len(viz_metrics[env_name][method][horizon][seed])
                print(method, horizon, tmp_cnt)
    np.savez(EXP_DIR+"horizon_viz_metrics.npz", data=viz_metrics)
else:
    viz_metrics = np.load(EXP_DIR+"horizon_viz_metrics.npz", allow_pickle=True)['data'].item()
    
print("*"*64)
for env_name in viz_metrics:
    for method in viz_metrics[env_name]:
        for horizon in viz_metrics[env_name][method]:
            tmp_cnt=0
            for seed in viz_metrics[env_name][method][horizon]:
                tmp_cnt += len(viz_metrics[env_name][method][horizon][seed])
            print(method, horizon, tmp_cnt)

seeds = [1007, 1008, 1009, 1010, 1011, 1012, 1013]
considered_stls = [18,19,20,21,22]
env_name="0lin"
plot_data = {}
for method in viz_metrics[env_name]:
    plot_data[method] = {}
    for seed in seeds:
        plot_data[method][seed]={}
        for horizon in viz_metrics[env_name][method]:
            plot_data[method][seed][horizon] = np.mean([viz_metrics[env_name][method][horizon][seed][str(stl_i)]["success rate"] for stl_i in considered_stls])

methods_in_order = ["3cem", "4taumdp", "6fmdp",  "5rnn", "2grad", "0ours", "1oursB"]
methods_d = {
    "0ours": r'$\mathrm{Ours}$',
    "1oursB": r'$\mathrm{Ours}^*$',
    "2grad": r'$\mathrm{Grad}$',
    "3cem": r'$\mathrm{CEM}$',
    "4taumdp": r'$\tau\mathrm{-MDP}$', # Corrected
    "5rnn": r'$\mathrm{RNN}$',
    "6fmdp": r'$\mathrm{F-MDP}$'
}

color_map = {
    "3cem": "goldenrod", "4taumdp": "darkseagreen", "6fmdp": "cadetblue",
    "5rnn": "slategray", "2grad": "darkgray", "0ours": "salmon", "1oursB": "firebrick"
}
FONTSIZE=18

fig, ax = plt.subplots(figsize=(14, 5))
for method in methods_in_order:
    horizons = sorted(plot_data[method][1007].keys())
    horizon_curves = np.array([[plot_data[method][seed][horizon] for horizon in horizons] for seed in seeds])
    curves_avg = np.mean(horizon_curves, axis=0)
    curves_std = np.std(horizon_curves, axis=0)
    
    is_ours = "ours" in method
    linewidth = 4.0 if is_ours else 2.5
    linestyle = '-' if is_ours else '--'
    zorder = 10 if is_ours else 5
    ax.plot(horizons, curves_avg, label=methods_d[method], color=color_map[method],
        marker='o', markersize=8, linestyle=linestyle, linewidth=linewidth, zorder=zorder)
    ax.fill_between(horizons, curves_avg - curves_std, curves_avg + curves_std, color=color_map[method], alpha=0.1)

handles, labels = ax.get_legend_handles_labels()
ax.axvspan(500, 1000, color='gray', alpha=0.1, zorder=0) # Removed label to keep legend clean
ax.annotate('Performance degrades', xy=(1000, 0.003125), xytext=(800, 0.3), arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8), fontsize=FONTSIZE, ha='center', zorder=10000)
ax.annotate('Ours* remains robust', xy=(1000, 0.99375), xytext=(750, 0.75), arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8), fontsize=FONTSIZE, ha='center', zorder=10000)

ax.set_xticks(sorted(horizons))
ax.set_xticklabels(sorted(horizons))
ax.set_xlabel('STL task horizon', fontsize=FONTSIZE)
ax.set_ylabel('Success rate', fontsize=FONTSIZE)
ax.tick_params(axis='x', labelsize=FONTSIZE)
ax.tick_params(axis='y', labelsize=FONTSIZE)
ax.set_ylim(-0.05, 1.05)
ax.set_xlim(0, 1050)
ax.grid(True, which='both', linestyle='--', linewidth=0.5)

# --- REPLACED a.legend() with fig.legend() ---
fig.legend(
    handles,
    labels,
    loc='upper center',          # Position the legend box
    bbox_to_anchor=(0.5, 1.04), # Place the anchor point above the plot
    ncol=len(methods_in_order), # Set number of columns to make it one line
    fontsize=FONTSIZE-1,
    # frameon=False              # Optional: remove the legend box frame
    handletextpad=0.5,
    labelspacing=0.3,
    columnspacing=1.1,
)

# --- Finalize and Display ---
# Use subplots_adjust to ensure the legend doesn't overlap with the title if you add one
plt.subplots_adjust(top=0.92)

# plt.show()
plt.savefig(EXP_DIR+"curve_plot_horizons6.png", dpi=300, bbox_inches='tight')
plt.savefig(EXP_DIR+"curve_plot_horizons6.pdf", bbox_inches='tight')
