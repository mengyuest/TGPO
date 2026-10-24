import os
import numpy as np
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import tgpo.utils as utils

def nice_s(arr):
    return " ".join(["%.2f"%xx for xx in arr])

def main():
    EXP_DIR="../" + utils.THE_EXP_ROOT_DIR + "/"
    IGNORES = ["OBSOLETE", "ANT", "GOAL_ANT"]
    DIRECT_LOAD = False
    START_NAME="BLABLABLA"
    END_NAME="NANANA"
    CODE_NAME_LIST = ["axis"]
    
    
    if DIRECT_LOAD==False:
        start = True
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
                if not include_this_one:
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

        seeds = []

        metrics = {}
        for item_i, (dname, item) in enumerate(data_list):
            number = dname.split("_")[-1]
            
            if number.isnumeric() and int(number) >100:
                USE_SEED=1
                seed = int(number)
            else:
                if "nt" in number:
                    continue
                else:
                    USE_SEED=0
                    seed = 1007
            if seed not in seeds:
                seeds.append(seed)
            
            env_name = dname.split("_")[2]
            if env_name not in metrics:
                metrics[env_name]={}
            
            method_name = dname.split("_")[3]
            if method_name not in metrics[env_name]:
                metrics[env_name][method_name]={}
            
            if seed not in metrics[env_name][method_name]:
                metrics[env_name][method_name][seed]={}
            
            stl_type = dname.split("_")[4]
            if stl_type not in metrics[env_name][method_name][seed]:
                metrics[env_name][method_name][seed][stl_type]={}
 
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
            
            print("%04d %50s %8s %10s %10s %02d %.4f %.4f %.4f"%(
                item_i, item["meta"]["exp_dir_full"], seed, item["meta"]["env"], item["meta"]["method"], item["meta"]["stl_type"], 
                di["train_acc"], di["stl_acc_0"], di["stl_acc_topk_tvar_critic"]))

        trans_acc_keys = ["train", "test0", "test_sim", "bay_0", "bay_cri", "bay_sim", "topT_cri", "topT_sim", "samp_cri"]

        envs = sorted(set([kk.split("-")[-1] for kk in metrics]))
        print(envs)

        # num_of_seeds check
        valid_exps = 0
        total_exps = 0

        for env_name in metrics:
            for method in metrics[env_name]:
                n_seeds = 0
                for seed in metrics[env_name][method]:
                    if method != "6fmdp":
                        if len(metrics[env_name][method][seed])==10:
                            valid_exps += 1
                            n_seeds += 1
                        else:
                            print(env_name, method, seed, metrics[env_name][method][seed].keys())
                    else:
                        if len(metrics[env_name][method][seed])==5:
                            valid_exps += 1
                            n_seeds += 1
                        else:
                            print(env_name, method, seed, metrics[env_name][method][seed].keys())
                    total_exps += 1
                print("%8s %8s n_seeds:%d VALID:%04d TOTAL:%04d"%(env_name, method, n_seeds, valid_exps, total_exps))

        viz_metrics={}
        for env in envs:
            cnt=0
            for env_name in metrics:
                if env in env_name:
                    viz_metrics[env]={}
                    split_part=env_name.split("-")[0]
                    for mi, method in enumerate(metrics[env_name]):
                        viz_metrics[env][method]={}
                        
                        for seed in seeds:
                            if seed not in metrics[env_name][method]:
                                continue
                            n_stls = len(metrics[env_name][method][seed])
                            if ("fmdp" not in method and n_stls<10) or ("fmdp" in method and n_stls<5):
                                continue
                            viz_metrics[env][method][seed]={}
                            cnt+=1
                            all_stls = list(metrics[env_name][method][seed].keys())
                            acc_keys = list([xx for xx in metrics[env_name][method][seed][all_stls[0]].keys() if xx != "train" and xx!= "stl_rate"])
                            
                            for stl_i in all_stls:
                                if method=="0ours":
                                    target_key = "stl_acc_samp_critic"
                                elif method=="1oursB":
                                    target_key = "stl_acc_topk_tvar_critic"
                                else:
                                    target_key = "stl_acc_sim"
                                viz_metrics[env][method][seed][stl_i] = {
                                    "success rate": metrics[env][method][seed][stl_i][target_key],
                                    "train": metrics[env][method][seed][stl_i]["train"],
                                    "stl_rate": metrics[env][method][seed][stl_i]["stl_rate"],
                                }
                                
                            for key in acc_keys:    
                                metrics[env_name][method][seed]["avg_"+key] = \
                                    np.mean([metrics[env_name][method][seed][kk][key] for kk in all_stls])
                                metrics[env_name][method][seed]["str_"+key] = \
                                    "".join(["1" if metrics[env_name][method][seed][kk][key]>0 else "O" for kk in sorted(all_stls)])
                            if cnt==1:
                                print("%-8s"%env, "SEED", " ".join(["%21s"%xx for xx in trans_acc_keys]), )
                            print("%-8s"%(method), "%4s"%(seed), " ".join(["%9.4f(%10s)"%(metrics[env_name][method][seed]["avg_"+key], 
                                                                            metrics[env_name][method][seed]["str_"+key]) for key in acc_keys]))
            print()

        np.savez("%s/viz_metrics_data_full.npz"%(EXP_DIR), data=viz_metrics)
    else:
        viz_metrics = np.load("%s/viz_metrics_data_full.npz"%(EXP_DIR), allow_pickle=True)['data'].item()
    
    
    envs = ["0lin", "1car", "2arm", "3drone", "4ant"]
    envs_d = {
        "0lin": "Linear",
        "1car": "Unicycle",
        "2arm": "Franka Panda",
        "3drone": "Quadrotor",
        "4ant": "Ant",
    }
    methods = ["3cem", "4taumdp", "6fmdp",  "5rnn", "2grad", "0ours", "1oursB"]
    methods_d = {
        "0ours": r'$\text{Ours}$',   #"Ours",
        "1oursB": r'$\text{Ours}^*$', # "Ours*"
        "2grad": r'$\text{Grad}$',   #"Grad",
        "3cem": r'$\text{CEM}$',   #"CEM",
        "4taumdp": r'$\tau\text{-MDP}$',   #"Tau-MDP",
        "5rnn": r'$\text{RNN}$',   #"RNN",
        "6fmdp": r'$\text{F-MDP}$',   #"F-MDP",
    }
    max_T = -1
    plot_data = {env: {method: {} for method in methods} for env in envs}
    for env in envs:
        for method in methods:
            if method not in viz_metrics[env]:
                # print("Missing", method, "in", env, "~~~")
                plot_data[env][method]['avg_total_avg'] = 0.0
                plot_data[env][method]['avg_13_17_avg'] = 0.0
                plot_data[env][method]['avg_18_22_avg'] = 0.0
                plot_data[env][method]['train_avg'] = 0.0
                plot_data[env][method]['avg_total_std'] = 0.0
                plot_data[env][method]['avg_13_17_std'] = 0.0
                plot_data[env][method]['avg_18_22_std'] = 0.0
                plot_data[env][method]['train_std'] = 0.0
                continue
            poss_seeds = sorted(viz_metrics[env][method].keys())
            # print(env, method, poss_seeds)
            for seed in poss_seeds:
                plot_data[env][method][seed] = {}
                all_rates = [xx["success rate"] for xx in viz_metrics[env][method][seed].values()]
                all_times = [xx["train"] for xx in viz_metrics[env][method][seed].values()]
                max_T = max(max_T, np.max(all_times))
                rates_13_17 = [v["success rate"] for k, v in viz_metrics[env][method][seed].items() if 13 <= int(k) <= 17]
                rates_18_22 = [v["success rate"] for k, v in viz_metrics[env][method][seed].items() if 18 <= int(k) <= 22]

                plot_data[env][method][seed]['avg_total'] = np.sum(all_rates)/10 if all_rates else 0
                plot_data[env][method][seed]['avg_13_17'] = np.sum(rates_13_17)/5 if rates_13_17 else 0
                plot_data[env][method][seed]['avg_18_22'] = np.sum(rates_18_22)/5 if rates_18_22 else 0
                plot_data[env][method][seed]["train"] = np.mean(all_times)
            
            plot_data[env][method]['avg_total_avg'] = np.mean([plot_data[env][method][seed]['avg_total'] for seed in poss_seeds])
            plot_data[env][method]['avg_13_17_avg'] = np.mean([plot_data[env][method][seed]['avg_13_17'] for seed in poss_seeds])
            plot_data[env][method]['avg_18_22_avg'] = np.mean([plot_data[env][method][seed]['avg_18_22'] for seed in poss_seeds])
            plot_data[env][method]["train_avg"] = np.mean([plot_data[env][method][seed]['train'] for seed in poss_seeds])
            plot_data[env][method]['avg_total_std'] = np.std([plot_data[env][method][seed]['avg_total'] for seed in poss_seeds])
            plot_data[env][method]['avg_13_17_std'] = np.std([plot_data[env][method][seed]['avg_13_17'] for seed in poss_seeds])
            plot_data[env][method]['avg_18_22_std'] = np.std([plot_data[env][method][seed]['avg_18_22'] for seed in poss_seeds])
            plot_data[env][method]["train_std"] = np.std([plot_data[env][method][seed]['train'] for seed in poss_seeds])

            for stl_i in range(13, 23):
                if str(stl_i) in viz_metrics[env][method][seed]:
                    plot_data[env][method][str(stl_i)+"_avg"] = np.mean([viz_metrics[env][method][seed][str(stl_i)]["success rate"] for seed in poss_seeds])
                    plot_data[env][method][str(stl_i)+"_std"] = np.std([viz_metrics[env][method][seed][str(stl_i)]["success rate"] for seed in poss_seeds])
            print("%7s %10s %8.4f (two-layer:%8.4f multi-layer:%8.4f)"%(
                env, method, plot_data[env][method]['avg_total_avg']*100, 
                plot_data[env][method]['avg_18_22_avg']*100, plot_data[env][method]['avg_13_17_avg']*100, ))
    # Setup for the plot aesthetics
    color_map = {
        "3cem": "goldenrod", "4taumdp": "darkseagreen", "6fmdp": "cadetblue",
        "5rnn": "slategray", "2grad": "darkgray", "0ours": "salmon", "1oursB": "firebrick"
    }
    method_colors = [color_map[name] for name in methods]
    
    # FIND IMPROVEMENT OVER THE SECOND BEST BASELINE
    avg_advantage=[]
    for env in plot_data:
        all_baselines = [plot_data[env][bsl_method]['avg_total_avg'] for bsl_method in ["3cem", "4taumdp", "6fmdp", "5rnn", "2grad"]]
        tgpo_star = plot_data[env]["1oursB"]['avg_total_avg']
        advantage = tgpo_star - np.max(all_baselines)
        avg_advantage.append(advantage)
        print(env, advantage)
    print("average", np.mean(avg_advantage))
    # OTHER BAR PLOT
    # one plot stack-2-merge
    FONTSIZE = 16
    
    # two-plot
    CAPSIZE = 5
    bar_width = 0.35
    plt.style.use('seaborn-v0_8-paper')
    fig, axes = plt.subplots(2, 5, figsize=(15, 3.6), sharey=True)
    method_indices = np.arange(len(methods))
    for i, env in enumerate(envs):
        
        all_avg_times_avg1 = [plot_data[env][method]['avg_13_17_avg'] for method in methods]
        all_avg_times_avg2 = [plot_data[env][method]['avg_18_22_avg'] for method in methods]
        all_avg_times_avg3 = [plot_data[env][method]['avg_total_avg'] for method in methods]
        all_avg_times_std1 = [plot_data[env][method]['avg_13_17_std'] for method in methods]
        all_avg_times_std2 = [plot_data[env][method]['avg_18_22_std'] for method in methods]
        all_avg_times_std3 = [plot_data[env][method]['avg_total_std'] for method in methods]
        
        ax = axes[0][i]
        ax.bar(method_indices, all_avg_times_avg3, 
                   yerr=all_avg_times_std3, capsize=CAPSIZE, error_kw={'markeredgewidth':1}, width=bar_width*2, color=method_colors, alpha=1.0, zorder=80)
        # --- Aesthetics and Labels ---
        ax.set_xticks(method_indices)
        ax.set_xticklabels([])
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', linestyle='--', alpha=0.8, color='gray', zorder=-999)
        ax.tick_params(axis='y', labelsize=FONTSIZE)
        if i == 0:
            ax.set_ylabel('Success rate', fontsize=FONTSIZE)
        
        ax = axes[1][i]
        ax.bar(method_indices-bar_width/2, all_avg_times_avg2, hatch="/",
                   yerr=all_avg_times_std2, capsize=CAPSIZE, error_kw={'markeredgewidth':1}, 
                   width=bar_width, color=method_colors, alpha=0.5, zorder=80)
        ax.bar(method_indices+bar_width/2, all_avg_times_avg1, hatch="\\\\\\",
                   yerr=all_avg_times_std1, capsize=CAPSIZE, error_kw={'markeredgewidth':1}, 
                   width=bar_width, color=method_colors, alpha=0.85, zorder=80)
        

        ax.set_xticks(method_indices)
        ax.set_xticklabels([])
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', linestyle='--', alpha=0.8, color='gray', zorder=-999)
        ax.tick_params(axis='y', labelsize=FONTSIZE)
        ax.set_title(f'{envs_d[env]}', fontsize=FONTSIZE, y=-0.25)
        if i == 0:
            ax.set_ylabel('Success rate', fontsize=FONTSIZE)
        
    
    legend_handles = [mpatches.Patch(color=color_map[met], alpha=0.8, label=methods_d[met]) for met in methods]
    stl_legends = [
            mpatches.Patch(facecolor="white", alpha=1.0, hatch="/", edgecolor='black', linewidth=1.5, label="Two-layer STLs"),
            mpatches.Patch(facecolor="white", alpha=1.0, hatch="\\\\\\", edgecolor='black', linewidth=1.5, label="Multi-layer STLs"),
        ]
    legend_handles = legend_handles + stl_legends
    fig.legend(
        handles=legend_handles,
        loc='upper center', 
        bbox_to_anchor=(0.5, 1.11), 
        ncol=len(legend_handles), 
        fontsize=FONTSIZE,
        labelspacing=0.05,
        handlelength=1.6,
        columnspacing=1.0,
    )
    
    
    plt.tight_layout()
    plt.savefig("%s/bar_plot_seeds_full_v2_new.png"%(EXP_DIR), dpi=300, bbox_inches='tight')
    plt.savefig("%s/bar_plot_seeds_full_v2_new.pdf"%(EXP_DIR), bbox_inches='tight')
    plt.close()
    
    
    ###################### 1. BAR PLOT (time only) ###########################
    plt.style.use('seaborn-v0_8-paper')
    fig, axes = plt.subplots(1, 5, figsize=(15, 3), sharey=False)

    # Bar plot settings
    # method_indices = np.arange(len(methods))
    # bar_width_main = 0.7
    # bar_width_inner = 0.3
    CAPSIZE = 5
    bar_width = 0.8
    for i, env in enumerate(envs):   
        all_avg_times_avg = [plot_data[env][method]["train_avg"] for method in methods]
        all_avg_times_std = [plot_data[env][method]["train_std"] for method in methods]
                
        curr_max_t = np.max(all_avg_times_avg)
        
        print(env, methods[0], methods[3], methods[-1], all_avg_times_avg[0]/all_avg_times_avg[-1], all_avg_times_avg[3]/all_avg_times_avg[-1])
        
        new_ax = axes[i]
        new_ax.bar(method_indices, all_avg_times_avg, yerr=all_avg_times_std, capsize=CAPSIZE, error_kw={'markeredgewidth':1}, width=bar_width, color=method_colors, alpha=1.0, zorder=80)
        new_ax.set_xticks(method_indices)
        new_ax.set_xticklabels([])
        new_ax.set_ylim(0, curr_max_t) # max_T
        new_ax.grid(axis='y', linestyle='--', alpha=0.8, color='gray', zorder=-999)
        new_ax.tick_params(axis='y', labelsize=14)
        new_ax.set_title(f'{envs_d[env].capitalize()}', fontsize=FONTSIZE, y=-0.2)
        
        if i == 0:
            new_ax.set_ylabel("Training time (s)", fontsize=FONTSIZE)

    legend_handles = [
        mpatches.Patch(color=color_map[met], alpha=0.8, label=methods_d[met]) for met in methods
    ]
    fig.legend(
        handles=legend_handles,
        loc='upper center', 
        bbox_to_anchor=(0.5, 1.2), 
        ncol=len(legend_handles), 
        fontsize=FONTSIZE,
        columnspacing=5.0,
    )
    
    plt.tight_layout()
    plt.savefig("%s/bar_plot_seeds_3_time_new.png"%(EXP_DIR), dpi=300, bbox_inches='tight')
    plt.savefig("%s/bar_plot_seeds_3_time_new.pdf"%(EXP_DIR), bbox_inches='tight')
    plt.close()
    

    ###################### 2. CURVE PLOT ###########################
    plot_data_curves = {env: {method: {} for method in methods} for env in envs}
    for env in envs:
        for method in methods:
            if env=="4ant" and method=="2grad":
                plot_data_curves[env][method]['mean'] = np.array([0.0])
                plot_data_curves[env][method]['std'] = np.array([0.0])
                continue
                
            poss_seeds = sorted(viz_metrics[env][method].keys())
            for seed in poss_seeds:
                plot_data_curves[env][method][seed]={}
                # Stack all STL curves for a given method into a single 2D array
                all_curves = np.stack([xxx["stl_rate"] for xxx in viz_metrics[env][method][seed].values()], axis=0)     
                if all_curves.size > 0:
                    # Calculate mean and std deviation across all STLs for each time step
                    plot_data_curves[env][method][seed]['mean'] = np.mean(all_curves, axis=0)
                    plot_data_curves[env][method][seed]['std'] = np.std(all_curves, axis=0)
                    if method=="6fmdp":
                        plot_data_curves[env][method][seed]['mean'] = plot_data_curves[env][method][seed]['mean'] / 2
                        plot_data_curves[env][method][seed]['std'] = plot_data_curves[env][method][seed]['mean'] / 2
                else: # Handle cases with no data
                    raise NotImplementedError
            plot_data_curves[env][method]['mean'] = np.mean(np.stack([plot_data_curves[env][method][seed]['mean'] for seed in poss_seeds], axis=0), axis=0)
            plot_data_curves[env][method]['std'] = np.std(np.stack([plot_data_curves[env][method][seed]['mean'] for seed in poss_seeds], axis=0), axis=0)
            

    # --- 4. Plotting ---
    plt.style.use('seaborn-v0_8-paper')
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5), sharey=True)
    SCALE = 1.0
    for i, env in enumerate(envs):
        ax = axes[i]
        # Plotting loop remains the same
        for method in methods:
            mean_curve = plot_data_curves[env][method]['mean']
            std_curve = plot_data_curves[env][method]['std'] * SCALE
            color = color_map[method]
            x_axis = np.arange(len(mean_curve))
            ax.plot(x_axis, mean_curve, color=color, label=methods_d[method], linewidth=2)
            ax.fill_between(x_axis, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.2)

        # --- Aesthetics and Labels ---
        # MODIFIED: Combine environment name and "Training Steps" into one two-line label.
        ax.set_xlabel(f"Training Steps\n{envs_d[env]}", fontsize=FONTSIZE) # Reduced font size for better fit

        # Other settings
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, len(mean_curve) - 1)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        # Ticks on the x-axis are less meaningful if the label is "Training Steps"
        # You could customize or remove them if desired, e.g., ax.set_xticks([])
        ax.tick_params(axis='both', labelsize=FONTSIZE)

        if i == 0:
            ax.set_ylabel('Success Rate', fontsize=FONTSIZE)

    # --- Create a single, shared legend ---
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(methods),
        fontsize=FONTSIZE
    )

    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig("%s/stl_curves_seeds_full_new.png"%(EXP_DIR), dpi=300)
    plt.savefig("%s/stl_curves_seeds_full_new.pdf"%(EXP_DIR), dpi=300)
    plt.close()


if __name__ == "__main__":
    t1=time.time()
    main()
    t2=time.time()
    print("Finished in %.3f seconds"%(t2-t1))