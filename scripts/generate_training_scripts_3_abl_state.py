

code_names = [
    "Axis", "Bolt", "Core", "Dart", "Echo", "Flux", "Grid", "Hawk", "Iron", 
    "Jolt", "Kilo", "Lynx", "Mako", "Nova", "Onyx", "Pulse", "Quad", "Rook", 
    "Shade", "Tango", "Unit", "Volt", "Wolf", "Xeno", "Yeti", "Zero"]
code_index = 3
CODE=code_names[code_index].lower()

envs_cfg_names = [
    ("linear", None, "0lin"), 
]

methods_tup = [
    ("ours", "bayesian", "1oursB"),   
]

abl_code_tup_list = [
    ("sparse-r", "--sparse_r"),
    ("sparse-r-inv", "--sparse_r_inv"),
    ("sparse-r-inv-dist", "--sparse_r_inv_dist"),
    ("sparse-r-inv-prog", "--sparse_r_inv_prog"),
    ("state-x", "--state_x"),
    ("state-xt", "--state_xt"),
]

stl_type = ["%s"%x for x in range(13, 23)]
two_level_stls = ["%s"%x for x in range(18, 23)]
seeds = [1007, 1008, 1009, 1010, 1011, 1012, 1013]

EXEC = "python -m tgpo.train_tgpo"
SUFFIX = ""

def replace(s, key, value):
    caches = s.split(" ")
    new_caches = list(caches)
    found=False
    for c_i, cache in enumerate(caches):
        if cache==key:
            if found:
                exit("Duplicate entries found for '%s' in '%s'."%(key, s))
            found=True
            new_caches[c_i+1]=value
    if not found:
        new_caches.append(key)
        new_caches.append(value)
    # assert found
    return " ".join(new_caches)

outfile = "training_scripts_3_abl_state_%s.sh"%(CODE)
cnt=0
TMP_CMD_list=[]
for seed_i, seed in enumerate(seeds):
    for env, dyna, env_name in envs_cfg_names:
        cnt+=1
        for stl_i in stl_type:
            for method, config, method_name in methods_tup:
                for abl_code, abl_suffix in abl_code_tup_list:
                    if len(seeds)==1 and seed==1007:
                        EXP_NAME = f"{CODE}_{env_name}_{method_name}_{stl_i}_ABL-{abl_code}"
                    else:
                        EXP_NAME = f"{CODE}_{env_name}_{method_name}_{stl_i}_{seed}_ABL-{abl_code}"
                    NEW_SUFFIX = SUFFIX
                    # CONSIDER ENVs
                    if env=="linear":
                        NEW_SUFFIX += " -T 1000"
                        
                    elif env=="unicycle":
                        NEW_SUFFIX += " -T 1000"
                    
                    elif env=="panda":
                        NEW_SUFFIX += " -T 2000"
                    
                    elif env=="drone":
                        NEW_SUFFIX += f" -T 4000"
                    else:
                        raise NotImplementedError
                    
                    # CONSIDER METHODSs
                    if method=="ours" and config == "bayesian":
                        NEW_SUFFIX += " --oursB"
                    
                    if method=="grad":
                        NEW_SUFFIX = replace(NEW_SUFFIX, "--lr", "2e-4")
                    
                    # CONSIDER STLS
                    if method=="f-mdp" and stl_i not in two_level_stls:
                        continue
                    TEMPLATE = f"{EXEC} -e {EXP_NAME} -s {seed} -E {env} -M {method} -i {stl_i}{NEW_SUFFIX} {abl_suffix}"
                    
                    TMP_CMD_list.append(TEMPLATE)

# re-order and split to files
with open(outfile, "w") as f:
    for stl_i in stl_type:
        sub_dir = [record for record in TMP_CMD_list if "-i " + stl_i in record]
        f.write("##### STL=%s, %d commands\n"%(stl_i, len(sub_dir)))
        for seed in seeds:
            subsubsubsub_dir = [record for record in sub_dir if f"-s {seed}" in record]
            for line in subsubsubsub_dir:
                f.write(line+"\n")
        f.write("\n")
        f.write("\n")

print("%d commands generated and saved in %s"%(len(TMP_CMD_list), outfile))
