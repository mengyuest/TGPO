

code_names = [
    "Axis", "Bolt", "Core", "Dart", "Echo", "Flux", "Grid", "Hawk", "Iron", 
    "Jolt", "Kilo", "Lynx", "Mako", "Nova", "Onyx", "Pulse", "Quad", "Rook", 
    "Shade", "Tango", "Unit", "Volt", "Wolf", "Xeno", "Yeti", "Zero"]
code_index = 0
CODE=code_names[code_index].lower()

envs_cfg_names = [
    ("linear", None, "0lin"), 
    ("unicycle", None, "1car"), 
    ("panda", None, "2arm"), 
    ("drone", "full", "3drone"),
    ("ant", None, "4ant"),
]

methods_tup = [
    ("ours",None, "0ours"), 
    ("ours", "bayesian", "1oursB"), 
    ("grad", None, "2grad"), 
    ("cem",None, "3cem"), 
    ("tau-mdp",None, "4taumdp"),
    ("f-mdp",None,"6fmdp"),
    ("rnn",None,"5rnn"),     
]

stl_type = ["%s"%x for x in range(13, 23)]
two_level_stls = ["%s"%x for x in range(18, 23)]
seeds=[1007, 1008, 1009, 1010, 1011, 1012, 1013]

PREFIX = ""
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

outfile = "training_scripts_0_main_%s.sh"%(CODE)
cnt=0
TMP_CMD_list=[]
for seed_i, seed in enumerate(seeds):
    for env, dyna, env_name in envs_cfg_names:
        cnt+=1
        for stl_i in stl_type:
            for method, config, method_name in methods_tup:
                EXP_NAME = f"{CODE}_{env_name}_{method_name}_{stl_i}_{seed}"
                NEW_SUFFIX = SUFFIX
                # CONSIDER ENVs
                PREFIX=""
                if env=="linear":
                    NEW_SUFFIX += " -T 1000"
                    
                elif env=="unicycle":
                    NEW_SUFFIX += " -T 1000"
                
                elif env=="panda":
                    NEW_SUFFIX += " -T 2000"
                
                elif env=="drone":
                    NEW_SUFFIX += " -T 4000"
                elif env=="ant":
                    NEW_SUFFIX += " -T 2000 --nt 200"
                    PREFIX = "XLA_PYTHON_CLIENT_MEM_FRACTION=.95 "
                    if method=="ours":
                        NEW_SUFFIX = replace(NEW_SUFFIX, "--n_chunks", "50")
                    elif method=="cem":
                        NEW_SUFFIX = replace(NEW_SUFFIX, "--n_chunks", "50")
                    elif method=="rnn":
                        NEW_SUFFIX = replace(NEW_SUFFIX, "--n_chunks", "50")
                    elif method=="tau-mdp":
                        NEW_SUFFIX = replace(NEW_SUFFIX, "--n_chunks", "200")
                    elif method=="f-mdp":
                        NEW_SUFFIX = replace(NEW_SUFFIX, "--n_chunks", "50")
                    else: # no grad for ant
                        continue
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
                
                TEMPLATE = f"{PREFIX}{EXEC} -e {EXP_NAME} -s {seed} -E {env} -M {method} -i {stl_i}{NEW_SUFFIX}"
                
                TMP_CMD_list.append(TEMPLATE)

# re-order and split to files
with open(outfile, "w") as f:
    for stl_i in stl_type:
        sub_dir = [record for record in TMP_CMD_list if "-i " + stl_i in record]
        f.write("##### STL=%s, %d commands\n"%(stl_i, len(sub_dir)))
        for _, _, env_name in envs_cfg_names:
            subsub_dir = [record for record in sub_dir if env_name in record]
            for _, _, method_name in methods_tup:
                subsubsub_dir = [record for record in subsub_dir if method_name in record]
                for line in subsubsub_dir:
                    f.write(line+"\n")
        f.write("\n")
        f.write("\n")


# re-order and split to files stl_i->seed->env->method
with open(outfile, "w") as f:
    for stl_i in stl_type:
        sub_dir = [record for record in TMP_CMD_list if "-i " + stl_i in record]
        f.write("##### STL=%s, %d commands\n"%(stl_i, len(sub_dir)))
        for seed in seeds:
            sub_dir_seed = [record for record in sub_dir if f"-s {seed}" in record]
            for _, _, env_name in envs_cfg_names:
                subsub_dir = [record for record in sub_dir_seed if env_name in record]
                for _, _, method_name in methods_tup:
                    subsubsub_dir = [record for record in subsub_dir if method_name in record]
                    for line in subsubsub_dir:
                        f.write(line+"\n")
        f.write("\n")
        f.write("\n")


print("%d commands generated and saved in %s"%(len(TMP_CMD_list), outfile))
