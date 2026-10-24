

code_names = [
    "Axis", "Bolt", "Core", "Dart", "Echo", "Flux", "Grid", "Hawk", "Iron", 
    "Jolt", "Kilo", "Lynx", "Mako", "Nova", "Onyx", "Pulse", "Quad", "Rook", 
    "Shade", "Tango", "Unit", "Volt", "Wolf", "Xeno", "Yeti", "Zero"]
code_index = 1
CODE=code_names[code_index].lower()

envs_cfg_names = [
    ("linear", None, "0lin"), 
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

horizons = [
    50, 
    200, 300, 500,
    800, 1000,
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

outfile = "training_scripts_1_horizon_%s.sh"%(CODE)
cnt=0
TMP_CMD_list=[]
for seed_i, seed in enumerate(seeds):
    for env, dyna, env_name in envs_cfg_names:
        for horizon in horizons:
            cnt+=1
            for stl_i in two_level_stls:
                for method, config, method_name in methods_tup:
                    if len(seeds)==1 and seed==1007:
                        EXP_NAME = f"{CODE}_{env_name}_{method_name}_{stl_i}_nt{horizon}"
                    else:
                        EXP_NAME = f"{CODE}_{env_name}_{method_name}_{stl_i}_nt{horizon}_{seed}"
                    NEW_SUFFIX = SUFFIX
                    # CONSIDER ENVs
                    if env=="linear":
                        if horizon < 100:
                            NEW_SUFFIX += " -T 2000"
                        else:                        
                            if horizon==200:
                                NEW_SUFFIX += " -T 1000 --dt 0.1"
                            elif horizon==300:
                                NEW_SUFFIX += " -T 1000 --dt 0.07"
                            elif horizon==400:
                                NEW_SUFFIX += " -T 1000 --dt 0.05"
                            elif horizon==500:
                                NEW_SUFFIX += " -T 1000 --dt 0.04"
                            elif horizon==800:
                                NEW_SUFFIX += " -T 1000 --dt 0.025"
                            elif horizon==1000:
                                NEW_SUFFIX += " -T 1000 --dt 0.02"
                            else:
                                raise NotImplementedError
                        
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
                    TEMPLATE = f"{EXEC} -e {EXP_NAME} -s {seed} -E {env} -M {method} --nt {horizon} -DC -i {stl_i}{NEW_SUFFIX}"
                    
                    if horizon>500:
                        TEMPLATE = "XLA_PYTHON_CLIENT_MEM_FRACTION=.95 " + TEMPLATE
                    
                    TMP_CMD_list.append(TEMPLATE)

# re-order and split to files
env_name="0lin"
n_split=2
with open(outfile, "w") as f:
    server_i=0
    for stl_i in two_level_stls:
        for idx in range(n_split):
            sub_dir = [record for record in TMP_CMD_list if "-i " + stl_i in record and int(record.split("-s ")[1].split(" -E")[0])%n_split==idx]
            f.write("##### Instance-%02d    STL=%s, seed%%1==%d, %d commands\n"%(server_i, stl_i, idx, len(sub_dir)))
            for seed in seeds:
                if seed % n_split !=idx:
                    continue
                subsub_dir = [record for record in sub_dir if env_name in record and f"-s {seed}" in record]
                for _, _, method_name in methods_tup:
                    subsubsub_dir = [record for record in subsub_dir if method_name in record]
                    for horizon in horizons:
                        sub_dir1 = [record for record in subsubsub_dir if "--nt " + str(horizon) + " " in record]
                        for line in sub_dir1:
                            f.write(line+"\n")
            server_i+=1
            f.write("\n")
            f.write("\n")

print("%d commands generated and saved in %s"%(len(TMP_CMD_list), outfile))
