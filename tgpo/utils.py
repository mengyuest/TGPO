import os
from os.path import join as ospj
import sys
import time
import shutil
from datetime import datetime
import random
import numpy as np
import imageio
import matplotlib.pyplot as plt

############################### 
THE_EXP_ROOT_DIR="exps_tgpo"  # 
###############################

def plt_save_close(img_path, bbox_inches='tight', pad_inches=0.1):
    plt.savefig(img_path, bbox_inches=bbox_inches, pad_inches=pad_inches)
    plt.close()

def get_exp_dir(just_local=False):
    if just_local:
        return "./"
    else:
        if "MY_EXPS_DIR" not in os.environ:
            dataroot="../"
        else:
            dataroot=os.environ["MY_EXPS_DIR"]
        dataroot=os.path.join(dataroot, THE_EXP_ROOT_DIR)
        return dataroot

def get_model_path(pretrained_path, just_local=False):
    return ospj(get_exp_dir(just_local), smart_path(pretrained_path))

def generate_gif(gif_path, duration, fs_list):
    with imageio.get_writer(gif_path, mode='I', duration=duration, loop=0) as writer:
        for filename in fs_list:
            image = imageio.imread(filename)
            writer.append_data(image)

def find_path(path, just_local=False):
    return os.path.join(get_exp_dir(just_local), path)

def find_npz_path(path, just_local=False):
    if ".npz" not in path:
        path = os.path.join(path, "cache.npz")
    if path.startswith("/"):
        path = path
    else:
        path = os.path.join(get_exp_dir(just_local=just_local), path)
    return path

def smart_npy_path(s):
    if ".npz" not in s:
        s = s+"/results.npz"
    s = os.path.join(get_exp_dir(False), s)
    return s

def smart_path(s):
    if ".ckpt" not in s:
        s = s+"/models/model_last.ckpt"
    return s

def jax_smart_path(s, just_local=False):
    if "ckpt_" not in s:
        s = s + "/models/ckpt_last0"
    s = os.path.join(get_exp_dir(just_local), s)
    s = os.path.abspath(s)
    return s

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    # torch.manual_seed(seed)

# TODO create the exp directory
def setup_exp_and_logger(args, set_gpus=True, just_local=False, test=False, dryrun=False):
    seed_everything(args.seed)
    if set_gpus and hasattr(args, "gpus") and args.gpus is not None:
        os.environ["D4RL_SUPPRESS_IMPORT_ERROR"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    
    if dryrun:
        return
    sys.stdout = logger = Logger()
    EXP_ROOT_DIR = get_exp_dir(just_local)
    if test:
        tuples = args.net_pretrained_path.split("/")
        if ".ckpt" in tuples[-1] or ".zip" in tuples[-1] :
            EXP_ROOT_DIR = ospj(EXP_ROOT_DIR, tuples[-3])
        elif "checkpoint_" in tuples[-1]:
            EXP_ROOT_DIR = "/".join(tuples[:-3])
        else:
            EXP_ROOT_DIR = ospj(EXP_ROOT_DIR, tuples[-1])
        
        if hasattr(args, "suffix") and args.suffix is not None:
            suffix="_"+args.suffix
        else:
            suffix=""
        args.exp_dir_full = os.path.join(EXP_ROOT_DIR, "test_%s%s" % (logger._timestr, suffix))
    else:
        keys = []  # ["exp"]
        if any([args.exp_name.startswith(key) for key in keys]) and "debug" not in str.lower(args.exp_name) and "dbg" not in str.lower(args.exp_name):
            args.exp_dir_full = os.path.join(EXP_ROOT_DIR, args.exp_name)
        else:
            args.exp_dir_full = os.path.join(EXP_ROOT_DIR, "g%s_%s" % (logger._timestr, args.exp_name))
    args.viz_dir = os.path.join(args.exp_dir_full, "viz")
    args.src_dir = os.path.join(args.exp_dir_full, "src")
    args.model_dir = os.path.join(args.exp_dir_full, "models")
    os.makedirs(args.viz_dir, exist_ok=True)
    os.makedirs(args.src_dir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)
    
    from pathlib import Path
    MAX_DIR_DEPTH=6
    destination_root = Path(args.src_dir)
    for source_path in Path('.').glob('**/*.py'):
        path_depth = len(source_path.parts)
        if path_depth > MAX_DIR_DEPTH:
            print(f"Skipping {source_path} because its depth ({path_depth}) > {MAX_DIR_DEPTH}.")
            continue
        destination_path = destination_root / source_path
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)        
    
    logger.create_log(args.exp_dir_full)
    write_cmd_to_file(args.exp_dir_full, sys.argv)
    np.savez(os.path.join(args.exp_dir_full, 'args'), args=args)
    return args


# TODO logger
class Logger(object):
    def __init__(self):
        self._terminal = sys.stdout
        self._timestr = datetime.fromtimestamp(time.time()).strftime("%m%d-%H%M%S")

    def create_log(self, log_path):
        self.log = open(log_path + "/log-%s.txt" % self._timestr, "a", 1)

    def write(self, message):
        self._terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass

def write_cmd_to_file(log_dir, argv):
    if argv[0].startswith("/"):
        module_name = argv[0].split("/")[-1].split(".py")[0]
        package_name = argv[0].split("/")[-2]
        with open(ospj(log_dir, "cmd.txt"), "w") as f:
            f.write("python -m " + package_name + "." + module_name + " " + " ".join(argv[1:]))
    else:
        with open(ospj(log_dir, "cmd.txt"), "w") as f:
            f.write("python " + " ".join(argv))